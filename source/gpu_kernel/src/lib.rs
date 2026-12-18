//! Verus for GPU: the kernel syntax.
//!
//! `kernel fn NAME(..) requires .. { .. }` inside `verus!` is a GPU kernel written per thread,
//! as in CUDA. This crate turns it into ordinary Verus items in the encoding of the trusted
//! GPU model (`gpu/lib/gpu.rs`). What a kernel author used to write by hand against that
//! model (the footprint of every access, the block and warp schedules, the loop invariants
//! about phases) is inferred from the body; the inference is a port of faial-subgroup's
//! (`infer.rs`). Nothing this crate produces is trusted: Verus and the model check it.

pub mod check;
pub mod claims;
pub mod cuda;
pub mod emit;
pub mod ensures;
pub mod erase;
pub mod export;
pub mod fmt;
pub mod infer;
pub mod kernel;
pub mod mma;
pub mod one_program;
pub mod sym;
pub mod values;

pub use kernel::Error;

use proc_macro2::{Delimiter, Group, Ident, TokenStream, TokenTree};
use verus_syn::parse::{Parse, ParseStream};
use verus_syn::{Item, ItemFn};

/// `kernel` is not a keyword of the parser: `kernel fn NAME` is recognised here, on the
/// token stream of a `verus!` block, and becomes `fn <MANGLE>NAME`, which `expand_items`
/// picks up after parsing. This keeps the parser fork (`dependencies/syn`) unchanged.
///
/// So is the proof of an `ensures` clause of a kernel: `CLAUSE by { PROOF }` becomes the two
/// clauses `CLAUSE, ensures_by__({ PROOF })` (`kernel::BY`), which `kernel::parse` puts
/// together again. This is done from the name of a kernel to the next `fn`: there, `by`
/// before braces and outside every bracket is nothing else.
pub fn preprocess(stream: TokenStream) -> TokenStream {
    let tokens: Vec<TokenTree> = stream.into_iter().collect();
    let mut out: Vec<TokenTree> = Vec::with_capacity(tokens.len());
    let is_ident =
        |t: Option<&TokenTree>, name: &str| matches!(t, Some(TokenTree::Ident(i)) if i == name);
    let mut in_kernel = false;
    let mut i = 0;
    while i < tokens.len() {
        if is_ident(tokens.get(i), "kernel") && is_ident(tokens.get(i + 1), "fn") {
            if let Some(TokenTree::Ident(name)) = tokens.get(i + 2) {
                out.push(tokens[i + 1].clone());
                out.push(TokenTree::Ident(Ident::new(
                    &format!("{}{}", kernel::MANGLE, name),
                    name.span(),
                )));
                in_kernel = true;
                i += 3;
                continue;
            }
        }
        if is_ident(tokens.get(i), "fn") {
            in_kernel = false;
        }
        if in_kernel && is_ident(tokens.get(i), "by") {
            if let Some(TokenTree::Group(g)) = tokens.get(i + 1) {
                if g.delimiter() == Delimiter::Brace {
                    let span = tokens[i].span();
                    let mut comma = proc_macro2::Punct::new(',', proc_macro2::Spacing::Alone);
                    comma.set_span(span);
                    out.push(TokenTree::Punct(comma));
                    out.push(TokenTree::Ident(Ident::new(kernel::BY, span)));
                    let mut arg = Group::new(
                        Delimiter::Parenthesis,
                        std::iter::once(tokens[i + 1].clone()).collect(),
                    );
                    arg.set_span(g.span());
                    out.push(TokenTree::Group(arg));
                    i += 2;
                    continue;
                }
            }
        }
        // the body of an inline module: `mod NAME { .. }`
        if let TokenTree::Group(g) = &tokens[i] {
            let after_mod = i >= 2
                && is_ident(tokens.get(i - 2), "mod")
                && matches!(tokens.get(i - 1), Some(TokenTree::Ident(_)));
            if g.delimiter() == Delimiter::Brace && after_mod {
                let mut inner = Group::new(Delimiter::Brace, preprocess(g.stream()));
                inner.set_span(g.span());
                out.push(TokenTree::Group(inner));
                i += 1;
                continue;
            }
        }
        out.push(tokens[i].clone());
        i += 1;
    }
    out.into_iter().collect()
}

/// A sequence of items, as in the body of a `verus!` block.
pub struct Items(pub Vec<Item>);

impl Parse for Items {
    fn parse(input: ParseStream) -> verus_syn::parse::Result<Items> {
        let mut items = Vec::new();
        while !input.is_empty() {
            items.push(input.parse()?);
        }
        Ok(Items(items))
    }
}

/// A kernel with everything the inference found out about it.
pub struct Analysed {
    pub kernel: kernel::Kernel,
    pub inferred: infer::Inferred,
    /// The items the kernel expands to.
    items: Vec<Item>,
}

pub fn analyse(f: ItemFn) -> Result<Analysed, Vec<Error>> {
    let kernel = kernel::parse(f)?;
    let inferred = infer::infer(&kernel)?;
    // What only the expansion finds (a launch contract that mentions the thread, a body the
    // erasure check cannot read) is an error of the kernel for every tool: a kernel without
    // an expansion has no protocol either.
    let tokens = emit::expand(&kernel, &inferred)?;
    let items = match verus_syn::parse2::<Items>(tokens.clone()) {
        Ok(items) => items.0,
        Err(e) => {
            return Err(vec![Error::new(
                kernel.name.span(),
                format!("internal error: the kernel expansion does not parse: {}\n{}", e, tokens),
            )]);
        }
    };
    // What Verus is given does what the body says. Everything inferred is checked by Verus
    // against these items, and this is what ties them to the kernel that was written.
    erase::check(&kernel, &items)?;
    Ok(Analysed { kernel, inferred, items })
}

/// The tokens one `kernel fn` expands to.
pub fn expand_tokens(f: ItemFn) -> Result<TokenStream, Vec<Error>> {
    let a = analyse(f)?;
    emit::expand(&a.kernel, &a.inferred)
}

/// The items one `kernel fn` expands to.
pub fn expand_fn(f: ItemFn) -> Result<Vec<Item>, Vec<Error>> {
    expand_analysed(&analyse(f)?)
}

/// The items an analysed kernel expands to.
fn expand_analysed(a: &Analysed) -> Result<Vec<Item>, Vec<Error>> {
    Ok(a.items.clone())
}

/// Replace every kernel among `items` (also inside inline modules) by its expansion.
/// A kernel with errors is removed; its errors are returned.
pub fn expand_items(items: Vec<Item>) -> (Vec<Item>, Vec<Error>) {
    let mut out = Vec::with_capacity(items.len());
    let mut errors = Vec::new();
    for item in items {
        match item {
            Item::Fn(f) if kernel::is_kernel(&f) => match expand_fn(f) {
                Ok(mut new) => out.append(&mut new),
                Err(mut e) => errors.append(&mut e),
            },
            Item::Mod(mut m) => {
                if let Some((brace, content)) = m.content.take() {
                    let (content, mut e) = expand_items(content);
                    errors.append(&mut e);
                    m.content = Some((brace, content));
                }
                out.push(Item::Mod(m));
            }
            other => out.push(other),
        }
    }
    (out, errors)
}

/// The same as `expand_items`, as tokens (for printing an expansion). The tokens of a kernel
/// are the ones the expansion produced: printing parsed items would lose the attributes
/// inside specification clauses (the messages of the launch contract).
pub fn expand_stream(items: Vec<Item>) -> (TokenStream, Vec<Error>) {
    use quote::ToTokens;
    use verus_syn::visit_mut::{self, VisitMut};
    /// `hide(f)` as its tokens. The printer of the syntax library writes the words `reveal`
    /// and `reveal_with_fuel` of such an expression and leaves `hide` out: an item with
    /// `hide(f);` in it would be printed with `(f);`.
    struct KeepHide;
    impl VisitMut for KeepHide {
        fn visit_expr_mut(&mut self, e: &mut verus_syn::Expr) {
            visit_mut::visit_expr_mut(self, e);
            if let verus_syn::Expr::RevealHide(r) = e {
                if r.hide_token.is_some() {
                    let (attrs, path) = (&r.attrs, &r.path);
                    *e = verus_syn::Expr::Verbatim(quote::quote!(#(#attrs)* hide(#path)));
                }
            }
        }
    }
    let mut out = TokenStream::new();
    let mut errors = Vec::new();
    for item in items {
        match item {
            Item::Fn(f) if kernel::is_kernel(&f) => match expand_tokens(f.clone()) {
                // (parsed as well, so that what is printed is known to be well formed)
                Ok(tokens) => match expand_fn(f) {
                    Ok(_) => out.extend(tokens),
                    Err(mut e) => errors.append(&mut e),
                },
                Err(mut e) => errors.append(&mut e),
            },
            Item::Mod(m) => {
                let (expanded, mut e) = expand_items(vec![Item::Mod(m)]);
                errors.append(&mut e);
                for mut i in expanded {
                    KeepHide.visit_item_mut(&mut i);
                    i.to_tokens(&mut out);
                }
            }
            mut other => {
                KeepHide.visit_item_mut(&mut other);
                other.to_tokens(&mut out)
            }
        }
    }
    (out, errors)
}

/// Every kernel among `items`, as written (for `emit-cuda`: the twin does not depend on
/// the inference).
pub fn parse_items(items: &[Item]) -> Vec<Result<kernel::Kernel, Vec<Error>>> {
    let mut out = Vec::new();
    for item in items {
        match item {
            Item::Fn(f) if kernel::is_kernel(f) => out.push(kernel::parse(f.clone())),
            Item::Mod(m) => {
                if let Some((_, content)) = &m.content {
                    out.extend(parse_items(content));
                }
            }
            _ => {}
        }
    }
    out
}

/// Every kernel among `items`, analysed (for the exports of the command-line tool).
pub fn analyse_items(items: &[Item]) -> Vec<Result<Analysed, Vec<Error>>> {
    let mut out = Vec::new();
    for item in items {
        match item {
            Item::Fn(f) if kernel::is_kernel(f) => out.push(analyse(f.clone())),
            Item::Mod(m) => {
                if let Some((_, content)) = &m.content {
                    out.extend(analyse_items(content));
                }
            }
            _ => {}
        }
    }
    out
}

/// Whether the launch of a kernel says what the kernel stores: one line of
/// `gpu-kernel followed`.
pub struct Followed {
    pub name: String,
    /// Why the inference does not follow the kernel's values; `None` when it does.
    pub why_not: Option<values::NotFollowed>,
    /// A followed kernel with a loop with barriers: the buffer arguments for which the
    /// launch does not derive what the kernel leaves in them (an `ensures` of the kernel
    /// can say it), each with the reason.
    pub underived: Vec<(String, values::NotFollowed)>,
    /// The kernel has an `ensures`.
    pub ensures: bool,
}

/// `NAME followed`, `NAME followed ensures`, or `NAME not-followed CODE: SENTENCE`; after a
/// followed kernel, `; underived BUF CODE: SENTENCE` for each such buffer.
impl std::fmt::Display for Followed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.why_not {
            None => {
                write!(f, "{} followed", self.name)?;
                if self.ensures {
                    write!(f, " ensures")?;
                }
                for (buf, why) in &self.underived {
                    write!(f, "; underived {} {}: {}", buf, why.code(), why)?;
                }
                Ok(())
            }
            Some(why) => write!(f, "{} not-followed {}: {}", self.name, why.code(), why),
        }
    }
}

/// Every kernel among `items` (also inside inline modules), in order: whether its values are
/// followed. A kernel whose expansion is an error has its errors instead, the ones that
/// `expand_items` returns for it.
pub fn followed_items(items: &[Item]) -> Vec<Result<Followed, Vec<Error>>> {
    let mut out = Vec::new();
    for item in items {
        match item {
            Item::Fn(f) if kernel::is_kernel(f) => out.push(analyse(f.clone()).and_then(|a| {
                // it is the launch that says so: a kernel without one has only errors (the
                // inference may accept a kernel whose launch contract is then rejected)
                expand_analysed(&a)?;
                let mut underived: Vec<(String, values::NotFollowed)> = Vec::new();
                if let Ok(plan) = &a.inferred.values {
                    for (k, why) in &plan.underived {
                        let buf = &plan.stores[*k].buf;
                        if !underived.iter().any(|(b, _)| b == buf) {
                            underived.push((buf.clone(), why.clone()));
                        }
                    }
                }
                Ok(Followed {
                    name: a.kernel.name.to_string(),
                    why_not: a.inferred.values.err(),
                    underived,
                    ensures: !a.kernel.ensures.is_empty(),
                })
            })),
            Item::Mod(m) => {
                if let Some((_, content)) = &m.content {
                    out.extend(followed_items(content));
                }
            }
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::Missing;
    use crate::sym::{self, Names};

    /// The kernel in `src` (the body of a `verus!` block), analysed.
    pub(crate) fn analysed(src: &str) -> Analysed {
        let tokens = preprocess(src.parse().expect("the source lexes"));
        let items = verus_syn::parse2::<Items>(tokens).expect("the source parses").0;
        let mut found = analyse_items(&items);
        assert_eq!(found.len(), 1, "one kernel");
        match found.remove(0) {
            Ok(a) => a,
            Err(e) => panic!(
                "rejected: {}",
                e.iter().map(|x| x.msg.clone()).collect::<Vec<_>>().join("; ")
            ),
        }
    }

    fn rejection(src: &str) -> String {
        let tokens = preprocess(src.parse().unwrap());
        let items = verus_syn::parse2::<Items>(tokens).unwrap().0;
        match analyse_items(&items).remove(0) {
            Ok(_) => panic!("accepted"),
            Err(e) => e.iter().map(|x| x.msg.clone()).collect::<Vec<_>>().join("; "),
        }
    }

    /// A kernel that needs the capability. The match has no wildcard: a capability cannot be
    /// added without a kernel that shows it is rejected under its name.
    fn needs(m: Missing) -> &'static str {
        match m {
            Missing::EarlyExit => {
                "kernel fn k(y: &Buf) { for i in 0..4 { if i == 2 { break; } y[i] = 1; } }"
            }
            Missing::WhileBarrier => {
                "kernel fn k(n: u32, y: &Buf) { let mut i = 0; while i < n { sync_threads(); i = i + 1; } }"
            }
            Missing::NestedBarrierLoops => {
                "kernel fn k(n: u32, m: u32, y: &Buf) {
                    for r in 0..n { for q in 0..m { sync_threads(); } }
                }"
            }
            Missing::StrideBarrier => {
                "kernel fn k(n: u32, y: &Buf) { for i in (0..n).step_by(2) { sync_threads(); } }"
            }
            Missing::ConditionalEvent => {
                "kernel fn k(n: u32, y: &Buf) { if n > 0 && { sync_threads(); true } { y[thread_idx()] = 1; } }"
            }
            Missing::CompoundStore => "kernel fn k(y: &Buf) { y[thread_idx()] += 1; }",
            Missing::TypedBuffers => "kernel fn k(x: &u32, y: &Buf) { y[thread_idx()] = 1; }",
            Missing::FloatOperation => {
                "kernel fn k(y: &Buf<f32>) { y[thread_idx()] = -y[thread_idx()]; }"
            }
            Missing::GenericKernel => "kernel fn k<T>(y: &Buf) { y[thread_idx()] = 1; }",
            Missing::NestedItem => "kernel fn k(y: &Buf) { fn f() {} y[thread_idx()] = 1; }",
            Missing::Closure => "kernel fn k(y: &Buf) { let f = |a: u32| a; y[thread_idx()] = 1; }",
            Missing::Match => "kernel fn k(y: &Buf) { match thread_idx() { _ => { y[0] = 1; } } }",
            Missing::GeneralLoop => "kernel fn k(y: &Buf) { loop { y[thread_idx()] = 1; } }",
            Missing::IteratorName => "kernel fn k(y: &Buf) { for i in it: 0..4 { y[i] = 1; } }",
            Missing::LoopEnsures => {
                "kernel fn k(y: &Buf) { for i in 0..4 ensures true { y[i] = 1; } }"
            }
            Missing::Stride => "kernel fn k(y: &Buf) { for i in (0..4).rev() { y[i] = 1; } }",
            Missing::Expression => "kernel fn k(y: &Buf) { unsafe { y[thread_idx()] = 1; } }",
            Missing::AsyncWaitForm => {
                "kernel fn k(n: u32, x: &Buf) {
                    let s = shared_buf(64);
                    cp_async(&s[thread_idx()], &x[thread_idx()]);
                    cp_async_commit();
                    cp_async_wait(n);
                }"
            }
            Missing::AsyncConditional => {
                "kernel fn k(n: u32, x: &Buf) {
                    let s = shared_buf(64);
                    cp_async(&s[thread_idx()], &x[thread_idx()]);
                    if n > 0 { cp_async_commit(); }
                    cp_async_wait(0);
                }"
            }
            Missing::AsyncLongFlight => {
                "kernel fn k(n: u32, x: &Buf) {
                    let s = shared_buf(64);
                    cp_async(&s[thread_idx()], &x[thread_idx()]);
                    cp_async_commit();
                    for t in 0..n { cp_async_commit(); sync_threads(); }
                    cp_async_wait(0);
                }"
            }
            Missing::AsyncLoop => {
                "kernel fn k(x: &Buf) {
                    let s = shared_buf(64);
                    for i in 0..4 { cp_async(&s[thread_idx()], &x[i]); }
                    cp_async_commit();
                    cp_async_wait(0);
                }"
            }
            Missing::AsyncKind => {
                "kernel fn k(x: &Buf, y: &Buf) {
                    cp_async(&y[thread_idx()], &x[thread_idx()]);
                    cp_async_commit();
                    cp_async_wait(0);
                }"
            }
            Missing::AsyncLoopForm => {
                "kernel fn k(x: &Buf) {
                    let s = shared_buf(64);
                    let mut o: u32 = 4;
                    while o > 0 {
                        cp_async(&s[thread_idx()], &x[thread_idx()]);
                        cp_async_commit();
                        cp_async_wait(0);
                        sync_threads();
                        o = o / 2;
                    }
                }"
            }
            Missing::StoredContents => {
                "kernel fn k(x: &Buf)
                    requires forall|i: int| 0 <= i < x.len() ==> x[i] < 1000,
                {
                    x[thread_idx()] = x[thread_idx()] + 1;
                }"
            }
            Missing::CompoundOperand => {
                "kernel fn k(y: &Buf<f32>) { let mut x: f32 = 1.0; x += { x = 2.0; 3.0 }; y[thread_idx()] = x; }"
            }
            Missing::Macro => {
                "kernel fn k(y: &Buf) { if thread_idx() == 0 { leave!(); } y[thread_idx()] = 1; }"
            }
            Missing::Unchecked => {
                "kernel fn k(y: &Buf) { let mut v = 1u32; core::mem::swap(&mut v, &mut 2u32); y[thread_idx()] = v; }"
            }
        }
    }

    /// What a statement of a kernel body can look like to Verus's parser once it is expanded:
    /// a loop with clauses, a block, a call, a `let`, a branch, a proof.
    fn shapes(tag: &str) -> Vec<String> {
        [
            "y[thread_idx()] = 1;",
            "let a_T = x[thread_idx()];",
            "x[thread_idx()];",
            "let mut w_T: u32 = 0; while w_T < n invariant w_T <= n, decreases n - w_T, { w_T = w_T + 1; }",
            "let mut o_T: u32 = 4; while o_T > 0 { o_T = o_T / 2; }",
            "for i_T in 0..n { let b_T = x[i_T]; }",
            "for i_T in 0..n invariant true, { }",
            "for i_T in (0..n).step_by(2) { let b_T = x[i_T]; }",
            "for r_T in 0..n { sync_threads(); }",
            "for r_T in 0..n { let s_T = shfl_xor(1, 1); }",
            "if n > 1 { let b_T = x[0]; }",
            "if n > 1 { sync_threads(); }",
            "if n > 1 { let c_T = x[0]; } else { let d_T = x[1]; }",
            "sync_threads();",
            "let s_T = shfl_xor(thread_idx(), 1);",
            "{ let e_T = x[0]; }",
            "{ }",
            "proof { }",
            "assert(true);",
            "cp_async(&sh[thread_idx()], &x[thread_idx()]);",
            "cp_async_commit();",
            "cp_async_wait(0);",
            "for c_T in 0..n { cp_async_commit(); cp_async_wait(0); sync_threads(); }",
        ]
        .iter()
        .map(|s| s.replace("_T", tag))
        .collect()
    }

    #[test]
    fn two_statements_in_a_row_expand_to_what_verus_parses() {
        // `while c invariant i { } { .. }` is refused by Verus's parser, and a store expands
        // to a block: what one statement expands to must not depend on its neighbour.
        let (first, second) = (shapes("_1"), shapes("_2"));
        for a in &first {
            for b in &second {
                let src = format!(
                    "kernel fn k(n: u32, x: &Buf, y: &Buf) {{ let sh = shared_buf(64); {} {} }}",
                    a, b
                );
                let tokens = preprocess(src.parse().unwrap());
                let Ok(Items(items)) = verus_syn::parse2::<Items>(tokens) else {
                    // a block that the author wrote after a loop: Verus refuses the source
                    assert!(b.starts_with('{'), "`{}` then `{}` does not parse", a, b);
                    continue;
                };
                match analyse_items(&items).remove(0) {
                    // the pair is not a kernel (two stores to `y`, say): not this test's
                    Err(_) => assert!(a.starts_with("y[") && b.starts_with("y[")),
                    Ok(k) => {
                        if let Err(e) = expand_analysed(&k) {
                            let msg = e[0].msg.lines().next().unwrap_or("").to_string();
                            panic!("`{}` then `{}`: {}", a, b, msg);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_copy_is_in_flight_from_its_issue_to_its_wait() {
        let a = analysed(
            "kernel fn k(x: &Buf, out: &Buf) {
                let s = shared_buf(64);
                cp_async(&s[thread_idx()], &x[thread_idx()]);
                cp_async_commit();
                sync_threads();
                cp_async_wait(0);
                sync_threads();
                out[thread_idx()] = s[thread_idx()];
            }",
        );
        let p = &a.inferred.protocol;
        assert!(p.async_copies);
        let flight = |s: &infer::Site| {
            (s.buf.clone(), text(&a, &s.bp), s.until.as_ref().map(|u| text(&a, u)))
        };
        let sites: Vec<_> = p.sites.iter().map(flight).collect();
        let phase = |n: u32| format!("{}int", n);
        assert_eq!(
            sites,
            [
                // the copy: its destination and its source, from phase 0 to the wait in phase 1
                ("s".to_string(), phase(0), Some(phase(1))),
                ("x".to_string(), phase(0), Some(phase(1))),
                ("s".to_string(), phase(2), None),
                ("out".to_string(), phase(2), None),
            ]
        );
        // the value is the one the source has before the launch, a store in the wait's phase
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        let copy = plan.stores.iter().find(|s| s.buf == "s").expect("the copy is a store");
        assert_eq!((copy.from.as_int(), copy.bp.as_int()), (Some(0), Some(1)));
        // the exported protocol marks the two sites
        let json = export::kernel(&a.kernel, p);
        assert_eq!(json.matches("\"until\": ").count(), 2, "{}", json);

        // a kernel without a copy says nothing about copies
        let plain =
            analysed("kernel fn k(x: &Buf, y: &Buf) { y[thread_idx()] = x[thread_idx()]; }");
        assert!(!plain.inferred.protocol.async_copies);
        let text = expand_analysed(&plain).unwrap();
        let text = quote::quote!(#(#text)*).to_string();
        assert!(!text.contains("flights") && !text.contains("async_copies"), "{}", text);
    }

    #[test]
    fn a_copy_with_a_source_size_and_a_copy_of_16_bytes() {
        // RFC 0014. Zero fill: the two sites of a copy, whatever the condition is, and a value
        // that is the cell of the source or zero.
        let a = analysed(
            "kernel fn k(x: &Buf, out: &Buf, n: u32) {
                let s = shared_buf(64);
                cp_async_zfill(&s[thread_idx()], &x[0], thread_idx() < n);
                cp_async_commit();
                cp_async_wait(0);
                sync_threads();
                out[thread_idx()] = s[thread_idx()];
            }",
        );
        let p = &a.inferred.protocol;
        let copies = |p: &infer::Protocol| p.sites.iter().filter(|s| s.until.is_some()).count();
        assert_eq!(copies(p), 2);
        assert!(p.sites.iter().filter(|s| s.until.is_some()).all(|s| s.guards.is_empty()));
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        let copy = plan.stores.iter().find(|s| s.buf == "s").expect("the copy is a store");
        assert!(matches!(copy.value, sym::Sym::Ite(..)), "{:?}", copy.value);
        let text = expand_analysed(&a).unwrap();
        let text = quote::quote!(#(#text)*).to_string();
        assert!(text.contains("cp_async_zfill (dst__"), "{}", text);

        // 16 bytes: four cells on each side, eight sites, four stores; `true` for a copy
        // that always takes its source
        let a = analysed(
            "kernel fn k(x: &Buf, out: &Buf, n: u32) {
                let s = shared_buf(64);
                cp_async16(&s[4 * thread_idx()], &x[4 * thread_idx()]);
                cp_async_commit();
                cp_async_wait(0);
                sync_threads();
                out[thread_idx()] = s[4 * thread_idx() + 3];
            }",
        );
        assert_eq!(copies(&a.inferred.protocol), 8);
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        assert_eq!(plan.stores.iter().filter(|s| s.buf == "s").count(), 4);
        let text = expand_analysed(&a).unwrap();
        let text = quote::quote!(#(#text)*).to_string();
        assert!(text.contains("cp_async16 (dst__") && text.contains(", true , th__)"), "{}", text);

        // a condition the inference does not know: the copy is declared, its value is not followed
        let a = analysed(
            "kernel fn k(x: &Buf, out: &Buf) {
                let s = shared_buf(64);
                out[thread_idx()] = 1;
                cp_async16_zfill(&s[4 * thread_idx()], &x[4 * thread_idx()], out[thread_idx()] == 1);
                cp_async_commit();
                cp_async_wait(0);
            }",
        );
        assert_eq!(copies(&a.inferred.protocol), 8);
        assert!(a.inferred.values.is_err());

        // the forms, and what is not built yet
        assert!(rejection(
            "kernel fn k(x: &Buf) { let s = shared_buf(64); cp_async16_zfill(&s[0], &x[0]); cp_async_commit(); cp_async_wait(0); }"
        )
        .contains("the arguments of `cp_async16_zfill` are the destination cell, the source cell and the condition"));
    }

    #[test]
    fn copies_issued_in_a_loop_are_a_family() {
        // the fetch loop: two copies of 16 bytes per thread, one commit, one wait
        let a = analysed(
            "kernel fn k(x: &Buf, out: &Buf, rows: u32) {
                let s = shared_buf(64);
                for r in 0..2 {
                    let g = 2 * thread_idx() + r;
                    let inside = g < rows;
                    cp_async16_zfill(&s[4 * g], &x[if inside { 4 * g } else { 0 }], inside);
                }
                cp_async_commit();
                cp_async_wait(0);
                sync_threads();
                out[thread_idx()] = s[8 * ((thread_idx() + 1) % block_dim()) + 5];
            }",
        );
        let p = &a.inferred.protocol;
        assert!(p.families);
        // four cells and four source cells, each a site with the loop's variable
        let flights: Vec<&infer::Site> = p.sites.iter().filter(|s| s.until.is_some()).collect();
        assert_eq!(flights.len(), 8);
        assert!(flights.iter().all(|s| s.binders.len() == 1));
        // the load after the barrier is followed back to a copy of one iteration of one thread
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        assert_eq!(plan.stores.iter().filter(|s| s.buf == "s").count(), 4);
        let text = expand_analysed(&a).unwrap();
        let text = quote::quote!(#(#text)*).to_string();
        // the loop's invariant: a copy in flight is one of an earlier iteration, and every
        // earlier iteration has its copy in flight; after the wait each is a store
        assert!(text.contains("exists | r__q : int |"), "{}", text);
        assert!(text.contains("r__q < (r as int)"), "{}", text);
        assert!(text.contains("ends (fl__"), "{}", text);
        assert!(text.contains("# [verifier :: rlimit (30)]"), "{}", text);

        // a kernel without such a loop keeps the usual limit and the statement without `exists`
        let one = analysed(
            "kernel fn k(x: &Buf) { let s = shared_buf(64); cp_async16(&s[4 * thread_idx()], &x[4 * thread_idx()]); cp_async_commit(); cp_async_wait(0); }",
        );
        assert!(!one.inferred.protocol.families);
        let text = expand_analysed(&one).unwrap();
        let text = quote::quote!(#(#text)*).to_string();
        assert!(!text.contains("rlimit") && !text.contains("__q"), "{}", text);

        // what is not built: each is refused by name
        let refused = |body: &str, why: &str| {
            let msg = rejection(&format!(
                "kernel fn k(x: &Buf, n: u32) {{ let s = shared_buf(64); {} }}",
                body
            ));
            assert!(msg.contains("(capability `async-loop`)") && msg.contains(why), "{}", msg);
        };
        refused(
            "for i in 0..2 { cp_async(&s[thread_idx()], &x[i]); } cp_async_commit(); cp_async_wait(0);",
            "to a cell that does not depend on `i`",
        );
        refused(
            "let mut i: u32 = 0; while i < 2 { cp_async(&s[2 * thread_idx() + i], &x[0]); i += 1; } cp_async_commit(); cp_async_wait(0);",
            "that is not `for v in lo..hi`",
        );
        // in a loop with barriers a family that the iteration ends is accepted, also across
        // the barrier of the iteration
        let rounds = analysed(
            "kernel fn k(x: &Buf, n: u32) {
                let s = shared_buf(64);
                for t in 0..n {
                    for i in 0..2 { cp_async(&s[2 * thread_idx() + i], &x[2 * thread_idx() + i]); }
                    cp_async_commit();
                    sync_threads();
                    cp_async_wait(0);
                }
            }",
        );
        assert!(rounds.inferred.protocol.families);
        assert!(rounds.inferred.protocol.stretches.is_empty());
    }

    /// A pipelined fetch: the copies of a loop are in flight where a loop with barriers
    /// begins an iteration. The iteration is verified in stretches, each a function that
    /// every thread of the block calls.
    #[test]
    fn an_iteration_with_copies_of_a_loop_in_flight_is_verified_in_stretches() {
        let pipelined = |acc: &str| {
            analysed(&format!(
                "kernel fn k(x: &Buf, n: u32) {{
                    let s = shared_buf(64);
                    let mut acc = {acc};
                    for i in 0..2 {{ cp_async(&s[2 * thread_idx() + i], &x[2 * thread_idx() + i]); }}
                    cp_async_commit();
                    for t in 0..n {{
                        cp_async_wait(0);
                        sync_threads();
                        acc = acc.wrapping_add(s[thread_idx()]);
                        sync_threads();
                        for i in 0..2 {{ cp_async(&s[2 * thread_idx() + i], &x[64 * (t + 1) + 2 * thread_idx() + i]); }}
                        cp_async_commit();
                    }}
                    cp_async_wait(0);
                }}"
            ))
        };
        let a = pipelined("0u32");
        let stretches = &a.inferred.protocol.stretches;
        let names = |k: usize| -> Vec<String> {
            stretches[k].params.iter().map(|(x, ty)| format!("{}: {}", x, ty)).collect()
        };
        // up to the first barrier; the load and the second barrier; the loop that issues
        // the copies; the commit
        assert_eq!(stretches.len(), 4);
        // the variable of the loop around is an argument of each; a local, of the stretch
        // that names it, which returns it if it assigns it
        assert_eq!(names(0), ["t: u32"]);
        assert_eq!(stretches[0].returns, None);
        assert_eq!(names(1), ["t: u32", "acc: u32"]);
        assert_eq!(stretches[1].returns.as_deref(), Some("u32"));
        // a stretch requires the statement that the one before it ensures
        let (ensured, required) = (&stretches[0].ensures, &stretches[1].requires);
        assert!(!ensured.is_empty());
        for e in ensured {
            let r = e.replace("final(th__)", "old(th__)");
            assert!(required.contains(&r), "{} not among {:?}", r, required);
        }
        let text = expand_analysed(&a).unwrap();
        let text = quote::quote!(#(#text)*).to_string();
        // the function is one that the whole block calls, and so it may hold a barrier
        assert!(text.contains("# [verifier :: block (convergent)] fn stretch_0"), "{}", text);
        assert!(text.contains("acc = self . stretch_1 (th__ , e__ , t , acc) ;"), "{}", text);
        // the entry of the body has a name in it
        assert!(
            text.contains("let e__ : Ghost < State < Self > > = Ghost (old (th__) @) ;"),
            "{}",
            text
        );
        assert!(text.contains("e__ @ . at_entry (* self)"), "{}", text);
        // the loop that issues the copies of the next iteration is verified on its own
        assert!(text.contains("# [verifier :: loop_isolation (true)] while i < i__hi"), "{}", text);

        // not cut where a stretch would take a local whose type its declaration does not show
        let b = pipelined("0");
        assert!(b.inferred.protocol.stretches.is_empty());
    }

    #[test]
    fn a_copy_fetched_ahead_in_a_loop_ends_in_the_next_iteration() {
        let a = analysed(
            "kernel fn k(n: u32, x: &Buf, out: &Buf) {
                let s0 = shared_buf(64);
                let s1 = shared_buf(64);
                cp_async(&s0[thread_idx()], &x[thread_idx()]);
                cp_async_commit();
                for t in 0..n {
                    if t + 1 < n {
                        if (t + 1) % 2 == 0 {
                            cp_async(&s0[thread_idx()], &x[(t + 1) * 64 + thread_idx()]);
                        } else {
                            cp_async(&s1[thread_idx()], &x[(t + 1) * 64 + thread_idx()]);
                        }
                    }
                    cp_async_commit();
                    cp_async_wait(1);
                    sync_threads();
                    out[thread_idx()] = s0[thread_idx()];
                    sync_threads();
                }
            }",
        );
        let p = &a.inferred.protocol;
        let copies: Vec<(String, String, String)> = p
            .sites
            .iter()
            .filter(|s| s.mode == infer::Mode::Write && s.until.is_some())
            .map(|s| (s.buf.clone(), text(&a, &s.bp), text(&a, s.until.as_ref().unwrap())))
            .collect();
        assert_eq!(
            copies,
            [
                // before the loop: ended by the wait of the first iteration, if there is one
                (
                    "s0".to_string(),
                    "0int".to_string(),
                    "(if (0int < (n as int)) { 0int } else { (2int * (n as int)) })".to_string()
                ),
                // in iteration t: ended by the wait of iteration t + 1 (the guard of the
                // copy says that there is one)
                (
                    "s0".to_string(),
                    "(2int * (t as int))".to_string(),
                    "((2int * (t as int)) + 2int)".to_string()
                ),
                (
                    "s1".to_string(),
                    "(2int * (t as int))".to_string(),
                    "((2int * (t as int)) + 2int)".to_string()
                ),
            ]
        );
        assert!(expand_analysed(&a).is_ok());
    }

    /// The loop over the tiles with the fetch one tile ahead: `REQUIRES`, and `AFTER` the loop.
    const AHEAD: &str = "kernel fn tiles(n: u32, x: &Buf, out: &Buf)
        requires block_dim() == 64 REQUIRES
    {
        let s = shared_buf(64);
        let mut acc: u32 = 0;
        cp_async(&s[thread_idx()], &x[thread_idx()]);
        cp_async_commit();
        for t in 0..n
            invariant acc == partial(|i: int| old(x)[i], (thread_idx() + 1) % 64, t as nat)
        {
            cp_async_wait(0);
            sync_threads();
            acc = acc.wrapping_add(s[(thread_idx() + 1) % 64]);
            sync_threads();
            let more = t + 1 < n;
            cp_async_zfill(&s[thread_idx()], &x[if more { (t + 1) * 64 + thread_idx() } else { 0 }], more);
            cp_async_commit();
        }
        AFTER
        out[thread_idx()] = acc;
    }";

    #[test]
    fn a_copy_of_a_round_is_the_store_of_the_phase_of_its_wait() {
        let wait = "cp_async_wait(0); sync_threads();";
        let ahead = |after: &str| AHEAD.replace("REQUIRES", "").replace("AFTER", after);
        let a = analysed(&ahead(wait));
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        // Each copy is the thread's store in the block phase of the wait that completes it,
        // as the iteration that issued it counts that phase: one phase, whether the wait is
        // the one of the next iteration or the one after the loop. Here a copy is issued
        // and completed in one block phase, across the edge of an iteration.
        let copies: Vec<(bool, String, String)> = plan
            .stores
            .iter()
            .filter(|s| s.copy)
            .map(|s| (s.crossing, text(&a, &s.from), text(&a, &s.bp)))
            .collect();
        let in_loop = "((2int * (t as int)) + 2int)".to_string();
        assert_eq!(
            copies,
            [(true, "0int".to_string(), "0int".to_string()), (true, in_loop.clone(), in_loop)]
        );
        // the footprint of the copy keeps the phases as the block counts them
        let site = a.inferred.protocol.sites.iter().find(|s| s.until.is_some()).unwrap();
        assert_eq!(
            text(&a, site.until.as_ref().unwrap()),
            "(if (0int < (n as int)) { 0int } else { (2int * (n as int)) })"
        );
        assert_eq!(site.lands.as_ref().map(|l| text(&a, l)).as_deref(), Some("0int"));
        // no statement about every block phase is made of a buffer with such a copy
        let s = plan.transitions.iter().find(|t| t.buf == "s").unwrap();
        assert!(s.cases.is_err());

        let (out, errors) = expansion(&ahead(wait));
        assert!(errors.is_empty(), "{:?}", errors);
        for part in [
            // at the load: the phase and the cell, and the thread that loads
            "let l__ = th__ @ . launch ; let t__ : nat = th__ @ . tid ; let p__ : int = ((2int * (t as int)) + 1int) ; let i__ : int = idx__1 as int ;",
            // no other lane of the warp stores to the cell in this block phase: the kernel's
            // race proof, asked with the warp phase of the load
            "self . race_free (l__ , t2__ , c__ , b__ , w__ , t__ , c__ , b__ , w__ , self . s . id () , i__) ;",
            "assert (th__ @ . undisturbed (self . s . id () , i__)) ;",
            // the copy before the loop, if the phase before is the first
            "if 0int == p__ - 1 && 0 <= (((t__ as int) + 1int) % 64int) && (((t__ as int) + 1int) % 64int) < l__ . bdim && self . wr_0_at (l__ , ((((t__ as int) + 1int) % 64int)) as nat) && (((t__ as int) + 1int) % 64int) == i__ {",
            "assert (l__ . run . at (self . s . id () , i__ , 0 , p__ as nat) == self . val_0 (l__ , ((((t__ as int) + 1int) % 64int)) as nat)) ;",
            // or the copy that the iteration before issued
            "self . alone_3 (l__ , ((((t__ as int) + 1int) % 64int)) as nat , (p__ - 1) as nat , i__) ;",
            "assert (l__ . run . at (self . s . id () , i__ , 0 , p__ as nat) == self . val_3 (l__ , ((((t__ as int) + 1int) % 64int)) as nat , ((t as int) - 1int))) ;",
            // or nobody: every store to the buffer is one of the two or in another phase
            "else { assert (no_writer (* self , l__ , 0 , (p__ - 1) as nat , self . s . id () , i__)) ; }",
        ] {
            assert!(out.contains(part), "missing `{}` in\n{}", part, out);
        }

        // without a wait after the loop the copy of the last iteration is never completed
        // (and the model rejects the kernel at its end)
        let why = |src: &str| {
            let w = analysed(src).inferred.values.err().expect("the values are not followed");
            (w.code(), w.to_string())
        };
        let never = "an asynchronous copy to `s` in or before a loop with barriers that no `cp_async_wait` ends on every path";
        assert_eq!(why(&ahead("")), ("barrier-count", never.to_string()));

        // A copy that only a wait in the loop completes is completed if the loop runs: a
        // clause of the contract may say that it does.
        let (code, sentence) = why(&TWO.replace("REQUIRES", ""));
        assert_eq!(code, "barrier-count");
        assert!(sentence.contains("to `s0`"), "{}", sentence);
        let a = analysed(&TWO.replace("REQUIRES", ", 1 <= n"));
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        let copies: Vec<(String, String, String)> = plan
            .stores
            .iter()
            .filter(|s| s.copy)
            .map(|s| (s.buf.clone(), text(&a, &s.from), text(&a, &s.bp)))
            .collect();
        // issued in one block phase and completed two later, by the wait of the next
        // iteration
        let (issue, lands) =
            ("(2int * (t as int))".to_string(), "((2int * (t as int)) + 2int)".to_string());
        assert_eq!(
            copies,
            [
                ("s0".to_string(), "0int".to_string(), "0int".to_string()),
                ("s0".to_string(), issue.clone(), lands.clone()),
                ("s1".to_string(), issue, lands),
            ]
        );
    }

    const TWO: &str = "kernel fn k(n: u32, x: &Buf, out: &Buf)
        requires block_dim() == 64 REQUIRES
    {
        let s0 = shared_buf(64);
        let s1 = shared_buf(64);
        let mut acc: u32 = 0;
        cp_async(&s0[thread_idx()], &x[thread_idx()]);
        cp_async_commit();
        for t in 0..n
            invariant acc == 0
        {
            if t + 1 < n {
                if (t + 1) % 2 == 0 {
                    cp_async(&s0[thread_idx()], &x[(t + 1) * 64 + thread_idx()]);
                } else {
                    cp_async(&s1[thread_idx()], &x[(t + 1) * 64 + thread_idx()]);
                }
            }
            cp_async_commit();
            cp_async_wait(1);
            sync_threads();
            sync_threads();
        }
        out[thread_idx()] = acc;
    }";

    #[test]
    fn which_copies_have_a_followed_value() {
        let why = |src: &str| {
            analysed(src).inferred.values.err().expect("the values are not followed").to_string()
        };
        // the source is a buffer the kernel stores to
        let w = why("kernel fn k(x: &Buf, out: &Buf) {
                let s = shared_buf(64);
                cp_async(&s[thread_idx()], &x[thread_idx()]);
                cp_async_commit();
                cp_async_wait(0);
                sync_threads();
                out[thread_idx()] = s[thread_idx()];
                x[thread_idx()] = 0;
            }");
        assert!(w.contains("a copy to `s` whose value the inference does not follow"), "{}", w);
        // no wait ends the copy: the kernel is rejected by the model, at its end, and by
        // nothing else
        let w = why("kernel fn k(x: &Buf) {
                let s = shared_buf(64);
                cp_async(&s[thread_idx()], &x[thread_idx()]);
                cp_async_commit();
            }");
        assert!(w.contains("a copy to `s` whose value the inference does not follow"), "{}", w);
        // a load in a phase at whose entry the copy is still in flight (and a data race)
        let w = why("kernel fn k(x: &Buf, out: &Buf) {
                let s = shared_buf(64);
                cp_async(&s[thread_idx()], &x[thread_idx()]);
                cp_async_commit();
                sync_threads();
                out[thread_idx()] = s[(thread_idx() + 1) % 64];
                cp_async_wait(0);
            }");
        assert!(w.contains("a copy to it is in flight"), "{}", w);
        // under a condition on the thread: followed
        let a = analysed(
            "kernel fn k(n: u32, x: &Buf, out: &Buf) {
                let s = shared_buf(64);
                if thread_idx() < n { cp_async(&s[thread_idx()], &x[thread_idx()]); }
                cp_async_commit();
                cp_async_wait(0);
                sync_threads();
                if thread_idx() < n { out[thread_idx()] = s[thread_idx()]; }
            }",
        );
        assert!(a.inferred.values.is_ok());
    }

    #[test]
    fn the_else_of_an_early_exit_is_a_block_of_its_own() {
        // what the `else` binds ends with it: the store is to cell 0, by every thread but one
        let (text, errors) = expansion(
            "kernel fn k(output: &Buf)
                requires grid_dim() == 1, block_dim() == 32, output.len() >= 32
            {
                let i = 0u32;
                if thread_idx() == 0 { return; } else { let i = thread_idx(); }
                output[i] = thread_idx();
            }",
        );
        assert!(errors.is_empty(), "{:?}", errors);
        let text: String = text.chars().filter(|c| !c.is_whitespace()).collect();
        for part in [
            "ifth__.thread_idx()==0{}else{{leti=th__.thread_idx();}{letval__0=th__.thread_idx();letidx__0=i;output.write(idx__0,val__0,th__);};}",
            "buf==self.output.id()&&i==0int",
        ] {
            assert!(text.contains(part), "{} is not in {}", part, text);
        }
        // an exit in the `else` would have to skip the rest as well: it is not rewritten away
        for body in [
            "if block_idx() > 0 { return; } else { if thread_idx() == 0 { return; } } output[thread_idx()] = 1;",
            "if block_idx() > 0 { return; } else if thread_idx() == 0 { return; } output[thread_idx()] = 1;",
            "if block_idx() > 0 { return; } else { { if thread_idx() == 0 { return; } } } output[thread_idx()] = 1;",
            "if block_idx() > 0 { return; } else { output[thread_idx()] = 2; return; } output[thread_idx()] = 1;",
        ] {
            let msg = rejection(&format!("kernel fn k(output: &Buf) {{ {} }}", body));
            assert!(msg.contains("(capability `early-exit`)"), "{}: {}", body, msg);
        }
    }

    #[test]
    fn a_macro_in_a_kernel_is_refused() {
        // wherever it is: a statement, an expression, a proof, an invariant, a clause
        for kernel in [
            "kernel fn k(y: &Buf) { if thread_idx() == 0 { leave!(); } y[thread_idx()] = 1; }",
            "kernel fn k(y: &Buf) { let v = one!(); y[thread_idx()] = v; }",
            "kernel fn k(y: &Buf<f32>) { let mut x: f32 = 1.0; x += { set!(x); 3.0 }; y[thread_idx()] = x; }",
            "kernel fn k(y: &Buf) { proof { calc! { (==) 1int; { } 1int; } } y[thread_idx()] = 1; }",
            "kernel fn k(n: u32, y: &Buf) { for i in 0..n invariant holds!(i), { y[thread_idx()] = i; } }",
            "kernel fn k(y: &Buf) requires fits!(y), { y[thread_idx()] = 1; }",
            "kernel fn k(y: &Buf) ensures forall|i: int| 0 <= i < 4 ==> y[i] == 1 by { shown!(); } { y[thread_idx()] = 1; }",
        ] {
            let msg = rejection(kernel);
            assert!(msg.contains("(capability `macro`)"), "{}: {}", kernel, msg);
        }
        // the name it is rejected under is in the message
        assert!(rejection("kernel fn k(y: &Buf) { y[thread_idx()] = one!(); }").contains("`one!`"));
    }

    #[test]
    fn a_compound_assignment_whose_right_side_assigns_is_refused() {
        // (the right side is evaluated before the left side is read)
        for body in [
            "let mut x: f32 = 1.0; x += { x = 2.0; 3.0 }; y[thread_idx()] = x;",
            "let mut x: f32 = 1.0; let mut z: f32 = 1.0; x *= { z += 1.0; z }; y[thread_idx()] = x;",
            "let mut r = [0.0; 4]; r[0] += { r[0] = 2.0; 3.0 }; y[thread_idx()] = r[0];",
            "let mut x: f32 = 1.0; let mut n: u32 = 1; n += { x = 2.0; 3 }; y[thread_idx()] = x;",
            // (what is done through a `&mut` is not read: it may assign)
            "let mut x: f32 = 1.0; x += set(&mut x); y[thread_idx()] = x;",
        ] {
            let msg = rejection(&format!("kernel fn k(y: &Buf<f32>) {{ {} }}", body));
            assert!(msg.contains("(capability `compound-operand`)"), "{}: {}", body, msg);
        }
        // one that assigns to nothing is what it was
        let a = analysed(
            "kernel fn k(y: &Buf<f32>) requires grid_dim() == 1 {
                let mut x: f32 = 1.0;
                let mut n: u32 = 1;
                x += x * 2.0;
                n += n * 2;
                y[thread_idx() + n] = x;
            }",
        );
        assert!(a.inferred.values.is_ok());
    }

    #[test]
    fn what_is_missing_is_rejected_by_name() {
        let mut names = std::collections::HashSet::new();
        for &m in Missing::ALL {
            let name = m.name();
            assert!(names.insert(name), "two capabilities are called {}", name);
            assert!(name.chars().all(|c| c.is_ascii_lowercase() || c == '-'), "{}", name);
            let tokens = preprocess(needs(m).parse().unwrap());
            let items = verus_syn::parse2::<Items>(tokens).unwrap().0;
            let msg = match analyse_items(&items).remove(0) {
                Ok(_) => panic!("the kernel for `{}` is accepted", name),
                Err(e) => e.iter().map(|x| x.msg.clone()).collect::<Vec<_>>().join("; "),
            };
            assert!(msg.contains(&format!("(capability `{}`)", name)), "{}: {}", name, msg);
        }
    }

    /// A value of the protocol as text, with loop variables by name.
    fn text(a: &Analysed, s: &sym::Sym) -> String {
        let p = &a.inferred.protocol;
        let var = |v: usize| p.binders[v].name.clone();
        sym::verus(s, &Names { launch: "l", tid: "tid", warp: None, var: &var, param_prefix: "" })
    }

    #[test]
    fn index_and_guard_of_saxpy() {
        let a = analysed(
            "kernel fn saxpy(n: u32, x: &Buf, y: &Buf) {
                let i = block_idx() * block_dim() + thread_idx();
                if i < n { y[i] = x[i]; }
            }",
        );
        let p = &a.inferred.protocol;
        assert_eq!(p.sites.len(), 2);
        let store = p.sites.iter().find(|s| s.mode == infer::Mode::Write).unwrap();
        assert_eq!(store.buf, "y");
        assert_eq!(
            text(&a, store.index.as_ref().unwrap()),
            "((tid as int) + ((l.bdim as int) * (l.bidx as int)))"
        );
        assert_eq!(store.guards.len(), 1);
        assert_eq!(text(&a, &store.bp), "0int");
    }

    #[test]
    fn phases_in_a_barrier_loop() {
        let a = analysed(
            "kernel fn k(n: u32, x: &Buf, y: &Buf) {
                for r in 0..n {
                    y[thread_idx()] = 1;
                    sync_threads();
                    x[thread_idx()] = y[thread_idx()];
                    sync_threads();
                }
                x[0] = 2;
            }",
        );
        let p = &a.inferred.protocol;
        let phases: Vec<String> = p.sites.iter().map(|s| text(&a, &s.bp)).collect();
        assert_eq!(
            phases,
            [
                "(2int * (r as int))",
                "((2int * (r as int)) + 1int)",
                "((2int * (r as int)) + 1int)",
                "(2int * (n as int))"
            ]
        );
        // the schedule of one iteration: the guard and two barriers
        assert_eq!(text(&a, &infer::sched_len(&p.block)), "((3int * (n as int)) + 1int)");
    }

    #[test]
    fn a_literal_assigned_in_a_branch_keeps_the_branch_condition() {
        // found by the comparison with the reference (case KF18): `flag = 1` has no type of its
        // own, and merging it with the declared `u32` used to forget the value altogether
        let a = analysed(
            "kernel fn k(y: &Buf) {
                let i = thread_idx();
                let mut flag: u32 = 0;
                if i % 2 != 0 { flag = 1; }
                if flag != 0 { y[i + 1] = i; }
            }",
        );
        let store = &a.inferred.protocol.sites[0];
        assert_eq!(store.guards.len(), 1, "the store is conditional");
        assert!(text(&a, &store.guards[0]).contains("% 2int"), "{}", text(&a, &store.guards[0]));
    }

    #[test]
    fn a_variable_advanced_by_the_loop_is_known() {
        let a = analysed(
            "kernel fn k(rounds: u32, buf: &Buf) {
                let mut base = thread_idx();
                for t in 0..rounds { buf[base] = 1; base += block_dim(); }
                buf[base] = 2;
            }",
        );
        let p = &a.inferred.protocol;
        assert_eq!(
            text(&a, p.sites[0].index.as_ref().unwrap()),
            "((tid as int) + ((l.bdim as int) * (t as int)))"
        );
        assert_eq!(
            text(&a, p.sites[1].index.as_ref().unwrap()),
            "((tid as int) + ((rounds as int) * (l.bdim as int)))"
        );
    }

    #[test]
    fn a_loop_inside_does_not_confuse_the_induction() {
        // the induction variable is tied to ITS loop, not to the innermost one
        let a = analysed(
            "kernel fn k(rounds: u32, buf: &Buf) {
                let mut base = thread_idx();
                for t in 0..rounds {
                    for j in 0..4 { buf[base + j] = 1; }
                    base += 4 * block_dim();
                }
            }",
        );
        let p = &a.inferred.protocol;
        assert_eq!(
            text(&a, p.sites[0].index.as_ref().unwrap()),
            "(((tid as int) + (j as int)) + ((t as int) * (4int * (l.bdim as int))))"
        );
    }

    #[test]
    fn a_loop_over_literal_values_is_counted() {
        let a = analysed(
            "kernel fn k(out: &Buf) {
                let mut v = thread_idx();
                let mut offset: u32 = 16;
                while offset > 0 {
                    v = v.wrapping_add(shfl_xor(v, offset));
                    offset = offset / 2;
                }
                out[thread_idx()] = v;
            }",
        );
        let p = &a.inferred.protocol;
        // five collectives, each after a warp-uniform guard, and the guard that ends the loop
        assert_eq!(text(&a, &infer::sched_len(&p.warp)), "11int");
        assert_eq!(p.binders[0].hi, Some(sym::int(5)));
    }

    #[test]
    fn a_conditional_value_is_known() {
        let a = analysed(
            "kernel fn k(n: u32, y: &Buf) {
                let i = thread_idx();
                let j = if i < n { i } else { i + n };
                y[j] = 1;
            }",
        );
        let store = &a.inferred.protocol.sites[0];
        assert_eq!(
            text(&a, store.index.as_ref().unwrap()),
            "(if ((tid as int) < (n as int)) { (tid as int) } else { ((n as int) + (tid as int)) })"
        );
        // and a loop bound that depends on the lane is seen as such (WarpDRF, Figure 5)
        let r = rejection(
            "kernel fn k(out: &Buf) {
                let bound = if thread_idx() < 16 { 2 } else { 4 };
                for i in 0..bound { out[i] = reduce_sum(1); }
            }",
        );
        assert!(r.contains("its bounds depend on the thread index"), "{}", r);
    }

    #[test]
    fn a_step_makes_the_iteration_count_the_loop_variable() {
        let a = analysed(
            "kernel fn k(n: u32, a: &Buf) {
                for i in (thread_idx()..n).step_by(block_dim()) { a[i] = i; }
            }",
        );
        let p = &a.inferred.protocol;
        assert_eq!(
            text(&a, p.sites[0].index.as_ref().unwrap()),
            "((tid as int) + ((l.bdim as int) * (i_k as int)))"
        );
        assert_eq!(p.binders[p.sites[0].binders[0]].lo, Some(sym::int(0)));
    }

    #[test]
    fn a_value_loaded_from_a_buffer_nobody_stores_to_has_a_name() {
        // faial-subgroup: a read is an uninterpreted function of its index
        let a = analysed(
            "kernel fn k(a: &Buf, out: &Buf) {
                let base = a[thread_idx() / 32];
                if base < 1000 { out[base + thread_idx()] = 1; }
            }",
        );
        let p = &a.inferred.protocol;
        let store = &p.sites[1];
        assert_eq!(
            text(&a, store.index.as_ref().unwrap()),
            "((tid as int) + (l.run.grid().stable(a.id(), ((tid as int) / 32int)) as int))"
        );
        assert_eq!(
            text(&a, &store.guards[0]),
            "((l.run.grid().stable(a.id(), ((tid as int) / 32int)) as int) < 1000int)"
        );
        // the body proves at the load that the value is that one
        assert!(p.quiet.contains("a") && !p.quiet.contains("out"));
        let body = quote::ToTokens::to_token_stream(&a.inferred.body).to_string();
        assert!(body.contains("quiet__a") && body.contains("grid_quiescent"), "{}", body);
    }

    #[test]
    fn every_buffer_argument_is_a_global_buffer() {
        // whether or not the kernel uses a value it loads from it; not the kernel's own
        // shared arrays, which the launch allocates
        let tokens = preprocess(
            "kernel fn k(x: &Buf, y: &Buf) {
                let s = shared_buf(64);
                s[thread_idx()] = x[thread_idx()];
                sync_threads();
                y[thread_idx()] = s[thread_idx()];
            }"
            .parse()
            .expect("the source lexes"),
        );
        let items = verus_syn::parse2::<Items>(tokens).expect("the source parses").0;
        let (out, errors) = expand_stream(items);
        assert!(errors.is_empty(), "rejected");
        let text: String = out.to_string().split_whitespace().collect();
        for b in ["x", "y"] {
            // a clause of the launch, and a fact of the kernel's precondition
            assert!(text.contains(&format!("!{}.shared(),", b)), "the launch of {}: {}", b, text);
            assert!(text.contains(&format!("&&!self.{}.shared()", b)), "pre of {}: {}", b, text);
        }
        assert!(text.contains("self.s.shared()") && !text.contains("!self.s.shared()"), "{}", text);
        assert!(text.contains("mustbeaglobalbuffer"), "{}", text);
    }

    #[test]
    fn a_loaded_value_costs_a_proof_only_where_something_uses_it() {
        // saxpy loads x[i] and y[i] and stores what it computed from them. What it stores is
        // part of what the kernel promises about memory, so the body shows that the load
        // from `x`, a buffer nobody stores to, is the value of the launch.
        let a = analysed(
            "kernel fn k(n: u32, x: &Buf, y: &Buf) {
                let i = thread_idx();
                if i < n { y[i] = x[i].wrapping_add(y[i]); }
            }",
        );
        assert!(a.inferred.values.is_ok(), "{:?}", a.inferred.values.as_ref().err());
        assert!(a.inferred.protocol.quiet.contains("x"));
        // A kernel whose values the inference does not follow (a warp barrier) has nothing
        // to show at a load that no barrier and no index depends on.
        let a = analysed(
            "kernel fn k(x: &Buf, y: &Buf) {
                y[thread_idx()] = x[thread_idx()].wrapping_add(1);
                sync_warp();
            }",
        );
        assert!(a.inferred.values.is_err());
        assert!(a.inferred.protocol.quiet.is_empty());
        let body = quote::ToTokens::to_token_stream(&a.inferred.body).to_string();
        assert!(!body.contains("grid_quiescent"), "{}", body);
    }

    #[test]
    fn what_a_kernel_computes() {
        // every block rotates its slice of x into out, through a shared array
        let a = analysed(
            "kernel fn rotate(x: &Buf, out: &Buf) {
                let s = shared_buf(64);
                let base = block_idx() * block_dim();
                s[thread_idx()] = x[base + thread_idx()];
                sync_threads();
                out[base + thread_idx()] = s[(thread_idx() + 1) % block_dim()];
            }",
        );
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        assert_eq!(plan.last.as_int(), Some(1));
        assert_eq!(plan.stores.len(), 2);
        assert_eq!(plan.outputs.len(), 1);
        // out after the launch: x before it, at the rotated index, loaded through `s`
        let value = format!("{:?}", plan.outputs[0].value);
        assert!(value.starts_with("Mem(\"x\""), "{}", value);
        assert_eq!(plan.outputs[0].steps.len(), 2, "{:?}", plan.outputs[0].steps);
        // the body shows the promise before the barrier and at its end
        let body: String = quote::ToTokens::to_token_stream(&a.inferred.body)
            .to_string()
            .split_whitespace()
            .collect();
        assert_eq!(body.matches("self.next(").count(), 2, "{}", body);

        // kernels outside the first stage keep the launch they had, and say why
        let why = |src: &str| {
            analysed(src).inferred.values.err().expect("the values are not followed").to_string()
        };
        let w = why("kernel fn k(y: &Buf) { y[thread_idx()] = 1; sync_warp(); }");
        assert!(w.contains("warp barrier"), "{}", w);
        // a store in a loop is followed when two iterations store to two cells
        let a = analysed(
            "kernel fn k(n: u32, y: &Buf) { for j in 0..n { y[thread_idx() * n + j] = j; } }",
        );
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        assert_eq!(plan.stores[0].binders.len(), 1);
        assert_eq!(plan.outputs.len(), 1);
        let w =
            why("kernel fn k(n: u32, y: &Buf) { for j in 0..n { y[thread_idx() + j * n] = j; } }");
        assert!(w.contains("inside a loop"), "{}", w);
        let w = why("kernel fn k(y: &Buf) { y[thread_idx()] = 1; y[thread_idx()] = 2; }");
        assert!(w.contains("two stores"), "{}", w);
        // a load after the thread's own store to the buffer, in the same phase, has no name
        let w = why(
            "kernel fn k(y: &Buf, z: &Buf) { y[thread_idx()] = 1; z[thread_idx()] = y[thread_idx()]; }",
        );
        assert!(w.contains("does not know"), "{}", w);
    }

    #[test]
    fn the_kernels_of_a_file_are_listed_as_followed_or_not() {
        // in the order of the file, the kernels of inline modules in their place
        let tokens = preprocess(
            "kernel fn first(x: &Buf, y: &Buf) { y[thread_idx()] = x[thread_idx()]; }
            mod m {
                kernel fn inside(y: &Buf) { y[thread_idx()] = 1; sync_warp(); }
                mod deeper {
                    kernel fn deeper_still(y: &Buf) { y[thread_idx()] = 1; y[thread_idx()] = 2; }
                }
            }
            kernel fn no_expansion(y: &Buf) requires thread_idx() < 4 { y[thread_idx()] = 1; }
            kernel fn no_protocol(y: &Buf) { if thread_idx() < 16 { sync_threads(); } }
            kernel fn last(y: &Buf) { y[thread_idx()] = 7; }"
                .parse()
                .expect("the source lexes"),
        );
        let items = verus_syn::parse2::<Items>(tokens).expect("the source parses").0;
        let lines: Vec<String> = followed_items(&items)
            .iter()
            .map(|k| match k {
                Ok(line) => line.to_string(),
                Err(e) => format!(
                    "error: {}",
                    e.iter().map(|x| x.msg.clone()).collect::<Vec<_>>().join("; ")
                ),
            })
            .collect();
        assert_eq!(
            lines,
            [
                "first followed",
                "inside not-followed warp-barrier: a warp barrier (what a cell holds across one is not derived yet)",
                "deeper_still not-followed several-stores: two stores to `y`",
                // a kernel has a line if it has an expansion: the launch contract of this
                // one is what the expansion rejects
                "error: the launch contract holds for a whole block; it cannot mention `thread_idx()`",
                "error: this branch contains a barrier or a warp collective, so every thread of the block must take it the same way; its condition depends on the thread index",
                "last followed",
            ]
        );
        assert!(analyse_items(&items)[3].is_err(), "without an expansion, no protocol either");

        // the errors are those of the expansion, and the sentence of a kernel that is not
        // followed is the one in the documentation of its launch
        let listed: Vec<String> = followed_items(&items)
            .into_iter()
            .filter_map(|k| k.err())
            .flatten()
            .map(|e| e.msg)
            .collect();
        let (out, errors) = expand_stream(items);
        assert_eq!(listed, errors.into_iter().map(|e| e.msg).collect::<Vec<_>>());
        let text = out.to_string();
        for sentence in [
            "a warp barrier (what a cell holds across one is not derived yet)",
            "two stores to `y`",
        ] {
            let doc = format!(
                "It says nothing about the buffers the kernel stores to: the kernel has {}.",
                sentence
            );
            assert!(text.contains(&doc), "{}", doc);
        }
    }

    /// A kernel with rounds; `ENSURES` is where its `ensures` goes.
    const ROUNDS: &str = "kernel fn rounds(n: u32, x: &Buf, out: &Buf)
        requires block_dim() <= 64
        ENSURES
    {
        let s = shared_buf(64);
        s[thread_idx()] = x[thread_idx()];
        sync_threads();
        for r in 0..n {
            s[thread_idx()] = s[thread_idx()].wrapping_add(1);
            sync_threads();
        }
        out[thread_idx()] = s[thread_idx()];
    }";

    /// The text of the expansion of the kernels in `src`, and its errors.
    fn expansion(src: &str) -> (String, Vec<String>) {
        let tokens = preprocess(src.parse().expect("the source lexes"));
        let items = verus_syn::parse2::<Items>(tokens).expect("the source parses").0;
        let (out, errors) = expand_stream(items);
        (out.to_string(), errors.into_iter().map(|e| e.msg).collect())
    }

    #[test]
    fn what_is_not_a_kernel_is_printed_as_written() {
        // (`hide` is a word that the printer of the syntax library leaves out)
        let (text, errors) = expansion(
            "pub fn host() { hide(k::f); reveal(k::g); let x = 1; proof { reveal_with_fuel(k::h, 2); } }",
        );
        assert!(errors.is_empty(), "{:?}", errors);
        let flat: String = text.split_whitespace().collect();
        assert!(flat.contains("{hide(k::f);reveal(k::g);letx=1;"), "{}", text);
        assert!(flat.contains("reveal_with_fuel(k::h,2);"), "{}", text);
    }

    #[test]
    fn a_loop_with_barriers_is_followed_round_by_round() {
        let a = analysed(&ROUNDS.replace("ENSURES", ""));
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        // the store of a round is in the block phase of its round, the last store after them
        let phases: Vec<(String, String, bool)> = plan
            .stores
            .iter()
            .map(|s| (s.buf.clone(), text(&a, &s.bp), s.round.is_some()))
            .collect();
        assert_eq!(
            phases,
            [
                ("s".to_string(), "0int".to_string(), false),
                ("s".to_string(), "((r as int) + 1int)".to_string(), true),
                ("out".to_string(), "((n as int) + 1int)".to_string(), false),
            ]
        );
        assert_eq!(text(&a, &plan.last), "((n as int) + 1int)");
        // what the rounds leave in `out` is not derived: it is for an `ensures` to say
        assert!(plan.outputs.is_empty());
        let underived: Vec<(&str, &str)> = plan
            .underived
            .iter()
            .map(|(k, why)| (plan.stores[*k].buf.as_str(), why.code()))
            .collect();
        assert_eq!(underived, [("out", "load-origin")]);
        // who stores to cell `i__` of `s` in the phase before `p__`: thread `i__`, in the
        // first phase or in round `p__ - 2`
        let names = |v: usize| match v {
            values::PHASE => "p__".to_string(),
            values::CELL => "i__".to_string(),
            _ => a.inferred.protocol.binders[v].name.clone(),
        };
        let show = |s: &sym::Sym| {
            sym::verus(
                s,
                &Names { launch: "l", tid: "tid", warp: None, var: &names, param_prefix: "" },
            )
        };
        let t = plan.transitions.iter().find(|t| t.buf == "s").expect("`s` is stored to");
        assert!(!t.param);
        let cases: Vec<(String, Option<String>)> = t
            .cases
            .as_ref()
            .expect("the stores are solved")
            .iter()
            .map(|c| (show(&c.thread), c.round.as_ref().map(&show)))
            .collect();
        assert_eq!(
            cases,
            [
                ("(i__ as int)".to_string(), None),
                ("(i__ as int)".to_string(), Some("((p__ as int) - 2int)".to_string())),
            ]
        );
        assert!(plan.transitions.iter().any(|t| t.buf == "out" && t.param));

        // the line of `gpu-kernel followed`
        let line = |src: &str| {
            let tokens = preprocess(src.parse().unwrap());
            let items = verus_syn::parse2::<Items>(tokens).unwrap().0;
            match followed_items(&items).remove(0) {
                Ok(f) => f.to_string(),
                Err(e) => panic!("{}", e[0].msg),
            }
        };
        let why = "; underived out load-origin: a load from `s`, which the kernel stores to, in or after a loop with barriers (what a cell holds across the rounds is for an `ensures` to say)";
        assert_eq!(line(&ROUNDS.replace("ENSURES", "")), format!("rounds followed{}", why));
        assert_eq!(
            line(&ROUNDS.replace("ENSURES", "ensures out[0] == old(x)[0]")),
            format!("rounds followed ensures{}", why)
        );
        // the documentation of the launch says so too
        let (out, errors) = expansion(&ROUNDS.replace("ENSURES", ""));
        assert!(errors.is_empty(), "{:?}", errors);
        assert!(
            out.contains("what its rounds leave in `out` is not derived (the kernel has a load from `s`, which the kernel stores to, in or after a loop with barriers (what a cell holds across the rounds is for an `ensures` to say))"),
            "{}",
            out
        );
        // in every round the thread keeps the promise of the phase of that round
        assert!(
            out.contains("self . mine (l__ , t2__ , ((((r as int) + 1int)) as nat)"),
            "{}",
            out
        );
        assert!(
            out.contains("th__ . stores () == Map :: < (nat , int) , u32 > :: empty ()"),
            "{}",
            out
        );
    }

    #[test]
    fn the_kernel_value_of_launch_has_a_name_of_the_expansion() {
        // `launch` builds the kernel from its arguments and names it; a parameter `k` (the
        // keys of an attention kernel) is not shadowed by that name
        let (text, errors) = expansion(
            "kernel fn add(q: &Buf, k: &Buf, out: &Buf) {
                out[thread_idx()] = q[thread_idx()].wrapping_add(k[thread_idx()]);
            }",
        );
        assert!(errors.is_empty(), "{:?}", errors);
        assert!(text.contains("let k__ = add {"), "{}", text);
        assert!(text.contains("launch_grid_v (dev , & k__ , grid_dim , block_dim)"), "{}", text);
        // the buffer keeps its name, in the contract of `launch` and in the body
        assert!(text.contains("old (dev) . allocated () . contains (k . id ())"), "{}", text);
        assert!(text.contains("let k = self . k ;"), "{}", text);
    }

    const TILES: &str = "kernel fn tiles(n: u32, x: &Buf, out: &Buf)
        requires block_dim() == 64
    {
        let s = shared_buf(64);
        let mut acc: u32 = 0;
        for t in 0..n
            invariant INVARIANT
        {
            s[thread_idx()] = x[t * 64 + thread_idx()];
            sync_threads();
            acc = acc.wrapping_add(s[(thread_idx() + 1) % 64]);
            sync_threads();
        }
        out[thread_idx()] = STORED;
    }";

    #[test]
    fn an_invariant_says_what_a_local_holds_across_barriers() {
        let kernel = |invariant: &str, stored: &str| {
            TILES.replace("INVARIANT", invariant).replace("STORED", stored)
        };
        let partial = "acc == partial(|i: int| old(x)[i], (thread_idx() + 1) % 64, t as nat)";
        let a = analysed(&kernel(partial, "acc"));
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        // the store after the loop stores what the invariant says of the last iteration:
        // the author's expression, with the kernel's values as arguments
        let out = plan.stores.iter().find(|s| s.buf == "out").expect("the store to out");
        let sym::Sym::Spec(template, args) = &out.value else { panic!("{:?}", out.value) };
        assert_eq!(
            template,
            "partial (| i : int | (stable__x ((i) as int)) , ((hole__0 as nat) + 1) % 64 , (hole__1 as u32) as nat)"
        );
        assert_eq!(args, &[sym::Sym::Tid, sym::Sym::Param("n".into())]);
        // and the launch says it of the device: the store is in the last block phase
        assert!(plan.underived.is_empty());
        assert_eq!(plan.outputs.len(), 1);
        let on_host = &plan.outputs[0];
        let sym::Sym::Spec(template, _) = &on_host.value else { panic!("{:?}", on_host.value) };
        assert!(template.contains("(mem__x ((i) as int))"), "{}", template);
        assert_eq!(on_host.same.len(), 1);
        assert_eq!(text(&a, &plan.stores[on_host.store].bp), "(2int * (n as int))");
        let (text, errors) = expansion(&kernel(partial, "acc"));
        assert!(errors.is_empty(), "{:?}", errors);
        for part in [
            // the invariant, from the same text as the value of the store
            "acc == (partial (| i : int | (th__ @ . launch . run . grid () . stable (self . x . id () , (i) as int)) , (((th__ @ . tid as int) as nat) + 1) % 64 , ((t as int) as u32) as nat))",
            "(((partial (| i : int | (l . run . grid () . stable (self . x . id () , (i) as int)) , (((tid as int) as nat) + 1) % 64 , ((self . n as int) as u32) as nat)) as int)) as u32",
            // at the load from `s`: what its cell held one phase back
            "th__ . left_phase (Ghost (((((2int * (t as int)) + 1int)) - 1) as nat) , Ghost (self . s . id ()) , Ghost (idx__2 as int)) ;",
            "let p__ : int = ((2int * (t as int)) + 1int) ; let i__ : int = idx__2 as int ;",
            // in the lemma of the launch: the closure over the launch's memory is the one
            // over the device
            "assert ((| i : int | (l__ . run . grid () . stable (self . x . id () , (i) as int))) =~= (| i : int | (mem0__ . mem (self . x . id () , (i) as int)))) ;",
            "assert (block_ran (k__ , l__ , mem0__ , * dev)) ; k__ . out_holds (l__ , mem0__ , * dev , t__) ;",
        ] {
            assert!(text.contains(part), "missing `{}` in\n{}", part, text);
        }

        // what the expression binds itself is not the kernel's: a closure parameter named
        // like the loop variable, a `let`
        let a = analysed(&kernel(
            "acc == f(|t: int| old(x)[t + n], { let n = t; n + thread_idx() })",
            "acc",
        ));
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        let out = plan.stores.iter().find(|s| s.buf == "out").expect("the store to out");
        let sym::Sym::Spec(template, args) = &out.value else { panic!("{:?}", out.value) };
        assert_eq!(
            template,
            "f (| t : int | (stable__x ((t + (hole__0 as u32)) as int)) , { let n = (hole__1 as u32) ; n + (hole__2 as nat) })"
        );
        assert_eq!(
            args,
            &[sym::Sym::Param("n".into()), sym::Sym::Param("n".into()), sym::Sym::Tid]
        );

        // an invariant in another form is an invariant and no more: the local is not known
        // after the loop
        let a = analysed(&kernel(
            "partial(|i: int| old(x)[i], (thread_idx() + 1) % 64, t as nat) == acc",
            "acc",
        ));
        assert_eq!(a.inferred.values.as_ref().unwrap_err().code(), "store-value");
        // so is one that mentions a local the inference does not know
        let a = analysed(&kernel("acc == g(acc, t as nat)", "acc"));
        assert_eq!(a.inferred.values.as_ref().unwrap_err().code(), "store-value");
        // in a kernel that is followed, an invariant that names memory still gets, at the
        // loads of the loop, what their cells held a phase back
        let (text, errors) = expansion(&kernel(
            "partial(|i: int| old(x)[i], (thread_idx() + 1) % 64, t as nat) == acc",
            "0",
        ));
        assert!(errors.is_empty(), "{:?}", errors);
        assert!(text.contains("th__ . left_phase ("), "{}", text);
        assert!(text.contains(
            "partial (| i : int | (th__ @ . launch . run . grid () . stable (self . x . id () , (i) as int)) , ((th__ @ . tid) + 1) % 64 , t as nat) == acc"
        ), "{}", text);
        // without such an invariant a load is a load
        let (text, _) = expansion(&kernel("acc <= u32::MAX", "0"));
        assert!(!text.contains("left_phase"), "{}", text);

        // the cell at the entry of the block phase: in the value of a store it is the model's
        // memory at the phase of the loop's end, and the launch does not say what that is
        let a = analysed(&kernel("acc == entry(s)[thread_idx() as int]", "acc"));
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        let out = plan.stores.iter().find(|s| s.buf == "out").expect("the store to out");
        assert_eq!(
            text_of(&a, &out.value),
            "(((l.run.at(self.s.id(), (((tid as int) as nat) as int) as int , 0nat , ((2int * (self.n as int))) as nat))) as int)"
        );
        let underived: Vec<&str> = plan.underived.iter().map(|(_, why)| why.code()).collect();
        assert_eq!(underived, ["load-origin"]);

        // a cell before the launch is a cell of a buffer nobody stores to
        let (_, errors) = expansion(&kernel("acc == f(old(s)[0])", "0"));
        assert_eq!(errors.len(), 1, "{:?}", errors);
        assert!(errors[0].starts_with("`old(s)[..]` in the body of a kernel is a cell of a buffer argument that the kernel never stores to"), "{}", errors[0]);
        let (_, errors) = expansion(&kernel("acc == f(entry(q)[0])", "0"));
        assert_eq!(errors, ["`entry(..)[..]` names a cell of a buffer of the kernel"]);
    }

    #[test]
    fn what_an_invariant_says_a_local_holds_is_a_value_and_not_a_place() {
        let partial = "acc == partial(|i: int| old(x)[i], (thread_idx() + 1) % 64, t as nat)";
        let kernel = |tail: &str| {
            TILES.replace("INVARIANT", partial).replace("out[thread_idx()] = STORED;", tail)
        };
        let kept = |s: &sym::Sym| s.mentions(&|x| matches!(x, sym::Sym::Spec(..)));
        // A load under a condition on such a local: the protocol has the load without the
        // condition (it may happen), the condition chooses the value, and the invariant
        // still says what the local holds.
        let a = analysed(&kernel(
            "let mut r = acc; if acc > 5 { r = x[thread_idx()]; } out[thread_idx()] = r;",
        ));
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        let out = plan.stores.iter().find(|s| s.buf == "out").expect("the store to out");
        let sym::Sym::Ite(c, then, other) = &out.value else { panic!("{:?}", out.value) };
        assert!(kept(c), "{:?}", c);
        assert!(matches!(&**then, sym::Sym::Load(b, _) if b == "x"), "{:?}", then);
        assert!(matches!(&**other, sym::Sym::Spec(..)), "{:?}", other);
        let (text, errors) = expansion(&kernel(
            "let mut r = acc; if acc > 5 { r = x[thread_idx()]; } out[thread_idx()] = r;",
        ));
        assert!(errors.is_empty(), "{:?}", errors);
        assert!(text.contains("th__ . left_phase ("), "{}", text);
        // so with `&&`, and with the local as an index: the value of the load has no name
        let a = analysed(&kernel(
            "let b = acc > 5 && x[thread_idx()] > 1; let mut r = acc; if b { r = 0; } out[thread_idx()] = r;",
        ));
        assert!(a.inferred.values.is_ok(), "{:?}", a.inferred.values.as_ref().err());
        let a = analysed(&kernel("let r = x[acc % 64]; out[thread_idx()] = acc;"));
        assert!(a.inferred.values.is_ok(), "{:?}", a.inferred.values.as_ref().err());
        // A store under such a condition is under one the inference does not know.
        let a = analysed(&kernel("if acc > 5 { out[thread_idx()] = acc; }"));
        assert_eq!(a.inferred.values.as_ref().unwrap_err().code(), "unknown-access");
        // And a loop of that many iterations has no known bound: the walk without the
        // invariant (the local is then not known at all).
        let a = analysed(&kernel("for j in 0..acc { out[thread_idx()] = j; }"));
        assert!(a.inferred.values.is_err());
    }

    /// A value as the kernel type's specification functions print it.
    fn text_of(a: &Analysed, s: &sym::Sym) -> String {
        let binders = &a.inferred.protocol.binders;
        let var = |v: usize| binders[v].name.clone();
        sym::verus(
            s,
            &Names { launch: "l", tid: "tid", warp: None, var: &var, param_prefix: "self." },
        )
    }

    #[test]
    fn the_proof_of_an_ensures_clause_is_handed_over_and_put_back() {
        let a = analysed(&ROUNDS.replace(
            "ENSURES",
            "ensures
                out[0] == old(x)[0] by { assert(at(s, 1)[0] == old(x)[0]); },
                forall|i: int| 0 <= i < 4 ==> out[i] == out[i],
                true by { }",
        ));
        let has_proof: Vec<bool> = a.kernel.ensures.iter().map(|e| e.proof.is_some()).collect();
        assert_eq!(has_proof, [true, false, true]);
        let stmts: Vec<usize> = a
            .kernel
            .ensures
            .iter()
            .map(|e| e.proof.as_ref().map_or(0, |p| p.stmts.len()))
            .collect();
        assert_eq!(stmts, [1, 0, 0]);
        // without a comma after the last proof, and a body that starts at once
        let a = analysed(
            "kernel fn k(y: &Buf) ensures true by { assert(true); } { y[thread_idx()] = 1; }",
        );
        assert_eq!(a.kernel.ensures.len(), 1);
        assert!(a.kernel.ensures[0].proof.is_some());
        // a proof belongs to the clause before it
        assert_eq!(
            rejection("kernel fn k(y: &Buf) ensures true by { } by { } { y[thread_idx()] = 1; }"),
            "`by { .. }` follows the clause it proves: `ensures CLAUSE by { PROOF }`"
        );
        // `by` in the body of a kernel, and after it, is left alone
        let a = analysed(
            "kernel fn k(y: &Buf) { proof { assert(1 + 1 == 2) by { } } y[thread_idx()] = 1; }
             proof fn after() { assert(true) by { } }",
        );
        assert!(a.kernel.ensures.is_empty());
    }

    #[test]
    fn what_an_ensures_says_and_where() {
        // a clause about the device before and after the launch, proved from the phases
        let (out, errors) = expansion(&ROUNDS.replace(
            "ENSURES",
            "ensures
                block_idx() < grid_dim() && block_dim() <= 64 && out[0] == old(x)[0] && x[1] == old(x)[1]
                by { assert(at(s, 1)[0] == old(x)[0]); }",
        ));
        assert!(errors.is_empty(), "{:?}", errors);
        for part in [
            // one lemma about one block, with a name for every buffer at the entry of a phase
            "pub proof fn ensures__ (& self , l__ : Launch , mem0__ : Device , after__ : Device)",
            "pub open spec fn s_at (& self , l : Launch , p : int , i : int) -> u32",
            "pub open spec fn block (b__ : nat) -> bool",
            // inside the lemma: the block is `l__`, the device after it `after__`; a buffer
            // the kernel has no store to holds what it held
            "(l__ . bidx) < (l__ . gdim) && (l__ . bdim) <= 64 && after__ . mem (out . id () , (0) as int) == mem0__ . mem (x . id () , (0) as int) && mem0__ . mem (x . id () , (1) as int) == mem0__ . mem (x . id () , (1) as int)",
            "assert (self . s_at (l__ , (1) as int , (0) as int) == mem0__ . mem (x . id () , (0) as int))",
            // the launch: for every block, by plain names
            "forall | b__ : nat | # ! [trigger Self :: block (b__)] ! (Self :: block (b__) && b__ < grid_dim) || (b__ < (grid_dim as nat) && (block_dim as nat) <= 64 && final (dev) . mem (out . id () , (0) as int) == old (dev) . mem (x . id () , (0) as int)",
            "k__ . ensures__ (l__ , mem0__ , * dev)",
        ] {
            assert!(out.contains(part), "{}\n\n{}", part, out);
        }
        // the facts of the stores to `s`, before the author's proof: the first phase, a round
        assert!(out.contains("self . val_1 (l__ , ((i__ as int)) as nat)"), "{}", out);
        assert!(
            out.contains("self . alone_3 (l__ , ((i__ as int)) as nat , (p__ - 1) as nat , i__)"),
            "{}",
            out
        );

        // what a clause cannot say
        let rejected = |ensures: &str| {
            let (_, errors) = expansion(&ROUNDS.replace("ENSURES", ensures));
            errors.join("; ")
        };
        assert_eq!(
            rejected("ensures out[0] == at(s, 1)[0]"),
            "`at(buf, p)[i]` is a cell while the block runs: it can be written in the proof of a clause (`by { .. }`), not in the clause"
        );
        assert_eq!(
            rejected("ensures out[thread_idx() as int] == 0"),
            "an `ensures` is about a whole block: it cannot mention `thread_idx()`"
        );
        assert_eq!(
            rejected("ensures s[0] == 0"),
            "`s` is a shared array: it has no cells before or after the launch (in the proof of a clause, `at(s, p)[i]` is a cell of it when the block enters block phase `p`)"
        );
        // a kernel that is not followed has no `ensures`: nothing is known to check it with
        let (_, errors) = expansion(
            "kernel fn k(y: &Buf) ensures y[0] == 1 { y[thread_idx()] = 1; sync_warp(); }",
        );
        assert_eq!(
            errors,
            [
                "`ensures` on a kernel whose stores the inference does not follow: the kernel has a warp barrier (what a cell holds across one is not derived yet)"
            ]
        );
        // a store whose thread is not found: nothing is stated about its buffer
        let (_, errors) = expansion(
            "kernel fn k(y: &Buf) ensures y[0] == 1 by { assert(at(y, 1)[0] == 1); } { y[2 * thread_idx()] = 1; }",
        );
        assert_eq!(errors.len(), 2, "{:?}", errors);
        assert!(errors[0].starts_with("nothing is stated about what the launch leaves in `y`: the kernel has the store to `y` at line 1 (which thread stores to a given cell is not found"), "{:?}", errors);
        assert!(errors[1].starts_with("nothing is stated about `y` during the launch: the kernel has the store to `y` at line 1"), "{:?}", errors);
    }

    #[test]
    fn a_value_loaded_from_a_buffer_the_kernel_stores_to() {
        // where no barrier and no collective depends on it, it is not a known value, and the
        // kernel has nothing to prove at the load
        let a = analysed(
            "kernel fn k(a: &Buf, out: &Buf) {
                out[a[thread_idx()]] = 1;
                if thread_idx() == 0 { a[0] = 2; }
            }",
        );
        let p = &a.inferred.protocol;
        assert!(p.sites.iter().any(|s| s.buf == "out" && s.index.is_none()));
        assert!(p.quiet.is_empty());
        let body = quote::ToTokens::to_token_stream(&a.inferred.body).to_string();
        assert!(!body.contains("quiescent"), "{}", body);

        // a barrier depends on it: it is the value of the cell in that block phase, and the
        // body proves at the load that no store falls on the cell in that phase
        let a = analysed(
            "kernel fn k(flag: &Buf) {
                if flag[0] > 0 { sync_threads(); }
                sync_threads();
                if thread_idx() == 0 { flag[1] = 7; }
            }",
        );
        let p = &a.inferred.protocol;
        let store = p.sites.iter().find(|s| s.mode == infer::Mode::Write).unwrap();
        assert_eq!(
            text(&a, &store.bp),
            "((if ((l.run.block_stable(flag.id(), 0int, 0nat, (0int) as nat) as int) > 0int) { 1int } else { 0int }) + 1int)"
        );
        assert!(p.quiet.is_empty());
        let body = quote::ToTokens::to_token_stream(&a.inferred.body).to_string();
        assert!(body.contains("block_quiescent") && !body.contains("grid_quiescent"), "{}", body);

        // the same for a cell of a shared array, of which every block has its own
        let a = analysed(
            "kernel fn k(y: &Buf) {
                let s = shared_buf(4);
                if thread_idx() == 0 { s[0] = 1; }
                sync_threads();
                if s[0] > 0 { sync_threads(); }
                y[thread_idx()] = 1;
            }",
        );
        let body = quote::ToTokens::to_token_stream(&a.inferred.body).to_string();
        assert!(body.contains("block_quiescent"), "{}", body);

        // WarpDRF, Figure 4: the store comes after a warp barrier, in the same block phase.
        // Only the warp phase of the load is free of stores, and the warp is all that has
        // to agree on the guard of a warp barrier.
        let a = analysed(
            "kernel fn k(g: &Buf) {
                let r = g[0];
                if r == 0 {
                    sync_warp();
                    if thread_idx() == 0 { g[0] = thread_idx() + 1; }
                }
            }",
        );
        let p = &a.inferred.protocol;
        let store = p.sites.iter().find(|s| s.mode == infer::Mode::Write).unwrap();
        assert_eq!(
            text(&a, &store.guards[0]),
            "((l.run.stable(g.id(), 0int, 0nat, (0int) as nat, (((tid as int) / 32int)) as nat, (0int) as nat) as int) == 0int)"
        );
        let body = quote::ToTokens::to_token_stream(&a.inferred.body).to_string();
        assert!(body.contains(". quiescent") && !body.contains("block_quiescent"), "{}", body);

        // a value of the warp phase is the warp's: a barrier of the block cannot depend on it
        // (here the block schedule asks for the value of the block phase, and Verus, not the
        // inference, finds that the warp stores to the cell in that phase)
        let a = analysed(
            "kernel fn k(g: &Buf) {
                let r = g[0];
                sync_warp();
                if thread_idx() == 0 { g[0] = 1; }
                if r == 0 { sync_threads(); }
            }",
        );
        let body = quote::ToTokens::to_token_stream(&a.inferred.body).to_string();
        assert!(body.contains("block_quiescent"), "{}", body);
    }

    #[test]
    fn a_product_is_shown_in_both_orders() {
        // the footprint has the factors in the order of the inference, the kernel in its own;
        // Verus's default mode sees a product only as the same product
        let a = analysed(
            "kernel fn k(y: &Buf) {
                y[block_idx() * block_dim() + thread_idx()] = 1;
            }",
        );
        let store = &a.inferred.protocol.sites[0];
        assert_eq!(
            text(&a, store.index.as_ref().unwrap()),
            "((tid as int) + ((l.bdim as int) * (l.bidx as int)))"
        );
        let body: String = quote::ToTokens::to_token_stream(&a.inferred.body)
            .to_string()
            .split_whitespace()
            .collect();
        assert!(
            body.contains(
                "assert((th__@.launch.bdimasint)*(th__@.launch.bidxasint)==(th__@.launch.bidxasint)*(th__@.launch.bdimasint))by(nonlinear_arith);"
            ),
            "{}",
            body
        );
        // nothing is added where there is no such product
        let a = analysed("kernel fn k(y: &Buf) { y[2 * thread_idx() + 1] = 1; }");
        let body = quote::ToTokens::to_token_stream(&a.inferred.body).to_string();
        assert!(!body.contains("nonlinear_arith"), "{}", body);
    }

    #[test]
    fn a_loaded_value_is_as_uniform_as_its_cell() {
        // one cell for the block: a barrier may depend on it
        analysed("kernel fn k(flag: &Buf) { if flag[0] > 0 { sync_threads(); } }");
        // one cell per warp: a warp collective may, a barrier may not
        analysed(
            "kernel fn k(m: &Buf, y: &Buf) {
                let mut v = thread_idx();
                if m[thread_idx() / 32] == 1 { v = shfl_xor(v, 1); }
                y[thread_idx()] = v;
            }",
        );
        let r =
            rejection("kernel fn k(m: &Buf) { if m[thread_idx() / 32] == 1 { sync_threads(); } }");
        assert!(r.contains("its condition depends on the thread index"), "{}", r);
        // one cell per thread: neither
        let r = rejection("kernel fn k(m: &Buf) { if m[thread_idx()] == 1 { sync_warp(); } }");
        assert!(r.contains("its condition depends on the thread index"), "{}", r);
    }

    #[test]
    fn what_is_not_supported_is_rejected_by_name() {
        let r = rejection(
            "kernel fn k(n: u32) { let mut i: u32 = 0; while i < n { sync_threads(); i = i + 1; } }",
        );
        assert!(r.contains("capability `while-barrier`"), "{}", r);
        let r = rejection("kernel fn k() { if thread_idx() < 16 { sync_threads(); } }");
        assert!(r.contains("depends on the thread index"), "{}", r);
        let r = rejection(
            "kernel fn k(n: u32, m: u32) { for r in 0..n { for j in 0..m { sync_threads(); } } }",
        );
        assert!(r.contains("capability `nested-barrier-loops`"), "{}", r);
    }

    #[test]
    fn the_twin_says_what_the_kernel_says() {
        let tokens = preprocess(
            "kernel fn k(n: u32, a: &Buf) requires n <= a.len(), grid_dim() == 1 {
                let s = shared_buf(8);
                if thread_idx() >= n { return; }
                for i in (thread_idx()..n).step_by(block_dim()) { a[i] = s[0].wrapping_add(i); }
                sync_threads();
            }"
            .parse()
            .unwrap(),
        );
        let items = verus_syn::parse2::<Items>(tokens).unwrap().0;
        let k = parse_items(&items).remove(0).ok().unwrap();
        let twin = cuda::emit(&k).ok().unwrap();
        let expected = "\
__global__ void k(unsigned int n, unsigned int *a) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  // not a fact about the launch in C: n <= a.len()
  __assume(((unsigned long)gridDim.x == 1ul));
  __shared__ unsigned int s[8];
  if (threadIdx.x >= n) {
    return;
  }
  for (unsigned int i = threadIdx.x; i < n; i += blockDim.x) {
    a[i] = (s[0] + i);
  }
  __syncthreads();
}
";
        assert_eq!(twin, expected);
    }

    // ---- floats (RFC 0011) ---------------------------------------------------------------

    /// What the one store of a kernel stores.
    fn stored(src: &str) -> String {
        let a = analysed(src);
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        assert_eq!(plan.stores.len(), 1);
        text(&a, &plan.stores[0].value)
    }

    #[test]
    fn a_float_value_is_the_operations_of_the_model_on_what_was_loaded() {
        // operators and methods of Rust, a literal and a negative one, a compound assignment,
        // an operation by the model's own name, locals with and without a type
        let v = stored(
            "kernel fn k(a: f32, x: &Buf<f32>, y: &Buf<f32>) {
                let mut v = (x[thread_idx()] * a - 1.5).exp2();
                v += f_log2(x[0]);
                let w: f32 = v / 2.;
                y[thread_idx()] = w.max(-1.0);
            }",
        );
        assert_eq!(
            v,
            "(f32_to_bits(fmax(fdiv(fadd(fexp2(fsub(fmul(f32_of_bits(l.run.grid().stable(x.id(), (tid as int))), a), 1.5f32)), flog2(f32_of_bits(l.run.grid().stable(x.id(), 0int)))), 2.0f32), (-1.0f32))) as int)"
        );
    }

    #[test]
    fn the_root_of_a_float_is_the_model_s_name_for_it() {
        // RFC 0019: the method and the model's own name
        let v = stored(
            "kernel fn k(m: f32, x: &Buf<f32>, y: &Buf<f32>) {
                let r = (m + 0.5).sqrt();
                y[thread_idx()] = x[thread_idx()] / r * f_sqrt(m);
            }",
        );
        assert_eq!(
            v,
            "(f32_to_bits(fmul(fdiv(f32_of_bits(l.run.grid().stable(x.id(), (tid as int))), fsqrt(fadd(m, 0.5f32))), fsqrt(m))) as int)"
        );
        let r =
            rejection("kernel fn k(x: &Buf<f32>) { x[thread_idx()] = x[thread_idx()].cbrt(); }");
        assert!(r.contains("capability `float-operation`"), "{}", r);
        assert!(r.contains("the model names `max`, `exp2`, `log2` and `sqrt`"), "{}", r);
    }

    #[test]
    fn the_twin_of_a_root() {
        let tokens = preprocess(
            "kernel fn k(m: f32, x: &Buf<f32>, y: &Buf<f32>) requires grid_dim() == 1 {
                let r = (m + 0.5).sqrt();
                y[thread_idx()] = x[thread_idx()] / r * f_sqrt(m);
            }"
            .parse()
            .unwrap(),
        );
        let items = verus_syn::parse2::<Items>(tokens).unwrap().0;
        let k = parse_items(&items).remove(0).ok().unwrap();
        let twin = cuda::emit(&k).ok().unwrap();
        assert!(twin.contains("float r = sqrtf((m + 0.5f));"), "{}", twin);
        assert!(twin.contains("y[threadIdx.x] = (x[threadIdx.x] / r) * sqrtf(m);"), "{}", twin);
    }

    #[test]
    fn an_operation_on_floats_has_no_law() {
        let of = |e: &str| {
            stored(&format!(
                "kernel fn k(a: f32, b: f32, c: f32, y: &Buf<f32>) {{ y[thread_idx()] = {}; }}",
                e
            ))
        };
        // the operands are in the order of the kernel, and so are the operations
        assert_eq!(of("a + b"), "(f32_to_bits(fadd(a, b)) as int)");
        assert_eq!(of("b + a"), "(f32_to_bits(fadd(b, a)) as int)");
        assert_eq!(of("a + b + c"), "(f32_to_bits(fadd(fadd(a, b), c)) as int)");
        assert_eq!(of("a + (b + c)"), "(f32_to_bits(fadd(a, fadd(b, c))) as int)");
        // nothing is computed, not even with literals
        assert_eq!(of("1.0 + 2.0"), "(f32_to_bits(fadd(1.0f32, 2.0f32)) as int)");
        assert_eq!(of("a * 1.0"), "(f32_to_bits(fmul(a, 1.0f32)) as int)");
    }

    #[test]
    fn the_two_conversions_undo_each_other() {
        let cell = "(l.run.grid().stable(x.id(), (tid as int)) as int)";
        // the bits of a cell, read as a float and stored as bits again
        assert_eq!(
            stored(
                "kernel fn k(x: &Buf<f32>, y: &Buf<f32>) { y[thread_idx()] = x[thread_idx()]; }"
            ),
            cell
        );
        assert_eq!(
            stored(
                "kernel fn k(x: &Buf, y: &Buf) {
                    y[thread_idx()] = float_as_uint(uint_as_float(x[thread_idx()]));
                }"
            ),
            cell
        );
        // a float through its bits
        assert_eq!(
            stored(
                "kernel fn k(a: f32, y: &Buf<f32>) {
                    y[thread_idx()] = uint_as_float(float_as_uint(a * a));
                }"
            ),
            "(f32_to_bits(fmul(a, a)) as int)"
        );
    }

    #[test]
    fn the_body_calls_the_functions_of_the_model() {
        let (out, errors) = expansion(
            "kernel fn k(a: f32, x: &Buf<f32>, y: &Buf<f32>) {
                let v = x[thread_idx()];
                if v > a { y[thread_idx()] = v * a; }
            }",
        );
        assert!(errors.is_empty(), "{:?}", errors);
        let flat: String = out.split_whitespace().collect();
        for call in ["=uint_as_float(({", "=float_as_uint(f_mul(v,a));", "f_lt(gt_right__"] {
            assert!(flat.contains(call), "the expansion lacks {}", call);
        }
        // Rust's operators on floats, whose results Verus does not specify, are gone
        assert!(!flat.contains("v*a") && !flat.contains("v>a"));
        // and the buffers are the model's, whatever their cells
        assert!(flat.contains("pubx:&'aBuf,puby:&'aBuf") && !flat.contains("Buf<"));
    }

    #[test]
    fn a_comparison_of_floats_is_a_condition_by_its_name_in_the_model() {
        let chosen = |cond: &str| {
            stored(&format!(
                "kernel fn k(a: f32, x: &Buf<f32>, y: &Buf<f32>) {{
                    let mut v = x[thread_idx()];
                    if {} {{ v = a; }}
                    y[thread_idx()] = v;
                }}",
                cond
            ))
        };
        let cell = "f32_of_bits(l.run.grid().stable(x.id(), (tid as int)))";
        let value =
            |cond: &str| format!("(f32_to_bits((if {} {{ a }} else {{ {} }})) as int)", cond, cell);
        assert_eq!(chosen("v < a"), value(&format!("flt({}, a)", cell)));
        // `a > b` is the device's `b < a`
        assert_eq!(chosen("v > a"), value(&format!("flt(a, {})", cell)));
        // the model's own name
        assert_eq!(chosen("f_lt(v, a)"), chosen("v < a"));
        assert_eq!(chosen("a > v"), chosen("v < a"));
        // no law: the two are different conditions, and a comparison of literals is not decided
        assert_ne!(chosen("v < a"), chosen("a < v"));
        assert_eq!(chosen("1.0 < 2.0"), value("flt(1.0f32, 2.0f32)"));
        assert_eq!(chosen("!(v < a)"), value(&format!("(!flt({}, a))", cell)));

        // the condition of a store: of parameters, the values are followed
        let a = analysed(
            "kernel fn k(a: f32, b: f32, y: &Buf<f32>) { if a < b { y[thread_idx()] = a; } }",
        );
        let store = a.inferred.protocol.sites.iter().find(|s| s.mode == infer::Mode::Write);
        let store = store.expect("the store");
        assert_eq!(store.guards.iter().map(|g| text(&a, g)).collect::<Vec<_>>(), ["flt(a, b)"]);
        assert!(a.inferred.values.is_ok());
        // of a float that was loaded from a buffer nobody stores to, they are too: for the
        // host the condition is one of the device before the launch (RFC 0013)
        let a = analysed(
            "kernel fn k(a: f32, x: &Buf<f32>, y: &Buf<f32>) {
                if x[thread_idx()] < a { y[thread_idx()] = a; }
            }",
        );
        let store = a.inferred.protocol.sites.iter().find(|s| s.mode == infer::Mode::Write);
        assert_eq!(text(&a, &store.expect("the store").guards[0]), format!("flt({}, a)", cell));
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        assert_eq!(
            plan.outputs[0].guards.iter().map(|g| text(&a, g)).collect::<Vec<_>>(),
            ["flt(f32_of_bits(mem0__.mem(x.id(), (tid as int))), a)"]
        );
        // the exported protocol has the comparison with its operands
        let json = export::kernel(&a.kernel, &a.inferred.protocol);
        assert!(
            json.contains(
                "{\"kind\": \"float-rel\", \"op\": \"lt\", \"lhs\": {\"kind\": \"float\", \"form\": \"of-bits\", \"args\": [{\"kind\": \"load\", \"array\": \"x\", "
            ) && json.contains(
                "\"rhs\": {\"kind\": \"float\", \"form\": \"parameter\", \"name\": \"a\", \"args\": []}}"
            ),
            "{}",
            json
        );
    }

    #[test]
    fn a_barrier_under_a_comparison_of_floats_needs_the_same_floats_in_every_thread() {
        let a = analysed(
            "kernel fn k(a: f32, y: &Buf<f32>) {
                if a > 1.0 { y[thread_idx()] = a; sync_threads(); }
            }",
        );
        match a.inferred.protocol.block.as_slice() {
            [infer::Sched::If { cond, guarded: true, .. }] => {
                assert_eq!(text(&a, cond), "flt(1.0f32, a)")
            }
            other => panic!("{:?}", other),
        }
        let r = rejection(
            "kernel fn k(x: &Buf<f32>, y: &Buf<f32>) {
                if x[thread_idx()] > 1.0 { sync_threads(); }
            }",
        );
        assert!(r.contains("its condition depends on the thread index"), "{}", r);
        // one cell for the whole block, which the kernel never stores to
        analysed("kernel fn k(x: &Buf<f32>, y: &Buf<f32>) { if x[0] > 1.0 { sync_threads(); } }");
    }

    #[test]
    fn the_bits_of_a_float_are_an_integer_value() {
        // stored
        assert_eq!(
            stored(
                "kernel fn k(x: &Buf<f32>, y: &Buf) {
                    y[thread_idx()] = float_as_uint(x[0] * 2.0);
                }"
            ),
            "(f32_to_bits(fmul(f32_of_bits(l.run.grid().stable(x.id(), 0int)), 2.0f32)) as int)"
        );
        // and in the condition of an access
        let a = analysed(
            "kernel fn k(a: f32, y: &Buf) {
                if float_as_uint(a * 2.0) == 0 { y[thread_idx()] = 1; }
            }",
        );
        let store = &a.inferred.protocol.sites[0];
        assert_eq!(text(&a, &store.guards[0]), "((f32_to_bits(fmul(a, 2.0f32)) as int) == 0int)");
        assert!(a.inferred.values.is_ok());
        let json = export::kernel(&a.kernel, &a.inferred.protocol);
        assert!(json.contains("{\"kind\": \"float-bits\", \"arg\": {\"kind\": \"float\", \"form\": \"op\", \"op\": \"fmul\", "), "{}", json);
    }

    #[test]
    fn a_shuffle_of_a_float_carries_its_bits() {
        let (text, errors) = expansion(
            "kernel fn k(x: &Buf<f32>, y: &Buf<f32>) {
                let v = x[thread_idx()];
                let w = shfl_xor(v, 1);
                y[thread_idx()] = w + shfl(v, 0);
            }",
        );
        assert!(errors.is_empty(), "{:?}", errors);
        let text: String = text.chars().filter(|c| !c.is_whitespace()).collect();
        assert!(
            text.contains("letw=uint_as_float(th__.shfl_xor(float_as_uint(v),1));"),
            "{}",
            text
        );
        // the result is a float: `+` on it is the model's
        assert!(text.contains("f_add(w,uint_as_float(th__.shfl(float_as_uint(v),0)))"), "{}", text);
    }

    #[test]
    fn an_operation_on_floats_that_the_model_does_not_name_is_refused() {
        for body in [
            "y[0] = -x[0];",
            "if x[0] <= x[1] { }",
            "if x[0] >= x[1] { }",
            "if x[0] == x[1] { }",
            "if x[0] != 1.0 { }",
            "y[0] = x[0].cbrt();",
            "y[0] = x[0].min(x[1]);",
            "y[0] = x[0] % x[1];",
            "let n = x[0] as u32;",
            "y[0] = thread_idx() as f32;",
            "y[0] = uint_as_float(reduce_sum(x[0]));",
            "let l = shfl(1, x[0]);",
            "let d: f64 = 1.0;",
            "y[0] = 1.0f64;",
        ] {
            let r = rejection(&format!("kernel fn k(x: &Buf<f32>, y: &Buf<f32>) {{ {} }}", body));
            assert!(r.contains("capability `float-operation`"), "`{}`: {}", body, r);
        }
        let r = rejection("kernel fn k(x: &Buf<f64>) { }");
        assert!(r.contains("capability `typed-buffers`"), "{}", r);
        let r = rejection("kernel fn k(x: &Buf) { let s = shared_buf::<u16>(8); }");
        assert!(r.contains("capability `typed-buffers`"), "{}", r);
        // a copy moves bits between two buffers of the same cells
        let r = rejection(
            "kernel fn k(x: &Buf<f32>) {
                let s = shared_buf(8);
                cp_async(&s[thread_idx()], &x[thread_idx()]);
                cp_async_commit();
                cp_async_wait(0);
            }",
        );
        assert!(r.contains("capability `typed-buffers`"), "{}", r);
    }

    #[test]
    fn the_twin_of_a_kernel_with_floats() {
        let tokens = preprocess(
            "kernel fn k(a: f32, x: &Buf<f32>, raw: &Buf, y: &Buf<f32>) requires grid_dim() == 1 {
                let s = shared_buf::<f32>(8);
                let mut m: f32 = uint_as_float(raw[0]);
                let v = x[thread_idx()] * a - 1.5;
                if v > m { m = v.max(-2.0).exp2(); }
                m += f_log2(v);
                let w = shfl_xor(m, 1);
                if f_lt(w, m) { m = w; }
                s[thread_idx()] = m;
                sync_threads();
                y[thread_idx()] = s[0];
                raw[thread_idx() + 1] = float_as_uint(m);
            }"
            .parse()
            .unwrap(),
        );
        let items = verus_syn::parse2::<Items>(tokens).unwrap().0;
        let k = parse_items(&items).remove(0).ok().unwrap();
        let twin = cuda::emit(&k).ok().unwrap();
        let expected = "\
__global__ void k(float a, float *x, unsigned int *raw, float *y) {
  __assume(blockDim.y == 1 && blockDim.z == 1);
  __assume(gridDim.y == 1 && gridDim.z == 1);
  __assume(((unsigned long)gridDim.x == 1ul));
  __shared__ float s[8];
  float m = __uint_as_float(raw[0]);
  float v = (x[threadIdx.x] * a) - 1.5f;
  if (v > m) {
    m = exp2f(fmaxf(v, -2.0f));
  }
  m += log2f(v);
  float w = __shfl_xor_sync(0xffffffffu, m, 1);
  if ((w < m)) {
    m = w;
  }
  s[threadIdx.x] = m;
  __syncthreads();
  y[threadIdx.x] = s[0];
  raw[threadIdx.x + 1] = __float_as_uint(m);
}
";
        assert_eq!(twin, expected);
    }

    // ---- the tensor cores (RFC 0012) -----------------------------------------------------

    /// A kernel whose body loads the registers of one tile and then is `rest`.
    fn tile(params: &str, rest: &str) -> String {
        format!(
            "kernel fn tile(q: &Buf, kt: &Buf, c: &Buf<f32>, s: &Buf<f32>{}) {{
                let g = thread_idx() / 4;
                let t = thread_idx() % 4;
                let a = [q[g * 8 + t], q[(g + 8) * 8 + t], q[g * 8 + t + 4], q[(g + 8) * 8 + t + 4]];
                let b = [kt[g * 8 + t], kt[g * 8 + t + 4]];
                let acc = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
                {}
            }}",
            params, rest
        )
    }

    fn squeezed(text: &str) -> String {
        text.chars().filter(|c| !c.is_whitespace()).collect()
    }

    #[test]
    fn a_multiply_accumulate_is_an_event_of_the_warp_and_says_what_every_lane_supplies() {
        let src = tile(
            "",
            "let d = mma_bf16(acc, a, b); s[g * 8 + 2 * t] = d[0]; s[g * 8 + 2 * t + 1] = d[1];",
        );
        let a = analysed(&src);
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        assert_eq!(plan.mmas.len(), 1);
        let words = plan.mmas[0].words.as_ref().expect("what the lanes supply is stated");
        assert_eq!(words.len(), 10, "four registers of A, two of B, four of C");
        // a word is what a lane loaded, at an index of the lane: a register of A, and an
        // element of C as its bits
        assert_eq!(
            text(&a, &words[1]),
            "(l.run.grid().stable(q.id(), (((8int * ((tid as int) / 4int)) + ((tid as int) % 4int)) + 64int)) as int)"
        );
        assert_eq!(
            text(&a, &words[6]),
            "(l.run.grid().stable(c.id(), ((8int * ((tid as int) / 4int)) + (2int * ((tid as int) % 4int)))) as int)"
        );
        // what the thread stores is its element of the result, by the kernel's function of
        // the instruction, applied to the memory of the launch
        assert_eq!(
            text(&a, &plan.stores[1].value),
            "(f32_to_bits((Self::mma_0_d(|i__: int| (l.run.grid().stable(q.id(), i__)), |i__: int| (l.run.grid().stable(kt.id(), i__)), |i__: int| (l.run.grid().stable(c.id(), i__)), (((tid as int)) as nat) / 32, mma_row((((tid as int)) as nat) % 32, 1), mma_col((((tid as int)) as nat) % 32, 1)))) as int)"
        );

        let (text, errors) = expansion(&src);
        assert!(errors.is_empty(), "{:?}", errors);
        let text = squeezed(&text);
        for part in [
            // the schedule of the warp has the instruction
            "WarpEv::Mma",
            // the functions of the instruction, the lemma that the launch gives them, and the
            // condition of the model on every lane's words
            "specfnmma_0_word(q:spec_fn(int)->u32,kt:spec_fn(int)->u32,c:spec_fn(int)->u32,tid__:nat,slot__:nat)->u32",
            "specfnmma_0_d(",
            "specfnmma_0_a(",
            "specfnmma_0_b(",
            "specfnmma_0_c(",
            "prooffnmma_0_kept(&self,l:Launch,warp:nat,r:int,j:int)",
            "specfnmma_inv(&self,l:Launch,warp:nat,pos:nat,lane:nat,slot:nat,v:u32)->bool",
            "(pos==0==>v==Self::mma_0_word(",
            // the body: the registers, the instruction of the model, the lemma for the four
            // elements of the lane
            "=th__.mma_bf16(mma_c__",
            "self.mma_0_kept(mma_l__",
            // two stores of a thread to `s`: one name for the host, a lemma each
            "specfns_cell(",
            "prooffns_holds_",
        ] {
            assert!(text.contains(part), "{} is not in {}", part, text);
        }
        assert_eq!(text.matches("specfns_cell(").count(), 1);
        assert_eq!(text.matches("prooffns_holds_").count(), 2);
    }

    #[test]
    fn when_a_multiply_accumulate_says_what_every_lane_supplies() {
        let stated = |params: &str, rest: &str| {
            let a = analysed(&tile(params, rest));
            let plan = a.inferred.values.as_ref().ok()?;
            Some(plan.mmas.iter().map(|m| m.words.is_some()).collect::<Vec<_>>())
        };
        let store = "s[g * 8 + 2 * t] = d[0];";
        // loads from buffers that no thread stores to, parameters, literals, operations
        assert_eq!(
            stated("", &format!("let d = mma_bf16(acc, a, b); {}", store)),
            Some(vec![true])
        );
        assert_eq!(
            stated(
                ", n: u32, x: f32",
                &format!(
                    "let mut z = [0.0; 4]; z[0] = acc[1] * 2.0; z[3] = x; let mut b2 = b; b2[1] = n.wrapping_add(1);
                     let d = mma_bf16(z, a, b2); {}",
                    store
                )
            ),
            Some(vec![true])
        );
        // under a condition that every thread takes alike
        assert_eq!(
            stated(", on: bool", &format!("if on {{ let d = mma_bf16(acc, a, b); {} }}", store)),
            Some(vec![true])
        );
        // the result of one that says it, as the C of the next
        assert_eq!(
            stated(
                "",
                &format!("let d1 = mma_bf16(acc, a, b); let d = mma_bf16(d1, a, b); {}", store)
            ),
            Some(vec![true, true])
        );
        // and a float computed from one
        assert_eq!(
            stated(
                "",
                &format!(
                    "let d1 = mma_bf16(acc, a, b);
                     let z = [d1[0] * 2.0, d1[1], d1[2].max(d1[3]), d1[3]];
                     let d = mma_bf16(z, a, b); {}",
                    store
                )
            ),
            Some(vec![true, true])
        );
        // a word loaded from the buffer that the kernel stores to, before the store: the cell
        // as it is when the block starts
        assert_eq!(
            stated(
                "",
                "let z = [s[thread_idx()], acc[1], acc[2], acc[3]]; let d = mma_bf16(z, a, b); s[thread_idx()] = d[0];"
            ),
            Some(vec![true])
        );
        // not in a loop, unless it accumulates into its own C (below): the store of its
        // result is then a store of a value that is not known
        let a = analysed(&tile(
            "",
            &format!("let mut d = acc; for i in 0..4 {{ d = mma_bf16(acc, a, b); }} {}", store),
        ));
        assert_eq!(a.inferred.values.as_ref().err().map(|w| w.code()), Some("store-value"));
        // not a word by an operation that the inference does not follow
        let a = analysed(&tile(
            ", n: u32",
            &format!("let b2 = [b[0], n ^ 1]; let d = mma_bf16(acc, a, b2); {}", store),
        ));
        assert_eq!(a.inferred.values.as_ref().err().map(|w| w.code()), Some("store-value"));
        // not a register that is not followed (an element assigned at an index that is not a
        // literal)
        let a = analysed(&tile(
            "",
            &format!("let mut z = acc; z[t as usize] = 1.0; let d = mma_bf16(z, a, b); {}", store),
        ));
        assert_eq!(a.inferred.values.as_ref().err().map(|w| w.code()), Some("store-value"));
        // either way the instruction is in the schedule of the warp, and the body calls the
        // model's
        let (text, errors) = expansion(&tile(
            "",
            &format!("let mut d = acc; for i in 0..4 {{ d = mma_bf16(acc, a, b); }} {}", store),
        ));
        assert!(errors.is_empty(), "{:?}", errors);
        let text = squeezed(&text);
        assert!(text.contains("WarpEv::Mma"), "{}", text);
        assert!(text.contains("d=th__.mma_bf16(acc,a,b);"), "{}", text);
        assert!(!text.contains("mma_0_word"), "{}", text);
    }

    #[test]
    fn an_accumulator_in_a_loop_is_stated_for_every_iteration() {
        let src = tile(
            "",
            "let mut d = acc; for i in 0..4 { d = mma_bf16(d, a, b); } s[g * 8 + 2 * t] = d[0];",
        );
        let a = analysed(&src);
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        let m = &plan.mmas[0];
        let acc = m.acc.as_ref().expect("the register is an accumulator");
        assert_eq!((acc.reg.as_str(), acc.init.len()), ("d", 4));
        assert_eq!((acc.lo.as_int(), acc.end.as_int()), (Some(0), Some(4)));
        // in an iteration the lane supplies the bits of its register as C
        let words = m.words.as_ref().expect("what the lanes supply is stated");
        assert!(text(&a, &words[6]).contains("Self::mma_0_acc("), "{}", text(&a, &words[6]));
        // after the loop the register is what the function says of the variable's last value
        assert_eq!(
            text(&a, &plan.stores[0].value),
            "(f32_to_bits((Self::mma_0_acc(|i__: int| (l.run.grid().stable(q.id(), i__)), |i__: int| (l.run.grid().stable(kt.id(), i__)), |i__: int| (l.run.grid().stable(c.id(), i__)), 4int, (((tid as int)) as nat), 0))) as int)"
        );
        let (text, errors) = expansion(&src);
        assert!(errors.is_empty(), "{:?}", errors);
        let text = squeezed(&text);
        let sig = "q:spec_fn(int)->u32,kt:spec_fn(int)->u32,c:spec_fn(int)->u32,";
        for part in [
            format!("specfnmma_0_ab({sig}v__:int,tid__:nat,slot__:nat)->u32"),
            format!("specfnmma_0_init({sig}tid__:nat,e__:nat)->f32"),
            format!("specfnmma_0_acc({sig}v__:int,tid__:nat,e__:nat)->f32decreasesv__-0int,0int"),
            format!("specfnmma_0_word({sig}v__:int,tid__:nat,slot__:nat)->u32"),
            format!("specfnmma_0_d({sig}v__:int,warp__:nat,r__:int,j__:int)->f32decreasesv__-0int,2int"),
            "prooffnmma_0_kept(&self,l:Launch,v:int,pos:nat,warp:nat,r:int,j:int)".to_string(),
            // the lemma is about one iteration, at its place in the schedule of the warp
            "requires0int<=v<4int,pos==((2int*(vasint))+1int),".to_string(),
            // which iteration a position of the schedule belongs to
            "letv__:int=0int+(posasint)/2int;((posasint)%2int==1&&0int<=v__&&v__<4int)==>v==Self::mma_0_word(".to_string(),
            // the loop keeps the register, and the instruction is given the iteration
            "d@[0]==(Self::mma_0_acc(".to_string(),
            "d@[3]==(Self::mma_0_acc(".to_string(),
            "letghostmma_p__".to_string(),
            "self.mma_0_kept(mma_l__".to_string(),
        ] {
            assert!(text.contains(&part), "{} is not in {}", part, text);
        }
    }

    #[test]
    fn when_a_register_is_an_accumulator() {
        // (which instructions say what the lanes supply, and which are accumulators)
        let found = |params: &str, rest: &str| {
            let a = analysed(&tile(params, rest));
            let plan = a.inferred.values.as_ref().ok()?;
            Some(plan.mmas.iter().map(|m| (m.words.is_some(), m.acc.is_some())).collect::<Vec<_>>())
        };
        let store = "s[g * 8 + 2 * t] = d[0];";
        let looped = |params: &str, before: &str, head: &str, body: &str| {
            found(params, &format!("let mut d = acc; {} {} {{ {} }} {}", before, head, body, store))
        };
        let yes = Some(vec![(true, true)]);
        assert_eq!(looped("", "", "for i in 0..4", "d = mma_bf16(d, a, b);"), yes);
        // the operands of an iteration may be loaded in it, at cells of the iteration; the
        // bounds may be parameters, the loop under a condition that the block agrees on
        assert_eq!(
            looped(
                ", n: u32, on: bool",
                "if on {",
                "for i in 1..n",
                "let a2 = [q[i * 128 + g * 8 + t], a[1], a[2], a[3]]; d = mma_bf16(d, a2, b); }"
            ),
            yes
        );
        // the register may be used in the loop, and after it as the C of another instruction
        assert_eq!(
            found(
                "",
                "let mut d = acc; let mut z = 0.0; for i in 0..4 { z = d[1]; d = mma_bf16(d, a, b); }
                 let e = mma_bf16(d, a, b); s[g * 8 + 2 * t] = e[0];"
            ),
            Some(vec![(true, true), (true, false)])
        );
        // the body may change the register after the instruction, or an element of it: the
        // register is then what the iteration before left (RFC 0015, stage 3)
        assert_eq!(looped("", "", "for i in 0..4", "d = mma_bf16(d, a, b); d[0] = 0.0;"), yes);
        assert_eq!(looped("", "", "for i in 0..4", "d = mma_bf16(d, a, b); d = acc;"), yes);
        // or before it: what the instruction takes is then made of what the register holds at
        // the head of the iteration, in the register or on the way to it
        for body in [
            "d[0] = d[0] * 0.5; d = mma_bf16(d, a, b);",
            "if t < 2 { d[0] = d[0] * 0.5; } d = mma_bf16(d, a, b);",
            "d = mma_bf16([d[0] * 0.5, d[1], d[2], d[3]], a, b);",
            "let e = [d[0] * 0.5, d[1], d[2], d[3]]; d = mma_bf16(e, a, b);",
            // and so may its A be
            "let a2 = [float_as_uint(d[0]), a[1], a[2], a[3]]; d = mma_bf16(d, a2, b);",
        ] {
            assert_eq!(looped("", "", "for i in 0..4", body), yes, "{}", body);
        }
        let no = |r: Option<Vec<(bool, bool)>>| r.is_none() || r == Some(vec![(false, false)]);
        // not: the instruction is in a loop inside the loop (under a condition in the loop
        // it is not accepted at all: the iterations then differ in their collectives)
        assert!(no(looped("", "", "for i in 0..4", "for j in 0..2 { d = mma_bf16(d, a, b); }")));
        // not: its C is another register
        assert!(no(looped("", "", "for i in 0..4", "d = mma_bf16(acc, a, b);")));
        // not: what the register holds before the loop is not known
        assert!(no(found(
            ", n: u32",
            &format!(
                "let mut d = acc; d[0] = uint_as_float(n ^ 1); for i in 0..4 {{ d = mma_bf16(d, a, b); }} {}",
                store
            )
        )));
    }

    // ---- an instruction of a loop that accumulates into no register -----------------------

    /// The scores of a round, the weights made of them, and the weights accumulated.
    fn two_in_a_round(first: &str, after: &str) -> String {
        tile(
            ", n: u32",
            &format!(
                "let mut d = acc;
                 for i in 0..n {{
                     let b2 = [kt[i * 64 + g * 8 + t], kt[i * 64 + g * 8 + t + 4]];
                     {first}
                     let p = [float_as_uint(s0[0]), float_as_uint(s0[1]), float_as_uint(s0[2]), float_as_uint(s0[3])];
                     d = mma_bf16(d, p, b);
                     {after}
                 }}
                 s[g * 8 + 2 * t] = d[0];"
            ),
        )
    }

    #[test]
    fn a_product_made_of_a_product_of_its_round_is_stated_for_every_round() {
        let a = analysed(&two_in_a_round("let s0 = mma_bf16([0.0; 4], a, b2);", ""));
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        let (first, second) = (&plan.mmas[0], &plan.mmas[1]);
        // the first accumulates into no register: its ten words are values of the round
        let lp = first.in_loop.as_ref().expect("stated for every round");
        assert!(first.acc.is_none());
        assert_eq!(lp.lo.as_int(), Some(0));
        assert_eq!(text(&a, &lp.end), "(n as int)");
        let words = first.words.as_ref().expect("what the lanes supply is stated");
        assert!(text(&a, &words[4]).contains("(64int * (i_0 as int))"), "{}", text(&a, &words[4]));
        // the second is the accumulator of the loop, and what the lanes supply as its A is
        // made of what the first computed in the same round
        let acc = second.acc.as_ref().expect("the register is an accumulator");
        assert!(second.in_loop.is_none());
        assert_eq!(acc.reg, "d");
        let words = second.words.as_ref().expect("what the lanes supply is stated");
        assert!(text(&a, &words[0]).contains("Self::mma_0_d("), "{}", text(&a, &words[0]));
        assert!(text(&a, &words[0]).contains("(i_0 as int), "), "{}", text(&a, &words[0]));
        // the functions of the first take the round, and the lemma of the body is about one
        let (expanded, errors) =
            expansion(&two_in_a_round("let s0 = mma_bf16([0.0; 4], a, b2);", ""));
        assert!(errors.is_empty(), "{:?}", errors);
        let expanded = squeezed(&expanded);
        assert!(
            expanded.contains("fnmma_0_word(q:spec_fn(int)->u32,kt:spec_fn(int)->u32,v__:int,tid__:nat,slot__:nat)"),
            "{}",
            expanded
        );
        assert!(
            expanded.contains("fnmma_0_kept(&self,l:Launch,v:int,pos:nat,warp:nat,r:int,j:int)")
        );
        assert!(expanded.contains("self.mma_0_kept(mma_l__"), "{}", expanded);
        // nothing of it goes to the next round: only the accumulator has that lemma
        assert!(!expanded.contains("mma_0_carried") && expanded.contains("fnmma_1_carried("));
    }

    #[test]
    fn when_a_product_of_a_loop_is_stated_for_every_round() {
        // (which instructions say what the lanes supply; for each: as an accumulator, and as
        // an instruction of the round)
        let found = |first: &str, after: &str| {
            let a = analysed(&two_in_a_round(first, after));
            let plan = a.inferred.values.as_ref().ok()?;
            Some(
                plan.mmas
                    .iter()
                    .map(|m| (m.words.is_some(), m.acc.is_some(), m.in_loop.is_some()))
                    .collect::<Vec<_>>(),
            )
        };
        let yes = Some(vec![(true, false, true), (true, true, false)]);
        assert_eq!(found("let s0 = mma_bf16([0.0; 4], a, b2);", ""), yes);
        // its C may be a register from before the loop that the loop does not change
        assert_eq!(found("let s0 = mma_bf16(acc, a, b2);", ""), yes);
        // not: its C is the register that the loop accumulates into (its functions would be
        // part of the recursion of that register); the second then has no A that is known
        assert_eq!(found("let s0 = mma_bf16(d, a, b2);", ""), None);
        // not: it is in a loop inside the loop
        assert_eq!(
            found("let mut s0 = [0.0; 4]; for j in 0..2 { s0 = mma_bf16([0.0; 4], a, b2); }", ""),
            None
        );
        // so in a loop that carries locals: the register is changed after its instruction
        assert_eq!(found("let s0 = mma_bf16([0.0; 4], a, b2);", "d[0] = d[0] * 0.5;"), yes);
        // and what such an instruction returns is not known after the loop
        let a = analysed(&tile(
            "",
            "let mut d = acc; for i in 0..4 { d = mma_bf16(acc, a, b); } s[g * 8 + 2 * t] = d[0];",
        ));
        assert!(a.inferred.values.is_err());
    }

    // ---- what a loop carries (RFC 0015, stage 3) ------------------------------------------

    #[test]
    fn a_register_changed_after_its_product_is_a_function_of_the_round() {
        let src = tile(
            "",
            "let mut d = acc; for i in 0..4 { d = mma_bf16(d, a, b); d[0] = d[0] * 0.5; } s[g * 8 + 2 * t] = d[0];",
        );
        let a = analysed(&src);
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        let system = plan.carried.as_ref().expect("the loop carries the register");
        assert!(system.locals.is_empty() && system.shuffles.is_empty());
        assert_eq!(system.accs, vec![0]);
        let acc = plan.mmas[0].acc.as_ref().expect("the register is a function of the round");
        let next = acc.next.as_ref().expect("with what a round leaves of it");
        // element 0 is the fragment by a half, the others the fragment
        assert!(
            text(&a, &next[0]).starts_with("fmul((Self::mma_0_frag("),
            "{}",
            text(&a, &next[0])
        );
        assert!(text(&a, &next[1]).starts_with("(Self::mma_0_frag("), "{}", text(&a, &next[1]));
        // after the loop the register is the function at the last value of the variable
        assert!(
            text(&a, &plan.stores[0].value).contains("Self::mma_0_acc(")
                && text(&a, &plan.stores[0].value).contains("4int, (((tid as int)) as nat), 0)"),
            "{}",
            text(&a, &plan.stores[0].value)
        );
        let (out, errors) = expansion(&src);
        assert!(errors.is_empty(), "{:?}", errors);
        let out = squeezed(&out);
        let sig = "q:spec_fn(int)->u32,kt:spec_fn(int)->u32,c:spec_fn(int)->u32,";
        for part in [
            // the functions of the loop are folded, and one group by their ranks
            format!("#[verifier::opaque]pubopenspecfnmma_0_acc({sig}v__:int,tid__:nat,e__:nat)->f32decreasesv__-0int,0int"),
            format!("#[verifier::opaque]pubopenspecfnmma_0_frag({sig}v__:int,tid__:nat,e__:nat)->f32"),
            format!("specfnmma_0_d({sig}v__:int,warp__:nat,r__:int,j__:int)->f32decreasesv__-0int,5int"),
            // by elements: what the round before left
            "elseife__==0{fmul((Self::mma_0_frag(".to_string(),
            // the lemmas that unfold a round, and the fragment as the device's function
            format!("pubprooffnmma_0_acc_is({sig}v__:int,tid__:nat)"),
            format!("pubprooffnmma_0_frag_d({sig}v__:int,tid__:nat,e__:nat)"),
            format!("pubprooffnmma_0_frag_is({sig}v__:int,tid__:nat,e__:nat)"),
            "ensuresSelf::mma_0_frag(q,kt,c,v__,tid__,e__)==mma_bf16_elem(mma_row(tid__%32,e__),mma_col(tid__%32,e__),".to_string(),
            // in the body: before the loop, and at the head of a round
            "Self::mma_0_acc_is(|i__:int|(th__@.launch.run.grid().stable(self.q.id(),i__)),".to_string(),
            // at the instruction the result is the fragment
            "Self::mma_0_frag_d(".to_string(),
        ] {
            assert!(out.contains(&part), "{} is not in {}", part, out);
        }
        // (an accumulator that nothing else changes keeps its form)
        let (plain, errors) = expansion(&tile(
            "",
            "let mut d = acc; for i in 0..4 { d = mma_bf16(d, a, b); } s[g * 8 + 2 * t] = d[0];",
        ));
        assert!(errors.is_empty(), "{:?}", errors);
        let plain = squeezed(&plain);
        assert!(
            !plain.contains("mma_0_frag") && plain.contains("prooffnmma_0_carried("),
            "{}",
            plain
        );
    }

    /// A kernel whose loop takes a maximum across lanes by a shuffle in every round.
    fn rounds_max(requires: &str, params: &str, body: &str) -> String {
        format!(
            "kernel fn pair_max(x: &Buf<f32>, out: &Buf<f32>, rounds: u32{params})
                requires grid_dim() == 1, {requires}, rounds <= 4, 64 * rounds <= x.len(), 64 <= out.len()
            {{
                let mut m: f32 = uint_as_float(0xff80_0000);
                for r in 0..rounds {{
                    let v = x[64 * r + thread_idx()];
                    {body}
                }}
                out[thread_idx()] = m;
            }}"
        )
    }

    #[test]
    fn a_float_and_the_shuffles_of_a_loop_are_functions_of_the_round() {
        let src =
            rounds_max("block_dim() == 64", "", "let w = v.max(shfl_xor(v, 1)); m = m.max(w);");
        let a = analysed(&src);
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        let system = plan.carried.as_ref().expect("the loop carries the float");
        assert_eq!(system.locals.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(), ["m"]);
        assert_eq!(system.shuffles.iter().map(|s| (s.id, s.mask)).collect::<Vec<_>>(), [(0, 1)]);
        // the float of the next round: of this round's, of what the thread supplied and of
        // what the lane that the mask names supplied
        assert_eq!(
            text(&a, &system.locals[0].next),
            "fmax((Self::m_at(|i__: int| (l.run.grid().stable(x.id(), i__)), (v as int), (((tid as int)) as nat))), fmax((Self::shfl_0(|i__: int| (l.run.grid().stable(x.id(), i__)), (v as int), (((tid as int)) as nat))), (Self::shfl_0(|i__: int| (l.run.grid().stable(x.id(), i__)), (v as int), ((((tid as int)) as nat) / 32) * 32 + xor_lane((((tid as int)) as nat) % 32, 1u32)))))"
                .replace("(v as int)", &text(&a, &sym::Sym::Var(system.binder)))
        );
        assert_eq!(
            text(&a, &plan.stores[0].value),
            "(f32_to_bits((Self::m_at(|i__: int| (l.run.grid().stable(x.id(), i__)), (rounds as int), (((tid as int)) as nat)))) as int)"
        );
        let (out, errors) = expansion(&src);
        assert!(errors.is_empty(), "{:?}", errors);
        let out = squeezed(&out);
        for part in [
            "#[verifier::opaque]pubopenspecfnm_at(x:spec_fn(int)->u32,v__:int,tid__:nat)->f32decreasesv__-0int,0int",
            "#[verifier::opaque]pubopenspecfnshfl_0(x:spec_fn(int)->u32,v__:int,tid__:nat)->f32decreasesv__-0int,1int",
            "pubprooffnm_at_is(x:spec_fn(int)->u32,v__:int,tid__:nat)",
            "pubprooffnshfl_is(x:spec_fn(int)->u32,v__:int,tid__:nat)",
            "pubprooffnxor_in_warp(lane:nat,mask:u32)requireslane<32,mask<32,ensuresxor_lane(lane,mask)<32,",
            // what every lane supplies, by the position in the schedule of the warp
            "openspecfnoperand_inv(&self,l:Launch,warp:nat,pos:nat,lane:nat,v:u32)->bool",
            "v==f32_to_bits(Self::shfl_0(|i__:int|(l.run.grid().stable(self.x.id(),i__)),r,warp*32+lane))",
            // the loop keeps the float, and the shuffle is given what the lane shows
            "m==(Self::m_at(|i__:int|(th__@.launch.run.grid().stable(self.x.id(),i__)),(rasint),",
            "assert(shf_s__0.operand_ok(shf_s__0.lane(),shf_v__0));",
            "letshf_r__0=th__.shfl_xor(shf_v__0,1);",
            "assert(shf_s__0.operand_ok(xor_lane(shf_s__0.lane(),1),shf_r__0));",
        ] {
            assert!(out.contains(part), "{} is not in {}", part, out);
        }
    }

    /// The round of a head of attention in small: the scores, their maximum, the register
    /// rescaled to it, and weights relative to it as the A of the product.
    fn rescaled_round() -> String {
        tile(
            ", n: u32",
            "let mut d = acc;
             let mut m: f32 = 0.0;
             for i in 0..n {
                 let b2 = [kt[i * 64 + g * 8 + t], kt[i * 64 + g * 8 + t + 4]];
                 let s0 = mma_bf16([0.0; 4], a, b2);
                 let w = s0[0].max(s0[1]);
                 let p = m;
                 m = m.max(w.max(shfl_xor(w, 1)));
                 let f = (p - m).exp2();
                 d = [d[0] * f, d[1] * f, d[2], d[3]];
                 let a2 = [float_as_uint(s0[0] - m), a[1], a[2], a[3]];
                 d = mma_bf16(d, a2, b);
             }
             s[g * 8 + 2 * t] = d[0];",
        )
    }

    #[test]
    fn what_a_product_of_a_round_takes_may_be_made_of_what_the_loop_carries() {
        let src = rescaled_round();
        let a = analysed(&src);
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        let system = plan.carried.as_ref().expect("the loop carries the float and the register");
        assert_eq!(system.locals.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(), ["m"]);
        assert_eq!(system.accs, vec![1]);
        // the scores are values of the round, outside the recursion
        assert!(plan.mmas[0].in_loop.is_some() && plan.mmas[0].acc.is_none());
        // the register as the product takes it: what it holds at the head of the round by
        // the factor; and the product's A is made of the maximum of the round
        let acc = plan.mmas[1].acc.as_ref().expect("the register is a function of the round");
        assert!(acc.linked);
        let taken = acc.taken.as_ref().expect("the round changes it before the product");
        assert!(
            text(&a, &taken[0]).starts_with("fmul((Self::mma_1_acc("),
            "{}",
            text(&a, &taken[0])
        );
        assert!(text(&a, &taken[2]).starts_with("(Self::mma_1_acc("), "{}", text(&a, &taken[2]));
        // in the order of the round: the shuffle of the maximum is before the product
        assert_eq!(system.shuffles.len(), 1);
        assert!(acc.rank.0 < system.shuffles[0].rank && system.shuffles[0].rank < acc.rank.1);
        // the last value of the maximum has the name of the maximum of the next round
        let words = plan.mmas[1].words.as_ref().expect("what the lanes supply is stated");
        assert!(!text(&a, &words[0]).contains(" + 1int)"), "{}", text(&a, &words[0]));
        assert!(
            text(&a, &system.named(&words[0])).contains(" + 1int), "),
            "{}",
            text(&a, &system.named(&words[0]))
        );
        let (out, errors) = expansion(&src);
        assert!(errors.is_empty(), "{:?}", errors);
        let out = squeezed(&out);
        let (p, q) = ("q:spec_fn(int)->u32,", "kt:spec_fn(int)->u32,");
        let round = format!("({p}{q}c:spec_fn(int)->u32,v__:int,");
        for part in [
            // what the product takes: functions of the recursion, folded
            format!(
                "#[verifier::opaque]pubopenspecfnmma_1_ab{round}tid__:nat,slot__:nat)->u32decreasesv__-0int,3int"
            ),
            format!(
                "#[verifier::opaque]pubopenspecfnmma_1_held{round}tid__:nat,e__:nat)->f32decreasesv__-0int,4int"
            ),
            format!(
                "#[verifier::opaque]pubopenspecfnmma_1_row{round}warp__:nat,r__:int)->Seq<u32>decreasesv__-0int,5int"
            ),
            // (the elements of A are not in it: a proof names them)
            format!("pubopenspecfnmma_1_a{round}warp__:nat,r__:int,k__:int)->u32{{"),
            // the lemmas that say what they are, from the first round on
            format!("pubprooffnmma_1_ab_is{round}tid__:nat)ensuresv__>=0int==>Self::mma_1_ab("),
            format!("pubprooffnmma_1_held_is{round}tid__:nat)ensuresv__>=0int==>Self::mma_1_held("),
            format!("pubprooffnmma_1_row_is{round}warp__:nat,r__:int)"),
            // the C of the device's function is the register as the product takes it
            "Self::mma_1_held(q,kt,c,v__,tid__,e__))".to_string(),
        ] {
            assert!(out.contains(&part), "{} is not in {}", part, out);
        }
        // what the locals hold is said once, at the head of the round
        assert_eq!(out.matches("Self::shfl_is(").count(), 1);
    }

    #[test]
    fn what_a_loop_does_not_carry() {
        let carried = |requires: &str, params: &str, body: &str| {
            let a = analysed(&rounds_max(requires, params, body));
            let plan = a.inferred.values.as_ref().ok()?;
            let system = plan.carried.as_ref()?;
            Some((
                system.locals.iter().map(|l| l.name.clone()).collect::<Vec<_>>(),
                system.shuffles.len(),
            ))
        };
        let both = "let w = v.max(shfl_xor(v, 1)); m = m.max(w);";
        let yes = Some((vec!["m".to_string()], 1));
        assert_eq!(carried("block_dim() == 64", "", both), yes);
        // a shuffle is followed where the kernel says that the block is made of complete
        // warps: by the size of the block, or by a multiply-accumulate in the loop
        assert_eq!(carried("block_dim() % 32 == 0, block_dim() <= 64", "", both), yes);
        assert_eq!(carried("64 == block_dim()", "", both), yes);
        assert_eq!(carried("block_dim() <= 64", "", both), None);
        assert_eq!(carried("block_dim() == 48", "", both), None);
        // not: a mask that is no literal, a mask beyond the warp, a shuffle that names a lane
        // by its number
        assert_eq!(
            carried("block_dim() == 64, k < 32", ", k: u32", "m = m.max(shfl_xor(v, k));"),
            None
        );
        assert_eq!(carried("block_dim() == 64", "", "m = m.max(shfl(v, 0));"), None);
        // a float that the author states by an invariant is the author's
        let a = analysed(
            "kernel fn k(x: &Buf<f32>, out: &Buf<f32>)
                requires grid_dim() == 1, block_dim() == 64, 256 <= x.len(), 64 <= out.len()
            {
                let mut m: f32 = 0.0;
                let mut n: f32 = 0.0;
                for r in 0..4
                    invariant n == 0.0f32,
                {
                    let v = x[64 * r + thread_idx()];
                    m = m.max(shfl_xor(v, 1));
                    n = n;
                }
                out[thread_idx()] = m + n;
            }",
        );
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        let system = plan.carried.as_ref().expect("the loop carries the other float");
        assert_eq!(system.locals.iter().map(|l| l.name.as_str()).collect::<Vec<_>>(), ["m"]);
        // one loop of a kernel carries: what a second one computes is not followed
        let a = analysed(
            "kernel fn k(x: &Buf<f32>, out: &Buf<f32>)
                requires grid_dim() == 1, block_dim() == 64, 256 <= x.len(), 64 <= out.len()
            {
                let mut m: f32 = 0.0;
                for r in 0..4 { let v = x[64 * r + thread_idx()]; m = m.max(shfl_xor(v, 1)); }
                for r in 0..4 { let v = x[64 * r + thread_idx()]; m = m.max(shfl_xor(v, 2)); }
                out[thread_idx()] = m;
            }",
        );
        assert!(a.inferred.values.is_err());
        // a register is carried when a product of the round accumulates into it
        let registers = |rest: &str| {
            let a = analysed(&tile("", rest));
            let plan = a.inferred.values.as_ref().ok()?;
            Some(plan.carried.as_ref().map(|c| c.accs.len()).unwrap_or(0))
        };
        let store = "s[g * 8 + 2 * t] = d[0];";
        let looped = |body: &str| {
            registers(&format!("let mut d = acc; for i in 0..4 {{ {} }} {}", body, store))
        };
        assert_eq!(looped("d = mma_bf16(d, a, b); d[0] = d[0] * 0.5;"), Some(1));
        assert_eq!(looped("d = mma_bf16(d, a, b); if t < 2 { d[0] = d[0] * 0.5; }"), Some(1));
        assert_eq!(looped("d[0] = d[0] * 0.5; d = mma_bf16(d, a, b);"), Some(1));
        // not: the product is given to a local of the round first
        assert_ne!(
            looped("let x = mma_bf16(d, a, b); d = [x[0] * 0.5, x[1], x[2], x[3]];"),
            Some(1)
        );
    }

    #[test]
    fn a_word_from_a_cell_that_another_thread_stored_is_what_that_thread_stored() {
        let staged = |stage: &str, load: &str| {
            format!(
                "kernel fn staged(q: &Buf, kt: &Buf, c: &Buf<f32>, s: &Buf<f32>) {{
                    let sq = shared_buf(32);
                    {stage}
                    sync_threads();
                    let g = thread_idx() / 4;
                    let t = thread_idx() % 4;
                    let a = [{load}, q[(g + 8) * 8 + t], q[g * 8 + t + 4], q[(g + 8) * 8 + t + 4]];
                    let b = [kt[g * 8 + t], kt[g * 8 + t + 4]];
                    let acc = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
                    let d = mma_bf16(acc, a, b);
                    s[g * 8 + 2 * t] = d[0];
                }}"
            )
        };
        // thread `31 - L` stores what lane `L` loads after the barrier
        let src = staged("sq[thread_idx()] = q[thread_idx() + 5];", "sq[31 - thread_idx()]");
        let a = analysed(&src);
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        let m = &plan.mmas[0];
        let words = m.words.as_ref().expect("what the lanes supply is stated");
        // the word is what that thread loaded from `q`
        assert_eq!(
            text(&a, &words[0]),
            "(l.run.grid().stable(q.id(), (36int - (tid as int))) as int)"
        );
        assert_eq!(m.origins.len(), 1);
        let o = &m.origins[0];
        assert_eq!((o.buf.as_str(), &o.bp), ("sq", &crate::sym::Sym::Int(0)));
        assert_eq!(text(&a, &o.thread), "(31int - (tid as int))");
        // the body shows it: the phase of the store is over, the thread executes the store
        // and is alone with the cell
        let (text, errors) = expansion(&src);
        assert!(errors.is_empty(), "{:?}", errors);
        let text = squeezed(&text);
        let site = o.sites[0];
        for part in [
            "th__.left_phase(Ghost((0int)asnat),Ghost(self.sq.id()),Ghost((31int-(th__@.tidasint))));"
                .to_string(),
            format!("self.wr_{site}(mma_l__"),
            format!("self.held_{site}(mma_l__"),
        ] {
            assert!(text.contains(&part), "{} is not in {}", part, text);
        }
        // not followed back: two stores to the array in that phase, a store in a loop, a
        // store at an index that is not `e + thread_idx()`, a store two phases back
        let stated = |stage: &str, load: &str| {
            let a = analysed(&staged(stage, load));
            a.inferred.values.as_ref().ok().map(|p| p.mmas[0].words.is_some())
        };
        let load = "sq[31 - thread_idx()]";
        assert_eq!(stated("sq[thread_idx()] = q[thread_idx() + 5];", load), Some(true));
        for stage in [
            "if thread_idx() < 16 { sq[thread_idx()] = 1; } else { sq[thread_idx()] = 2; }",
            "for i in 0..1 { sq[thread_idx() + i] = 1; }",
            "sq[thread_idx() / 2] = 1;",
            "sq[thread_idx()] = 1; sync_threads();",
        ] {
            assert_ne!(stated(stage, load), Some(true), "{}", stage);
        }
    }

    #[test]
    fn a_word_from_a_cell_that_a_copy_staged_is_what_the_copy_carried() {
        // A tile of sixteen rows of eight cells in shared memory: `fetch` stages it with
        // copies, and after the barrier the lanes load their registers of A from it.
        let tile = |fetch: &str, first: &str| {
            format!(
                "kernel fn tile(q: &Buf, kt: &Buf, c: &Buf<f32>, s: &Buf<f32>, rows: u32) {{
                    let sq = shared_buf(128);
                    {fetch}
                    cp_async_commit();
                    cp_async_wait(0);
                    sync_threads();
                    let g = thread_idx() / 4;
                    let t = thread_idx() % 4;
                    let a = [{first}, sq[(g + 8) * 8 + t], sq[g * 8 + t + 4], sq[(g + 8) * 8 + t + 4]];
                    let b = [kt[g * 8 + t], kt[g * 8 + t + 4]];
                    let acc = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
                    let d = mma_bf16(acc, a, b);
                    s[g * 8 + 2 * t] = d[0];
                }}"
            )
        };
        // one copy of 16 bytes for each thread, half a row, zeros beyond the rows of `q`
        let one = "cp_async16_zfill(&sq[4 * thread_idx()], &q[4 * thread_idx()], thread_idx() / 2 < rows);";
        let src = tile(one, "sq[g * 8 + t]");
        let a = analysed(&src);
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        let m = &plan.mmas[0];
        let words = m.words.as_ref().expect("what the lanes supply is stated");
        assert_eq!(m.origins.len(), 4);
        // The second register is of row `g + 8`: of thread `2 * (g + 8)`, and which of the
        // four cells of its copy depends on the lane.
        let o = &m.origins[1];
        assert_eq!((o.buf.as_str(), &o.bp, o.sites.len()), ("sq", &crate::sym::Sym::Int(0), 4));
        assert_eq!(text(&a, &o.thread), "((2int * ((tid as int) / 4int)) + 16int)");
        assert_eq!(text(&a, &o.which), "((tid as int) % 4int)");
        assert!(o.vars.is_empty() && o.value.is_some());
        // (zeros where the copy does not take its source: not a tile with a lemma about
        // any cell, and the word has the lemma of its load)
        assert!(o.tile.is_none());
        // the word is a cell of `q`, or zero
        let word = text(&a, &words[1]);
        assert!(
            word.contains("l.run.grid().stable(q.id(), ") && word.ends_with("else { 0int })"),
            "{}",
            word
        );
        // the body asks the kernel's lemma for each cell, and has five times the usual limit
        let (text_, errors) = expansion(&src);
        assert!(errors.is_empty(), "{:?}", errors);
        let text_ = squeezed(&text_);
        for part in [
            "pubprooffnmma_0_from_1(&self,l:Launch,tid:nat)",
            "self.mma_0_from_1(mma_l__",
            "self.held_0(l,(((2int*((tidasint)/4int))+16int))asnat,(0int)asnat,",
            "#[verifier::rlimit(50)]",
        ] {
            assert!(text_.contains(part), "{} is not in {}", part, text_);
        }
        // The same tile fetched whole, by copies that take all of their source: the copies
        // lie side by side and so do their sources, and the kernel has one lemma about any
        // cell of the tile, without an iteration, which the instruction uses at the cell of
        // each register.
        let whole =
            tile("cp_async16(&sq[4 * thread_idx()], &q[4 * thread_idx()]);", "sq[g * 8 + t]");
        let a = analysed(&whole);
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        let o = &plan.mmas[0].origins[1];
        let lemma = crate::mma::tile_name(o);
        assert!(o.tile.is_some() && o.vars.is_empty());
        let (text_, errors) = expansion(&whole);
        assert!(errors.is_empty(), "{:?}", errors);
        let text_ = squeezed(&text_);
        for part in [
            format!("pubprooffn{lemma}(&self,l:Launch,i:int)requiresl.wf(),self.pre(l),"),
            "==(l.run.grid().stable(self.q.id(),i)asint),{lettid:nat=(i/4int)asnat;ifi%4int==0{"
                .to_string(),
            format!(
                "(((8int*((th__@.tidasint)/4int))+((th__@.tidasint)%4int))+4int));self.{lemma}(mma_l__"
            ),
            ",(((8int*((th__@.tidasint)/4int))+((th__@.tidasint)%4int))+68int));".to_string(),
        ] {
            assert!(text_.contains(&part), "{} is not in {}", part, text_);
        }
        assert!(!text_.contains("pubprooffnmma_0_from_"));
        // a row fetched by its thread in a loop of two copies: the second half of row
        // `g + 8` is of thread `g + 8` in iteration 1
        let looped = "if thread_idx() < 16 { for k in 0..2 { cp_async16_zfill(&sq[8 * thread_idx() + 4 * k], &q[8 * thread_idx() + 4 * k], thread_idx() < rows); } }";
        let a = analysed(&tile(looped, "sq[g * 8 + t]"));
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        let o = &plan.mmas[0].origins[3];
        assert_eq!(text(&a, &o.thread), "(((tid as int) / 4int) + 8int)");
        assert_eq!(o.vars, vec![crate::sym::Sym::Int(1)]);
        // Not stated: a register from a cell that is not a lane's place in a copy, and a
        // tile of single cells that the lanes of a group do not all find.
        let stated = |fetch: &str, first: &str| {
            let a = analysed(&tile(fetch, first));
            a.inferred.values.as_ref().ok().map(|p| p.mmas[0].words.is_some())
        };
        assert_eq!(stated(one, "sq[g * 8 + t]"), Some(true));
        assert_ne!(stated(one, "sq[g * 8 + 2 * t]"), Some(true));
        assert_ne!(
            stated("cp_async(&sq[8 * thread_idx()], &q[thread_idx()]);", "sq[g * 8 + t]"),
            Some(true)
        );
        // The product in a loop over the two halves of a tile of 32 columns. The cell of a
        // register is another in every iteration: the lemma is about one iteration, and the
        // loop keeps what the stores of the thread are (the barrier before it emptied them).
        let halves = "kernel fn tile(q: &Buf, kt: &Buf, s: &Buf<f32>, rows: u32) {
            let sq = shared_buf(256);
            let inside = thread_idx() / 2 < rows;
            cp_async16_zfill(&sq[8 * thread_idx()], &q[if inside { 8 * thread_idx() } else { 0 }], inside);
            cp_async16_zfill(&sq[8 * thread_idx() + 4], &q[if inside { 8 * thread_idx() + 4 } else { 0 }], inside);
            cp_async_commit();
            cp_async_wait(0);
            sync_threads();
            let g = thread_idx() / 4;
            let t = thread_idx() % 4;
            let mut d = [0.0; 4];
            for i in 0..2 {
                let a = [sq[g * 16 + i * 8 + t], sq[(g + 8) * 16 + i * 8 + t], sq[g * 16 + i * 8 + t + 4], sq[(g + 8) * 16 + i * 8 + t + 4]];
                let b = [kt[i * 64 + g * 8 + t], kt[i * 64 + g * 8 + t + 4]];
                d = mma_bf16(d, a, b);
            }
            s[g * 8 + 2 * t] = d[0];
        }";
        let a = analysed(halves);
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        let m = &plan.mmas[0];
        assert!(m.acc.is_some() && m.words.is_some());
        // the second half of row `g + 8` in iteration `i` is of thread `2 * (g + 8) + i`
        let o = &m.origins[3];
        assert_eq!(
            text(&a, &o.thread),
            "(((i_0 as int) + (2int * ((tid as int) / 4int))) + 16int)"
        );
        assert_eq!(text(&a, &o.which), "((tid as int) % 4int)");
        let (text_, errors) = expansion(halves);
        assert!(errors.is_empty(), "{:?}", errors);
        let text_ = squeezed(&text_);
        for part in [
            "pubprooffnmma_0_from_3(&self,l:Launch,tid:nat,i_0:int)requiresl.wf(),self.pre(l),tid<l.bdim,0int<=i_0,i_0<2int,",
            ",(iasint));assertforall|s__:nat|",
            ",th__.stores()==st__",
        ] {
            assert!(text_.contains(part), "{} is not in {}", part, text_);
        }
        // The same product on a tile that a loop of copies fetched: the second half of row
        // `g + 8` in step `i` is of thread `2 * (g + 8) + i` in its iteration 1.
        let two = "cp_async16_zfill(&sq[8 * thread_idx()], &q[if inside { 8 * thread_idx() } else { 0 }], inside);
            cp_async16_zfill(&sq[8 * thread_idx() + 4], &q[if inside { 8 * thread_idx() + 4 } else { 0 }], inside);";
        assert_eq!(halves.matches(two).count(), 1);
        let fetched = halves.replace(
            two,
            "for h in 0..2 { cp_async16_zfill(&sq[8 * thread_idx() + 4 * h], &q[if inside { 8 * thread_idx() + 4 * h } else { 0 }], inside); }",
        );
        let a = analysed(&fetched);
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        let o = &plan.mmas[0].origins[3];
        assert_eq!(
            text(&a, &o.thread),
            "(((i_1 as int) + (2int * ((tid as int) / 4int))) + 16int)"
        );
        assert_eq!(o.vars, vec![crate::sym::Sym::Int(1)]);
        // That is stated because the body is cut at the barrier between the fetch and the
        // product (`the_body_is_cut_at_a_barrier_where_no_copy_is_in_flight`). Where it
        // cannot be cut, the two are not stated together: the proof has too little to
        // spare. The kernel is then checked, and its values are not followed.
        assert_eq!(a.inferred.cuts.iter().filter(|c| c.barrier).count(), 1);
        let uncut = fetched
            .replace(
                "let sq = shared_buf(256);",
                "let sq = shared_buf(256); let mut z = thread_idx();",
            )
            .replace("s[g * 8 + 2 * t] = d[0];", "s[g * 8 + 2 * t] = d[0]; z = 0;");
        let a = analysed(&uncut);
        assert!(a.inferred.cuts.is_empty());
        assert!(!a.inferred.values.as_ref().is_ok_and(|p| p.mmas[0].words.is_some()));
    }

    #[test]
    fn a_word_from_a_tile_that_the_round_staged_is_what_the_copy_of_the_round_carried() {
        // Every round stages its tile with copies of 16 bytes, waits for them and
        // multiplies: `fetch` is the copy of round `r`.
        let rounds = |fetch: &str| {
            format!(
                "kernel fn attend(q: &Buf, k: &Buf, c: &Buf<f32>, s: &Buf<f32>, tiles: u32) {{
                    let sq = shared_buf(128);
                    let g = thread_idx() / 4;
                    let t = thread_idx() % 4;
                    let b = [k[g * 8 + t], k[g * 8 + t + 4]];
                    let mut acc = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
                    for r in 0..tiles {{
                        {fetch}
                        cp_async_commit();
                        cp_async_wait(0);
                        sync_threads();
                        let a = [sq[g * 8 + t], sq[(g + 8) * 8 + t], sq[g * 8 + t + 4], sq[(g + 8) * 8 + t + 4]];
                        acc = mma_bf16(acc, a, b);
                        sync_threads();
                    }}
                    s[g * 8 + 2 * t] = acc[0];
                }}"
            )
        };
        let src = rounds("cp_async16(&sq[4 * thread_idx()], &q[128 * r + 4 * thread_idx()]);");
        let a = analysed(&src);
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        let m = &plan.mmas[0];
        assert!(m.words.is_some());
        assert_eq!(m.origins.len(), 4);
        // The second register is of row `g + 8`: of the copy of thread `2 * (g + 8)` in
        // the same round, which is the store of the phase before the instruction.
        let o = &m.origins[1];
        assert_eq!((o.buf.as_str(), o.bp.as_int(), o.sites.len()), ("sq", None, 4));
        assert_eq!(text(&a, &o.bp), "(2int * (r as int))");
        assert_eq!(o.vars.iter().map(|v| text(&a, v)).collect::<Vec<_>>(), ["(r as int)"]);
        assert_eq!(text(&a, &o.thread), "((2int * ((tid as int) / 4int)) + 16int)");
        assert_eq!(text(&a, &o.which), "((tid as int) % 4int)");
        assert!(o.value.is_some());
        // The copies of the threads lie side by side, and so do their sources: a tile, of
        // which cell `i` is a copy of cell `128 * r + i` of `q`. The four origins are cells
        // of the one tile.
        let tile = o.tile.as_ref().expect("the copies stage a tile");
        assert_eq!((tile.first.as_int(), tile.cells, tile.src.as_str()), (Some(0), 4, "q"));
        assert_eq!(text(&a, &tile.src_first), "(128int * (r as int))");
        assert!(m.origins.iter().all(|x| x.tile.as_ref() == Some(tile)));
        let lemma = crate::mma::tile_name(o);
        // The round is verified in stretches: the issue, up to the first barrier, and the
        // loads with the product.
        let stretches = &a.inferred.protocol.stretches;
        assert_eq!(stretches.len(), 3);
        assert_eq!(stretches[2].returns.as_deref(), Some("[f32; 4]"));
        assert!(a.inferred.protocol.undisturbed.contains("sq"));
        let (text_, errors) = expansion(&src);
        assert!(errors.is_empty(), "{:?}", errors);
        let text_ = squeezed(&text_);
        let cell = "(((8int*((th__@.tidasint)/4int))+((th__@.tidasint)%4int))+64int)";
        for part in [
            // the kernel's lemma about any cell of the tile, for every round
            format!("pubprooffn{lemma}(&self,l:Launch,i:int,r:int)requiresl.wf(),self.pre(l),0int<=r,r<(self.tilesasint),"),
            "i<(4int*(l.bdimasint)),step(*self,l,0,((2int*(rasint)))asnat,self.sq.id(),i),ensures(l.run.at(self.sq.id(),i,0,(((2int*(rasint)))+1)asnat)asint)==(l.run.grid().stable(self.q.id(),((128int*(rasint))+i))asint),{lettid:nat=(i/4int)asnat;ifi%4int==0{".to_string(),
            // no other thread stores to a cell that a thread loads
            "pubprooffnundisturbed__sq(&self,st:State<Self>,i:int)".to_string(),
            // both asked at the load, where the word is stated, at the cell of the load
            format!("self.undisturbed__sq(th__@,{cell});self.{lemma}(th__@.launch,{cell},(rasint));"),
            // a copy in flight at a cut carries what the kernel says
            ".value==self.val_".to_string(),
            "acc=self.stretch_2(th__,e__,r,acc,b,g,t);".to_string(),
        ] {
            assert!(text_.contains(&part), "{} is not in {}", part, text_);
        }
        // one lemma for the tile, and none for a load
        assert_eq!(text_.matches("pubprooffntile_").count(), 1);
        assert!(!text_.contains("pubprooffnmma_0_from_"));
        // Not a tile: copies that leave cells between them, copies whose sources do not
        // lie as they do, and copies under a condition. The words are stated all the
        // same, each with the lemma of its load.
        for fetch in [
            "cp_async16(&sq[8 * thread_idx()], &q[128 * r + 8 * thread_idx()]); cp_async16(&sq[8 * thread_idx() + 4], &q[128 * r + 8 * thread_idx() + 4]);",
            "cp_async16(&sq[4 * thread_idx()], &q[128 * r + 8 * thread_idx()]);",
        ] {
            let a = analysed(&rounds(fetch));
            let plan = a.inferred.values.as_ref().expect("the values are followed");
            let m = &plan.mmas[0];
            assert!(m.words.is_some(), "{}", fetch);
            assert!(m.origins.iter().all(|x| x.tile.is_none()), "{}", fetch);
            let (text_, errors) = expansion(&rounds(fetch));
            assert!(errors.is_empty(), "{:?}", errors);
            let text_ = squeezed(&text_);
            assert!(
                text_.contains("pubprooffnmma_0_from_1(&self,l:Launch,tid:nat,r:int)"),
                "{}",
                fetch
            );
            assert!(!text_.contains("pubprooffntile_"), "{}", fetch);
        }
        // Not cut, and not stated, when the round has no copy of its own to wait for: the
        // tile of the first round is fetched before the loop.
        let b = analysed(&rounds("").replace(
            "for r in 0..tiles {",
            "cp_async16(&sq[4 * thread_idx()], &q[4 * thread_idx()]); for r in 0..tiles {",
        ));
        assert!(b.inferred.values.is_err());
    }

    #[test]
    fn a_word_from_a_tile_fetched_one_round_ahead_is_what_the_copy_of_the_round_before_carried() {
        // The tile of round `r + 1` is fetched while the warp multiplies the tile of round
        // `r`: `before` is the copy before the loop, `ahead` the copy at the end of a round.
        let rounds = |before: &str, ahead: &str| {
            format!(
                "kernel fn attend(q: &Buf, k: &Buf, c: &Buf<f32>, s: &Buf<f32>, tiles: u32)
                    requires tiles >= 1,
                {{
                    let sq = shared_buf(128);
                    let g = thread_idx() / 4;
                    let t = thread_idx() % 4;
                    let b = [k[g * 8 + t], k[g * 8 + t + 4]];
                    let mut acc = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
                    {before}
                    cp_async_commit();
                    for r in 0..tiles {{
                        cp_async_wait(0);
                        sync_threads();
                        let a = [sq[g * 8 + t], sq[(g + 8) * 8 + t], sq[g * 8 + t + 4], sq[(g + 8) * 8 + t + 4]];
                        acc = mma_bf16(acc, a, b);
                        sync_threads();
                        {ahead}
                        cp_async_commit();
                    }}
                    cp_async_wait(0);
                    s[g * 8 + 2 * t] = acc[0];
                }}"
            )
        };
        let before = "cp_async16(&sq[4 * thread_idx()], &q[4 * thread_idx()]);";
        let ahead = "cp_async16(&sq[4 * thread_idx()], &q[128 * (r + 1) + 4 * thread_idx()]);";
        let src = rounds(before, ahead);
        let a = analysed(&src);
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        let m = &plan.mmas[0];
        assert!(m.words.is_some());
        assert_eq!(m.origins.len(), 4);
        // The second register is of row `g + 8`: of the copy that thread `2 * (g + 8)`
        // issued in the round before, and in the first round of its copy before the loop.
        let o = &m.origins[1];
        assert_eq!(text(&a, &o.bp), "(2int * (r as int))");
        assert_eq!(text(&a, &o.thread), "((2int * ((tid as int) / 4int)) + 16int)");
        assert_eq!(o.vars.iter().map(|v| text(&a, v)).collect::<Vec<_>>(), ["((r as int) - 1int)"]);
        let first = o.first.as_ref().expect("the copy of the first round");
        assert_eq!((first.sites.len(), first.vars.len()), (4, 0));
        assert!(first.sites[0] < o.sites[0]);
        let binder = o.round.expect("the round of the load");
        assert_eq!(a.inferred.protocol.binders[binder].name, "r");
        // What it carried is the tile of the round of the load, as the copy of a round
        // that stages its own tile carries it.
        let tile = o.tile.as_ref().expect("the copies stage a tile");
        assert_eq!((tile.first.as_int(), tile.cells, tile.src.as_str()), (Some(0), 4, "q"));
        assert_eq!(text(&a, &tile.src_first), "(128int * (r as int))");
        let lemma = crate::mma::tile_name(o);
        let (text_, errors) = expansion(&src);
        assert!(errors.is_empty(), "{:?}", errors);
        let text_ = squeezed(&text_);
        let (pre, own) = (first.sites[0], o.sites[0]);
        for part in [
            format!("pubprooffn{lemma}(&self,l:Launch,i:int,r:int)requiresl.wf(),self.pre(l),0int<=r,r<(self.tilesasint),"),
            "ensures(l.run.at(self.sq.id(),i,0,(((2int*(rasint)))+1)asnat)asint)==(l.run.grid().stable(self.q.id(),((128int*(rasint))+i))asint)".to_string(),
            // the first round by the copy before the loop, the others by the copy of the
            // round before
            format!("ifr==0int{{#[verifier::custom_err("),
            format!("assert(self.wr_{pre}_at(l,tid));"),
            format!("self.held_{pre}(l,tid,((2int*(rasint)))asnat,i);}}else{{"),
            format!("assert(self.wr_{own}_at(l,tid,((rasint)-1int)));"),
            format!("self.held_{own}(l,tid,((2int*(rasint)))asnat,i,((rasint)-1int));"),
            "in the iteration before, or in the first iteration the copy at line".replace(' ', ""),
        ] {
            assert!(text_.contains(&part), "{} is not in {}", part, text_);
        }
        assert_eq!(text_.matches("pubprooffntile_").count(), 1);
        // A copy that takes its source only while there is a tile after this one: every
        // tile that a round loads was taken, by the bounds of the loop. Not a tile (zeros
        // elsewhere), and the word is stated with the lemma of its load.
        let filled = "cp_async16_zfill(&sq[4 * thread_idx()], &q[128 * (r + 1) + 4 * thread_idx()], r + 1 < tiles);";
        let src = rounds(before, filled);
        let a = analysed(&src);
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        let m = &plan.mmas[0];
        assert!(m.words.is_some());
        assert!(m.origins.iter().all(|x| x.first.is_some() && x.tile.is_none()));
        let value = m.origins[1].value.as_ref().expect("what the copy carried");
        assert!(!value.mentions(&|x| matches!(x, sym::Sym::Ite(..))), "{}", text(&a, value));
        let (text_, errors) = expansion(&src);
        assert!(errors.is_empty(), "{:?}", errors);
        let text_ = squeezed(&text_);
        assert!(text_.contains("pubprooffnmma_0_from_1(&self,l:Launch,tid:nat,r:int)"));
        assert!(text_.contains("ifr==0int{"));
        assert!(!text_.contains("pubprooffntile_"));
        // Not followed: a copy before the loop that carries another tile than the copy of
        // a round before the first would, a copy of a round that carries the tile after
        // the next, one that may not have taken the tile of the round that loads it, and
        // a tile that a round refills before it is loaded.
        for (before, ahead) in [
            ("cp_async16(&sq[4 * thread_idx()], &q[128 + 4 * thread_idx()]);", ahead),
            (before, "cp_async16(&sq[4 * thread_idx()], &q[128 * (r + 2) + 4 * thread_idx()]);"),
            (
                before,
                "cp_async16_zfill(&sq[4 * thread_idx()], &q[128 * (r + 1) + 4 * thread_idx()], r + 2 < tiles);",
            ),
            ("cp_async16(&sq[4 * (31 - thread_idx())], &q[4 * thread_idx()]);", ahead),
        ] {
            let a = analysed(&rounds(before, ahead));
            let stated = a.inferred.values.as_ref().is_ok_and(|p| p.mmas[0].words.is_some());
            assert!(!stated, "{} {}", before, ahead);
        }
    }

    #[test]
    fn a_stretch_that_does_nothing_to_the_copies_says_that_they_are_the_same() {
        // The case of the suite with two tiles fetched one round ahead: while the warp
        // multiplies the keys the copies of the values are in flight, and the other way.
        let file = include_str!("../../../gpu/tests/kernels/tensor/tile_ahead.rs");
        let start = file.find("kernel fn attend").expect("the kernel of the case");
        let end = start + file[start..].find("\n}\n").expect("its end") + 3;
        let a = analysed(&file[start..end]);
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        assert!(plan.mmas.iter().all(|m| m.words.is_some() && m.origins.len() == 4));
        // (the copies of the values take their source while a tile follows: every tile
        // that a round multiplies was taken, and a word is no choice between it and zero)
        assert!(plan.mmas.iter().flat_map(|m| &m.origins).all(|o| {
            o.first.is_some()
                && o.value
                    .as_ref()
                    .is_some_and(|v| !v.mentions(&|x| matches!(x, sym::Sym::Ite(..))))
        }));
        let stretches = &a.inferred.protocol.stretches;
        assert_eq!(stretches.len(), 7);
        let same = "final(th__).flights() == old(th__).flights()".to_string();
        let carried = |texts: &[String]| texts.iter().any(|t| t.contains(".value == self.val_"));
        let in_flight =
            |texts: &[String]| texts.iter().any(|t| t.contains(".flights().contains_key("));
        // The wait and the barrier at the head of a round: what is in flight changes, and
        // the stretch says what is in flight at its end, with what each copy carries.
        assert!(carried(&stretches[0].requires) && carried(&stretches[0].ensures));
        assert!(!stretches[0].ensures.contains(&same));
        // The loads, the product and the barrier after it, of the keys and of the values:
        // the stretch is told which copies are in flight (it may not load from a cell of
        // one) and not what they carry, and says of them that they are the same.
        for k in [1, 4] {
            let s = &stretches[k];
            assert_eq!(s.returns.as_deref(), Some("[f32; 4]"));
            assert!(in_flight(&s.requires) && !carried(&s.requires), "{:?}", s.requires);
            assert!(s.ensures.contains(&same) && !in_flight(&s.ensures), "{:?}", s.ensures);
            // and its barrier does not say again what is in flight
            let body = squeezed(&s.body.to_string());
            let after = body.rsplit("th__.sync_threads()").next().unwrap();
            assert!(
                body.contains("th__.sync_threads()") && !after.contains("contains_key"),
                "{}",
                after
            );
            assert!(after.contains("assert(th__.flights()==fl__"), "{}", after);
        }
        let text = expand_analysed(&a).unwrap();
        let text = squeezed(&quote::quote!(#(#text)*).to_string());
        // After each call the iteration says that the thread and the launch are those of
        // the entry: what the stretch before said of the copies names them.
        let call = "acc=self.stretch_1(th__,e__,r,acc,b,g,t);proof{assert(th__@.launch==e__@.launch);assert(th__@.tid==e__@.tid);}";
        assert!(text.contains(call), "{}", text);
        assert_eq!(text.matches("assert(th__@.launch==e__@.launch);").count(), 7);
        // The launch shows the four cells of a result that a thread stores to in one step:
        // what the model says of the block is taken once for them.
        for cell in ["s_cell", "o_cell"] {
            let proof = format!(
                "assertforall|b__:nat,t__:nat|#[trigger]Self::{cell}(b__,t__)&&b__<grid_dim&&t__<block_dimimplies"
            );
            assert_eq!(text.matches(&proof).count(), 1, "{}", cell);
            let clause = format!("forall|b__:nat,t__:nat|#![triggerSelf::{cell}(b__,t__)]");
            assert_eq!(text.matches(&clause).count(), 4, "{}", cell);
        }
        assert_eq!(text.matches("assert(block_ran(k__,l__,mem0__,*dev));").count(), 8);
    }

    #[test]
    fn a_cell_of_a_copy_of_16_bytes_that_depends_on_the_thread_has_its_copy_named() {
        // A lane sums its fragment of the tile of every round: lane `4 * g + t` loads cell
        // `t` of the copies of threads `2 * g` and `2 * g + 16`. `before` is issued before
        // the loop, `first` at the start of a round and `last` at its end.
        let sum = |before: &str, first: &str, last: &str| {
            format!(
                "kernel fn attend(q: &Buf, out: &Buf, tiles: u32) {{
                    let sq = shared_buf(128);
                    let g = thread_idx() / 4;
                    let t = thread_idx() % 4;
                    let mut acc: u32 = 0;
                    {before}
                    for r in 0..tiles
                        invariant acc == part(|i: int| old(q)[i], (thread_idx() / 4) as int, (thread_idx() % 4) as int, r as nat),
                    {{
                        {first}
                        cp_async_wait(0);
                        sync_threads();
                        let a0 = sq[g * 8 + t];
                        let a1 = sq[(g + 8) * 8 + t];
                        acc = acc.wrapping_add(a0).wrapping_add(a1);
                        sync_threads();
                        {last}
                    }}
                    cp_async_wait(0);
                    out[thread_idx()] = acc;
                }}"
            )
        };
        let copy = |tile: &str| {
            format!(
                "cp_async16(&sq[4 * thread_idx()], &q[128 * {tile} + 4 * thread_idx()]); cp_async_commit();"
            )
        };
        // The tile of a round is fetched in the round: what a load finds is one value,
        // whichever of the four cells of the copy it is, by a lemma of the kernel.
        let src = sum("", &copy("r"), "");
        let a = analysed(&src);
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        assert_eq!(plan.staged.len(), 2);
        let o = &plan.staged[1].origin;
        assert_eq!(text(&a, &o.thread), "((2int * ((tid as int) / 4int)) + 16int)");
        assert_eq!(text(&a, &o.which), "((tid as int) % 4int)");
        assert_eq!(a.inferred.protocol.stretches.len(), 3);
        // the copies stage a tile: both loads use the kernel's lemma about any cell of it
        let lemma = crate::mma::tile_name(o);
        assert!(o.tile.is_some() && plan.staged[0].origin.tile == o.tile);
        let (text_, errors) = expansion(&src);
        assert!(errors.is_empty(), "{:?}", errors);
        let text_ = squeezed(&text_);
        let cell = "(((8int*((th__@.tidasint)/4int))+((th__@.tidasint)%4int))+64int)";
        for part in [
            format!("pubprooffn{lemma}(&self,l:Launch,i:int,r:int)"),
            format!("self.undisturbed__sq(th__@,{cell});self.{lemma}(th__@.launch,{cell},(rasint));"),
            // the stretch of the loads says what the cell held
            "(final(th__)@.launch.run.at(self.sq.id(),(((8int*((final(th__)@.tidasint)/4int))+((final(th__)@.tidasint)%4int))+64int),0,(((2int*(rasint)))+1)asnat)asint)==".to_string(),
        ] {
            assert!(text_.contains(&part), "{} is not in {}", part, text_);
        }
        assert_eq!(text_.matches("pubprooffntile_").count(), 1);
        assert!(!text_.contains("pubprooffnstaged_"));
        // Copies that leave cells between them stage no tile: a load has its own lemma.
        let apart = sum(
            "",
            "cp_async16(&sq[8 * thread_idx()], &q[128 * r + 8 * thread_idx()]); cp_async16(&sq[8 * thread_idx() + 4], &q[128 * r + 8 * thread_idx() + 4]); cp_async_commit();",
            "",
        );
        let (text_, errors) = expansion(&apart);
        assert!(errors.is_empty(), "{:?}", errors);
        let text_ = squeezed(&text_);
        assert!(text_.contains("pubprooffnstaged_1(&self,l:Launch,tid:nat,r:int)"), "{}", text_);
        assert!(!text_.contains("pubprooffntile_"));
        // A load under a condition has no lemma: it is stated by cases, and what the stretch
        // says of it is under the condition.
        let some = src.replace(
            "let a1 = sq[(g + 8) * 8 + t];",
            "let mut a1: u32 = 0; if thread_idx() < 16 { a1 = sq[(g + 8) * 8 + t]; }",
        );
        assert_ne!(some, src);
        let a = analysed(&some);
        assert_eq!(a.inferred.values.as_ref().expect("the values are followed").staged.len(), 1);
        let (text_, errors) = expansion(&some);
        assert!(errors.is_empty(), "{:?}", errors);
        let part = "((((final(th__)@.tidasint)<16int))==>({letl__=final(th__)@.launch;";
        assert!(squeezed(&text_).contains(part), "{} is not in {}", part, squeezed(&text_));
        // The tile is fetched one round ahead: the copy of the round before, or the one
        // before the loop. The two carry one tile for the round that loads it, and the
        // kernel's lemma about any cell of it has them as cases.
        let src = sum(&copy("0"), "", &copy("(r + 1)"));
        let a = analysed(&src);
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        assert_eq!(plan.staged.len(), 2);
        let o = &plan.staged[1].origin;
        assert!(o.first.is_some() && o.tile.is_some() && plan.staged[0].origin.tile == o.tile);
        assert_eq!(o.vars.iter().map(|v| text(&a, v)).collect::<Vec<_>>(), ["((r as int) - 1int)"]);
        let lemma = crate::mma::tile_name(o);
        let (text_, errors) = expansion(&src);
        assert!(errors.is_empty(), "{:?}", errors);
        let text_ = squeezed(&text_);
        for part in [
            format!("pubprooffn{lemma}(&self,l:Launch,i:int,r:int)"),
            "ifr==0int{".to_string(),
            format!(
                "self.undisturbed__sq(th__@,{cell});self.{lemma}(th__@.launch,{cell},(rasint));"
            ),
        ] {
            assert!(text_.contains(&part), "{} is not in {}", part, text_);
        }
        assert_eq!(text_.matches("pubprooffntile_").count(), 1);
        // A copy before the loop that carries another tile: by cases at the load, as
        // before; every cell of a copy is a case.
        let src = sum(&copy("1"), "", &copy("(r + 1)"));
        let a = analysed(&src);
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        assert!(plan.staged.is_empty());
        let (text_, errors) = expansion(&src);
        assert!(errors.is_empty(), "{:?}", errors);
        let text_ = squeezed(&text_);
        for part in [
            // at the second load: the copy of thread `2 * g + 16` in the round before
            "(((2int*((t__asint)/4int))+16int))asnat,((rasint)-1int))&&((8int*((t__asint)/4int))+67int)==i__",
        ] {
            assert!(text_.contains(part), "{} is not in {}", part, text_);
        }
    }

    #[test]
    fn the_body_is_cut_at_a_barrier_where_no_copy_is_in_flight() {
        // `before`: declarations at the head of the body; `fetch`: up to the first barrier;
        // `after`: what follows it.
        let kernel = |before: &str, fetch: &str, after: &str| {
            format!(
                "kernel fn k(x: &Buf, out: &Buf, n: u32) {{
                    let s = shared_buf(64);
                    {before}
                    {fetch}
                    sync_threads();
                    {after}
                }}"
            )
        };
        let fetch =
            "cp_async(&s[thread_idx()], &x[thread_idx()]); cp_async_commit(); cp_async_wait(0);";
        let cuts = |src: &str| analysed(src).inferred.cuts.iter().map(|c| c.at).collect::<Vec<_>>();
        // What comes before the barrier is a function of its own. It requires what the body
        // requires and ensures where the thread is, that it has no store of its own in the
        // new block phase and no copy in flight; the body begins with a call of it.
        let src = kernel("", fetch, "out[thread_idx()] = s[(thread_idx() + 1) % block_dim()];");
        assert_eq!(cuts(&src), vec![4]);
        let (text, errors) = expansion(&src);
        assert!(errors.is_empty(), "{:?}", errors);
        let text = squeezed(&text);
        for part in [
            "#[verifier::cluster(convergent)]fnbody_until_0(&self,th__:&mutThread<Self>)requiresold(th__)@.at_entry(*self),old(th__).stores()==Map::<(nat,int),u32>::empty(),old(th__).flights()==Map::<(nat,int),Flight>::empty(),ensuresfinal(th__)@==(State{bphase:(1int)asnat,bpc:(1int)asnat,wphase:(0int)asnat,wpc:(0int)asnat,..old(th__)@}),final(th__).stores()==Map::<(nat,int),u32>::empty(),final(th__).flights()==Map::<(nat,int),Flight>::empty(),opens_invariantsnone{",
            "fnbody(&self,th__:&mutThread<Self>){letx=self.x;letout=self.out;letn=self.n;lets=self.s;self.body_until_0(th__);",
        ] {
            assert!(text.contains(part), "{} is not in {}", part, text);
        }
        // A local that is a function of the thread and the launch may be declared before
        // and named after: the part after declares it again.
        let src = kernel(
            "let w = (thread_idx() + n) % block_dim(); let v = if w < 2 { w } else { 0 };",
            fetch,
            "out[thread_idx()] = s[w] + v;",
        );
        assert_eq!(cuts(&src), vec![6]);
        let (text, errors) = expansion(&src);
        assert!(errors.is_empty(), "{:?}", errors);
        let text = squeezed(&text);
        assert_eq!(
            text.matches("letw=(th__.thread_idx()+n)%th__.block_dim();").count(),
            2,
            "{}",
            text
        );
        assert!(text.contains("letv=ifw<2{w}else{0};self.body_until_0(th__);"), "{}", text);
        // Not cut: a local that was loaded, or that may be assigned, is named after
        assert_eq!(
            cuts(&kernel("let w = x[0];", fetch, "out[thread_idx()] = s[thread_idx()] + w;")),
            vec![]
        );
        assert_eq!(
            cuts(&kernel("let mut w = thread_idx();", fetch, "out[thread_idx()] = s[w];")),
            vec![]
        );
        // not cut: no copy before the barrier
        assert_eq!(
            cuts(&kernel(
                "",
                "s[thread_idx()] = x[thread_idx()];",
                "out[thread_idx()] = s[thread_idx()];"
            )),
            vec![]
        );
        // Not cut at a barrier where a copy is still in flight: at the one after its wait.
        let late = "cp_async(&s[thread_idx()], &x[thread_idx()]); cp_async_commit();";
        assert_eq!(
            cuts(&kernel(
                "",
                late,
                "cp_async_wait(0); sync_threads(); out[thread_idx()] = s[thread_idx()];"
            )),
            vec![5]
        );
        // not cut: the barrier is the last statement of the body
        assert_eq!(cuts(&kernel("", fetch, "")), vec![]);
    }

    #[test]
    fn the_copies_of_a_loop_are_cut_off_where_they_are_issued_and_where_they_land() {
        let fetched = |before: &str, fetch: &str, cell: &str| {
            format!(
                "kernel fn k(x: &Buf, out: &Buf, n: u32) requires block_dim() <= 8 {{
                    let s = shared_buf(64);
                    {before}
                    {fetch}
                    cp_async_commit();
                    cp_async_wait(0);
                    sync_threads();
                    out[thread_idx()] = s[{cell}];
                }}"
            )
        };
        let cuts = |src: &str| {
            analysed(src).inferred.cuts.iter().map(|c| (c.at, c.barrier)).collect::<Vec<_>>()
        };
        let kernel = |before: &str, fetch: &str| {
            fetched(before, fetch, "2 * ((thread_idx() + 1) % block_dim()) + 1")
        };
        let row = "for i in 0..2 { cp_async(&s[2 * thread_idx() + i], &x[2 * thread_idx() + i]); }";
        // After the loop, after the wait, after the barrier: three functions, each beginning
        // with a call of the one before.
        let src = kernel("", row);
        assert_eq!(cuts(&src), vec![(1, false), (3, false), (4, true)]);
        let (text, errors) = expansion(&src);
        assert!(errors.is_empty(), "{:?}", errors);
        let text = squeezed(&text);
        for part in [
            // where the copies are issued: the thread has stored nothing, and the copies of
            // the loop are in flight
            "wpc:(0int)asnat,..old(th__)@}),final(th__).stores()==Map::<(nat,int),u32>::empty(),forall|d__:(nat,int)|#![triggerfinal(th__).flights().contains_key(d__)]final(th__).flights().contains_key(d__)==>((exists|i_0__q:int|#![triggerself.wr_0_at(final(th__)@.launch,final(th__)@.tid,(i_0__qasint))]",
            // where they land: they are the stores of the thread, and none is in flight
            "..old(th__)@}),forall|d__:(nat,int)|#![triggerfinal(th__).stores().contains_key(d__)]final(th__).stores().contains_key(d__)==>((exists|i_0__q:int|#![triggerself.wr_0_at(final(th__)@.launch,final(th__)@.tid,(i_0__qasint))]",
            "forall|i_0__q:int|#![triggerself.wr_0_at(final(th__)@.launch,final(th__)@.tid,(i_0__qasint))]self.wr_0_at(final(th__)@.launch,final(th__)@.tid,(i_0__qasint))==>final(th__).stores().contains_key(",
            "final(th__).flights()==Map::<(nat,int),Flight>::empty(),opens_invariantsnone{letx=self.x;letout=self.out;letn=self.n;lets=self.s;self.body_until_0(th__);",
            "self.body_until_1(th__);",
            "lets=self.s;self.body_until_2(th__);",
        ] {
            assert!(text.contains(part), "{} is not in {}", part, text);
        }
        // the loop may be under a condition
        assert_eq!(
            cuts(&kernel("", &format!("if thread_idx() < 4 {{ {} }}", row))),
            vec![(1, false), (3, false), (4, true)]
        );
        // A barrier that the copies of a loop cross: what is in flight is said again of the
        // thread after it, which is the same thread of the same launch.
        let late = src.replace("cp_async_commit();", "cp_async_commit(); sync_threads();");
        assert_eq!(cuts(&late), vec![(1, false), (4, false), (5, true)]);
        let (text, errors) = expansion(&late);
        assert!(errors.is_empty(), "{:?}", errors);
        let text = squeezed(&text);
        let part = "th__.sync_threads();proof{assert(th__@.launch==launch__";
        assert!(text.contains(part), "{} is not in {}", part, text);
        // Only at the barrier: the thread stored something else before, or has a copy in
        // flight that is not one of a loop (what it carries is known where it is issued).
        assert_eq!(cuts(&kernel("s[32 + thread_idx()] = 1;", row)), vec![(5, true)]);
        assert_eq!(cuts(&kernel("cp_async(&s[32 + thread_idx()], &x[0]);", row)), vec![(5, true)]);
        // Two nested loops: the same three cuts. A copy of 16 bytes in them is issued
        // through a function that states the model's rule as a frame.
        let nested = fetched(
            "",
            "for i in 0..2 { for j in 0..2 { cp_async16(&s[16 * thread_idx() + 8 * i + 4 * j], &x[16 * thread_idx() + 8 * i + 4 * j]); } }",
            "16 * ((thread_idx() + 1) % block_dim()) + 13",
        );
        let a = analysed(&nested);
        assert!(a.inferred.protocol.families && a.inferred.protocol.framed);
        assert!(a.inferred.values.is_ok(), "the values are followed");
        assert_eq!(cuts(&nested), vec![(1, false), (3, false), (4, true)]);
        let (text, errors) = expansion(&nested);
        assert!(errors.is_empty(), "{:?}", errors);
        let text = squeezed(&text);
        for part in [
            "fncopy16__(&self,dst:&Buf,i:u32,src:&Buf,j:u32,take:bool,th__:&mutThread<Self>)->(v:Ghost<Seq<u32>>)requires#![verifier::custom_err(\"async-declared:",
            "#![verifier::custom_err(\"async-in-flight:accesstoacellofacopyofthisthreadthatisinflight\")]old(th__).clear_of_flights(dst.id(),i+3,src.id(),j+3),ensures",
            "forall|d__:(nat,int)|#[trigger]old(th__).flights().contains_key(d__)==>final(th__).flights().contains_key(d__)&&final(th__).flights()[d__]==old(th__).flights()[d__],",
            "{dst.cp_async16(i,src,j,take,th__)}",
            "=self.copy16__(s,dst__",
        ] {
            assert!(text.contains(part), "{} is not in {}", part, text);
        }
        // in one loop, and for a copy of one cell, the model's function is called
        let one = analysed(&kernel(
            "",
            "for i in 0..2 { cp_async16(&s[8 * thread_idx() + 4 * i], &x[8 * thread_idx() + 4 * i]); }",
        ));
        assert!(!one.inferred.protocol.framed);
        let cells = analysed(&fetched(
            "",
            "for i in 0..2 { for j in 0..2 { cp_async(&s[4 * thread_idx() + 2 * i + j], &x[4 * thread_idx() + 2 * i + j]); } }",
            "4 * ((thread_idx() + 1) % block_dim()) + 3",
        ));
        assert!(cells.inferred.protocol.families && !cells.inferred.protocol.framed);
        assert!(cells.inferred.values.is_ok(), "the values are followed");
        // a plain store in two nested loops is followed as before: not to its values
        let stores = analysed(
            "kernel fn k(n: u32, y: &Buf) { for i in 0..n { for j in 0..4 { y[4 * i + j] = 1; } } }",
        );
        assert!(stores.inferred.values.is_err());
    }

    #[test]
    fn a_parameter_may_have_the_name_of_a_launch_in_the_expansion() {
        let (text, errors) = expansion(
            "kernel fn k(l: u32, x: &Buf, out: &Buf) requires l <= 4 { out[thread_idx()] = x[thread_idx()] + l; }",
        );
        assert!(errors.is_empty(), "{:?}", errors);
        let text = squeezed(&text);
        // the launch that the contract is asked of does not hide the parameter
        assert!(
            text.contains("forall|l__:Launch|#![triggerSelf::contract_0(l__,l,x,out)]"),
            "{}",
            text
        );
    }

    #[test]
    fn a_multiply_accumulate_needs_every_lane_of_the_warp() {
        // as a shuffle: not under a condition that the lanes of a warp may take differently
        let r = rejection(&tile(
            "",
            "if thread_idx() < 16 { let d = mma_bf16(acc, a, b); s[thread_idx()] = d[0]; }",
        ));
        assert!(r.contains("every thread of the warp must take it the same way"), "{}", r);
        let r = rejection(&tile(
            "",
            "if q[thread_idx()] == 0 { let d = mma_bf16(acc, a, b); s[thread_idx()] = d[0]; }",
        ));
        assert!(r.contains("every thread of the warp must take it the same way"), "{}", r);
    }

    #[test]
    fn a_register_is_followed_element_by_element() {
        // an element is a value like a local: here the index of a store
        let index = |body: &str| {
            let a = analysed(&format!("kernel fn k(n: u32, y: &Buf) {{ {} }}", body));
            let p = &a.inferred.protocol;
            assert_eq!(p.sites.len(), 1);
            text(&a, p.sites[0].index.as_ref().expect("the index is known"))
        };
        assert_eq!(index("let r = [n, thread_idx()]; y[r[1]] = 1;"), "(tid as int)");
        assert_eq!(
            index("let mut r = [0; 2]; r[1] = thread_idx(); y[r[1] + r[0]] = 1;"),
            "(tid as int)"
        );
        assert_eq!(
            index("let mut r = [n; 2]; let q = r; r = [1, 2]; y[q[0] + r[1] + thread_idx()] = 1;"),
            "(((n as int) + (tid as int)) + 2int)"
        );
        // assigned in one branch: the value of the other branch elsewhere
        assert_eq!(
            index("let mut r = [0, 0]; if n == 0 { r[0] = 8; } y[r[0] + thread_idx()] = 1;"),
            "((tid as int) + (if ((n as int) == 0int) { 8int } else { 0int }))"
        );

        // `[e; N]` is written out (the model allows a kernel the device's operations only),
        // and a compound assignment to an element of floats is the model's operation
        let (text, errors) = expansion(
            "kernel fn k(x: f32, y: &Buf<f32>) {
                let mut r = [x; 3];
                r[2] += 1.0;
                y[thread_idx()] = r[2];
            }",
        );
        assert!(errors.is_empty(), "{:?}", errors);
        let text = squeezed(&text);
        assert!(text.contains("letmutr=({letrep__0=x;[rep__0,rep__0,rep__0]});"), "{}", text);
        assert!(text.contains("r[2]=f_add(r[2],1.0);"), "{}", text);
        assert_eq!(
            stored(
                "kernel fn k(x: f32, y: &Buf<f32>) { let mut r = [x; 3]; r[2] += 1.0; y[thread_idx()] = r[2]; }"
            ),
            "(f32_to_bits(fadd(x, 1.0f32)) as int)"
        );
    }

    #[test]
    fn a_name_that_c_would_read_differently_has_no_twin() {
        let twin = |body: &str| {
            let src = format!("kernel fn k(n: u32, y: &Buf) {{ {} }}", body);
            let items = verus_syn::parse2::<Items>(preprocess(src.parse().unwrap())).unwrap().0;
            let k = parse_items(&items).remove(0).ok().unwrap();
            cuda::emit(&k).map_err(|es| es.into_iter().map(|e| e.msg).collect::<Vec<String>>())
        };
        // the declaration of C is in scope in its own initialiser, the `let` of Rust is not
        for body in [
            "let i = thread_idx(); if i < n { let i = i + 1; y[i] = 1; }",
            "let i = thread_idx(); let i = (i * 2) as u32; y[i] = 1;",
            "let i = thread_idx(); for i in i..n { y[i] = 1; }",
            "let i = 2u32; for i in (0..n).step_by(i as usize) { y[i] = 1; }",
            // Rust evaluates a range once, C the bound in every round
            "let mut m: u32 = 4; for j in 0..m { m = 1; y[j] = 1; }",
            "let mut m: u32 = 4; for j in 0..n + m { if j > 2 { m -= 1; } y[j] = 1; }",
        ] {
            let why = twin(body).err().expect(body);
            assert!(why.len() == 1 && why[0].contains("in C that is"), "{}: {:?}", body, why);
        }
        // a name of an inner block that reads another is what it is in C
        let text = twin("let i = thread_idx(); if i < n { let i = n - 1; y[i] = 1; } y[i] = 2;")
            .ok()
            .unwrap();
        assert!(text.contains("unsigned int i = n - 1;"), "{}", text);
    }

    #[test]
    fn a_kernel_with_a_multiply_accumulate_has_no_twin() {
        let tokens = preprocess(
            tile("", "let d = mma_bf16(acc, a, b); s[thread_idx()] = d[0];").parse().unwrap(),
        );
        let items = verus_syn::parse2::<Items>(tokens).unwrap().0;
        let k = parse_items(&items).remove(0).ok().unwrap();
        let why: Vec<String> =
            cuda::emit(&k).err().expect("no twin").into_iter().map(|e| e.msg).collect();
        assert!(why.len() == 1 && why[0].contains("has no CUDA twin"), "{:?}", why);
    }

    // ---- 16-bit floats in a body (RFC 0012) ----------------------------------------------

    /// Does the inference follow the values of the kernel?
    fn follows(src: &str) -> bool {
        analysed(src).inferred.values.is_ok()
    }

    #[test]
    fn two_bf16_elements_in_a_word_are_the_pair_of_the_model() {
        let k = |e: &str| {
            format!(
                "kernel fn k(a: f32, b: f32, raw: &Buf, y: &Buf) {{
                    let lo = f_to_bf16(a);
                    let hi = f_to_bf16(b);
                    y[thread_idx()] = {};
                }}",
                e
            )
        };
        let pair = "(pack16(bf16_of_f32(a), bf16_of_f32(b)) as int)";
        assert_eq!(stored(&k("lo | (hi << 16)")), pair);
        assert_eq!(stored(&k("(hi << 16) | lo")), pair);
        // one conversion is the model's function of the float, and nothing is computed
        assert_eq!(stored(&k("lo")), "(bf16_of_f32(a) as int)");
        assert_eq!(
            stored(&k("f_to_bf16(bf16_to_f(raw[0] & 0xffff))")),
            "(bf16_of_f32(f32_of_bf16(half(l.run.grid().stable(raw.id(), 0int), 0))) as int)"
        );
        // the upper element may be any word (the model keeps its lower half) ...
        assert_eq!(
            stored(&k("lo | (raw[0] << 16)")),
            "(pack16(bf16_of_f32(a), l.run.grid().stable(raw.id(), 0int)) as int)"
        );
        // (a cell as an operand of the pair is the device before the launch for the host)
        let (text, errors) = expansion(&k("lo | (raw[0] << 16)"));
        assert!(errors.is_empty(), "{:?}", errors);
        assert!(
            squeezed(&text).contains(
                "final(dev).mem(y.id(),(t__asint))==pack16(bf16_of_f32(a),(*old(dev)).mem(raw.id(),0int))"
            ),
            "{}",
            text
        );
        // ... the lower one has to be below 2^16 for the word to be the pair
        assert!(!follows(&k("raw[0] | (hi << 16)")));
        assert!(follows(&k("(raw[0] & 0xffff) | (hi << 16)")));
        assert!(follows(&k("(raw[0] >> 16) | (hi << 16)")));
        // other shapes are not the pair
        for e in ["lo | (hi << 8)", "lo | hi", "(lo << 16) | (hi << 16)"] {
            assert!(!follows(&k(e)), "{}", e);
        }
    }

    #[test]
    fn a_bf16_pattern_taken_from_a_word_is_the_half_of_the_model() {
        let k = |e: &str| {
            format!(
                "kernel fn k(raw: &Buf, y: &Buf<f32>) {{
                    let w = raw[thread_idx()];
                    y[thread_idx()] = bf16_to_f({});
                }}",
                e
            )
        };
        let cell = "l.run.grid().stable(raw.id(), (tid as int))";
        let half = |e: u8| format!("(f32_to_bits(f32_of_bf16(half({}, {}))) as int)", cell, e);
        // either spelling of a half
        assert_eq!(stored(&k("w >> 16")), half(1));
        assert_eq!(stored(&k("w / 65536")), half(1));
        assert_eq!(stored(&k("w & 0xffff")), half(0));
        assert_eq!(stored(&k("w % 65536")), half(0));
        // the half that a condition chooses
        assert_eq!(
            stored(&k("if thread_idx() % 2 == 0 { w & 0xffff } else { w >> 16 }")),
            format!(
                "(f32_to_bits(f32_of_bf16((if (((tid as int) % 2int) == 0int) {{ half({c}, 0) }} else {{ half({c}, 1) }}))) as int)",
                c = cell
            )
        );
        // a pattern that is no half of a word: as it is
        assert_eq!(stored(&k("w")), format!("(f32_to_bits(f32_of_bf16({})) as int)", cell));
    }

    #[test]
    fn the_body_shows_what_the_bit_operations_are() {
        let body = |src: &str| {
            let (text, errors) = expansion(src);
            assert!(errors.is_empty(), "{:?}", errors);
            squeezed(&text)
        };
        // a shift right is the quotient that the inference works with
        let text =
            body("kernel fn k(x: &Buf, y: &Buf) { y[thread_idx()] = x[thread_idx()] >> 3; }");
        assert!(text.contains("/8)by(bit_vector)requiresshifted__"), "{}", text);
        // a word of two elements is the pair when the lower one is below 2^16
        let text = body(
            "kernel fn k(a: f32, b: f32, y: &Buf) {
                y[thread_idx()] = f_to_bf16(a) | (f_to_bf16(b) << 16);
            }",
        );
        assert!(text.contains(">0xffff||packed__"), "{}", text);
        assert!(text.contains("by(bit_vector)requirespacked__"), "{}", text);
        // a conversion from BF16 comes with what the halves of a word are, whatever the
        // inference knows of the pattern: the body has to show that it is below 2^16
        for arg in ["x[thread_idx()] >> 16", "x[thread_idx()]"] {
            let text = body(&format!(
                "kernel fn k(x: &Buf, y: &Buf<f32>) {{ y[thread_idx()] = bf16_to_f({}); }}",
                arg
            ));
            for fact in [
                "assert(forall|w__:u32|#[trigger](w__>>16)==w__/65536)by(bit_vector);",
                "assert(forall|w__:u32|#[trigger](w__&0xffff)==w__%65536)by(bit_vector);",
            ] {
                assert!(text.contains(fact), "{}: {}", arg, text);
            }
        }
    }

    #[test]
    fn a_proof_is_written_where_only_the_walk_for_values_knows_the_operands() {
        // What a multiply-accumulate returns is known to the walk for values, not to the
        // walk that writes the body. The kernel says that the word is the pair, so the body
        // has to come with the proof of it.
        let src = tile(
            ", o: &Buf",
            "let d = mma_bf16(acc, a, b);
             o[thread_idx()] = f_to_bf16(d[0]) | (f_to_bf16(d[1]) << 16);",
        );
        assert!(stored(&src).starts_with("(pack16(bf16_of_f32("), "{}", stored(&src));
        let (text, errors) = expansion(&src);
        assert!(errors.is_empty(), "{:?}", errors);
        assert!(squeezed(&text).contains("by(bit_vector)requirespacked__"), "{}", text);
        // the same of a mask and of a shift
        let src = tile(
            ", o: &Buf",
            "let d = mma_bf16(acc, a, b);
             o[thread_idx()] = (f_to_bf16(d[0]) & 0xff) + (f_to_bf16(d[1]) >> 8);",
        );
        assert!(follows(&src));
        let (text, errors) = expansion(&src);
        assert!(errors.is_empty(), "{:?}", errors);
        let text = squeezed(&text);
        assert!(text.contains("%256)by(bit_vector)requiresmasked__"), "{}", text);
        assert!(text.contains("/256)by(bit_vector)requiresshifted__"), "{}", text);
    }

    #[test]
    fn the_twin_declares_the_two_conversions() {
        let tokens = preprocess(
            "kernel fn k(a: f32, x: &Buf, y: &Buf)
                requires grid_dim() == 1, block_dim() <= x.len(), block_dim() <= y.len(),
            {
                y[thread_idx()] = f_to_bf16(a * bf16_to_f(x[thread_idx()] >> 16));
            }"
            .parse()
            .unwrap(),
        );
        let items = verus_syn::parse2::<Items>(tokens).unwrap().0;
        let k = parse_items(&items).remove(0).ok().unwrap();
        let twin = cuda::emit(&k).ok().unwrap();
        assert!(
            twin.contains(
                "__device__ unsigned int f_to_bf16(float x);\n__device__ float bf16_to_f(unsigned int h);\n"
            ),
            "{}",
            twin
        );
        assert!(twin.contains("f_to_bf16(a * bf16_to_f(x[threadIdx.x] >> 16))"), "{}", twin);
    }

    // ---- what a buffer holds, in the launch contract (RFC 0013) ----------------------

    const GATHER: &str = "kernel fn gather(pt: &Buf, kv: &Buf, out: &Buf)
        requires
            block_dim() == 64,
            pt.len() == 8,
            kv.len() == 32,
            out.len() == 64,
            forall|i: int| 0 <= i < 8 ==> pt[i] < 4,
        {
            let r = thread_idx() / 8;
            let c = thread_idx() % 8;
            out[thread_idx()] = kv[pt[r] * 8 + c];
        }";

    /// The text without its white space: a comparison that does not depend on how the tokens
    /// are printed.
    fn dense(s: &str) -> String {
        s.chars().filter(|c| !c.is_whitespace()).collect()
    }

    #[test]
    fn a_clause_about_a_cell_is_asked_of_what_the_device_holds() {
        let (out, errors) = expansion(GATHER);
        assert!(errors.is_empty(), "{:?}", errors);
        let out = dense(&out);
        // the cell of the clause is the value that the cell has for the whole launch
        assert!(
            out.contains(&dense(
                "forall|i: int| 0 <= i < 8 ==> (launch.run.grid().stable(pt.id(), (i) as int)) < 4"
            )),
            "{}",
            out
        );
        // the launch asks for that clause, and for no other, of the runs that start from the
        // device's memory
        assert_eq!(out.matches("starts_from(l__,*old(dev))").count(), 1, "{}", out);
        assert!(
            out.contains(&dense(
                "&& l__.cdim == 1 && starts_from(l__, *old(dev))) || Self::contract_4(l__, pt, kv, out)"
            )),
            "{}",
            out
        );
        // the host reads the clause as the author wrote it
        assert!(
            out.contains(&dense(
                "the kernel requires `forall | i: int | 0 <= i < 8 ==> pt[i] < 4`, and this launch"
            )),
            "{}",
            out
        );
        // every load of the buffer is shown to be the value that the clause speaks of
        assert!(out.contains(&dense("self.quiet__pt();")), "{}", out);
    }

    #[test]
    fn a_load_that_nothing_else_names_still_gets_the_fact_of_the_contract() {
        // the sum is computed in a loop, so the inference does not follow the value; that the
        // addition does not overflow is the clause, about each load
        let k = |clause: &str| {
            format!(
                "kernel fn k(n: u32, x: &Buf, y: &Buf)
                    requires n <= x.len(), block_dim() <= y.len(), {}
                {{
                    let mut acc: u32 = 0;
                    for j in 0..n {{
                        acc = acc.wrapping_add(x[j] + 1);
                    }}
                    y[thread_idx()] = acc;
                }}",
                clause
            )
        };
        let (with, errors) = expansion(&k("forall|i: int| 0 <= i < x.len() ==> x[i] < 1000,"));
        assert!(errors.is_empty(), "{:?}", errors);
        assert!(dense(&with).contains("self.quiet__x();"), "{}", with);
        let (without, errors) = expansion(&k(""));
        assert!(errors.is_empty(), "{:?}", errors);
        assert!(!dense(&without).contains("self.quiet__x();"), "{}", without);
        assert!(!without.contains("starts_from"), "{}", without);
    }

    #[test]
    fn a_cell_of_floats_in_a_clause_is_a_float() {
        let (out, errors) = expansion(
            "kernel fn k(lo: f32, x: &Buf<f32>, y: &Buf<f32>)
                requires block_dim() <= x.len(), block_dim() <= y.len(), flt(lo, #[trigger] x[0]),
            {
                y[thread_idx()] = x[thread_idx()];
            }",
        );
        assert!(errors.is_empty(), "{:?}", errors);
        assert!(
            dense(&out).contains(&dense(
                "flt(lo, #[trigger] f32_of_bits(launch.run.grid().stable(x.id(), (0) as int)))"
            )),
            "{}",
            out
        );
    }

    #[test]
    fn a_clause_names_a_cell_of_a_block_by_the_launch() {
        // the index of the cell is a launch query: one clause for every block
        let (out, errors) = expansion(
            "kernel fn k(table: &Buf, out: &Buf)
                requires grid_dim() <= table.len(), block_dim() <= 16, 4096 <= out.len(),
                    table[block_idx() as int] < 256,
            {
                out[table[block_idx()] * 16 + thread_idx()] = 1;
            }",
        );
        assert!(errors.is_empty(), "{:?}", errors);
        assert!(
            dense(&out).contains(&dense(
                "launch.run.grid().stable(table.id(), ((launch.bidx) as int) as int)"
            )),
            "{}",
            out
        );
    }

    #[test]
    fn a_clause_about_a_buffer_that_is_not_the_launchs_is_refused() {
        let refused = |src: &str| -> String {
            let (_, errors) = expansion(src);
            assert!(!errors.is_empty(), "accepted: {}", src);
            errors.join("; ")
        };
        // a buffer that the kernel stores to: by name
        let msg = refused(
            "kernel fn k(x: &Buf)
                requires block_dim() <= x.len(), forall|i: int| 0 <= i < x.len() ==> x[i] < 1000,
            {
                x[thread_idx()] = x[thread_idx()] + 1;
            }",
        );
        assert!(msg.contains("(capability `stored-contents`)"), "{}", msg);
        assert!(msg.contains("the kernel stores to `x`"), "{}", msg);
        // the spelling of the body
        let msg = refused(&GATHER.replace("pt[i] < 4", "old(pt)[i] < 4"));
        assert!(msg.contains("a cell is written `pt[..]` there"), "{}", msg);
        // a shared array
        let msg = refused(
            "kernel fn k(y: &Buf)
                requires block_dim() <= 64, block_dim() <= y.len(), s[0] < 4,
            {
                let s = shared_buf(64);
                s[thread_idx()] = 1;
                sync_threads();
                y[thread_idx()] = s[0];
            }",
        );
        assert!(msg.contains("`s` is a shared array of the kernel"), "{}", msg);
    }

    #[test]
    fn the_twin_has_a_clause_about_a_cell_as_a_comment() {
        let tokens = preprocess(GATHER.parse().unwrap());
        let items = verus_syn::parse2::<Items>(tokens).unwrap().0;
        let k = parse_items(&items).remove(0).ok().unwrap();
        let twin = cuda::emit(&k).ok().unwrap();
        assert!(
            twin.contains(
                "// not a fact about the launch in C: forall | i: int | 0 <= i < 8 ==> pt[i] < 4\n"
            ),
            "{}",
            twin
        );
        assert!(!twin.contains("__assume(pt"), "{}", twin);
    }

    #[test]
    fn what_is_loaded_through_a_table_is_a_cell_of_the_device_before_the_launch() {
        // the value of a gather: for the kernel the cells are the ones every thread of the
        // launch loads, for the host the ones of the device before the launch
        let a = analysed(GATHER);
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        assert_eq!(plan.outputs.len(), 1);
        let o = &plan.outputs[0];
        assert_eq!(
            text(&a, &plan.stores[o.store].value),
            "(l.run.grid().stable(kv.id(), ((8int * (l.run.grid().stable(pt.id(), ((tid as int) / 8int)) as int)) + ((tid as int) % 8int))) as int)"
        );
        assert_eq!(
            text(&a, &o.value),
            "(mem0__.mem(kv.id(), ((8int * (mem0__.mem(pt.id(), ((tid as int) / 8int)) as int)) + ((tid as int) % 8int))) as int)"
        );
        assert_eq!(text(&a, &o.index), "(tid as int)");
        assert!(o.guards.is_empty());
        let (out, errors) = expansion(GATHER);
        assert!(errors.is_empty(), "{:?}", errors);
        assert!(dense(&out).contains(&dense("final(dev).mem(out.id(), (t__ as int)) == (*old(dev)).mem(kv.id(), ((8int * ((*old(dev)).mem(pt.id(), ((t__ as int) / 8int)) as int)) + ((t__ as int) % 8int)))")), "{}", out);

        // the index and the condition of a store: the cell that the launch speaks of, and
        // the cells that it says are as they were
        let paged = "kernel fn paged(n: u32, table: &Buf, out: &Buf)
            requires
                block_dim() <= 16,
                grid_dim() <= table.len(),
                16 * n <= out.len(),
                forall|i: int, j: int| 0 <= i < j < table.len() ==> table[i] != table[j],
            {
                let page = table[block_idx()];
                if page < n { out[page * 16 + thread_idx()] = thread_idx(); }
            }";
        let a = analysed(paged);
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        let o = &plan.outputs[0];
        assert_eq!(
            text(&a, &plan.stores[o.store].index),
            "((tid as int) + (16int * (l.run.grid().stable(table.id(), (l.bidx as int)) as int)))"
        );
        assert_eq!(
            text(&a, &o.index),
            "((tid as int) + (16int * (mem0__.mem(table.id(), (l.bidx as int)) as int)))"
        );
        assert_eq!(
            o.guards.iter().map(|g| text(&a, g)).collect::<Vec<_>>(),
            ["((mem0__.mem(table.id(), (l.bidx as int)) as int) < (n as int))"]
        );
        let (out, errors) = expansion(paged);
        assert!(errors.is_empty(), "{:?}", errors);
        let out = dense(&out);
        assert!(out.contains(&dense("Self::out_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && ((((*old(dev)).mem(table.id(), (b__ as int)) as int) < (n as int))) ==> final(dev).mem(out.id(), ((t__ as int) + (16int * ((*old(dev)).mem(table.id(), (b__ as int)) as int)))) == ((t__ as int)) as u32")), "{}", out);
        // (the threads of that clause have a name of their own: under the name of the cells
        // the two clauses would ask each other without end)
        assert!(out.contains(&dense("Self::out_other__(b__, t__) && b__ < grid_dim && t__ < block_dim && ((((*old(dev)).mem(table.id(), (b__ as int)) as int) < (n as int))) ==> ((t__ as int) + (16int * ((*old(dev)).mem(table.id(), (b__ as int)) as int))) != i__) ==> final(dev).mem(out.id(), i__) == old(dev).mem(out.id(), i__)")), "{}", out);
    }

    #[test]
    fn a_loaded_value_is_followed_only_if_nobody_stores_to_its_buffer() {
        let code = |src: &str| analysed(src).inferred.values.as_ref().err().map(|w| w.code());
        // an index loaded through two tables, a trip count, a stride
        assert_eq!(
            code(
                "kernel fn k(x: &Buf, i1: &Buf, i2: &Buf, y: &Buf) {
                    y[thread_idx()] = x[i1[i2[thread_idx()]]];
                }"
            ),
            None
        );
        assert_eq!(
            code(
                "kernel fn k(w: &Buf, m: &Buf) {
                    let stride = w[0];
                    for j in 0..stride { m[thread_idx() * stride + j] = j; }
                }"
            ),
            None
        );
        // the table is stored to by the kernel: what the host knows of the cell that a
        // thread loaded is not the device before the launch
        assert_eq!(
            code(
                "kernel fn k(a: &Buf, out: &Buf) {
                    out[a[thread_idx()]] = 1;
                    if thread_idx() == 0 { a[0] = 2; }
                }"
            ),
            Some("memory-dependent-access")
        );
        // a table staged in shared memory
        assert_eq!(
            code(
                "kernel fn k(idx: &Buf, x: &Buf, y: &Buf) {
                    let s = shared_buf(64);
                    s[thread_idx()] = idx[thread_idx()];
                    sync_threads();
                    y[thread_idx()] = x[s[thread_idx()]];
                }"
            ),
            Some("memory-dependent-access")
        );
    }
}
