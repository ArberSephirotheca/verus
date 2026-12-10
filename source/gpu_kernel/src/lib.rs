//! Verus for GPU: the kernel syntax.
//!
//! `kernel fn NAME(..) requires .. { .. }` inside `verus!` is a GPU kernel written per thread,
//! as in CUDA. This crate turns it into ordinary Verus items in the encoding of the trusted
//! GPU model (`gpu/lib/gpu.rs`). What a kernel author used to write by hand against that
//! model (the footprint of every access, the block and warp schedules, the loop invariants
//! about phases) is inferred from the body; the inference is a port of faial-subgroup's
//! (`infer.rs`). Nothing this crate produces is trusted: Verus and the model check it.

pub mod check;
pub mod cuda;
pub mod emit;
pub mod export;
pub mod fmt;
pub mod infer;
pub mod kernel;
pub mod sym;
pub mod values;

pub use kernel::Error;

use proc_macro2::{Delimiter, Group, Ident, TokenStream, TokenTree};
use verus_syn::parse::{Parse, ParseStream};
use verus_syn::{Item, ItemFn};

/// `kernel` is not a keyword of the parser: `kernel fn NAME` is recognised here, on the
/// token stream of a `verus!` block, and becomes `fn <MANGLE>NAME`, which `expand_items`
/// picks up after parsing. This keeps the parser fork (`dependencies/syn`) unchanged.
pub fn preprocess(stream: TokenStream) -> TokenStream {
    let tokens: Vec<TokenTree> = stream.into_iter().collect();
    let mut out: Vec<TokenTree> = Vec::with_capacity(tokens.len());
    let is_ident =
        |t: Option<&TokenTree>, name: &str| matches!(t, Some(TokenTree::Ident(i)) if i == name);
    let mut i = 0;
    while i < tokens.len() {
        if is_ident(tokens.get(i), "kernel") && is_ident(tokens.get(i + 1), "fn") {
            if let Some(TokenTree::Ident(name)) = tokens.get(i + 2) {
                out.push(tokens[i + 1].clone());
                out.push(TokenTree::Ident(Ident::new(
                    &format!("{}{}", kernel::MANGLE, name),
                    name.span(),
                )));
                i += 3;
                continue;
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
}

pub fn analyse(f: ItemFn) -> Result<Analysed, Vec<Error>> {
    let kernel = kernel::parse(f)?;
    let inferred = infer::infer(&kernel)?;
    // What only the expansion finds (a launch contract that mentions the thread) is an error
    // of the kernel for every tool: a kernel without an expansion has no protocol either.
    emit::expand(&kernel, &inferred)?;
    Ok(Analysed { kernel, inferred })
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
    let tokens = emit::expand(&a.kernel, &a.inferred)?;
    match verus_syn::parse2::<Items>(tokens.clone()) {
        Ok(items) => Ok(items.0),
        Err(e) => Err(vec![Error::new(
            a.kernel.name.span(),
            format!("internal error: the kernel expansion does not parse: {}\n{}", e, tokens),
        )]),
    }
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
                for i in expanded {
                    i.to_tokens(&mut out);
                }
            }
            other => other.to_tokens(&mut out),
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
}

/// `NAME followed`, or `NAME not-followed CODE: SENTENCE`.
impl std::fmt::Display for Followed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.why_not {
            None => write!(f, "{} followed", self.name),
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
                Ok(Followed { name: a.kernel.name.to_string(), why_not: a.inferred.values.err() })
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
            Missing::GenericKernel => "kernel fn k<T>(y: &Buf) { y[thread_idx()] = 1; }",
            Missing::KernelPostcondition => {
                "kernel fn k(y: &Buf) ensures true { y[thread_idx()] = 1; }"
            }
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
                    for i in 0..4 { cp_async(&s[i], &x[i]); }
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
        assert_eq!((copy.from, copy.bp), (0, 1));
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
        assert_eq!(plan.last, 1);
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
}
