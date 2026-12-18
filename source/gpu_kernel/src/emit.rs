//! From a kernel and its inferred protocol to Verus items in the encoding of the GPU model
//! (`gpu/lib/gpu.rs`): the kernel type, its `Protocol`, `GridProtocol` and `Kernel`
//! implementations, and the host-side `launch`.
//!
//! Everything emitted here is ordinary, untrusted Verus code.

use crate::infer::{
    Ev, Inferred, Level, Mode, Protocol, Sched, SpecQueries, TH, item_len, sched_len,
};
use crate::kernel::{Error, Kernel, ParamKind};
use crate::mma::Sig;
use crate::sym::{self, Names, Sym, add, int};
use crate::values::{Output, Step, Store};
use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use verus_syn::visit::{self, Visit};
use verus_syn::visit_mut::VisitMut;
use verus_syn::{Expr, UnOp};

/// The closures in the template of a `Sym::Spec` that are values (the outermost ones; what a
/// quantifier binds is not one), as text.
fn closures(template: &str) -> Vec<String> {
    struct Found(Vec<String>);
    impl<'ast> Visit<'ast> for Found {
        fn visit_expr(&mut self, e: &'ast Expr) {
            match e {
                Expr::Closure(c) => self.0.push(quote::ToTokens::to_token_stream(c).to_string()),
                Expr::Unary(u)
                    if matches!(u.op, UnOp::Forall(_) | UnOp::Exists(_) | UnOp::Choose(_)) =>
                {
                    match &*u.expr {
                        Expr::Closure(c) => self.visit_expr(&c.body),
                        other => self.visit_expr(other),
                    }
                }
                _ => visit::visit_expr(self, e),
            }
        }
    }
    let mut found = Found(Vec::new());
    if let Ok(e) = verus_syn::parse_str::<Expr>(template) {
        found.visit_expr(&e);
    }
    found.0
}

struct Emit<'a> {
    kernel: &'a Kernel,
    proto: &'a Protocol,
    errors: Vec<Error>,
}

impl Emit<'_> {
    fn parse(&mut self, text: &str) -> Expr {
        match verus_syn::parse_str::<Expr>(text) {
            Ok(e) => e,
            Err(err) => {
                self.errors.push(Error::new(
                    self.kernel.name.span(),
                    format!("internal error: cannot parse generated `{}`: {}", text, err),
                ));
                verus_syn::parse_quote!(true)
            }
        }
    }

    /// A value inside a specification function of the kernel type.
    fn spec(&self, s: &Sym, warp: Option<&str>) -> String {
        let binders = &self.proto.binders;
        let var = |v: usize| binders[v].name.clone();
        sym::verus(s, &Names { launch: "l", tid: "tid", warp, var: &var, param_prefix: "self." })
    }

    /// The same of a value that a cell holds, as a `u32`.
    fn spec_u32(&self, s: &Sym) -> String {
        let binders = &self.proto.binders;
        let var = |v: usize| binders[v].name.clone();
        sym::verus_u32(
            s,
            &Names { launch: "l", tid: "tid", warp: None, var: &var, param_prefix: "self." },
        )
    }

    /// The event at position `k` (an `int` expression, relative to the start of `items`).
    fn sched_text(&self, items: &[Sched], k: &str, level: Level) -> String {
        let warp = if level == Level::Warp { Some("warp") } else { None };
        let (guard, default) = match level {
            Level::Block => ("BlockEv::Guard", "BlockEv::Sync"),
            Level::Warp => ("WarpEv::Guard", "WarpEv::Sync"),
        };
        let mut out = String::new();
        let mut offset = int(0);
        for it in items {
            let end = add(offset.clone(), item_len(it));
            let rel = if offset == int(0) {
                k.to_string()
            } else {
                format!("({} - {})", k, self.spec(&offset, warp))
            };
            let piece = match it {
                Sched::Ev(ev) => ev.model().to_string(),
                Sched::If { cond, guarded, then, els } => {
                    let c = self.spec(cond, warp);
                    if *guarded {
                        let inner = format!("({} - 1int)", rel);
                        format!(
                            "if {rel} == 0int {{ {guard}({c}) }} else if {c} {{ {} }} else {{ {} }}",
                            self.sched_text(then, &inner, level),
                            self.sched_text(els, &inner, level),
                        )
                    } else {
                        format!(
                            "if {c} {{ {} }} else {{ {} }}",
                            self.sched_text(then, &rel, level),
                            self.sched_text(els, &rel, level),
                        )
                    }
                }
                Sched::Loop { binder, lo, trips, guarded, per_iter, body } => {
                    let v = &self.proto.binders[*binder].name;
                    let lo = self.spec(lo, warp);
                    let trips = self.spec(trips, warp);
                    let per = *per_iter;
                    if *guarded {
                        let inner = format!("({rel} % {per}int - 1int)");
                        format!(
                            "if {rel} == {trips} * {per}int {{ {guard}(false) }} else if {rel} % {per}int == 0int {{ {guard}(true) }} else {{ let {v}: int = {lo} + {rel} / {per}int; {} }}",
                            self.sched_text(body, &inner, level),
                        )
                    } else {
                        let inner = format!("({rel} % {per}int)");
                        format!(
                            "{{ let {v}: int = {lo} + {rel} / {per}int; {} }}",
                            self.sched_text(body, &inner, level)
                        )
                    }
                }
            };
            out.push_str(&format!("if {} < {} {{ {} }} else ", k, self.spec(&end, warp), piece));
            offset = end;
        }
        out.push_str(&format!("{{ {} }}", default));
        out
    }

    /// What the kernel says of the operand of a shuffle at position `k` of the schedule of
    /// a warp, in the shape of `sched_text`: `said` gives it for a shuffle by its number in
    /// the order of the walk (`seen` counts them), and of any other place the text is `true`.
    fn operand_text(
        &self,
        items: &[Sched],
        k: &str,
        seen: &mut usize,
        said: &dyn Fn(usize) -> Option<String>,
    ) -> String {
        let warp = Some("warp");
        let mut out = String::new();
        let mut offset = int(0);
        for it in items {
            let end = add(offset.clone(), item_len(it));
            let rel = if offset == int(0) {
                k.to_string()
            } else {
                format!("({} - {})", k, self.spec(&offset, warp))
            };
            let piece = match it {
                Sched::Ev(Ev::Shfl | Ev::ShflXor) => {
                    let n = *seen;
                    *seen += 1;
                    said(n).unwrap_or_else(|| "true".to_string())
                }
                Sched::Ev(_) => "true".to_string(),
                Sched::If { cond, guarded, then, els } => {
                    let c = self.spec(cond, warp);
                    let inner = if *guarded { format!("({} - 1int)", rel) } else { rel.clone() };
                    let t = self.operand_text(then, &inner, seen, said);
                    let e = self.operand_text(els, &inner, seen, said);
                    if *guarded {
                        format!("if {rel} == 0int {{ true }} else if {c} {{ {t} }} else {{ {e} }}")
                    } else {
                        format!("if {c} {{ {t} }} else {{ {e} }}")
                    }
                }
                Sched::Loop { binder, lo, trips, guarded, per_iter, body } => {
                    let v = &self.proto.binders[*binder].name;
                    let lo = self.spec(lo, warp);
                    let trips = self.spec(trips, warp);
                    let per = *per_iter;
                    if *guarded {
                        let inner = format!("({rel} % {per}int - 1int)");
                        format!(
                            "if {rel} == {trips} * {per}int {{ true }} else if {rel} % {per}int == 0int {{ true }} else {{ let {v}: int = {lo} + {rel} / {per}int; {} }}",
                            self.operand_text(body, &inner, seen, said),
                        )
                    } else {
                        let inner = format!("({rel} % {per}int)");
                        format!(
                            "{{ let {v}: int = {lo} + {rel} / {per}int; {} }}",
                            self.operand_text(body, &inner, seen, said)
                        )
                    }
                }
            };
            out.push_str(&format!("if {} < {} {{ {} }} else ", k, self.spec(&end, warp), piece));
            offset = end;
        }
        out.push_str("{ true }");
        out
    }
}

/// A lemma that opens folded functions (`crate::mma::Lemma`), as an item of the kernel type:
/// `params` are the parameters of the functions.
fn lemma_tokens(em: &mut Emit, params: &[TokenStream], l: &crate::mma::Lemma) -> TokenStream {
    let name = format_ident!("{}", l.name);
    let last: TokenStream = l.last.parse().expect("parameters");
    let requires: Vec<Expr> = l.requires.iter().map(|t| em.parse(t)).collect();
    let ensures: Vec<Expr> = l.ensures.iter().map(|t| em.parse(t)).collect();
    let proof = em.parse(&l.proof);
    let doc = &l.doc;
    let requires = if requires.is_empty() {
        TokenStream::new()
    } else {
        quote! { requires #(#requires,)* }
    };
    quote! {
        #[doc = #doc]
        pub proof fn #name(#(#params,)* #last)
            #requires
            ensures
                #(#ensures,)*
        #proof
    }
}
/// The copy that an origin names, for a message: its line, and where the cell is fetched
/// one iteration ahead (`mma::Origin::first`) the line of the copy before the loop too.
fn copy_named(proto: &Protocol, o: &crate::mma::Origin) -> String {
    let line = |site: usize| proto.sites[site].span.start().line;
    match &o.first {
        Some(f) => format!(
            "the copy at line {} in the iteration before, or in the first iteration the copy at line {}",
            line(o.sites[0]),
            line(f.sites[0])
        ),
        None => format!("the copy at line {}", line(o.sites[0])),
    }
}

/// What a cell that a thread loads holds where an asynchronous copy of the block phase
/// before left it (`mma::Origin::value`): the thread of the copy executes it and is alone
/// with the cell (`held_K`). A lemma of its own, so that the cases over the cells of a copy
/// of 16 bytes are not cases of the body's proof. `round`: the variable of the loop with
/// barriers that the load is in, its first value and the value it stays below; the cell may
/// be another in every iteration, and the lemma is about one iteration. `uses`: what the
/// thread loads the cell for, in the message and in the comment.
fn from_lemma(
    em: &mut Emit,
    name: &str,
    o: &crate::mma::Origin,
    span: Span,
    guards: &[Sym],
    round: Option<(usize, &Sym, &Sym)>,
    uses: (&str, &str),
) -> Option<TokenStream> {
    let proto = em.proto;
    let value = o.value.as_ref()?;
    let from = format_ident!("{}", name);
    let b = format_ident!("{}", o.buf);
    let (cell, thread, which) =
        (em.spec(&o.index, None), em.spec(&o.thread, None), em.spec(&o.which, None));
    let vars: String = o.vars.iter().map(|r| format!(", {}", em.spec(r, None))).collect();
    let bp_text = em.spec(&o.bp, None);
    let bp = em.parse(&bp_text);
    let copy = copy_named(proto, o);
    let msg = format!(
        "the kernel inference takes what the thread loaded from `{}` {} to be what a thread of the block stored there in the block phase before ({}); that there is such a thread and that it executes that copy could not be shown",
        o.buf, uses.0, copy
    );
    // (fetched one iteration ahead: in the first iteration the copy is the one before
    // the loop)
    let first = match (&o.first, round) {
        (Some(f), Some((binder, lo, _))) => {
            let vars: String = f.vars.iter().map(|r| format!(", {}", em.spec(r, None))).collect();
            Some((f, vars, proto.binders[binder].name.clone(), em.spec(lo, None)))
        }
        (Some(_), None) => return None,
        (None, _) => None,
    };
    let mut cases = String::new();
    for (k, site) in o.sites.iter().enumerate() {
        if o.which.as_int().is_some_and(|w| w != k as i128) {
            continue;
        }
        // (the iteration by name first: the footprint asks for one)
        let steps_of = |site: usize, vars: &str| {
            format!(
                "#[verifier::custom_err({msg:?})] assert(0 <= {thread} && self.wr_{site}_at(l, ({thread}) as nat{vars})); #[verifier::custom_err({msg:?})] assert(self.wr_{site}(l, 0, ({bp}) as nat, 0, ({thread}) as nat, self.{buf}.id(), {cell})); self.held_{site}(l, ({thread}) as nat, ({bp}) as nat, {cell}{vars});",
                bp = bp_text,
                buf = o.buf
            )
        };
        let steps = match &first {
            Some((f, before, v, lo)) => format!(
                "if {v} == {lo} {{ {} }} else {{ {} }}",
                steps_of(f.sites[k], before),
                steps_of(*site, &vars)
            ),
            None => steps_of(*site, &vars),
        };
        cases.push_str(&match o.which.as_int() {
            Some(_) => steps,
            None => format!("if {which} == {k} {{ {steps} }} "),
        });
    }
    let proof = em.parse(&format!("{{ {cases} }}"));
    let proof = crate::infer::respan(quote!(#proof), span);
    let when: Vec<Expr> = guards.iter().map(|g| em.parse(&em.spec(g, None))).collect();
    let (cell, value) = (em.parse(&cell), em.parse(&em.spec(value, None)));
    let doc = format!(
        " What the cell of `{}` that thread `tid` loads {} from holds when the block has left the block phase of {}: what that copy carried.",
        o.buf, uses.1, copy
    );
    let (iteration, within) = match round {
        Some((binder, lo, end)) => {
            let v = format_ident!("{}", proto.binders[binder].name);
            let lo = em.parse(&em.spec(lo, None));
            let end = em.parse(&em.spec(end, None));
            (quote!(, #v: int), quote!(#lo <= #v, #v < #end,))
        }
        None => (quote!(), quote!()),
    };
    Some(quote! {
        #[doc = #doc]
        pub proof fn #from(&self, l: Launch, tid: nat #iteration)
            requires
                l.wf(),
                self.pre(l),
                tid < l.bdim,
                #within
                #(#when,)*
                step(*self, l, 0, (#bp) as nat, self.#b.id(), #cell),
            ensures
                (l.run.at(self.#b.id(), #cell, 0, ((#bp) + 1) as nat) as int) == #value,
        #proof
    })
}

/// What any cell of a tile holds where the copies of the block phase before left it
/// (`mma::Tile`): the copy that cell `i` is in is the copy of one thread of the block,
/// which executes it and is alone with the cell (`held_K`), and what that copy carried
/// there is the cell of the source at the same place in the tile. One lemma for the copies
/// of a statement and about any cell they stage: every load from the tile uses it, at its
/// own cell. The variable of a loop with barriers around the copies is a parameter: the
/// lemma is about one iteration.
fn tile_lemma(em: &mut Emit, o: &crate::mma::Origin, span: Span) -> Option<TokenStream> {
    let proto = em.proto;
    let t = o.tile.as_ref()?;
    let name = format_ident!("{}", crate::mma::tile_name(o));
    let (b, src) = (format_ident!("{}", o.buf), format_ident!("{}", t.src));
    let copy = copy_named(proto, o);
    let cells = t.cells;
    // the cell, counted from the first of the tile
    let off = match t.first.as_int() {
        Some(0) => "i".to_string(),
        _ => format!("(i - {})", em.spec(&t.first, None)),
    };
    let bp_text = em.spec(&o.bp, None);
    let vars: String = o.vars.iter().map(|r| format!(", {}", em.spec(r, None))).collect();
    let msg = format!(
        "the kernel inference takes a cell of `{}` to hold what {} carried there, once the block has left the block phase of that copy; that a thread of the block executes the copy that the cell is in could not be shown",
        o.buf, copy
    );
    // the thread whose copy the cell is in
    let mut cases = match cells {
        1 => format!("let tid: nat = ({off}) as nat; "),
        _ => format!("let tid: nat = ({off} / {cells}int) as nat; "),
    };
    // the iteration of the loop with barriers around the load: its name and its bounds
    let round = match o.round {
        Some(b) => {
            let b = &proto.binders[b];
            Some((b.name.clone(), em.spec(b.lo.as_ref()?, None), em.spec(b.hi.as_ref()?, None)))
        }
        None => None,
    };
    // (fetched one iteration ahead: in the first iteration the copy is the one before
    // the loop)
    let first = match (&o.first, &round) {
        (Some(f), Some(_)) => {
            let vars: String = f.vars.iter().map(|r| format!(", {}", em.spec(r, None))).collect();
            Some((f, vars))
        }
        (Some(_), None) => return None,
        (None, _) => None,
    };
    for (k, site) in o.sites.iter().enumerate() {
        // (the iteration by name first: the footprint asks for one)
        let steps_of = |site: usize, vars: &str| {
            format!(
                "#[verifier::custom_err({msg:?})] assert(self.wr_{site}_at(l, tid{vars})); #[verifier::custom_err({msg:?})] assert(self.wr_{site}(l, 0, ({bp}) as nat, 0, tid, self.{buf}.id(), i)); self.held_{site}(l, tid, ({bp}) as nat, i{vars});",
                bp = bp_text,
                buf = o.buf
            )
        };
        let steps = match (&first, &round) {
            (Some((f, before)), Some((v, lo, _))) => format!(
                "if {v} == {lo} {{ {} }} else {{ {} }}",
                steps_of(f.sites[k], before),
                steps_of(*site, &vars)
            ),
            _ => steps_of(*site, &vars),
        };
        cases.push_str(&match cells {
            1 => steps,
            _ => format!("if {off} % {cells}int == {k} {{ {steps} }} "),
        });
    }
    let proof = em.parse(&format!("{{ {cases} }}"));
    let proof = crate::infer::respan(quote!(#proof), span);
    let (mut iteration, mut within) = (Vec::new(), Vec::new());
    if let Some((v, lo, hi)) = &round {
        let v = format_ident!("{}", v);
        let (lo, hi) = (em.parse(lo), em.parse(hi));
        iteration.push(quote!(, #v: int));
        within.push(quote!(#lo <= #v, #v < #hi,));
    }
    let outside = format!(
        "the kernel inference takes what a thread loads from `{}` to be what {} carried there; that the cell is one of those that the copies of the threads of the block stage could not be shown",
        o.buf, copy
    );
    let first = em.parse(&em.spec(&t.first, None));
    let end = sym::add(t.first.clone(), sym::mul(sym::int(cells), Sym::Bdim));
    let end = em.parse(&em.spec(&end, None));
    let bp = em.parse(&bp_text);
    let from = match t.src_first.as_int() {
        Some(0) => off.clone(),
        _ => format!("({} + {off})", em.spec(&t.src_first, None)),
    };
    let from = em.parse(&from);
    let doc = format!(
        " What cell `i` of the tile that the threads of the block stage in `{}` with {} holds when the block has left the block phase of that copy: the cell of `{}` at the same place, whichever thread's copy the cell is in. A load from the tile uses it at its own cell.",
        o.buf, copy, t.src
    );
    Some(quote! {
        #[doc = #doc]
        pub proof fn #name(&self, l: Launch, i: int #(#iteration)*)
            requires
                l.wf(),
                self.pre(l),
                #(#within)*
                #![verifier::custom_err(#outside)]
                #first <= i,
                #![verifier::custom_err(#outside)]
                i < #end,
                step(*self, l, 0, (#bp) as nat, self.#b.id(), i),
            ensures
                (l.run.at(self.#b.id(), i, 0, ((#bp) + 1) as nat) as int)
                    == (l.run.grid().stable(self.#src.id(), #from) as int),
        #proof
    })
}

pub fn expand(kernel: &Kernel, inferred: &Inferred) -> Result<TokenStream, Vec<Error>> {
    let proto = &inferred.protocol;
    let mut em = Emit { kernel, proto, errors: Vec::new() };
    let name = &kernel.name;
    // The kernel type implements the model's public traits with open specifications, so it is
    // public whatever the visibility written on the kernel.
    let _ = &kernel.vis;
    let attrs = &kernel.attrs;
    let th = format_ident!("{}", TH);

    let buffers: Vec<_> = kernel.buffers().into_iter().cloned().collect();
    let generics = if buffers.is_empty() { quote!() } else { quote!(<'a>) };

    // ---- the kernel type -------------------------------------------------------------
    let mut fields = Vec::new();
    let mut contract_params = Vec::new();
    let mut launch_params = Vec::new();
    let mut self_args = Vec::new();
    let mut param_names = Vec::new();
    let mut body_lets = Vec::new();
    for p in &kernel.params {
        let (n, ty) = (&p.name, &p.ty);
        match p.kind {
            // (whatever the type of its cells, a buffer is the model's `Buf`: a cell of
            // floats is a view that the kernel declares, RFC 0011)
            ParamKind::Buf => {
                fields.push(quote!(pub #n: &'a Buf));
                launch_params.push(quote!(#n: &'a Buf));
                contract_params.push(quote!(#n: &Buf));
            }
            ParamKind::Scalar(_) => {
                fields.push(quote!(pub #n: #ty));
                launch_params.push(quote!(#n: #ty));
                contract_params.push(quote!(#n: #ty));
            }
        }
        self_args.push(quote!(self.#n));
        param_names.push(n.clone());
        body_lets.push(quote!(let #n = self.#n;));
    }
    let mut shared_fields = Vec::new();
    let mut shared_allocs = Vec::new();
    let mut shared_inits = Vec::new();
    let mut shared_facts = Vec::new();
    for s in &kernel.shared {
        let n = &s.name;
        let len = proc_macro2::Literal::u64_unsuffixed(s.len);
        shared_fields.push(quote!(pub #n: &'a Buf));
        shared_allocs.push(quote!(let #n = dev.alloc_shared(#len);));
        shared_inits.push(quote!(#n: &#n));
        shared_facts.push(quote!(&& self.#n.len() == #len && self.#n.shared()));
        body_lets.push(quote!(let #n = self.#n;));
    }

    // ---- the launch contract ---------------------------------------------------------
    let mut requires: Vec<Expr> = inferred.contract.iter().map(|c| c.expr.clone()).collect();
    {
        let mut q = SpecQueries { launch: "launch", tid: None, errors: Vec::new() };
        for r in requires.iter_mut() {
            q.visit_expr_mut(r);
        }
        em.errors.append(&mut q.errors);
    }
    let mut distinct = Vec::new();
    for (i, a) in buffers.iter().enumerate() {
        for b in buffers.iter().skip(i + 1) {
            distinct.push(quote!(&& self.#a.id() != self.#b.id()));
        }
    }
    let param_bufs: Vec<_> =
        kernel.params.iter().filter(|p| p.kind == ParamKind::Buf).map(|p| p.name.clone()).collect();

    // What a launch must establish, clause by clause, each with the message a host call gets
    // when it fails it.
    let said = |text: String| proc_macro2::Literal::string(&text);
    let mut launch_requires = Vec::new();
    {
        let msg = said(format!("launch of `{}`: the grid needs at least one block", name));
        launch_requires.push(quote!(#![verifier::custom_err(#msg)] 0 < grid_dim,));
        let msg = said(format!("launch of `{}`: a block has between 1 and 1024 threads", name));
        launch_requires.push(quote!(#![verifier::custom_err(#msg)] 0 < block_dim <= 1024,));
    }
    for b in &param_bufs {
        let msg = said(format!(
            "launch of `{}`: the buffer `{}` does not belong to this device",
            name, b
        ));
        launch_requires
            .push(quote!(#![verifier::custom_err(#msg)] old(dev).allocated().contains(#b.id()),));
    }
    // Every buffer argument is a global buffer, as a pointer argument of a CUDA kernel is. The
    // kernel's shared arrays are its own (`shared_buf`), allocated by the launch; a shared
    // array has an instance per block, so one passed in from outside would be a different
    // array in every block.
    let mut global_facts = Vec::new();
    for b in &param_bufs {
        let msg = said(format!(
            "launch of `{}`: `{}` must be a global buffer (`Device::alloc`), not a shared array",
            name, b
        ));
        launch_requires.push(quote!(#![verifier::custom_err(#msg)] !#b.shared(),));
        global_facts.push(quote!(&& !self.#b.shared()));
    }
    for (i, a) in param_bufs.iter().enumerate() {
        for b in param_bufs.iter().skip(i + 1) {
            let msg =
                said(format!("launch of `{}`: `{}` and `{}` must be distinct buffers", name, a, b));
            launch_requires.push(quote!(#![verifier::custom_err(#msg)] #a.id() != #b.id(),));
        }
    }
    // A buffer of which the kernel uses a loaded value as the same for every thread of the
    // launch: no thread stores to it (and it is global, as every buffer argument is).
    let mut quiet_lemmas = Vec::new();
    for b in &proto.quiet {
        let ident = format_ident!("{}", b);
        let lemma = format_ident!("quiet__{}", b);
        let doc = format!(" No thread stores to `{}`: the kernel has no store to it.", b);
        quiet_lemmas.push(quote! {
            #[doc = #doc]
            pub proof fn #lemma(&self)
                ensures
                    forall|l: Launch, cp: nat, bp: nat, wp: nat, t: nat, i: int|
                        #![trigger self.wr(l, cp, bp, wp, t, self.#ident.id(), i)]
                        !self.pre(l) || !self.wr(l, cp, bp, wp, t, self.#ident.id(), i),
            {
            }
        });
    }
    // A shared array that only asynchronous copies store to, where the body needs that no
    // other lane of the warp stores to the cell of a load in another warp phase of the
    // load's block phase (`State::undisturbed`): a copy is declared in every warp phase, so
    // a lane that could would be in a data race with the load, and the kernel's race proof
    // excludes that.
    for b in &proto.undisturbed {
        let ident = format_ident!("{}", b);
        let lemma = format_ident!("undisturbed__{}", b);
        let doc = format!(
            " No other lane of the warp stores to a cell of `{}` in another warp phase of the block phase in which a thread loads it: every store to `{}` is an asynchronous copy, which is declared in every warp phase, and the load races with none.",
            b, b
        );
        quiet_lemmas.push(quote! {
            #[doc = #doc]
            pub proof fn #lemma(&self, st: State<Self>, i: int)
                requires
                    st.kernel == *self,
                    st.launch.wf(),
                    self.pre(st.launch),
                    st.tid < st.launch.bdim,
                    st.block_phases_only(),
                    self.rd(st.launch, st.cphase, st.bphase, st.wphase, st.tid, self.#ident.id(), i),
                ensures
                    st.undisturbed(self.#ident.id(), i),
            {
                let l = st.launch;
                let c = st.cphase;
                let b = st.bphase;
                let w = st.wphase;
                assert forall|t2: nat, q2: nat| t2 < l.bdim && t2 != st.tid && q2 != w implies
                    !#[trigger] self.wr(l, c, b, q2, t2, self.#ident.id(), i) by {
                    if self.wr(l, c, b, q2, t2, self.#ident.id(), i) {
                        assert(self.wr(l, c, b, w, t2, self.#ident.id(), i));
                        self.race_free(l, t2, c, b, w, st.tid, c, b, w, self.#ident.id(), i);
                    }
                }
            }
        });
    }
    let mut contract_fns = Vec::new();
    let mut contract_calls = Vec::new();
    for (i, (clause, written)) in requires.iter().zip(kernel.requires.iter()).enumerate() {
        // A clause about what a buffer holds is a fact about the device's memory at the
        // launch: the model asks for the precondition of a kernel only of the runs that start
        // from it (`launch_grid_v`), and so does the launch of the host (RFC 0013).
        let block = quote! {
            l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1
        };
        let asked_of = if inferred.contract[i].contents {
            quote!(#block && starts_from(l__, *old(dev)))
        } else {
            block
        };
        let f = format_ident!("contract_{}", i);
        let shown: String = crate::fmt::pretty(quote::ToTokens::to_token_stream(written))
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let doc = format!(" The clause `{}` of the launch contract.", shown);
        contract_fns.push(quote! {
            #[doc = #doc]
            pub open spec fn #f(launch: Launch #(, #contract_params)*) -> bool {
                #clause
            }
        });
        contract_calls.push(quote!(&& Self::#f(launch #(, #param_names)*)));
        let msg = said(format!(
            "launch of `{}`: the kernel requires `{}`, and this launch does not establish it for every block",
            name, shown
        ));
        launch_requires.push(quote! {
            #![verifier::custom_err(#msg)]
            forall|l__: Launch| #![trigger Self::#f(l__ #(, #param_names)*)]
                !(#asked_of) || Self::#f(l__ #(, #param_names)*),
        });
    }

    // ---- footprints: one specification function per access ---------------------------
    let mut site_fns = Vec::new();
    let mut wr_disjuncts = Vec::new();
    let mut rd_disjuncts = Vec::new();
    for s in &proto.sites {
        let f = format_ident!("{}", s.fn_name());
        let at = format_ident!("{}_at", s.fn_name());
        let vars: Vec<String> = s.binders.iter().map(|b| proto.binders[*b].name.clone()).collect();
        let var_idents: Vec<_> = vars.iter().map(|v| format_ident!("{}", v)).collect();
        // where the loop variables range, and the conditions on the path
        let mut at_conj: Vec<String> = Vec::new();
        for b in &s.binders {
            let binder = &proto.binders[*b];
            if let Some(lo) = &binder.lo {
                at_conj.push(format!("{} <= {}", em.spec(lo, None), binder.name));
            }
            if let Some(hi) = &binder.hi {
                at_conj.push(format!("{} < {}", binder.name, em.spec(hi, None)));
            }
        }
        for g in &s.guards {
            at_conj.push(em.spec(g, None));
        }
        let at_text = if at_conj.is_empty() { "true".to_string() } else { at_conj.join(" && ") };
        let at_body = em.parse(&at_text);
        let call_vars: String = vars.iter().map(|v| format!(", {}", v)).collect();
        let mut conj = vec![format!("self.{}(l, tid{})", at, call_vars), "cp == 0".to_string()];
        match &s.until {
            None => {
                conj.push(format!("bp == {}", em.spec(&s.bp, None)));
                conj.push(format!("wp == {}", em.spec(&s.wp, None)));
            }
            // a cell of an asynchronous copy: from the block phase of the issue to the block
            // phase of the wait that ends the copy, in every warp phase
            Some(until) => {
                conj.push(format!("{} <= bp", em.spec(&s.bp, None)));
                conj.push(format!("bp <= {}", em.spec(until, None)));
            }
        }
        conj.push(format!("buf == self.{}.id()", s.buf));
        match &s.index {
            Some(ix) => conj.push(format!("i == {}", em.spec(ix, None))),
            None => conj.push(format!("0 <= i && i < self.{}.len()", s.buf)),
        }
        let text = if vars.is_empty() {
            conj.join(" && ")
        } else {
            let decls: Vec<String> = vars.iter().map(|v| format!("{}: int", v)).collect();
            format!(
                "exists|{}| #![trigger self.{}(l, tid{})] {}",
                decls.join(", "),
                at,
                call_vars,
                conj.join(" && ")
            )
        };
        let body = em.parse(&text);
        let line = s.span.start().line;
        let doc = format!(
            " {} of `{}` at line {} of the kernel",
            match (s.mode, s.until.is_some()) {
                (Mode::Write, false) => "Store to a cell",
                (Mode::Read, false) => "Load from a cell",
                (Mode::Write, true) => "Asynchronous copy, while it is in flight, to a cell",
                (Mode::Read, true) => "Asynchronous copy, while it is in flight, from a cell",
            },
            s.buf,
            line
        );
        site_fns.push(quote! {
            #[doc = #doc]
            pub open spec fn #f(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
                #body
            }
            pub open spec fn #at(&self, l: Launch, tid: nat #(, #var_idents: int)*) -> bool {
                #at_body
            }
        });
        let call = quote!(|| self.#f(l, cp, bp, wp, tid, buf, i));
        if s.mode == Mode::Write {
            wr_disjuncts.push(call);
        } else {
            rd_disjuncts.push(call);
        }
    }

    // ---- schedules -------------------------------------------------------------------
    let mut sched_impls = Vec::new();
    let mut sched_fns = Vec::new();
    if !proto.block.is_empty() {
        let len = em.parse(&em.spec(&sched_len(&proto.block), None));
        let at = em.parse(&em.sched_text(&proto.block, "k", Level::Block));
        sched_impls.push(quote! {
            open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
                Seq::new((#len) as nat, |k: int| self.bsched_at(l, k))
            }
        });
        sched_fns.push(quote! {
            /// The event at position `k` of the block schedule.
            pub open spec fn bsched_at(&self, l: Launch, k: int) -> BlockEv {
                #at
            }
        });
    }
    if !proto.warp.is_empty() {
        let len = em.parse(&em.spec(&sched_len(&proto.warp), Some("warp")));
        let at = em.parse(&em.sched_text(&proto.warp, "k", Level::Warp));
        sched_impls.push(quote! {
            open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
                Seq::new((#len) as nat, |k: int| self.wsched_at(l, warp, k))
            }
        });
        sched_fns.push(quote! {
            /// The event at position `k` of the schedule of warp `warp`.
            pub open spec fn wsched_at(&self, l: Launch, warp: nat, k: int) -> WarpEv {
                #at
            }
        });
    }

    // ---- the host side ---------------------------------------------------------------
    let allocated_after = if kernel.shared.is_empty() {
        quote!(final(dev).allocated() == old(dev).allocated())
    } else {
        // (`==>` cannot be written in `quote!`: the tokens `==` and `>` would not be rejoined)
        quote!(forall|id: nat| #![trigger final(dev).allocated().contains(id)]
            !old(dev).allocated().contains(id) || final(dev).allocated().contains(id))
    };
    let launch_doc = format!(
        " `{}<<<grid_dim, block_dim>>>(..)`: launch the kernel on a grid of `grid_dim` blocks of `block_dim` threads.",
        name
    );

    // ---- values (RFC 0007) ---------------------------------------------------------
    // What the stores leave in memory, as the promise of every block phase, and what the
    // launch leaves on the device, as its postcondition. None of it is trusted.
    let mut value_fns = Vec::new();
    let mut value_impls = Vec::new();
    let mut post_clauses: Vec<Expr> = Vec::new();
    let mut post_proofs: Vec<Expr> = Vec::new();
    let values_doc = match &inferred.values {
        Ok(plan) if !plan.underived.is_empty() => {
            let mut bufs: Vec<&str> =
                plan.underived.iter().map(|(k, _)| plan.stores[*k].buf.as_str()).collect();
            bufs.dedup();
            let named: Vec<String> = bufs.iter().map(|b| format!("`{}`", b)).collect();
            format!(
                " The kernel has a loop with barriers: what its rounds leave in {} is not derived (the kernel has {}). Its postcondition says what an `ensures` of the kernel says, and that every buffer argument the kernel has no store to holds what it held.",
                named.join(", "),
                plan.underived[0].1
            )
        }
        Ok(_) => " Its postcondition says, for every store of the kernel to a buffer argument, what the device holds in the cell that thread `t__` of block `b__` stores to, in terms of the device before the launch (`assert(K::BUF_cell(b, t))` asks it about one cell), and that every other cell of the buffer arguments holds what it held.".to_string(),
        Err(why) => format!(" Its postcondition says that a buffer argument the kernel has no store to holds what it held. It says nothing about the buffers the kernel stores to: the kernel has {}.", why),
    };
    if let Ok(plan) = &inferred.values {
        let binders = &proto.binders;
        let var_name = |v: usize| binders[v].name.clone();
        // a value in the postcondition of `launch`: the launch is `l__` (replaced by plain
        // names below), the thread `t__`, the parameters by name, a loop variable by its name
        let host_names =
            Names { launch: "l__", tid: "t__", warp: None, var: &var_name, param_prefix: "" };
        let host = |s: &Sym| sym::verus(s, &host_names);
        // the same inside a lemma of the kernel type: the parameters are fields
        let inside_names =
            Names { launch: "l__", tid: "t__", warp: None, var: &var_name, param_prefix: "self." };
        let inside = |s: &Sym| sym::verus(s, &inside_names);
        let mut mine_clauses: Vec<String> = Vec::new();
        for s in &plan.stores {
            let vars: Vec<String> = s.binders.iter().map(|b| var_name(*b)).collect();
            let var_idents: Vec<_> = vars.iter().map(|v| format_ident!("{}", v)).collect();
            let call_vars: String = vars.iter().map(|v| format!(", {}", v)).collect();
            let val = format_ident!("val_{}", s.site);
            let alone = format_ident!("alone_{}", s.site);
            let wr_k = format_ident!("wr_{}", s.site);
            let b = format_ident!("{}", s.buf);
            let value = em.parse(&em.spec_u32(&s.value));
            let line = proto.sites[s.site].span.start().line;
            // The warp phase in which the thread's store meets an access of another thread
            // in warp phase `q2`: its own, and for an asynchronous copy, which is declared
            // in every warp phase, that one.
            let meets = if proto.sites[s.site].until.is_some() { quote!(q2) } else { quote!(0) };
            let doc = format!(
                " What the store to `{}` at line {} of the kernel stores, as a function of the storing thread{}.",
                s.buf,
                line,
                if vars.is_empty() { "" } else { " and of the iteration" }
            );
            value_fns.push(quote! {
                #[doc = #doc]
                pub open spec fn #val(&self, l: Launch, tid: nat #(, #var_idents: int)*) -> u32 {
                    #value
                }

                /// The thread of that store is the only thread of its block that may store to
                /// the cell in block phase `bp`: the kernel's race proof.
                pub proof fn #alone(&self, l: Launch, tid: nat, bp: nat, i: int)
                    requires
                        l.wf(),
                        self.pre(l),
                        tid < l.bdim,
                        self.#wr_k(l, 0, bp, 0, tid, self.#b.id(), i),
                    ensures
                        sole_writer(*self, l, 0, bp, tid, self.#b.id(), i),
                {
                    assert(self.wr(l, 0, bp, 0, tid, self.#b.id(), i));
                    assert forall|t2: nat, q2: nat| t2 < l.bdim && t2 != tid implies !#[trigger] self.wr(l, 0, bp, q2, t2, self.#b.id(), i) by {
                        if self.wr(l, 0, bp, q2, t2, self.#b.id(), i) {
                            self.race_free(l, tid, 0, bp, #meets, t2, 0, bp, q2, self.#b.id(), i);
                        }
                    }
                }
            });
            // The same thread's store is what the cell holds when the block phase is over:
            // the model's `step`, the race proof and the promise of the phase, in one
            // lemma, so that a proof that needs the cell asks one question.
            let held = format_ident!("held_{}", s.site);
            let is_this = if proto.sites[s.site].until.is_some() || !vars.is_empty() {
                em.parse(&format!(
                    "self.wr_{k}_at(l, tid{call_vars}) && bp == {bp} && i == {idx}",
                    k = s.site,
                    bp = em.spec(&s.bp, None),
                    idx = em.spec(&s.index, None)
                ))
            } else {
                em.parse("true")
            };
            value_fns.push(quote! {
                /// When that block phase is over, the cell holds what the thread stored there.
                pub proof fn #held(&self, l: Launch, tid: nat, bp: nat, i: int #(, #var_idents: int)*)
                    requires
                        l.wf(),
                        self.pre(l),
                        tid < l.bdim,
                        self.#wr_k(l, 0, bp, 0, tid, self.#b.id(), i),
                        #is_this,
                        step(*self, l, 0, bp, self.#b.id(), i),
                    ensures
                        l.run.at(self.#b.id(), i, 0, (bp + 1) as nat) == self.#val(l, tid #(, #var_idents)*),
                {
                    self.#alone(l, tid, bp, i);
                    assert(self.wr(l, 0, bp, 0, tid, self.#b.id(), i));
                    assert(self.mine(l, tid, bp, self.#b.id(), i, l.run.at(self.#b.id(), i, 0, (bp + 1) as nat)));
                }
            });
            mine_clauses.push(if proto.sites[s.site].until.is_some() && vars.is_empty() {
                // an asynchronous copy is the thread's store in the block phase of the wait
                // that ends it; before, its cell is declared and holds anything
                format!(
                    "(self.wr_{k}_at(l, tid) && bp == {bp} && buf == self.{buf}.id() && i == {idx} ==> v == self.val_{k}(l, tid))",
                    k = s.site,
                    bp = em.spec(&s.bp, None),
                    buf = s.buf,
                    idx = em.spec(&s.index, None)
                )
            } else if vars.is_empty() {
                format!(
                    "(self.wr_{k}(l, 0, bp, 0, tid, buf, i) ==> v == self.val_{k}(l, tid))",
                    k = s.site
                )
            } else {
                let decls: Vec<String> = vars.iter().map(|v| format!("{}: int", v)).collect();
                format!(
                    "(forall|{decls}| #![trigger self.wr_{k}_at(l, tid{call_vars})] self.wr_{k}_at(l, tid{call_vars}) && bp == {bp} && buf == self.{buf}.id() && i == {idx} ==> v == self.val_{k}(l, tid{call_vars}))",
                    decls = decls.join(", "),
                    k = s.site,
                    bp = em.spec(&s.bp, None),
                    buf = s.buf,
                    idx = em.spec(&s.index, None)
                )
            });
        }
        let mine_body = em.parse(&if mine_clauses.is_empty() {
            "true".to_string()
        } else {
            mine_clauses.join(" && ")
        });
        value_fns.push(quote! {
            /// What the stores of thread `tid` in block phase `bp` promise for cell (buf, i):
            /// if one of them is to that cell, the cell holds the value of that store.
            pub open spec fn mine(&self, l: Launch, tid: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
                #mine_body
            }
        });
        let next_body = em.parse(
            "forall|t__: nat, q__: nat| #![trigger self.wr(l, cp, bp, q__, t__, buf, i)] t__ < l.bdim && self.wr(l, cp, bp, q__, t__, buf, i) ==> self.mine(l, t__, bp, buf, i, v)",
        );
        value_impls.push(quote! {
            /// The promise of every block phase: a cell holds what the stores of every thread
            /// that may store to it promise (`mine`).
            open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
                #next_body
            }
        });
        // The postcondition speaks about the block and the thread by plain names
        // (`grid_dim`, `b__`, `block_dim`, `t__`), not through a `Launch` value: a host
        // instantiates it with literals, and the solver then computes a product such as
        // `block_dim * block_idx` on two numbers. (Through the fields of a value it is a
        // product of two terms that happen to be known, which the solver does not always
        // work out.)
        let plain = |text: String, mem: &str| -> String {
            text.replace("(l__.bdim as int)", "(block_dim as int)")
                .replace("(l__.bidx as int)", "(b__ as int)")
                .replace("(l__.gdim as int)", "(grid_dim as int)")
                .replace(&format!("{}.mem(", sym::MEM0), &format!("{}.mem(", mem))
        };
        // The proofs of the clauses about the cells of one buffer, until the last of them:
        // of each its conditions, its claim and its steps.
        let mut of_group: std::collections::BTreeMap<String, Vec<(String, String, String)>> =
            std::collections::BTreeMap::new();
        for o in &plan.outputs {
            let s = &plan.stores[o.store];
            let vars: Vec<String> = s.binders.iter().map(|b| var_name(*b)).collect();
            let var_idents: Vec<_> = vars.iter().map(|v| format_ident!("{}", v)).collect();
            let call_vars: String = vars.iter().map(|v| format!(", {}", v)).collect();
            let decl_vars: String = vars.iter().map(|v| format!(", {}: int", v)).collect();
            let p = format_ident!("{}", s.buf);
            let cell = format_ident!("{}_cell", s.buf);
            // The stores of a thread to this buffer (several of one block phase are stores
            // to different cells, RFC 0012): one name asks `launch` about the cells of
            // all of them, and each has its lemma.
            let group: Vec<&Output> =
                plan.outputs.iter().filter(|x| plan.stores[x.store].buf == s.buf).collect();
            let first_of_group = std::ptr::eq(group[0], o);
            let last_of_group = std::ptr::eq(group[group.len() - 1], o);
            let holds = if group.len() == 1 {
                format_ident!("{}_holds", s.buf)
            } else {
                format_ident!("{}_holds_{}", s.buf, s.site)
            };
            let conj = |f: &dyn Fn(&Sym) -> String| -> String {
                if o.stored.is_empty() {
                    "true".to_string()
                } else {
                    o.stored.iter().map(f).collect::<Vec<_>>().join(" && ")
                }
            };
            // inside the lemma of the kernel type: about one block `l__`
            let stored_in = em.parse(&conj(&inside));
            // A cell of a buffer of floats that holds the bits of a float the kernel computed
            // is stated as the float with its bits, and its value as a float (RFC 0011).
            // Bits that no operation on floats computed (a copy of another cell, an integer
            // read as a float) are stated as bits: that says more, and a host that reads
            // the cell as a float has the float of those bits.
            let float_cell = kernel.is_float_buf(&s.buf) && matches!(o.value, Sym::Bits(_));
            let as_float = sym::of_bits(o.value.clone());
            let (fo, fc) = if float_cell { ("f32_of_bits(", ")") } else { ("", "") };
            let cell_in = em.parse(&format!(
                "{fo}after__.mem(self.{}.id(), {}){fc}",
                s.buf,
                inside(&o.index)
            ));
            let value_in = em.parse(&if float_cell {
                inside(&as_float)
            } else {
                sym::verus_u32(&o.value, &inside_names)
            });
            // a block phase as an argument of the model's functions
            let phase = |bp: &Sym| match bp.as_int() {
                Some(k) => k.to_string(),
                None => format!("(({}) as nat)", inside(bp)),
            };
            let mut steps = String::from("{ ");
            for st in &o.steps {
                match st {
                    Step::Stored { site, buf, bp, thread, index, vars } => {
                        let (t, i) = (inside(thread), inside(index));
                        let bp = phase(bp);
                        if !vars.is_empty() {
                            let vs: String =
                                vars.iter().map(|v| format!(", {}", inside(v))).collect();
                            steps.push_str(&format!(
                                "assert(self.wr_{site}_at(l__, ({t}) as nat{vs})); "
                            ));
                        }
                        steps.push_str(&format!(
                            "assert(self.wr_{site}(l__, 0, {bp}, 0, ({t}) as nat, self.{buf}.id(), {i})); assert(self.wr(l__, 0, {bp}, 0, ({t}) as nat, self.{buf}.id(), {i})); self.alone_{site}(l__, ({t}) as nat, {bp}, {i}); assert(step(*self, l__, 0, {bp}, self.{buf}.id(), {i})); "
                        ));
                    }
                    Step::Kept { buf, bp, index } => {
                        let i = inside(index);
                        steps.push_str(&format!(
                            "assert(step(*self, l__, 0, {bp}, self.{buf}.id(), {i})); "
                        ));
                    }
                    Step::Untouched { buf, bp, index } => {
                        let i = inside(index);
                        let msg = format!(
                            "the kernel inference takes the cell of `{buf}` that the store to `{}` at line {} loaded, at an index loaded from another buffer, to be as it was before the block stored to `{buf}` (the stores to `{buf}` name their cells by other loads); that no thread of the block stores to that cell could not be shown from what the kernel requires",
                            s.buf,
                            proto.sites[s.site].span.start().line
                        );
                        steps.push_str(&format!(
                            "#[verifier::custom_err({msg:?})] assert(no_writer(*self, l__, 0, {bp}, self.{buf}.id(), {i})); assert(step(*self, l__, 0, {bp}, self.{buf}.id(), {i})); "
                        ));
                    }
                }
            }
            steps.push_str(&format!(
                "lemma_owner_alone(*self, l__, 0, {}, 0, t__, self.{}.id(), {}); ",
                phase(&s.bp),
                s.buf,
                inside(&s.index)
            ));
            // A float that was stored as its bits and is read back from them, by a load of
            // the kernel or by this statement: the model's lemma.
            let mut round_trips: Vec<&Sym> = o.floats.iter().collect();
            if let (true, Sym::Bits(f)) = (float_cell, &o.value) {
                round_trips.push(f);
            }
            for f in round_trips {
                steps.push_str(&format!("lemma_f32_of_its_bits({}); ", inside(f)));
            }
            // What a loop invariant says of a local, with a cell before the launch inside a
            // closure: the closure over the launch's memory and the one over the device are
            // the same function.
            for (in_kernel, on_host) in &o.same {
                let (Sym::Spec(tk, ak), Sym::Spec(th, ah)) = (in_kernel, on_host) else { continue };
                let names = Names {
                    launch: "l__",
                    tid: "t__",
                    warp: None,
                    var: &var_name,
                    param_prefix: "self.",
                };
                for (ck, ch) in closures(tk).iter().zip(closures(th).iter()) {
                    if sym::template_has(ck, sym::STABLE) || sym::template_has(ck, sym::AT) {
                        steps.push_str(&format!(
                            "assert(({}) =~= ({})); ",
                            sym::expand(ck, ak, &names),
                            sym::expand(ch, ah, &names)
                        ));
                    }
                }
            }
            steps.push('}');
            let steps = em.parse(&steps);
            // (a step that the contract has to give: its failure is reported at the store)
            let steps = if o.steps.iter().any(|st| matches!(st, Step::Untouched { .. })) {
                crate::infer::respan(quote!(#steps), proto.sites[s.site].span)
            } else {
                quote!(#steps)
            };
            let line = proto.sites[s.site].span.start().line;
            let cell_doc = if group.len() == 1 {
                format!(
                    " A name for the cell of `{}` that thread `t__` of block `b__` stores to{} (line {} of the kernel): `assert` it to ask the postcondition of `launch` about that cell.",
                    s.buf,
                    if vars.is_empty() { "" } else { " in one iteration" },
                    line
                )
            } else {
                let lines: Vec<String> = group
                    .iter()
                    .map(|x| proto.sites[plan.stores[x.store].site].span.start().line.to_string())
                    .collect();
                format!(
                    " A name for the cells of `{}` that thread `t__` of block `b__` stores to (lines {} of the kernel): `assert` it to ask the postcondition of `launch` about those cells.",
                    s.buf,
                    lines.join(", ")
                )
            };
            if first_of_group {
                value_fns.push(quote! {
                    #[doc = #cell_doc]
                    pub open spec fn #cell(b__: nat, t__: nat #(, #var_idents: int)*) -> bool {
                        true
                    }
                });
            }
            value_fns.push(quote! {
                /// The cell on the device after the launch, for thread `t__` of block `l__`: the
                /// store of the thread, the stores of earlier phases that its value was loaded
                /// from, and Condition 1 between blocks. `mem0__` is the device before.
                pub proof fn #holds(&self, l__: Launch, mem0__: Device, after__: Device, t__: nat #(, #var_idents: int)*)
                    requires
                        l__.wf(),
                        self.pre(l__),
                        t__ < l__.bdim,
                        block_ran(*self, l__, mem0__, after__),
                        #(mem0__.allocated().contains(self.#param_bufs.id()),)*
                        #(after__.allocated().contains(self.#param_bufs.id()),)*
                        #stored_in,
                    ensures
                        #cell_in == #value_in,
                #steps
            });
            // on the host's side
            let clause = |mem: &str| -> (String, String, String) {
                (
                    plain(conj(&host), mem),
                    plain(host(&o.index), mem),
                    plain(
                        if float_cell {
                            host(&as_float)
                        } else {
                            sym::verus_u32(&o.value, &host_names)
                        },
                        mem,
                    ),
                )
            };
            let (st, ix, va) = clause("(*old(dev))");
            post_clauses.push(em.parse(&format!(
                "forall|b__: nat, t__: nat{decl_vars}| #![trigger Self::{cell}(b__, t__{call_vars})] Self::{cell}(b__, t__{call_vars}) && b__ < grid_dim && t__ < block_dim && ({st}) ==> {fo}final(dev).mem({p}.id(), {ix}){fc} == {va}"
            )));
            let (st, ix, va) = clause("mem0__");
            // The lemma is asked about the device as it was when the launch began. With an
            // invariant's expression in the value it is asked about the device before the
            // shared arrays were allocated (the same for the block: no buffer argument
            // changed), so that a closure over that device is the term of the postcondition.
            let call = if o.same.is_empty() {
                format!(
                    "k__.{holds}(block_of(run__@, grid_dim as nat, b__, block_dim as nat), before__, *dev, t__{call_vars});"
                )
            } else {
                format!(
                    "let l__ = block_of(run__@, grid_dim as nat, b__, block_dim as nat); assert(block_ran(k__, l__, mem0__, *dev)); k__.{holds}(l__, mem0__, *dev, t__{call_vars});"
                )
            };
            // One proof for the cells of the buffer that a thread stores to, where the
            // clauses are about the same thread: what the model says of the block
            // (`block_ran`) is then taken once for them. With a proof for each cell the
            // solver matched the model's statements about the memory of the device against
            // the cells of every proof, and a kernel with two results of a multiply-accumulate
            // had a launch over the budget of `gpu/x step quant`.
            let together =
                group.len() > 1 && group.iter().all(|x| plan.stores[x.store].binders == s.binders);
            if together {
                let claim = format!("{fo}dev.mem({p}.id(), {ix}){fc} == {va}");
                let proofs = of_group.entry(s.buf.clone()).or_default();
                proofs.push((st, claim, call));
                if last_of_group {
                    let claims: Vec<String> = proofs
                        .iter()
                        .map(|(st, claim, _)| format!("(({st}) ==> {claim})"))
                        .collect();
                    let steps: String = proofs
                        .iter()
                        .map(|(st, _, call)| format!("if {st} {{ {call} }} "))
                        .collect();
                    post_proofs.push(em.parse(&format!(
                        "{{ assert forall|b__: nat, t__: nat{decl_vars}| #[trigger] Self::{cell}(b__, t__{call_vars}) && b__ < grid_dim && t__ < block_dim implies {} by {{ {steps} }} }}",
                        claims.join(" && ")
                    )));
                }
            } else {
                post_proofs.push(em.parse(&format!(
                    "{{ assert forall|b__: nat, t__: nat{decl_vars}| #[trigger] Self::{cell}(b__, t__{call_vars}) && b__ < grid_dim && t__ < block_dim && ({st}) implies {fo}dev.mem({p}.id(), {ix}){fc} == {va} by {{ {call} }} }}"
                )));
            }
            // A cell of the buffer that no thread stores to holds what it held: said once
            // for the buffer, of the cells of all its stores. (For a store in a loop this is
            // not said yet, nor for a buffer with a store whose cell is not derived.)
            let all: Vec<&Store> = plan.stores.iter().filter(|x| x.buf == s.buf).collect();
            if !last_of_group
                || all.len() != group.len()
                || all.iter().any(|x| !x.binders.is_empty())
            {
                continue;
            }
            // (the stores to the buffer are those of `group`: each has its output, with its
            // index and its conditions over the device before the launch)
            let guards = |x: &Output, mem: &str| -> String {
                if x.guards.is_empty() {
                    "true".to_string()
                } else {
                    plain(x.guards.iter().map(&host).collect::<Vec<_>>().join(" && "), mem)
                }
            };
            // Of the thread `t__` of block `b__`: no store of it is to cell `i__`. The thread
            // is named by a function of its own, not by the name of the cells. To show the
            // clause of one cell the solver takes a thread of which it knows nothing; under
            // the name of the cells that thread asked the clauses above about its cells,
            // each a cell of the buffer to ask this clause about, and so on without end. What
            // a host then cost the solver depended on the solver's seed.
            let other = format_ident!("{}_other__", s.buf);
            value_fns.push(quote! {
                #[doc(hidden)]
                pub open spec fn #other(b__: nat, t__: nat) -> bool {
                    true
                }
            });
            let elsewhere = |mem: &str| -> String {
                let named = format!("Self::{other}(b__, t__) && b__ < grid_dim && t__ < block_dim");
                match group.as_slice() {
                    [x] => format!(
                        "{named} && ({}) ==> {} != i__",
                        guards(x, mem),
                        plain(host(&x.index), mem)
                    ),
                    several => {
                        let each: Vec<String> = several
                            .iter()
                            .map(|x| {
                                format!(
                                    "(({}) ==> {} != i__)",
                                    guards(x, mem),
                                    plain(host(&x.index), mem)
                                )
                            })
                            .collect();
                        format!("{named} ==> {}", each.join(" && "))
                    }
                }
            };
            let no_store = elsewhere("(*old(dev))");
            post_clauses.push(em.parse(&format!(
                "forall|i__: int| #![trigger final(dev).mem({p}.id(), i__)] (forall|b__: nat, t__: nat| #![trigger Self::{other}(b__, t__)] {no_store}) ==> final(dev).mem({p}.id(), i__) == old(dev).mem({p}.id(), i__)"
            )));
            let no_store = elsewhere("mem0__");
            post_proofs.push(em.parse(&format!(
                "{{ assert forall|i__: int| (forall|b__: nat, t__: nat| #![trigger Self::{other}(b__, t__)] {no_store}) implies #[trigger] dev.mem({p}.id(), i__) == mem0__.mem({p}.id(), i__) by {{ assert forall|b__: nat| b__ < grid_dim implies never_writes(k__, #[trigger] block_of(run__@, grid_dim as nat, b__, block_dim as nat), {p}.id(), i__) by {{ assert forall|c__: nat, p__: nat, q__: nat, t__: nat| t__ < block_dim implies !#[trigger] k__.wr(block_of(run__@, grid_dim as nat, b__, block_dim as nat), c__, p__, q__, t__, {p}.id(), i__) by {{ assert(Self::{other}(b__, t__)); }} }} }} }}"
            )));
        }
    }
    // ---- the multiply-accumulates of the tensor cores (RFC 0012) --------------------
    // For each whose words the kernel states of every lane: the word of a thread, the
    // element of the result as the device's function of the words of the warp, the lemma
    // that the model's result is that, and in `mma_inv` what every lane supplies.
    let mut mma_fns = Vec::new();
    if let Ok(plan) = &inferred.values {
        let binders = &proto.binders;
        let var_name = |v: usize| binders[v].name.clone();
        // in the kernel, for the launch `l` and the warp `warp` (where an instruction is and
        // under which conditions is the same for every lane of a warp: no thread is named)
        let names = Names {
            launch: "l",
            tid: "(warp * 32)",
            warp: Some("warp"),
            var: &var_name,
            param_prefix: "self.",
        };
        // The tiles that copies stage: one lemma each, for every load from it.
        let mut tiles: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
        // The loads of a cell of a copy of 16 bytes that depends on the thread (RFC 0015).
        for (j, s) in plan.staged.iter().enumerate() {
            if s.origin.tile.is_some() {
                if tiles.insert(s.origin.sites[0]) {
                    mma_fns.extend(tile_lemma(&mut em, &s.origin, s.span));
                }
                continue;
            }
            // (a word of a multiply-accumulate has the lemma of its instruction)
            let of_a_product = |m: &crate::mma::Mma| {
                m.words.is_some() && m.looped().is_some() && m.origins.contains(&s.origin)
            };
            if plan.mmas.iter().any(of_a_product) {
                continue;
            }
            let round = Some((s.binder, &s.lo, &s.hi));
            let name = format!("staged_{}", j);
            let uses = ("here", "it");
            mma_fns.extend(from_lemma(&mut em, &name, &s.origin, s.span, &[], round, uses));
        }
        let mut said: Vec<String> = Vec::new();
        for m in &plan.mmas {
            let Some(words) = &m.words else { continue };
            let sig = Sig::stated(kernel, m, words);
            let line = m.span.start().line;
            let params: Vec<TokenStream> = sig
                .params()
                .iter()
                .map(|(n, ty)| format!("{}: {}", n, ty).parse().expect("a parameter"))
                .collect();
            for item in sig.items(words, m.acc.as_ref(), line) {
                let f = format_ident!("{}", sig.item(item.what));
                let last: TokenStream = item.last.parse().expect("parameters");
                let ty: TokenStream = item.ty.parse().expect("a type");
                let decreases: TokenStream = match &item.decreases {
                    Some(d) => format!("decreases {}", d).parse().expect("what decreases"),
                    None => TokenStream::new(),
                };
                let body = em.parse(&item.body);
                let doc = &item.doc;
                // An element of the result is folded: a lemma that needs what it is made
                // of opens it (`reveal`), and a host that names a cell holding one does
                // not have the definition in its query.
                let folded =
                    if item.folded { quote!(#[verifier::opaque]) } else { TokenStream::new() };
                mma_fns.push(quote! {
                    #[doc = #doc]
                    #folded
                    pub open spec fn #f(#(#params,)* #last) -> #ty
                        #decreases
                    {
                        #body
                    }
                });
            }
            // What a cell that a word was loaded from holds where an asynchronous copy of the
            // block phase before left it (`mma::Origin::value`).
            for (j, o) in m.origins.iter().enumerate() {
                if o.tile.is_some() {
                    if tiles.insert(o.sites[0]) {
                        mma_fns.extend(tile_lemma(&mut em, o, m.span));
                    }
                    continue;
                }
                let round = m.looped();
                let name = format!("mma_{}_from_{}", m.id, j);
                let uses = ("for this multiply-accumulate", "a word of this instruction");
                mma_fns.extend(from_lemma(&mut em, &name, o, m.span, &m.guards, round, uses));
            }
            let (prefix, args) = sig.prefix();
            let prefix = sym::expand(&prefix, &args, &names);
            let guards: Vec<String> = m.guards.iter().map(|g| sym::verus(g, &names)).collect();
            let when: Vec<Expr> = guards.iter().map(|g| em.parse(g)).collect();
            let also: String = guards.iter().map(|g| format!(" && {}", g)).collect();
            let kept = format_ident!("{}", sig.item("kept"));
            let doc = format!(
                " Every lane of the warp supplied what `mma_inv` says (the model gives this to a lane after the instruction): the device then computed `{}`.",
                sig.item("d")
            );
            let Some((binder, lo, end)) = m.looped() else {
                let pos = match m.pos.as_int() {
                    Some(k) => k.to_string(),
                    None => format!("(({}) as nat)", sym::verus(&m.pos, &names)),
                };
                let all = em.parse(&format!(
                    "forall|lane: nat, slot: nat| lane < 32 && slot < 10 ==> self.mma_inv(l, warp, {pos}, lane, slot, #[trigger] l.run.mma_operand(warp, {pos}, lane, slot))"
                ));
                let computed = em.parse(&format!(
                    "mma_d(l.run, warp, {pos}, r, j) == Self::{}({prefix}warp, r, j)",
                    sig.item("d")
                ));
                let proof = em.parse(&sig.kept_proof(&prefix, &pos, None));
                mma_fns.push(quote! {
                    #[doc = #doc]
                    pub proof fn #kept(&self, l: Launch, warp: nat, r: int, j: int)
                        requires
                            0 <= r < 16,
                            0 <= j < 8,
                            #(#when,)*
                            #all,
                        ensures
                            #computed,
                    #proof
                });
                said.push(format!(
                    "(pos == {pos}{also} ==> v == Self::{}({prefix}warp * 32 + lane, slot))",
                    sig.item("word")
                ));
                continue;
            };
            // In a loop: the same of the iteration in which the loop variable is `v`,
            // where the warp is at position `pos`. The positions of two iterations are
            // `step` apart, so the position says which iteration it is.
            let of_v = |_: usize| "v".to_string();
            let at_v = Names {
                launch: "l",
                tid: "(warp * 32)",
                warp: Some("warp"),
                var: &of_v,
                param_prefix: "self.",
            };
            // The position is `rest + step * (v - lo + skipped) + offset`: the iteration and the
            // place in it are the quotient and the remainder of one division, the same for
            // every instruction of the loop. (With a division for each, the body of a loop
            // with three instructions and eight shuffles took 11.2 units of the solver on
            // average over 72 seeds and 27.4 at most; so, 9.4 and 16.7.)
            let step = sym::var_coeff(&m.pos, binder).unwrap_or(1);
            let first = m.pos.subst(binder, lo);
            let constant = sym::polynomial(&first).map_or(0, |(k, _)| k);
            let (skipped, offset) = (constant.div_euclid(step), constant.rem_euclid(step));
            let place_in = match sym::sub(first, sym::int(constant)) {
                rest if rest.as_int() == Some(0) => "(pos as int)".to_string(),
                rest => format!("((pos as int) - {})", sym::verus(&rest, &names)),
            };
            let skipped = if skipped == 0 { String::new() } else { format!(" - {}int", skipped) };
            let (lo, end) = (sym::verus(lo, &names), sym::verus(end, &names));
            let range = em.parse(&format!("{lo} <= v < {end}"));
            let place = em.parse(&format!("pos == {}", sym::verus(&m.pos, &at_v)));
            let all = em.parse(
                "forall|lane: nat, slot: nat| lane < 32 && slot < 10 ==> self.mma_inv(l, warp, pos, lane, slot, #[trigger] l.run.mma_operand(warp, pos, lane, slot))",
            );
            let computed = em.parse(&format!(
                "mma_d(l.run, warp, pos, r, j) == Self::{}({prefix}v, warp, r, j)",
                sig.item("d")
            ));
            let proof = em.parse(&sig.kept_proof(&format!("{prefix}v, "), "pos", m.acc.as_ref()));
            mma_fns.push(quote! {
                #[doc = #doc]
                pub proof fn #kept(&self, l: Launch, v: int, pos: nat, warp: nat, r: int, j: int)
                    requires
                        #range,
                        #place,
                        0 <= r < 16,
                        0 <= j < 8,
                        #(#when,)*
                        #all,
                    ensures
                        #computed,
                #proof
            });
            // The register at the head of the next iteration is the lane's fragment of that
            // result. Stated here, where the definition of an element is open: in the body
            // it is folded, and `mma_K_acc` reaches it through the recursion.
            // (what every lane supplies there: the position says which iteration it is)
            said.push(format!(
                "({{ let v__: int = {lo} + {place_in} / {step}int{skipped}; ({place_in} % {step}int == {offset} && {lo} <= v__ && v__ < {end}{also}) ==> v == Self::{}({prefix}v__, warp * 32 + lane, slot) }})",
                sig.item("word")
            ));
            // (an instruction that accumulates into no register: nothing goes to the next
            // iteration)
            let Some(acc) = &m.acc else { continue };
            if let (Some(_), Some(c)) = (&acc.next, &plan.carried) {
                // (a register that the loop carries: what it holds next is by `mma_K_acc_is`)
                for l in sig.acc_lemmas(words, acc, c) {
                    mma_fns.push(lemma_tokens(&mut em, &params, &l));
                }
                continue;
            }
            let carried = format_ident!("{}", sig.item("carried"));
            let next = em.parse(&format!(
                "Self::{}({prefix}v + 1, tid, e) == Self::{}({prefix}v, tid / 32, mma_row(tid % 32, e), mma_col(tid % 32, e))",
                sig.item("acc"),
                sig.item("d")
            ));
            let from = em.parse(&format!("{lo} <= v"));
            let open = em.parse(&format!("{{ reveal({}::{}); }}", kernel.name, sig.item("d")));
            mma_fns.push(quote! {
                /// What the register holds at the head of the next iteration: the lane's
                /// fragment of what the instruction computed in this one.
                pub proof fn #carried(&self, l: Launch, v: int, tid: nat, e: nat)
                    requires
                        #from,
                    ensures
                        #next,
                #open
            });
        }
        if !said.is_empty() {
            let body = em.parse(&said.join(" && "));
            value_impls.push(quote! {
                /// What every lane supplies to a multiply-accumulate: each lane proves it of
                /// its own ten words and may assume it of the words of the other lanes.
                open spec fn mma_inv(&self, l: Launch, warp: nat, pos: nat, lane: nat, slot: nat, v: u32) -> bool {
                    #body
                }
            });
        }
        // The locals that a loop carries (RFC 0015, stage 3): a function for each float,
        // one for what a thread supplies to each shuffle, the lemmas that open them, and in
        // `operand_inv` what every lane supplies to a shuffle.
        if let Some(c) = &plan.carried {
            let sig = Sig::carried(kernel, c);
            let params: Vec<TokenStream> = sig
                .params()
                .iter()
                .map(|(n, ty)| format!("{}: {}", n, ty).parse().expect("a parameter"))
                .collect();
            for named in sig.carried_items(c) {
                let f = format_ident!("{}", named.name);
                let item = &named.item;
                let last: TokenStream = item.last.parse().expect("parameters");
                let ty = format_ident!("{}", item.ty);
                let decreases: TokenStream = match &item.decreases {
                    Some(d) => format!("decreases {}", d).parse().expect("what decreases"),
                    None => TokenStream::new(),
                };
                let body = em.parse(&item.body);
                let doc = &item.doc;
                mma_fns.push(quote! {
                    #[doc = #doc]
                    #[verifier::opaque]
                    pub open spec fn #f(#(#params,)* #last) -> #ty
                        #decreases
                    {
                        #body
                    }
                });
            }
            for l in sig.carried_lemmas(c) {
                mma_fns.push(lemma_tokens(&mut em, &params, &l));
            }
            if !c.shuffles.is_empty() {
                // (`==>` cannot be written in `quote!`)
                let within = em.parse(
                    "{ let x__ = lane as u32; assert(x__ < 32 && mask < 32 ==> (x__ ^ mask) < 32) by (bit_vector); }",
                );
                mma_fns.push(quote! {
                    /// The lane that a shuffle by a mask below 32 names is a lane of the warp.
                    pub proof fn xor_in_warp(lane: nat, mask: u32)
                        requires
                            lane < 32,
                            mask < 32,
                        ensures
                            xor_lane(lane, mask) < 32,
                    #within
                });
                let (prefix, args) = sig.prefix();
                let prefix = sym::expand(&prefix, &args, &names);
                let said = |n: usize| {
                    let sh = c.shuffles.iter().find(|sh| sh.id == n)?;
                    Some(format!(
                        "v == f32_to_bits(Self::{}({prefix}{}, warp * 32 + lane))",
                        crate::mma::shfl_name(sh.id),
                        var_name(c.binder)
                    ))
                };
                let text = em.operand_text(&proto.warp, "k", &mut 0, &said);
                let body = em.parse(&format!("{{ let k: int = pos as int; {} }}", text));
                value_impls.push(quote! {
                    /// What every lane supplies to a shuffle: each lane proves it of its own
                    /// operand and may assume it of the operand of the lane it reads. By the
                    /// position in the schedule of the warp, as `wsched_at`.
                    open spec fn operand_inv(&self, l: Launch, warp: nat, pos: nat, lane: nat, v: u32) -> bool {
                        #body
                    }
                });
            }
        }
    }
    // What the author states of a block (`crate::ensures`).
    let mut ensures_doc = String::new();
    if let Some(first) = kernel.ensures.first() {
        match &inferred.values {
            Ok(plan) => {
                let mut e = crate::ensures::emit(kernel, proto, plan, &mut em.errors);
                value_fns.append(&mut e.fns);
                post_clauses.append(&mut e.post);
                post_proofs.append(&mut e.proofs);
                ensures_doc = format!(
                    " For every block `b__` of the grid it says what the `ensures` of the kernel says of that block (`assert({}::block(b))` asks it about block `b`).",
                    name
                );
            }
            Err(why) => em.errors.push(Error::new(
                verus_syn::spanned::Spanned::span(&first.clause),
                format!(
                    "`ensures` on a kernel whose stores the inference does not follow: the kernel has {}",
                    why
                ),
            )),
        }
    }
    // Every kernel declares the block phase in which its threads end, so that every launch
    // can say what it leaves in memory (`launch_grid_v`).
    {
        let last = em.parse(&format!("Some(({}) as nat)", em.spec(&inferred.last_bp, None)));
        value_impls.push(quote! {
            /// The number of block barriers every thread executes.
            open spec fn last_phase(&self, l: Launch) -> Option<nat> {
                #last
            }
        });
    }
    // A buffer argument that the kernel has no store to holds what it held.
    for b in &param_bufs {
        if proto.sites.iter().any(|s| s.mode == Mode::Write && *b == s.buf) {
            continue;
        }
        post_clauses.push(em.parse(&format!(
            "forall|i__: int| #![trigger final(dev).mem({b}.id(), i__)] final(dev).mem({b}.id(), i__) == old(dev).mem({b}.id(), i__)"
        )));
        post_proofs.push(em.parse(&format!(
            "{{ assert forall|i__: int| #[trigger] dev.mem({b}.id(), i__) == mem0__.mem({b}.id(), i__) by {{ assert forall|b__: nat| b__ < grid_dim implies never_writes(k__, #[trigger] block_of(run__@, grid_dim as nat, b__, block_dim as nat), {b}.id(), i__) by {{}} }} }}"
        )));
    }
    // A global buffer that is not an argument of the kernel holds what it held: no
    // footprint of the kernel names it, and the model says of a cell that no thread of the
    // grid may write that it is as it was. (Of the buffer arguments the clauses above
    // speak.) Without it a host knows nothing, after a launch, of a buffer that it filled
    // before for a later kernel.
    {
        let others: String = param_bufs.iter().map(|b| format!(" && buf__ != {b}.id()")).collect();
        post_clauses.push(em.parse(&format!(
            "forall|buf__: nat, i__: int| #![trigger final(dev).mem(buf__, i__)] old(dev).allocated().contains(buf__) && !is_shared(buf__){others} ==> final(dev).mem(buf__, i__) == old(dev).mem(buf__, i__)"
        )));
        post_proofs.push(em.parse(&format!(
            "{{ assert forall|buf__: nat, i__: int| mem0__.allocated().contains(buf__) && !is_shared(buf__){others} implies #[trigger] dev.mem(buf__, i__) == mem0__.mem(buf__, i__) by {{ assert forall|b__: nat| b__ < grid_dim implies never_writes(k__, #[trigger] block_of(run__@, grid_dim as nat, b__, block_dim as nat), buf__, i__) by {{}} }} }}"
        )));
    }
    // Asynchronous copies: the kernel says that it issues them, and has a name for what
    // the body states of a copy in flight.
    let mut copy_fns = Vec::new();
    if proto.async_copies {
        value_impls.push(quote! {
            /// The kernel issues asynchronous copies.
            open spec fn async_copies(&self) -> bool {
                true
            }
        });
        copy_fns.push(quote! {
            /// A copy in flight, but for the value it carries: the cell it reads and its group.
            pub open spec fn flight_is__(f: Flight, src: nat, at: int, group: Option<nat>) -> bool {
                f.src == src && f.at == at && f.group == group
            }
        });
    }
    if proto.framed {
        // (each clause with the name and the sentence of the model's obligation, which is
        // what Verus then reports at the copy)
        let (kind, align, footprint, in_flight) = (
            "async-kind: cp.async copies from global memory to a `__shared__` array",
            "async-align: a copy of 16 bytes does not start at a multiple of four cells",
            "async-footprint: a copy is in flight in a block phase whose footprints do not declare it",
            "async-in-flight: access to a cell of a copy of this thread that is in flight",
        );
        let mut clauses: Vec<(&str, String)> = vec![
            (
                "async-declared: the kernel does not say that it issues asynchronous copies (`async_copies`)",
                "old(th__)@.kernel.async_copies()".to_string(),
            ),
            (
                "async-cluster: the rule for asynchronous copies is not stated for kernels with cluster barriers",
                "old(th__)@.block_phases_only()".to_string(),
            ),
            (kind, "dst.shared()".to_string()),
            (kind, "!src.shared()".to_string()),
            (align, "i % 4 == 0".to_string()),
            (align, "j % 4 == 0".to_string()),
            ("bounds: write index out of bounds", "i + 4 <= dst.len()".to_string()),
            ("bounds: read index out of bounds", "j + 4 <= src.len()".to_string()),
        ];
        for k in 0..4 {
            clauses.push((
                footprint,
                format!(
                    "old(th__).declares(old(th__)@.bphase, dst.id(), i + {k}, src.id(), j + {k})"
                ),
            ));
        }
        for k in 0..4 {
            clauses.push((
                in_flight,
                format!("old(th__).clear_of_flights(dst.id(), i + {k}, src.id(), j + {k})"),
            ));
        }
        let mut requires = Vec::new();
        for (msg, text) in &clauses {
            let clause = em.parse(text);
            requires.push(quote!(#![verifier::custom_err(#msg)] #clause,));
        }
        let mut ensures = Vec::new();
        for k in 0..4 {
            ensures.push(em.parse(&format!(
                "final(th__).flights().contains_key((dst.id(), i + {k})) && final(th__).flights()[(dst.id(), i + {k})] == (Flight {{ src: src.id(), at: j + {k}, value: v@[{k}], group: None }})"
            )));
            ensures.push(em.parse(&format!("old(th__).carries(src.id(), j + {k}, take, v@[{k}])")));
        }
        let kept = em.parse(
            "forall|d__: (nat, int)| #[trigger] old(th__).flights().contains_key(d__) ==> final(th__).flights().contains_key(d__) && final(th__).flights()[d__] == old(th__).flights()[d__]",
        );
        let only = em.parse(
            "forall|d__: (nat, int)| #[trigger] final(th__).flights().contains_key(d__) ==> old(th__).flights().contains_key(d__) || d__ == (dst.id(), i + 0) || d__ == (dst.id(), i + 1) || d__ == (dst.id(), i + 2) || d__ == (dst.id(), i + 3)",
        );
        copy_fns.push(quote! {
            /// A copy of 16 bytes (`Buf::cp_async16`), with what the model says of it in
            /// another form: the four copies it issues are in flight, a copy that was in
            /// flight is as it was, and no other is. The model says it as the map of the
            /// copies in flight with four more entries.
            fn copy16__(&self, dst: &Buf, i: u32, src: &Buf, j: u32, take: bool, th__: &mut Thread<Self>) -> (v: Ghost<Seq<u32>>)
                requires
                    #(#requires)*
                ensures
                    final(th__)@ == old(th__)@,
                    v@.len() == 4,
                    final(th__).stores() == old(th__).stores(),
                    #kept,
                    #only,
                    #(#ensures,)*
                opens_invariants none
            {
                dst.cp_async16(i, src, j, take, th__)
            }
        });
    }
    let launch_doc = format!(
        "{}{}{} A global buffer of the device that is not an argument of the kernel holds what it held.",
        launch_doc, values_doc, ensures_doc
    );
    let launch_body = quote! {
        let ghost mem0__ = *dev;
        #(#shared_allocs)*
        let k__ = #name { #(#param_names,)* #(#shared_inits,)* };
        let ghost before__ = *dev;
        let run__ = launch_grid_v(dev, &k__, grid_dim, block_dim);
        proof {
            #(#post_proofs)*
        }
    };

    // The race obligations: one lemma per pair of accesses (check.rs), used by the two
    // obligations of the model. What is left of the obligations themselves is reported at
    // the kernel's name.
    let proofs = crate::check::generate(kernel, proto);
    let (lemmas, race_body, grid_body) = (proofs.lemmas, proofs.race_body, proofs.grid_body);
    let race_proofs = crate::infer::respan(
        quote! {
            proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
                #race_body
            }
        },
        name.span(),
    );
    let grid_proofs = crate::infer::respan(
        quote! {
            proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
                #grid_body
            }
        },
        name.span(),
    );
    let body_sig =
        crate::infer::respan(quote!(fn body(&self, #th: &mut Thread<Self>)), name.span());
    // The body of a kernel with a family of copies is one query with a statement about the
    // copies in flight at every step of the loop: it gets three times the usual limit. (The
    // trial kernels of RFC 0014 verify under every solver seed tried at 8, some not at 6.)
    // One with a multiply-accumulate on what copies staged gets five times the limit. Where
    // the body is cut at the barrier between the two (below), each part is checked alone:
    // under six seeds the part with the product took at most 11 units and the part with
    // the copies at most 3. Where it is not cut, every step after the wait is checked with
    // what the model says of the copies before it: at most 6 with one copy for a thread,
    // and at most 17 with a loop of copies or with the product in a loop.
    let on_copies = inferred
        .values
        .as_ref()
        .is_ok_and(|plan| plan.mmas.iter().any(|m| m.origins.iter().any(|o| o.value.is_some())));
    let budget = if on_copies {
        quote!(#[verifier::rlimit(50)])
    } else if proto.families {
        quote!(#[verifier::rlimit(30)])
    } else {
        quote!()
    };
    // The body in pieces (`infer::Cut`): the statements up to a cut are a function of their
    // own, which begins with the function of the cut before. Each is what `Kernel::body` is
    // for the model, a function that every thread of the block enters, cut short: it
    // requires what `body` requires, and ensures where the thread is after its barrier.
    let stmts = &inferred.body.stmts;
    // (the step from "no cell has a copy in flight" to "the thread has none", as at the end
    // of the body)
    let none = em.parse(&format!(
        "(forall|d__: (nat, int)| #![trigger {th}.flights().contains_key(d__)] !{th}.flights().contains_key(d__)) ==> {th}.flights() =~= Map::<(nat, int), Flight>::empty()",
        th = crate::infer::TH
    ));
    let mut pieces = Vec::new();
    let (mut done, mut before) = (0usize, quote!());
    // (the locals of the pieces before that this piece may name: `infer::Cut::repeat`)
    let mut again: Vec<&verus_syn::Stmt> = Vec::new();
    for (k, cut) in inferred.cuts.iter().enumerate() {
        let f = format_ident!("body_until_{}", k);
        let sig = crate::infer::respan(quote!(fn #f(&self, #th: &mut Thread<Self>)), name.span());
        let (piece, state, thread) = (&stmts[done..cut.at], &cut.state, &cut.thread);
        let family = if proto.families { quote!(#[verifier::rlimit(30)]) } else { quote!() };
        let doc = format!(
            " The body of the kernel up to {} (cut {} of the body): verified on its own, and the rest of the body with what this ensures.",
            cut.what,
            k + 1
        );
        pieces.push(quote! {
            #[doc = #doc]
            #[verifier::loop_isolation(false)]
            #[allow(unused_variables, unused_mut, unused_parens, unused_braces, unused_assignments, non_snake_case)]
            #family
            #[verifier::cluster(convergent)]
            #sig
                requires
                    old(#th)@.at_entry(*self),
                    old(#th).stores() == Map::<(nat, int), u32>::empty(),
                    old(#th).flights() == Map::<(nat, int), Flight>::empty(),
                ensures
                    #state,
                    #(#thread,)*
                opens_invariants none
            {
                #(#body_lets)*
                #(#again)*
                #before
                #(#piece)*
                proof {
                    assert(#none);
                }
            }
        });
        before = quote!(self.#f(#th););
        done = cut.at;
        again = cut.repeat.iter().map(|i| &stmts[*i]).collect();
    }
    let rest = &stmts[done..];
    // The stretches of an iteration of a loop with barriers (`infer::Stretch`): each is
    // called from the iteration, by every thread of the block, with the state of the thread
    // at the entry of the body by its name.
    for stretch in &proto.stretches {
        let f = verus_syn::Ident::new(&stretch.name, name.span());
        let entry = verus_syn::Ident::new(crate::infer::ENTRY, name.span());
        let params: Vec<TokenStream> = stretch
            .params
            .iter()
            .map(|(x, ty)| {
                let x = verus_syn::Ident::new(x, name.span());
                let ty: TokenStream = ty.parse().expect("the type of a local");
                quote!(#x: #ty)
            })
            .collect();
        let returns = match &stretch.returns {
            Some(ty) => {
                let ty: TokenStream = ty.parse().expect("the types of locals");
                quote!(-> (out__: #ty))
            }
            None => quote!(),
        };
        let sig = crate::infer::respan(
            quote!(fn #f(&self, #th: &mut Thread<Self>, #entry: Ghost<State<Self>> #(, #params)*) #returns),
            name.span(),
        );
        let requires: Vec<Expr> = stretch.requires.iter().map(|t| em.parse(t)).collect();
        let ensures: Vec<Expr> = stretch.ensures.iter().map(|t| em.parse(t)).collect();
        let inner = &stretch.body;
        pieces.push(quote! {
            /// A stretch of an iteration of a loop with barriers: verified on its own, and
            /// the iteration with what this ensures.
            #[verifier::loop_isolation(false)]
            #[allow(unused_variables, unused_mut, unused_parens, unused_braces, unused_assignments, non_snake_case)]
            #[verifier::rlimit(30)]
            #[verifier::block(convergent)]
            #sig
                requires
                    #(#requires,)*
                ensures
                    #(#ensures,)*
                opens_invariants none
            {
                #(#body_lets)*
                #inner
            }
        });
    }
    let _ = Span::call_site();
    let out = quote! {
        #(#attrs)*
        #[allow(non_camel_case_types)]
        pub struct #name #generics {
            #(#fields,)*
            #(#shared_fields,)*
        }

        impl #generics #name #generics {
            /// The launch contract: what the kernel assumes of its arguments and of the launch.
            pub open spec fn contract(launch: Launch #(, #contract_params)*) -> bool {
                true #(#contract_calls)*
            }

            #(#contract_fns)*

            #(#site_fns)*

            #lemmas

            #(#quiet_lemmas)*

            #(#sched_fns)*

            #(#value_fns)*

            #(#mma_fns)*

            #(#copy_fns)*

            #(#pieces)*

            #[doc = #launch_doc]
            #[allow(unused_variables)]
            pub fn launch(dev: &mut Device, grid_dim: u32, block_dim: u32 #(, #launch_params)*)
                requires
                    #(#launch_requires)*
                ensures
                    #allocated_after,
                    #(#post_clauses,)*
            {
                #launch_body
            }
        }

        impl #generics Protocol for #name #generics {
            open spec fn pre(&self, l: Launch) -> bool {
                Self::contract(l #(, #self_args)*) #(#distinct)* #(#shared_facts)* #(#global_facts)*
            }

            open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
                false #(#wr_disjuncts)*
            }

            open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
                false #(#rd_disjuncts)*
            }

            #(#sched_impls)*

            #(#value_impls)*

            #race_proofs
        }

        impl #generics GridProtocol for #name #generics {
            #grid_proofs
        }

        impl #generics Kernel for #name #generics {
            #[verifier::loop_isolation(false)]
            #[allow(unused_variables, unused_mut, unused_parens, unused_braces, unused_assignments, non_snake_case)]
            #budget
            #body_sig {
                #(#body_lets)*
                #(#again)*
                #before
                #(#rest)*
            }
        }
    };
    if em.errors.is_empty() { Ok(out) } else { Err(em.errors) }
}
