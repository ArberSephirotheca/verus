//! From a kernel and its inferred protocol to Verus items in the encoding of the GPU model
//! (`gpu/lib/gpu.rs`): the kernel type, its `Protocol`, `GridProtocol` and `Kernel`
//! implementations, and the host-side `launch`.
//!
//! Everything emitted here is ordinary, untrusted Verus code (gpu/DESIGN.md, rule 1).

use crate::infer::{Inferred, Level, Mode, Protocol, Sched, SpecQueries, TH, item_len, sched_len};
use crate::kernel::{Error, Kernel, ParamKind};
use crate::sym::{self, Names, Sym, add, int};
use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote};
use verus_syn::Expr;
use verus_syn::visit_mut::VisitMut;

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
            ParamKind::Buf => {
                fields.push(quote!(pub #n: &'a Buf));
                launch_params.push(quote!(#n: &'a Buf));
            }
            ParamKind::Scalar(_) => {
                fields.push(quote!(pub #n: #ty));
                launch_params.push(quote!(#n: #ty));
            }
        }
        contract_params.push(quote!(#n: #ty));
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
    let mut requires: Vec<Expr> = kernel.requires.clone();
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
    let mut contract_fns = Vec::new();
    let mut contract_calls = Vec::new();
    for (i, (clause, written)) in requires.iter().zip(kernel.requires.iter()).enumerate() {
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
            forall|l: Launch| #![trigger Self::#f(l #(, #param_names)*)]
                !(l.gdim == grid_dim && l.bidx < grid_dim && l.bdim == block_dim && l.cdim == 1)
                    || Self::#f(l #(, #param_names)*),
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
        let mut conj = vec![
            format!("self.{}(l, tid{})", at, call_vars),
            "cp == 0".to_string(),
            format!("bp == {}", em.spec(&s.bp, None)),
            format!("wp == {}", em.spec(&s.wp, None)),
            format!("buf == self.{}.id()", s.buf),
        ];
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
            if s.mode == Mode::Write { "Store to a cell" } else { "Load from a cell" },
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

    let body = &inferred.body;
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

            #[doc = #launch_doc]
            #[allow(unused_variables)]
            pub fn launch(dev: &mut Device, grid_dim: u32, block_dim: u32 #(, #launch_params)*)
                requires
                    #(#launch_requires)*
                ensures
                    #allocated_after,
            {
                #(#shared_allocs)*
                let k = #name { #(#param_names,)* #(#shared_inits,)* };
                launch_grid(dev, &k, grid_dim, block_dim);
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

            #race_proofs
        }

        impl #generics GridProtocol for #name #generics {
            #grid_proofs
        }

        impl #generics Kernel for #name #generics {
            #[verifier::loop_isolation(false)]
            #[allow(unused_variables, unused_mut, unused_parens, unused_braces, unused_assignments, non_snake_case)]
            #body_sig {
                #(#body_lets)*
                #body
            }
        }
    };
    if em.errors.is_empty() { Ok(out) } else { Err(em.errors) }
}
