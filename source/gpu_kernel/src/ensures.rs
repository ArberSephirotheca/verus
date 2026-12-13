//! `ensures` on a kernel (RFC 0007): what one block of a launch leaves in memory, as
//! the author states it.
//!
//! ```text
//! kernel fn sum8(x: &Buf, out: &Buf)
//!     ensures
//!         out[0] == tree8(|i: int| old(x)[i])
//!         by {
//!             assert forall|i: int| 0 <= i < 4 implies at(s, 2)[i] == wadd(at(s, 1)[i], at(s, 1)[i + 4]) by {}
//!             ..
//!         },
//! ```
//!
//! In a clause, `buf[i]` is cell `i` of a buffer argument after the launch and `old(buf)[i]`
//! the cell before it; `block_idx()`, `block_dim()` and `grid_dim()` are those of the block
//! the clause is about. In the proof after `by`, `at(buf, p)[i]` is the cell when the block
//! enters block phase `p`. A cell of a buffer of `f32` cells is a float in all three
//! (RFC 0011): the float with the bits that the model has for the cell.
//!
//! Nothing here is trusted. The clauses are the postcondition of a lemma about one block
//! (`ensures__`), which Verus checks from what the model says a block did (`block_ran`):
//! before the author's proof the lemma states, for every buffer, what a cell holds at the
//! entry of a phase in terms of the phase before (`values::Transition`: the store of that
//! phase to the cell, or else what the cell held), and that the device ends with what the
//! block left in a cell it stores to. What the phases add up to is the author's proof. The
//! postcondition of `launch` is the lemma, for every block.

use crate::infer::Protocol;
use crate::kernel::{Ensure, Error, Kernel, ParamKind};
use crate::sym::{self, Names, Sym};
use crate::values::{self, Plan, Transition};
use proc_macro2::{Span, TokenStream};
use quote::{format_ident, quote, quote_spanned};
use std::collections::HashMap;
use verus_syn::spanned::Spanned;
use verus_syn::visit_mut::{self, VisitMut};
use verus_syn::{Block, Expr, Ident};

/// What the `ensures` of a kernel adds to its expansion.
pub struct Emitted {
    /// Functions of the kernel type: `BUF_at`, `block`, `ensures__`.
    pub fns: Vec<TokenStream>,
    /// Postconditions of `launch`.
    pub post: Vec<Expr>,
    /// Their proofs, after the launch.
    pub proofs: Vec<Expr>,
}

/// Where a clause is written out, and under which names.
struct Terms<'a> {
    kernel: &'a Kernel,
    /// The device after the launch and before it.
    after: &'a str,
    before: &'a str,
    /// `block_idx()`, `block_dim()`, `grid_dim()`.
    bidx: &'a str,
    bdim: &'a str,
    gdim: &'a str,
    /// The launch, where `at(buf, p)[i]` may be written (the proof); `None` in a clause.
    at: Option<&'a str>,
    /// The buffers the kernel stores to.
    stored: &'a [String],
    /// The buffers about which the lemma states nothing, and why.
    unknown: &'a HashMap<String, String>,
    errors: Vec<Error>,
}

fn strip(mut e: &Expr) -> &Expr {
    while let Expr::Paren(p) = e {
        e = &p.expr;
    }
    e
}

fn path_name(e: &Expr) -> Option<Ident> {
    match strip(e) {
        Expr::Path(p) if p.qself.is_none() => p.path.get_ident().cloned(),
        _ => None,
    }
}

impl Terms<'_> {
    /// `text` as an expression at `span`. (Every token has the place of what the author
    /// wrote: Verus reports a clause that fails at the clause.)
    fn parse(&mut self, text: &str, span: Span) -> Expr {
        let parsed = text.parse::<TokenStream>().map_err(|err| err.to_string()).and_then(|ts| {
            verus_syn::parse2::<Expr>(crate::infer::respan(ts, span)).map_err(|err| err.to_string())
        });
        match parsed {
            Ok(e) => e,
            Err(err) => {
                self.errors.push(Error::new(span, format!("internal error: {}", err)));
                verus_syn::parse_quote!(true)
            }
        }
    }

    /// `buf[i]`, `old(buf)[i]`, `at(buf, p)[i]`: a cell. `None`: `ix` is none of them.
    fn cell(&mut self, ix: &mut verus_syn::ExprIndex) -> Option<Expr> {
        let span = ix.span();
        enum View {
            After,
            Before,
            At(Box<Expr>),
        }
        let (buf, view) = match strip(&ix.expr) {
            Expr::Call(c) => match path_name(&c.func)?.to_string().as_str() {
                "old" if c.args.len() == 1 => (path_name(&c.args[0])?, View::Before),
                "at" if c.args.len() == 2 => {
                    (path_name(&c.args[0])?, View::At(Box::new(c.args[1].clone())))
                }
                _ => return None,
            },
            other => (path_name(other)?, View::After),
        };
        let name = buf.to_string();
        if !self.kernel.is_buffer(&name) {
            return None;
        }
        let shared = self.kernel.shared.iter().any(|s| s.name == name);
        let float = self.kernel.is_float_buf(&name);
        // (where the cell is refused: something of its type)
        let nothing = || -> Expr {
            if float {
                verus_syn::parse_quote!(f32_of_bits(0u32))
            } else {
                verus_syn::parse_quote!(0u32)
            }
        };
        self.visit_expr_mut(&mut ix.index);
        // (an attribute of the cell, `#[trigger]`, stays on what the cell becomes)
        let (i, attrs) = (&ix.index, &ix.attrs);
        let device = |me: &mut Self, dev: &str| -> Expr {
            let dev = me.parse(dev, span);
            if float {
                verus_syn::parse_quote_spanned! {span=>
                    #(#attrs)* f32_of_bits(#dev.mem(#buf.id(), (#i) as int))
                }
            } else {
                verus_syn::parse_quote_spanned! {span=> #(#attrs)* #dev.mem(#buf.id(), (#i) as int) }
            }
        };
        Some(match view {
            View::At(mut p) => {
                let Some(l) = self.at else {
                    self.errors.push(Error::new(
                        span,
                        "`at(buf, p)[i]` is a cell while the block runs: it can be written in the proof of a clause (`by { .. }`), not in the clause",
                    ));
                    return Some(nothing());
                };
                if let Some(why) = self.unknown.get(&name) {
                    self.errors.push(Error::new(
                        span,
                        format!(
                            "nothing is stated about `{}` during the launch: the kernel has {}",
                            name, why
                        ),
                    ));
                    return Some(nothing());
                }
                self.visit_expr_mut(&mut p);
                let (f, l) = (format_ident!("{}_at", name, span = span), Ident::new(l, span));
                if float {
                    verus_syn::parse_quote_spanned! {span=>
                        #(#attrs)* f32_of_bits(self.#f(#l, (#p) as int, (#i) as int))
                    }
                } else {
                    verus_syn::parse_quote_spanned! {span=>
                        #(#attrs)* self.#f(#l, (#p) as int, (#i) as int)
                    }
                }
            }
            _ if shared => {
                self.errors.push(Error::new(
                    span,
                    format!(
                        "`{}` is a shared array: it has no cells before or after the launch (in the proof of a clause, `at({}, p)[i]` is a cell of it when the block enters block phase `p`)",
                        name, name
                    ),
                ));
                nothing()
            }
            // a buffer argument the kernel has no store to holds what it held
            View::After if self.stored.contains(&name) => {
                if let Some(why) = self.unknown.get(&name) {
                    self.errors.push(Error::new(
                        span,
                        format!(
                            "nothing is stated about what the launch leaves in `{}`: the kernel has {}",
                            name, why
                        ),
                    ));
                }
                let after = self.after;
                device(self, after)
            }
            _ => {
                let before = self.before;
                device(self, before)
            }
        })
    }
}

impl VisitMut for Terms<'_> {
    fn visit_expr_mut(&mut self, e: &mut Expr) {
        if let Expr::Index(ix) = e {
            if let Some(new) = self.cell(ix) {
                *e = new;
                return;
            }
        }
        visit_mut::visit_expr_mut(self, e);
        let Expr::Call(c) = e else { return };
        let Some(name) = path_name(&c.func) else { return };
        let text = match name.to_string().as_str() {
            "block_idx" => self.bidx,
            "block_dim" => self.bdim,
            "grid_dim" => self.gdim,
            "thread_idx" => {
                self.errors.push(Error::new(
                    c.span(),
                    "an `ensures` is about a whole block: it cannot mention `thread_idx()`",
                ));
                return;
            }
            _ => return,
        };
        if !c.args.is_empty() {
            self.errors.push(Error::new(c.span(), format!("`{}()` takes no argument", name)));
            return;
        }
        *e = self.parse(text, c.span());
    }
}

/// A value of the kernel inside the lemma: the launch is `l__`, the phase `p__`, the cell
/// `i__`, a parameter a field.
fn text(proto: &Protocol, s: &Sym) -> String {
    text_with(&|v| proto.binders[v].name.clone(), s)
}

/// The same, with the names of the loop variables given.
fn text_with(names: &dyn Fn(usize) -> String, s: &Sym) -> String {
    let var = |v: usize| match v {
        values::PHASE => "p__".to_string(),
        values::CELL => "i__".to_string(),
        _ => names(v),
    };
    sym::verus(
        s,
        &Names { launch: "l__", tid: "t__", warp: None, var: &var, param_prefix: "self." },
    )
}

/// One store to a buffer, for cell `i__` and block phase `p__` of block `l__`: the
/// condition under which it is the store of phase `p__ - 1` to the cell, its thread, and
/// the arguments of its value function after the launch.
fn arm(c: &values::Case, plan: &Plan, names: &dyn Fn(usize) -> String) -> (String, String, String) {
    let s = &plan.stores[c.store];
    let th = text_with(names, &c.thread);
    let round: String = s
        .binders
        .iter()
        .filter_map(|b| c.iteration(*b, s.round))
        .map(|r| format!(", {}", text_with(names, r)))
        .collect();
    let (bp, index) =
        (text_with(names, &c.of(&s.bp, s.round)), text_with(names, &c.of(&s.index, s.round)));
    let when = format!(
        "{bp} == p__ - 1 && 0 <= {th} && {th} < l__.bdim && self.wr_{k}_at(l__, ({th}) as nat{round}) && {index} == i__",
        k = s.site
    );
    (when, th, round)
}

/// For cell `i__` of the buffer and a block phase `p__` that is not the first, of block
/// `l__` (three names of the place where the text is put), given `step` of the model for
/// phase `p__ - 1` and the cell: the proof of what the cell holds when the block enters
/// phase `p__`. By cases over the stores to the buffer: the thread of the store of phase
/// `p__ - 1` to the cell is the only one that may have stored to it, or no thread may
/// have. `None`: a store to the buffer for which thread and iteration are not found.
pub fn step_cases(t: &Transition, plan: &Plan, names: &dyn Fn(usize) -> String) -> Option<String> {
    let Ok(cases) = &t.cases else { return None };
    let buf = &t.buf;
    let mut proof = String::new();
    for c in cases {
        let k = plan.stores[c.store].site;
        let (when, th, _) = arm(c, plan, names);
        proof.push_str(&format!(
            "if {when} {{ assert(self.wr_{k}(l__, 0, (p__ - 1) as nat, 0, ({th}) as nat, self.{buf}.id(), i__)); self.alone_{k}(l__, ({th}) as nat, (p__ - 1) as nat, i__); }} else "
        ));
    }
    proof.push_str(&format!(
        "{{ assert(no_writer(*self, l__, 0, (p__ - 1) as nat, self.{buf}.id(), i__)); }}"
    ));
    Some(proof)
}

/// The same for one load of the body, in a kernel with copies in the rounds of a loop: by
/// cases over the stores that may be the store of phase `p__ - 1` to the cell of the load
/// (`values::origins`), with the thread of the load as `t__`. `complete`: a cell that none
/// of them stores to has no writer in that phase.
pub fn load_cases(
    buf: &str,
    cases: &[values::Case],
    complete: bool,
    plan: &Plan,
    names: &dyn Fn(usize) -> String,
) -> (String, Vec<String>) {
    let mut proof = String::new();
    // what each case shows, as a statement over the same names: the cell holds, when the
    // block enters phase `p__`, what that store stored
    let mut held: Vec<String> = Vec::new();
    let mut earlier = String::new();
    for c in cases {
        let k = plan.stores[c.store].site;
        let (when, th, round) = arm(c, plan, names);
        let holds = format!(
            "l__.run.at(self.{buf}.id(), i__, 0, p__ as nat) == self.val_{k}(l__, ({th}) as nat{round})"
        );
        proof.push_str(&format!(
            "if {when} {{ assert(self.wr_{k}(l__, 0, (p__ - 1) as nat, 0, ({th}) as nat, self.{buf}.id(), i__)); self.alone_{k}(l__, ({th}) as nat, (p__ - 1) as nat, i__); assert({holds}); }} else "
        ));
        held.push(format!("({when}){earlier} ==> {holds}"));
        earlier.push_str(&format!(" && !({when})"));
    }
    if complete {
        proof.push_str(&format!(
            "{{ assert(no_writer(*self, l__, 0, (p__ - 1) as nat, self.{buf}.id(), i__)); }}"
        ));
    } else {
        proof.push_str("{ }");
    }
    (proof, held)
}

/// The facts of the stores to one buffer, as statements of the lemma. `float`: a buffer of
/// `f32` cells.
fn facts(t: &Transition, plan: &Plan, proto: &Protocol, float: bool, out: &mut String) {
    let Ok(cases) = &t.cases else { return };
    let buf = &t.buf;
    let last = text(proto, &plan.last);
    let names = |v: usize| proto.binders[v].name.clone();
    // the value of the cell when the block enters phase `p__`, by cases over the stores
    let mut value = String::new();
    for c in cases {
        let s = &plan.stores[c.store];
        let k = s.site;
        let (when, th, round) = arm(c, plan, &names);
        let index = text(proto, &c.of(&s.index, s.round));
        value.push_str(&format!("if {when} {{ self.val_{k}(l__, ({th}) as nat{round}) }} else "));
        // A cell of a buffer argument that the block stores to: no other block stores to
        // it (Condition 1), so the device ends with what the block left there.
        if t.param {
            let alone = |phase: &str| {
                format!(
                    "assert(self.wr_{k}(l__, 0, {phase}, 0, ({th}) as nat, self.{buf}.id(), i__)); lemma_owner_alone(*self, l__, 0, {phase}, 0, ({th}) as nat, self.{buf}.id(), i__);"
                )
            };
            match s.round {
                None => {
                    let phase = format!("({}) as nat", text(proto, &s.bp));
                    out.push_str(&format!(
                        "assert forall|i__: int| 0 <= {th} && {th} < l__.bdim && self.wr_{k}_at(l__, ({th}) as nat) && {index} == i__ implies #[trigger] after__.mem(self.{buf}.id(), i__) == self.{buf}_at(l__, {last} + 1, i__) by {{ {} }}\n",
                        alone(&phase)
                    ));
                }
                // a store of a round: asked through the cell after that round
                Some(_) => out.push_str(&format!(
                    "assert forall|p__: int, i__: int| #![trigger self.{buf}_at(l__, p__, i__)] 1 <= p__ && p__ <= {last} + 1 && {when} implies after__.mem(self.{buf}.id(), i__) == self.{buf}_at(l__, {last} + 1, i__) by {{ {} }}\n",
                    alone("(p__ - 1) as nat")
                )),
            }
        }
    }
    let kept = format!("l__.run.at(self.{buf}.id(), i__, 0, (p__ - 1) as nat)");
    let proof = step_cases(t, plan, &names).unwrap_or_default();
    out.push_str(&format!(
        "assert forall|p__: int, i__: int| 1 <= p__ && p__ <= {last} + 1 implies #[trigger] self.{buf}_at(l__, p__, i__) == ({value}{{ {kept} }}) by {{ assert(step(*self, l__, 0, (p__ - 1) as nat, self.{buf}.id(), i__)); {proof} }}\n"
    ));
    // A buffer of floats: where a store stored the bits of a float, the cell read as a float
    // is that float (the model's lemma: a float is the float of its bits).
    if float {
        let mut earlier = String::new();
        for c in cases {
            let s = &plan.stores[c.store];
            let (when, _, _) = arm(c, plan, &names);
            if let Sym::Bits(f) = c.of(&s.value, s.round) {
                let f = text(proto, &f);
                out.push_str(&format!(
                    "assert forall|p__: int, i__: int| 1 <= p__ && p__ <= {last} + 1 && {when}{earlier} implies #[trigger] f32_of_bits(self.{buf}_at(l__, p__, i__)) == {f} by {{ lemma_f32_of_its_bits({f}); }}\n"
                ));
            }
            earlier.push_str(&format!(" && !({})", when));
        }
    }
}

pub fn emit(kernel: &Kernel, proto: &Protocol, plan: &Plan, errors: &mut Vec<Error>) -> Emitted {
    let name = &kernel.name;
    let param_bufs: Vec<&Ident> =
        kernel.params.iter().filter(|p| p.kind == ParamKind::Buf).map(|p| &p.name).collect();
    // every buffer has its facts: the ones of its stores, or that it holds what it held
    let mut transitions: Vec<Transition> = plan.transitions.clone();
    for b in kernel.buffers() {
        if !transitions.iter().any(|t| *b == t.buf) {
            transitions.push(Transition {
                buf: b.to_string(),
                param: param_bufs.contains(&b),
                cases: Ok(Vec::new()),
            });
        }
    }
    let stored: Vec<String> = plan.transitions.iter().map(|t| t.buf.clone()).collect();
    let unknown: HashMap<String, String> = transitions
        .iter()
        .filter_map(|t| t.cases.as_ref().err().map(|why| (t.buf.clone(), why.clone())))
        .collect();

    // ---- the clauses, written out three times ------------------------------------------
    let render = |e: &Ensure,
                  after: &str,
                  before: &str,
                  host: bool,
                  errors: &mut Vec<Error>|
     -> (Expr, Option<Block>) {
        let (bidx, bdim, gdim) = if host {
            ("b__", "(block_dim as nat)", "(grid_dim as nat)")
        } else {
            ("(l__.bidx)", "(l__.bdim)", "(l__.gdim)")
        };
        let mut t = Terms {
            kernel,
            after,
            before,
            bidx,
            bdim,
            gdim,
            at: None,
            stored: &stored,
            unknown: &unknown,
            errors: Vec::new(),
        };
        let mut clause = e.clause.clone();
        t.visit_expr_mut(&mut clause);
        let mut proof = e.proof.clone();
        if let (Some(p), false) = (&mut proof, host) {
            t.at = Some("l__");
            t.visit_block_mut(p);
        }
        errors.append(&mut t.errors);
        (clause, proof)
    };
    let mut lemma_clauses: Vec<Expr> = Vec::new();
    let mut lemma_proofs: Vec<TokenStream> = Vec::new();
    let mut post: Vec<Expr> = Vec::new();
    let mut shown: Vec<Expr> = Vec::new();
    for e in &kernel.ensures {
        // inside the lemma: the errors of the clause are reported here, once
        let (clause, proof) = render(e, "after__", "mem0__", false, errors);
        let span = e.clause.span();
        let msg = "this `ensures` clause of the kernel is not shown: it has to follow from its proof (`by { .. }`) and from what the stores of the kernel leave in memory";
        // (reported at the clause: every token of the attribute has its place)
        let said = crate::infer::respan(quote!(#[verifier::custom_err(#msg)]), span);
        lemma_proofs.push(match proof {
            Some(p) => {
                let stmts = &p.stmts;
                quote_spanned! {span=>
                    assert(#clause) by {
                        #(#stmts)*
                        #said
                        assert(#clause);
                    }
                }
            }
            None => quote_spanned! {span=>
                #said
                assert(#clause);
            },
        });
        lemma_clauses.push(clause);
        let mut ignored = Vec::new();
        let (clause, _) = render(e, "final(dev)", "old(dev)", true, &mut ignored);
        post.push(verus_syn::parse_quote! {
            forall|b__: nat| #![trigger Self::block(b__)]
                !(Self::block(b__) && b__ < grid_dim) || (#clause)
        });
        let (clause, _) = render(e, "dev", "mem0__", true, &mut ignored);
        shown.push(clause);
    }

    // ---- the lemma about one block ---------------------------------------------------------
    let mut lets: Vec<TokenStream> = Vec::new();
    for p in &kernel.params {
        let n = &p.name;
        lets.push(quote!(let #n = self.#n;));
    }
    for s in &kernel.shared {
        let n = &s.name;
        lets.push(quote!(let #n = self.#n;));
    }
    let mut stated = String::from("{\n");
    for t in &transitions {
        facts(t, plan, proto, kernel.is_float_buf(&t.buf), &mut stated);
    }
    stated.push('}');
    let stated: Block = match verus_syn::parse_str::<Block>(&stated) {
        Ok(b) => b,
        Err(err) => {
            errors.push(Error::new(
                name.span(),
                format!("internal error: cannot parse generated `{}`: {}", stated, err),
            ));
            verus_syn::parse_quote!({})
        }
    };
    let stated = &stated.stmts;
    let ensured: Vec<TokenStream> =
        lemma_clauses.iter().map(|c| quote!(({ #(#lets)* #c }))).collect();
    let mut fns: Vec<TokenStream> = Vec::new();
    for t in &transitions {
        let (b, at) = (format_ident!("{}", t.buf), format_ident!("{}_at", t.buf));
        let doc = format!(
            " `at({}, p)[i]`: cell `i` of `{}` when the block of `l` enters block phase `p`.",
            t.buf, t.buf
        );
        fns.push(quote! {
            #[doc = #doc]
            pub open spec fn #at(&self, l: Launch, p: int, i: int) -> u32 {
                l.run.at(self.#b.id(), i, 0, p as nat)
            }
        });
    }
    let block_doc = format!(
        " A name for block `b__` of a launch: `assert({}::block(b))` asks the postcondition of `launch` what the `ensures` of the kernel says of block `b`.",
        name
    );
    fns.push(quote! {
        #[doc = #block_doc]
        pub open spec fn block(b__: nat) -> bool {
            true
        }

        /// The `ensures` of the kernel, for the block `l__` of a launch. `mem0__` is the
        /// device before the launch, `after__` the device after it. First what the stores
        /// of the kernel leave in memory, phase by phase (the promise of every phase, the
        /// kernel's race proof); then the author's proof of each clause.
        pub proof fn ensures__(&self, l__: Launch, mem0__: Device, after__: Device)
            requires
                l__.wf(),
                self.pre(l__),
                block_ran(*self, l__, mem0__, after__),
                #(mem0__.allocated().contains(self.#param_bufs.id()),)*
                #(after__.allocated().contains(self.#param_bufs.id()),)*
            ensures
                #(#ensured,)*
        {
            #(#lets)*
            #(#stated)*
            #(#lemma_proofs)*
        }
    });

    // ---- the launch ---------------------------------------------------------------------------
    let proofs: Vec<Expr> = vec![verus_syn::parse_quote! {{
        assert forall|b__: nat| #[trigger] Self::block(b__) && b__ < grid_dim implies #((#shown))&&* by {
            let l__ = block_of(run__@, grid_dim as nat, b__, block_dim as nat);
            assert(block_ran(k__, l__, mem0__, *dev));
            k__.ensures__(l__, mem0__, *dev);
        }
    }}];
    Emitted { fns, post, proofs }
}
