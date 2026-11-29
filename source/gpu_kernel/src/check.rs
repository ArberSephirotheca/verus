//! The check ported from faial-subgroup: the proofs of the model's race obligations.
//!
//! Faial decides data-race freedom with one solver query per pair of accesses: the conditions
//! of the two accesses, with the thread-local variables of each thread renamed apart, the
//! equality of their indices, and the distinctness of the two threads; the query must be
//! unsatisfiable (`drf/lib/symbexp.ml`). Here the same query is a lemma per pair,
//!
//!     proof fn race_A_B(&self, l, t1, t2, <loop variables of A>, <loop variables of B>)
//!         requires <A's conditions for t1>, <B's conditions for t2>, same cell, same phase
//!         ensures false
//!
//! and the model's obligations `race_free` (two threads of a block) and `grid_free` (two
//! blocks) are proved by calling the lemmas of all pairs. A pair whose conditions multiply or
//! divide two unknowns (strides, `blockIdx.x * blockDim.x + threadIdx.x`) is given to the
//! solver with non-linear arithmetic switched on, over exactly the flat facts of the query,
//! which is how Faial's solver sees it; Verus's default mode does not reason about products.
//!
//! This is a proof method, not a verdict: Verus checks every lemma (gpu/DESIGN.md, rule 1).
//! A lemma that fails is a potential race, reported at the first access of the pair.

use crate::infer::{Mode, Protocol, Site, respan};
use crate::kernel::Kernel;
use crate::sym::{self, Names, Sym};
use proc_macro2::TokenStream;
use std::collections::BTreeSet;

/// One access as seen by one of the two threads of a query.
struct Side {
    /// Names of the access's loop variables for this thread.
    vars: Vec<String>,
    /// `self.<site>_at(launch, tid, vars..)`
    at_call: String,
    /// The conditions of the access, written out: loop ranges and path conditions.
    atoms: Vec<String>,
    index: Option<String>,
    bp: String,
    wp: String,
    nonlinear: bool,
}

fn side(p: &Protocol, s: &Site, launch: &str, tid: &str, prefix: &str) -> Side {
    let var = |v: usize| format!("{}{}", prefix, p.binders[v].name);
    let names = Names { launch, tid, warp: None, var: &var, param_prefix: "self." };
    let text = |x: &Sym| sym::verus(x, &names);
    let vars: Vec<String> = s.binders.iter().map(|b| var(*b)).collect();
    let mut atoms = Vec::new();
    let mut nonlinear = false;
    let mut note = |x: &Sym| nonlinear |= sym::nonlinear(x);
    for b in &s.binders {
        let binder = &p.binders[*b];
        if let Some(lo) = &binder.lo {
            note(lo);
            atoms.push(format!("{} <= {}", text(lo), var(*b)));
        }
        if let Some(hi) = &binder.hi {
            note(hi);
            atoms.push(format!("{} < {}", var(*b), text(hi)));
        }
    }
    for g in &s.guards {
        note(g);
        atoms.push(text(g));
    }
    if let Some(ix) = &s.index {
        note(ix);
    }
    note(&s.bp);
    note(&s.wp);
    let call_vars: String = vars.iter().map(|v| format!(", {}", v)).collect();
    Side {
        at_call: format!("self.{}_at({}, {}{})", s.fn_name(), launch, tid, call_vars),
        vars,
        atoms,
        index: s.index.as_ref().map(&text),
        bp: text(&s.bp),
        wp: text(&s.wp),
        nonlinear,
    }
}

fn access(s: &Site) -> &'static str {
    if s.mode == Mode::Write { "store" } else { "load" }
}

fn decls(a: &Side, b: &Side) -> String {
    a.vars.iter().chain(b.vars.iter()).map(|v| format!(", {}: int", v)).collect()
}

fn args(a: &Side, b: &Side) -> String {
    a.vars.iter().chain(b.vars.iter()).map(|v| format!(", {}", v)).collect()
}

/// The conditions under which the two accesses of a block-level query meet.
fn race_meet(a: &Side, b: &Side) -> Vec<String> {
    let mut out = Vec::new();
    if let (Some(x), Some(y)) = (&a.index, &b.index) {
        out.push(format!("{} == {}", x, y));
    }
    out.push(format!("{} == {}", a.bp, b.bp));
    out.push(format!("(((t1 as int) / 32int) != ((t2 as int) / 32int) || {} == {})", a.wp, b.wp));
    out
}

fn grid_meet(a: &Side, b: &Side) -> Vec<String> {
    match (&a.index, &b.index) {
        (Some(x), Some(y)) => vec![format!("{} == {}", x, y)],
        _ => Vec::new(),
    }
}

fn race_lemma(p: &Protocol, a: &Site, b: &Site) -> String {
    let (sa, sb) = (side(p, a, "l", "t1", "p_"), side(p, b, "l", "t2", "q_"));
    let meet = race_meet(&sa, &sb);
    let mut reqs: Vec<String> = ["l.wf()", "self.pre(l)", "t1 < l.bdim", "t2 < l.bdim", "t1 != t2"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    reqs.push(sa.at_call.clone());
    reqs.push(sb.at_call.clone());
    reqs.extend(meet.iter().cloned());
    let proof = if sa.nonlinear || sb.nonlinear {
        // Faial's query, flat: the solver gets these facts and nothing else.
        let mut facts: Vec<String> = [
            "l.bidx < l.gdim",
            "0 < l.bdim",
            "l.bdim <= 1024",
            "self.pre(l)",
            "t1 < l.bdim",
            "t2 < l.bdim",
            "t1 != t2",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        facts.extend(sa.atoms.iter().cloned());
        facts.extend(sb.atoms.iter().cloned());
        facts.extend(meet.iter().cloned());
        format!(" by (nonlinear_arith) requires {}", facts.join(", "))
    } else {
        String::new()
    };
    let msg = format!(
        "data race: the {} at line {} and the {} at line {} can touch the same cell of `{}` from two threads in the same phase",
        access(a),
        a.span.start().line,
        access(b),
        b.span.start().line,
        a.buf
    );
    format!(
        "pub proof fn race_{}_{}(&self, l: Launch, t1: nat, t2: nat{}) requires {}, ensures false, {{ #[verifier::custom_err(\"{}\")] assert(false){}; }}",
        a.id,
        b.id,
        decls(&sa, &sb),
        reqs.join(", "),
        msg,
        proof
    )
}

fn grid_lemma(p: &Protocol, a: &Site, b: &Site) -> String {
    let (sa, sb) = (side(p, a, "l1", "t1", "p_"), side(p, b, "l2", "t2", "q_"));
    let meet = grid_meet(&sa, &sb);
    let mut reqs: Vec<String> = [
        "l1.wf()",
        "l1.other_block(l2)",
        "self.pre(l1)",
        "self.pre(l2)",
        "t1 < l1.bdim",
        "t2 < l2.bdim",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    reqs.push(sa.at_call.clone());
    reqs.push(sb.at_call.clone());
    reqs.extend(meet.iter().cloned());
    let proof = if sa.nonlinear || sb.nonlinear {
        let mut facts: Vec<String> = [
            "l1.bidx < l1.gdim",
            "l2.bidx < l2.gdim",
            "l1.gdim == l2.gdim",
            "l1.bdim == l2.bdim",
            "0 < l1.bdim",
            "l1.bdim <= 1024",
            "l1.bidx != l2.bidx",
            "self.pre(l1)",
            "self.pre(l2)",
            "t1 < l1.bdim",
            "t2 < l2.bdim",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        facts.extend(sa.atoms.iter().cloned());
        facts.extend(sb.atoms.iter().cloned());
        facts.extend(meet.iter().cloned());
        format!(" by (nonlinear_arith) requires {}", facts.join(", "))
    } else {
        String::new()
    };
    let msg = format!(
        "data race between blocks: the {} at line {} and the {} at line {} can touch the same cell of `{}` from two blocks, and no barrier orders two blocks",
        access(a),
        a.span.start().line,
        access(b),
        b.span.start().line,
        a.buf
    );
    format!(
        "pub proof fn grid_{}_{}(&self, l1: Launch, t1: nat, l2: Launch, t2: nat{}) requires {}, ensures false, {{ #[verifier::custom_err(\"{}\")] assert(false){}; }}",
        a.id,
        b.id,
        decls(&sa, &sb),
        reqs.join(", "),
        msg,
        proof
    )
}

/// The use of a pair's lemma inside `race_free` / `grid_free`: for all values of the loop
/// variables under which the two accesses meet, the lemma gives a contradiction.
fn use_lemma(sa: &Side, sb: &Side, meet: &[String], call: &str) -> String {
    if sa.vars.is_empty() && sb.vars.is_empty() {
        return format!("{};", call);
    }
    let binders: Vec<String> =
        sa.vars.iter().chain(sb.vars.iter()).map(|v| format!("{}: int", v)).collect();
    let mut triggers = Vec::new();
    if !sa.vars.is_empty() {
        triggers.push(sa.at_call.clone());
    }
    if !sb.vars.is_empty() {
        triggers.push(sb.at_call.clone());
    }
    let mut hyps = vec![sa.at_call.clone(), sb.at_call.clone()];
    hyps.extend(meet.iter().cloned());
    format!(
        "assert forall|{}| #![trigger {}] {} implies false by {{ {}; }}",
        binders.join(", "),
        triggers.join(", "),
        hyps.join(" && "),
        call
    )
}

pub struct Proofs {
    /// The lemmas, members of the kernel type.
    pub lemmas: TokenStream,
    /// The bodies of `race_free` and `grid_free`.
    pub race_body: TokenStream,
    pub grid_body: TokenStream,
}

fn tokens(text: &str) -> TokenStream {
    // the text is generated here from identifiers and integers; it always lexes
    text.parse().unwrap_or_else(
        |_| quote::quote!(compile_error!("internal error: generated proof does not lex");),
    )
}

pub fn generate(kernel: &Kernel, p: &Protocol) -> Proofs {
    let shared: Vec<String> = kernel.shared.iter().map(|s| s.name.to_string()).collect();
    let mut lemmas = TokenStream::new();
    let mut race_body = String::new();
    let mut grid_body = String::new();
    let mut have_race: BTreeSet<(usize, usize)> = BTreeSet::new();
    let mut have_grid: BTreeSet<(usize, usize)> = BTreeSet::new();
    for a in p.sites.iter().filter(|s| s.mode == Mode::Write) {
        for b in p.sites.iter().filter(|s| s.buf == a.buf) {
            // Two stores: one lemma serves both orders of the two threads.
            let swapped = b.mode == Mode::Write && b.id < a.id;
            let (x, y) = if swapped { (b, a) } else { (a, b) };

            // ---- two threads of one block
            if have_race.insert((x.id, y.id)) {
                lemmas.extend(respan(tokens(&race_lemma(p, x, y)), x.span));
            }
            let (sa, sb) = (side(p, a, "l", "t1", "p_"), side(p, b, "l", "t2", "q_"));
            let call = if swapped {
                format!("self.race_{}_{}(l, t2, t1{})", x.id, y.id, args(&sb, &sa))
            } else {
                format!("self.race_{}_{}(l, t1, t2{})", x.id, y.id, args(&sa, &sb))
            };
            race_body.push_str(&format!(
                "if self.{}(l, cp1, bp1, wp1, t1, buf, i) && self.{}(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {{ {} }}\n",
                a.fn_name(),
                b.fn_name(),
                use_lemma(&sa, &sb, &race_meet(&sa, &sb), &call)
            ));

            // ---- two blocks; every block has its own instance of a shared array
            if shared.contains(&a.buf) {
                continue;
            }
            if have_grid.insert((x.id, y.id)) {
                lemmas.extend(respan(tokens(&grid_lemma(p, x, y)), x.span));
            }
            let (sa, sb) = (side(p, a, "l1", "t1", "p_"), side(p, b, "l2", "t2", "q_"));
            let call = if swapped {
                format!("self.grid_{}_{}(l2, t2, l1, t1{})", x.id, y.id, args(&sb, &sa))
            } else {
                format!("self.grid_{}_{}(l1, t1, l2, t2{})", x.id, y.id, args(&sa, &sb))
            };
            grid_body.push_str(&format!(
                "if self.{}(l1, cp1, bp1, wp1, t1, buf, i) && self.{}(l2, cp2, bp2, wp2, t2, buf, i) {{ {} }}\n",
                a.fn_name(),
                b.fn_name(),
                use_lemma(&sa, &sb, &grid_meet(&sa, &sb), &call)
            ));
        }
    }
    Proofs { lemmas, race_body: tokens(&race_body), grid_body: tokens(&grid_body) }
}
