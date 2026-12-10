//! The check ported from faial-subgroup: the proofs of the model's race obligations.
//!
//! Faial decides data-race freedom with one solver query per pair of accesses: the conditions
//! of the two accesses, with the thread-local variables of each thread renamed apart, the
//! equality of their indices, and the distinctness of the two threads; the query must be
//! unsatisfiable (`drf/lib/symbexp.ml`). Here the same query is a lemma per pair,
//!
//! ```text
//! proof fn race_A_B(&self, l, t1, t2, <loop variables of A>, <loop variables of B>)
//!     requires <A's conditions for t1>, <B's conditions for t2>, same cell, same phase
//!     ensures false
//! ```
//!
//! and the model's obligations `race_free` (two threads of a block) and `grid_free` (two
//! blocks) are proved by calling the lemmas of all pairs. A pair whose conditions multiply or
//! divide two unknowns (strides, `blockIdx.x * blockDim.x + threadIdx.x`) is given to the
//! solver with non-linear arithmetic switched on, over exactly the flat facts of the query,
//! which is how Faial's solver sees it; Verus's default mode does not reason about products.
//!
//! This is a proof method, not a verdict: Verus checks every lemma.
//! A lemma that fails is a potential race, reported at the first access of the pair.

use crate::infer::{Mode, Protocol, Site, respan};
use crate::kernel::Kernel;
use crate::sym::{self, CmpOp, Names, Sym, add, int, mul};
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
    /// A cell of an asynchronous copy: the last block phase in which it is declared
    /// (`Site::until`).
    until: Option<String>,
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
    if let Some(u) = &s.until {
        note(u);
    }
    let call_vars: String = vars.iter().map(|v| format!(", {}", v)).collect();
    Side {
        at_call: format!("self.{}_at({}, {}{})", s.fn_name(), launch, tid, call_vars),
        vars,
        atoms,
        index: s.index.as_ref().map(&text),
        bp: text(&s.bp),
        wp: text(&s.wp),
        until: s.until.as_ref().map(&text),
        nonlinear,
    }
}

/// How a value is spelled for one of the two threads of a query.
fn printer<'a>(
    p: &'a Protocol,
    launch: &'a str,
    tid: &'a str,
    prefix: &'a str,
) -> impl Fn(&Sym) -> String + 'a {
    move |x: &Sym| {
        let var = |v: usize| format!("{}{}", prefix, p.binders[v].name);
        sym::verus(x, &Names { launch, tid, warp: None, var: &var, param_prefix: "self." })
    }
}

fn access(s: &Site) -> &'static str {
    if s.until.is_some() {
        "copy"
    } else if s.mode == Mode::Write {
        "store"
    } else {
        "load"
    }
}

/// What a failed lemma of two threads of a block says.
fn race_message(a: &Site, b: &Site) -> String {
    let line = |s: &Site| s.span.start().line;
    match (a.until.is_some(), b.until.is_some()) {
        (false, false) => format!(
            "data race: the {} at line {} and the {} at line {} can touch the same cell of `{}` from two threads in the same phase",
            access(a),
            line(a),
            access(b),
            line(b),
            a.buf
        ),
        (true, true) => format!(
            "data race: the copy at line {} and the copy at line {} can be in flight on the same cell of `{}` from two threads at the same time",
            line(a),
            line(b),
            a.buf
        ),
        _ => {
            let (copy, other) = if a.until.is_some() { (a, b) } else { (b, a) };
            format!(
                "data race: the copy at line {} is in flight {} a cell of `{}` that the {} at line {} can touch from another thread",
                line(copy),
                if copy.mode == Mode::Write { "to" } else { "from" },
                a.buf,
                access(other),
                line(other)
            )
        }
    }
}

/// Does the access depend on a value loaded from memory?
fn loads(s: &Site) -> bool {
    let load = |x: &Sym| x.mentions(&|y| matches!(y, Sym::Load(..)));
    s.index.as_ref().is_some_and(load) || s.guards.iter().any(load) || load(&s.bp) || load(&s.wp)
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
    match (&a.until, &b.until) {
        (None, None) => {
            out.push(format!("{} == {}", a.bp, b.bp));
            out.push(format!(
                "(((t1 as int) / 32int) != ((t2 as int) / 32int) || {} == {})",
                a.wp, b.wp
            ));
        }
        // A copy is in its two cells from the block phase of its issue to the block phase
        // of the wait that ends it, in every warp phase: it meets an access in one of those
        // block phases, and another copy if the two intervals meet.
        (Some(end), None) => out.push(format!("{} <= {} && {} <= {}", a.bp, b.bp, b.bp, end)),
        (None, Some(end)) => out.push(format!("{} <= {} && {} <= {}", b.bp, a.bp, a.bp, end)),
        (Some(end_a), Some(end_b)) => {
            out.push(format!("{} <= {} && {} <= {}", a.bp, end_b, b.bp, end_a))
        }
    }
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
    let nonlinear = sa.nonlinear || sb.nonlinear;
    let (digits, derived) = if nonlinear {
        let (ta, tb) = (printer(p, "l", "t1", "p_"), printer(p, "l", "t2", "q_"));
        equal_digits(&Known { p, site: a }, &Known { p, site: b }, &ta, &tb)
    } else {
        (String::new(), Vec::new())
    };
    let proof = if nonlinear {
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
        facts.extend(derived.iter().cloned());
        format!(" by (nonlinear_arith) requires {}", facts.join(", "))
    } else {
        String::new()
    };
    let msg = race_message(a, b);
    format!(
        "pub proof fn race_{}_{}(&self, l: Launch, t1: nat, t2: nat{}) requires {}, ensures false, {{ {} #[verifier::custom_err(\"{}\")] assert(false){}; }}",
        a.id,
        b.id,
        decls(&sa, &sb),
        reqs.join(", "),
        digits,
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
    let nonlinear = sa.nonlinear || sb.nonlinear;
    let (digits, derived) = if nonlinear {
        let (ta, tb) = (printer(p, "l1", "t1", "p_"), printer(p, "l2", "t2", "q_"));
        equal_digits(&Known { p, site: a }, &Known { p, site: b }, &ta, &tb)
    } else {
        (String::new(), Vec::new())
    };
    let proof = if nonlinear {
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
        // two blocks of one launch load one value from one cell
        if [a, b].iter().any(|s| loads(s)) {
            facts.push("l1.run.grid() == l2.run.grid()".to_string());
        }
        facts.extend(sa.atoms.iter().cloned());
        facts.extend(sb.atoms.iter().cloned());
        facts.extend(meet.iter().cloned());
        facts.extend(derived.iter().cloned());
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
        "pub proof fn grid_{}_{}(&self, l1: Launch, t1: nat, l2: Launch, t2: nat{}) requires {}, ensures false, {{ {} #[verifier::custom_err(\"{}\")] assert(false){}; }}",
        a.id,
        b.id,
        decls(&sa, &sb),
        reqs.join(", "),
        digits,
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

// ---------------------------------------------------------------------------------------
// Indices as digit strings
// ---------------------------------------------------------------------------------------
//
// `blockIdx.x * blockDim.x + threadIdx.x`, `row * stride + col`, `lo + k * step`: an index is
// usually a number written in a mixed radix, with digits that the launch or a loop bounds.
// Two such numbers are equal only if their digits are. Faial leaves this to the solver's
// default strategy for bounded non-linear integer arithmetic, or rewrites the index into a
// tuple (`delinearize.ml`). Verus's solver mode does neither reliably, so the same step is
// written out as a proof: split both indices by the same radix, show each remainder is a
// digit string below the radix (`digit__`), and conclude with the uniqueness of quotient and
// remainder (`radix__`). Both lemmas are proved once per kernel.

/// A sum of integer multiples of products of factors (a constant has no factors).
type Poly = Vec<(i128, Vec<Sym>)>;

fn poly(s: &Sym) -> Option<Poly> {
    let (k, mut terms) = sym::polynomial(s)?;
    if k != 0 {
        terms.push((k, Vec::new()));
    }
    Some(terms)
}

fn product(fs: &[Sym]) -> Sym {
    fs.iter().cloned().reduce(mul).unwrap_or(int(1))
}

fn poly_sym(p: &Poly) -> Sym {
    p.iter().fold(int(0), |acc, (c, fs)| add(acc, mul(int(*c), product(fs))))
}

/// `p == q * m + r`, term by term: a term that contains every factor of `m` goes to `q`.
fn divide(p: &Poly, m: &[Sym]) -> (Poly, Poly) {
    let (mut q, mut r) = (Vec::new(), Vec::new());
    for (c, fs) in p {
        let mut rest = fs.clone();
        let divisible = m.iter().all(|x| match rest.iter().position(|f| f == x) {
            Some(i) => {
                rest.remove(i);
                true
            }
            None => false,
        });
        if divisible { q.push((*c, rest)) } else { r.push((*c, fs.clone())) }
    }
    (q, r)
}

/// The polynomial as one digit: zero, or a single factor.
fn one_digit(p: &Poly) -> Option<Sym> {
    match p.as_slice() {
        [] => Some(int(0)),
        [(1, fs)] if fs.len() == 1 => Some(fs[0].clone()),
        _ => None,
    }
}

fn lt_fact(g: &Sym, a: &Sym, x: &Sym) -> bool {
    match g {
        Sym::Cmp(CmpOp::Lt, l, r) => **l == *a && **r == *x,
        Sym::Cmp(CmpOp::Gt, l, r) => **r == *a && **l == *x,
        Sym::And(l, r) => lt_fact(l, a, x) || lt_fact(r, a, x),
        _ => false,
    }
}

/// What is known of one access without arithmetic: the bounds of the thread, the block, the
/// loop variables, and the conditions on the path.
struct Known<'a> {
    p: &'a Protocol,
    site: &'a Site,
}

impl Known<'_> {
    fn below(&self, a: &Sym, x: &Sym) -> bool {
        if matches!((a, x), (Sym::Tid, Sym::Bdim) | (Sym::Bidx, Sym::Gdim)) {
            return true;
        }
        let ranged = self
            .site
            .binders
            .iter()
            .any(|b| *a == Sym::Var(*b) && self.p.binders[*b].hi.as_ref() == Some(x));
        ranged || self.site.guards.iter().any(|g| lt_fact(g, a, x))
    }

    fn nonneg(&self, a: &Sym) -> bool {
        sym::nonneg(a, &|v| self.p.binders.get(v).and_then(|b| b.lo.clone()))
    }

    fn positive(&self, x: &Sym) -> bool {
        matches!(x, Sym::Bdim | Sym::Gdim)
            || x.as_int().is_some_and(|k| k > 0)
            || self.site.guards.iter().any(|g| lt_fact(g, &int(0), x))
    }

    /// `r` as digits in the radix `xs` (most significant first): `r == d[0] * (xs[1] * ..) +
    /// d[1] * (xs[2] * ..) + .. + d[n-1]` with `0 <= d[i] < xs[i]`, each bound known.
    fn digits(&self, r: &Poly, xs: &[Sym]) -> Option<Vec<Sym>> {
        let mut r = r.clone();
        let mut out = Vec::new();
        for i in 0..xs.len() {
            let rest = &xs[i + 1..];
            let (q, r2) = if rest.is_empty() { (r.clone(), Vec::new()) } else { divide(&r, rest) };
            let d = one_digit(&q)?;
            let known = if d == int(0) {
                self.positive(&xs[i])
            } else {
                self.below(&d, &xs[i]) && self.nonneg(&d)
            };
            if !known {
                return None;
            }
            out.push(d);
            r = r2;
        }
        Some(out)
    }
}

/// The same for both threads and both blocks of a launch: a radix can only be made of these.
/// (A loaded value is, when its cell is: every thread of the launch gets the same.)
fn shared(f: &Sym) -> bool {
    match f {
        Sym::Param(_) | Sym::Bdim | Sym::Gdim => true,
        Sym::Load(_, index) => {
            !index.mentions(&|x| matches!(x, Sym::Tid | Sym::Warp | Sym::Bidx | Sym::Var(_)))
        }
        _ => false,
    }
}

fn permutations(items: &[Sym]) -> Vec<Vec<Sym>> {
    if items.len() <= 1 {
        return vec![items.to_vec()];
    }
    let mut out = Vec::new();
    for i in 0..items.len() {
        let mut rest = items.to_vec();
        let head = rest.remove(i);
        for mut tail in permutations(&rest) {
            tail.insert(0, head.clone());
            out.push(tail);
        }
    }
    out
}

/// Candidate radices: the sequences of up to three shared factors of the two indices,
/// longest first.
fn radices(a: &Poly, b: &Poly) -> Vec<Vec<Sym>> {
    let mut fs: Vec<Sym> = Vec::new();
    for (_, term) in a.iter().chain(b.iter()) {
        if term.len() < 2 {
            continue;
        }
        for f in term {
            if shared(f) && !fs.contains(f) {
                fs.push(f.clone());
            }
        }
    }
    fs.truncate(3);
    let n = fs.len();
    let mut out = Vec::new();
    for size in (1..=n).rev() {
        for mask in 0u32..(1 << n) {
            if mask.count_ones() as usize != size {
                continue;
            }
            let subset: Vec<Sym> =
                (0..n).filter(|i| mask & (1 << i) != 0).map(|i| fs[i].clone()).collect();
            out.extend(permutations(&subset));
        }
    }
    out
}

/// The proof that two equal indices have equal digits: its text, and the equalities it
/// establishes. Empty if the indices are not digit strings in a common radix.
fn equal_digits(
    ka: &Known,
    kb: &Known,
    ta: &dyn Fn(&Sym) -> String,
    tb: &dyn Fn(&Sym) -> String,
) -> (String, Vec<String>) {
    let none = (String::new(), Vec::new());
    let (Some(ia), Some(ib)) = (&ka.site.index, &kb.site.index) else { return none };
    let (Some(pa), Some(pb)) = (poly(ia), poly(ib)) else { return none };
    for xs in radices(&pa, &pb) {
        let ((qa, ra), (qb, rb)) = (divide(&pa, &xs), divide(&pb, &xs));
        if qa.is_empty() && qb.is_empty() {
            continue;
        }
        let (Some(da), Some(db)) = (ka.digits(&ra, &xs), kb.digits(&rb, &xs)) else { continue };
        // The radix and the remainders, written so that every step talks about the same terms:
        //   P[n-1] = x[n-1],  P[i] = (x[i] * P[i+1]);   R[n-1] = d[n-1],  R[i] = (d[i] * P[i+1] + R[i+1])
        let n = xs.len();
        let build = |t: &dyn Fn(&Sym) -> String, d: &[Sym]| {
            let mut p = vec![String::new(); n];
            let mut r = vec![String::new(); n];
            p[n - 1] = t(&xs[n - 1]);
            r[n - 1] = t(&d[n - 1]);
            for i in (0..n - 1).rev() {
                p[i] = format!("({} * {})", t(&xs[i]), p[i + 1]);
                r[i] = format!("({} * {} + {})", t(&d[i]), p[i + 1], r[i + 1]);
            }
            (p, r)
        };
        let ((p1, r1), (p2, r2)) = (build(ta, &da), build(tb, &db));
        let mut text = String::new();
        let mut derived = Vec::new();
        // each remainder is below its radix
        for i in (0..n - 1).rev() {
            text.push_str(&format!(
                "Self::digit__({}, {}, {}, {}); ",
                ta(&da[i]),
                ta(&xs[i]),
                p1[i + 1],
                r1[i + 1]
            ));
            text.push_str(&format!(
                "Self::digit__({}, {}, {}, {}); ",
                tb(&db[i]),
                tb(&xs[i]),
                p2[i + 1],
                r2[i + 1]
            ));
        }
        // each index is quotient * radix + remainder
        let (q1, q2) = (ta(&poly_sym(&qa)), tb(&poly_sym(&qb)));
        text.push_str(&format!(
            "assert({} == {} * {} + {}) by (nonlinear_arith); ",
            ta(ia),
            q1,
            p1[0],
            r1[0]
        ));
        text.push_str(&format!(
            "assert({} == {} * {} + {}) by (nonlinear_arith); ",
            tb(ib),
            q2,
            p2[0],
            r2[0]
        ));
        // so the quotients agree and the remainders agree, digit by digit
        text.push_str(&format!("Self::radix__({}, {}, {}, {}, {}); ", q1, r1[0], q2, r2[0], p1[0]));
        derived.push(format!("{} == {}", q1, q2));
        for i in 0..n - 1 {
            text.push_str(&format!(
                "Self::radix__({}, {}, {}, {}, {}); ",
                ta(&da[i]),
                r1[i + 1],
                tb(&db[i]),
                r2[i + 1],
                p1[i + 1]
            ));
            derived.push(format!("{} == {}", ta(&da[i]), tb(&db[i])));
        }
        derived.push(format!("{} == {}", ta(&da[n - 1]), tb(&db[n - 1])));
        return (text, derived);
    }
    none
}

/// The two lemmas the digit proofs rest on, members of the kernel type.
const DIGIT_LEMMAS: &str = "
    /// Quotient and remainder are unique.
    pub proof fn radix__(q1: int, r1: int, q2: int, r2: int, m: int)
        requires 0 <= r1 < m, 0 <= r2 < m, q1 * m + r1 == q2 * m + r2,
        ensures q1 == q2, r1 == r2,
    {
        if q1 < q2 { assert(q1 * m + m <= q2 * m) by (nonlinear_arith) requires q1 < q2, 0 < m; }
        if q2 < q1 { assert(q2 * m + m <= q1 * m) by (nonlinear_arith) requires q2 < q1, 0 < m; }
    }
    /// A digit followed by a digit string is a digit string.
    pub proof fn digit__(a: int, x: int, n: int, r: int)
        requires 0 <= a < x, 0 <= r < n,
        ensures 0 <= a * n + r < x * n,
    {
        assert(a * n + n <= x * n) by (nonlinear_arith) requires a < x, 0 < n;
        assert(0 <= a * n) by (nonlinear_arith) requires 0 <= a, 0 <= n;
    }
";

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
    if lemmas.to_string().contains("radix__") {
        lemmas.extend(tokens(DIGIT_LEMMAS));
    }
    Proofs { lemmas, race_body: tokens(&race_body), grid_body: tokens(&grid_body) }
}
