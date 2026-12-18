//! The inference ported from faial-subgroup.
//!
//! One walk over the kernel body, in execution order, that does two things at once:
//!
//!  1. it works out the kernel's *protocol*: one `Site` per memory access (buffer, index,
//!     the conditions and loop ranges it is under, the phases it happens in) and the block
//!     and warp *schedules* (the barriers, collectives and uniform guards every thread
//!     executes, in order);
//!  2. it rewrites the body into calls of the GPU model (`gpu/lib/gpu.rs`): accesses become
//!     `Buf::read` / `Buf::write`, guards around barriers are declared uniform, counted loops
//!     get the invariant that ties the thread's phase to the loop counter.
//!
//! Nothing here is trusted: the model checks every access against the footprint built from
//! the sites and every barrier against the schedule.
//!
//! Values loaded from memory. A load from a buffer parameter that the body never stores to
//! is a value with a name, `Sym::Load`: nobody writes the cell during the launch, so every
//! thread that loads it gets the same value (faial-subgroup: a read is an uninterpreted
//! function of its index). Where the result mentions such a value, the body proves at the
//! load that it is that value, from the model's rule for a location nobody may write
//! (`Buf::read`, `grid_quiescent`).
//!
//! A load from a buffer the body does store to, or from a shared array, is a known value
//! only where a barrier or a collective depends on it (a guard or a loop bound around one):
//! there the group must agree on it, so the value is named for the interval in which the
//! group loads it, the block phase (`Sym::BlockLoad`) or the warp phase (`Sym::WarpLoad`),
//! and the body proves at the load that no store can fall on the cell in that interval
//! (`block_quiescent`, `quiescent`). (faial-subgroup: a read is a function of its index and
//! of the number of stores to the array that precede it in the program text.) Everywhere
//! else such a load is not a known value.
//!
//! Asynchronous copies (`cp_async(&s[i], &x[j])`, `cp_async_commit()`, `cp_async_wait(n)`;
//! the model's rules are in `gpu/lib/gpu.rs`). The walk keeps the list of the thread's copies
//! that are in flight: for each its two cells, the conditions under which it is in flight
//! and its group. An issue adds a copy of the open group, a commit closes the group and ages
//! the others, a wait ends every copy of a group that it waits for. A copy has two sites,
//! the store to its destination and the load of its source, each declared from the block
//! phase of the issue to the block phase of the wait that ends it (`Site::until`), in every
//! warp phase. After each of the three operations the body states which copies are in
//! flight, and a loop states it in its invariant; the model checks all of it, as it checks
//! that no access of the thread touches a cell of a copy in flight and that the thread ends
//! with none. A copy with a source size (`cp_async_zfill(&s[i], &x[j], cond)`) is a copy in
//! all of this, whatever its condition is: the condition is part of the value it carries
//! (`Sym::Ite`), not of where it is. A copy of 16 bytes (`cp_async16`, `cp_async16_zfill`)
//! is four copies, of the cells from `i` and from `j`: eight sites, four copies in flight.
//!
//! A copy issued in a `for v in lo..hi` loop without barriers is a family (RFC 0014): one
//! record that leaves `v` open (`InFlight::over`) and stands for the copy of every
//! iteration that has issued it. In the loop those are the iterations before the one the
//! walk is in, found by a walk ahead over a copy of the body; after it, all of them. The
//! statement about the copies in flight then has two halves: a cell with a copy in flight
//! is the cell of one of these iterations, and each of these iterations has its copy in
//! flight, to that cell, from that source, with that value (`Walker::flights_text`; the
//! site's `wr_K_at` says that an iteration issues the copy, and is the trigger of both).
//! After the wait each copy of the family is a store of the thread, of the value the copy
//! carried. The loops may be nested: the record then leaves the variable of each open. The
//! body of such a kernel is given a larger limit for the solver (`Protocol::families`) and
//! is verified in pieces (`cuts_of`): the loops that issue the copies, the commit and the
//! wait, and what follows the barrier after them. A copy of 16 bytes in nested loops is
//! issued through a function of the expansion that states the model's rule as a frame
//! (`Protocol::framed`). A family may be in flight where a loop with barriers begins an
//! iteration (a fetch that runs ahead of the work on a tile): the iteration is then
//! verified in stretches, each a function of the expansion that the whole block calls
//! (`Walker::round`, `Stretch`), and a loop that issues copies in it from its invariants
//! alone (`Walker::isolation`).
//!
//! Floats (RFC 0011; `Walker::float`). A cell of a buffer of `f32` cells is loaded
//! through `uint_as_float` and stored through `float_as_uint`; an operation on floats is
//! rewritten to the model's function of its name (`a + b` to `f_add(a, b)`), whose result
//! the model names (`fadd(a, b)`). A float value is that name applied to the values of its
//! operands (`Sym::F`). Whether an expression is a float is read off its text before it is
//! lowered (`Walker::is_float`), because the walk keeps no type for a value it does not
//! know. A comparison of floats is the model's `f_lt`, and a condition with the name the
//! model gives it (`Sym::Flt`): of a branch, of a store, of a barrier (it is then the same
//! in every thread only if its operands are). The bits of a float (`float_as_uint`) are an
//! integer value like another. A shuffle of a float carries its bits.
//!
//! Correspondence with faial-subgroup:
//!   protocol extraction        -> `Walker::site`, the environment and the path
//!   wellformed.ml              -> `Walker::if_expr`, `Walker::for_loop`: code around a
//!                                 barrier must be under uniform guards
//!   aligned.ml, phasesplit.ml  -> the counters: a phase is the number of barriers executed,
//!                                 inside a barrier loop `entry + (v - lo) * per_iteration`

use crate::kernel::{Error, Kernel, Missing, ParamKind};
use crate::mma::{self, Mma};
use crate::sym::{
    self, CmpOp, F, FOp, Names, Sym, Ty, WrapOp, add, bits, cmp, flt, int, ite, mul, not, of_bits,
    simp, sub,
};
use crate::values::{self, NotFollowed, Plan};
use proc_macro2::Span;
use quote::format_ident;
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::rc::Rc;
use verus_syn::spanned::Spanned;
use verus_syn::visit::{self, Visit};
use verus_syn::visit_mut::{self, VisitMut};
use verus_syn::{
    BinOp, Block, Expr, ExprBinary, Ident, Lit, Pat, RangeLimits, Stmt, Type, UnOp, parse_quote,
    parse_quote_spanned,
};

/// The name of the thread handle in the expansion.
pub const TH: &str = "th__";
/// The state of the thread at the entry of the body, where it has a name (`Walker::round`).
pub const ENTRY: &str = "e__";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Level {
    Block,
    Warp,
}

/// A synchronisation event of the model.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ev {
    /// `sync_threads()`
    Sync,
    /// `sync_warp()`
    WarpSync,
    Shfl,
    ShflXor,
    Reduce,
    /// `mma_bf16(c, a, b)`: the multiply-accumulate of the tensor cores (RFC 0012)
    Mma,
}

impl Ev {
    pub fn level(self) -> Level {
        match self {
            Ev::Sync => Level::Block,
            _ => Level::Warp,
        }
    }

    /// The constructor of the model's event type.
    pub fn model(self) -> &'static str {
        match self {
            Ev::Sync => "BlockEv::Sync",
            Ev::WarpSync => "WarpEv::Sync",
            Ev::Shfl => "WarpEv::Shfl",
            Ev::ShflXor => "WarpEv::ShflXor",
            Ev::Reduce => "WarpEv::Reduce",
            Ev::Mma => "WarpEv::Mma",
        }
    }

    pub fn json(self) -> &'static str {
        match self {
            Ev::Sync => "sync",
            Ev::WarpSync => "warp-sync",
            Ev::Shfl => "shfl",
            Ev::ShflXor => "shfl-xor",
            Ev::Reduce => "reduce",
            Ev::Mma => "mma",
        }
    }
}

/// The schedule of one level, as the structure of the code around its events.
#[derive(Clone, Debug)]
pub enum Sched {
    Ev(Ev),
    /// A branch that contains events of this level. `guarded`: the guard itself is an event
    /// of this level (it is not when the branch was declared uniform at a coarser level).
    If {
        cond: Sym,
        guarded: bool,
        then: Vec<Sched>,
        els: Vec<Sched>,
    },
    /// A counted loop that contains events of this level. `per_iter` is the number of events
    /// of one iteration, the guard included if `guarded`; it is a literal.
    Loop {
        binder: usize,
        lo: Sym,
        trips: Sym,
        guarded: bool,
        per_iter: i128,
        body: Vec<Sched>,
    },
}

/// Number of events in a schedule.
pub fn sched_len(items: &[Sched]) -> Sym {
    let mut n = int(0);
    for it in items {
        n = add(n, item_len(it));
    }
    n
}

pub fn item_len(it: &Sched) -> Sym {
    match it {
        Sched::Ev(_) => int(1),
        Sched::If { cond, guarded, then, els } => {
            add(int(*guarded as i128), ite(cond.clone(), sched_len(then), sched_len(els)))
        }
        Sched::Loop { trips, guarded, per_iter, .. } => {
            add(mul(trips.clone(), int(*per_iter)), int(*guarded as i128))
        }
    }
}

/// The variable of a counted loop: `lo <= v < hi`. A bound the inference does not know is
/// `None`.
#[derive(Clone, Debug)]
pub struct Binder {
    /// Name in the generated specification functions.
    pub name: String,
    /// Name in the kernel body.
    pub exec: Ident,
    pub ty: Ty,
    pub lo: Option<Sym>,
    pub hi: Option<Sym>,
    /// For a variable without an upper bound of its own (the iteration count of a loop
    /// with a step): a value it stays below, for tools that enumerate it.
    pub below: Option<Sym>,
    /// The variable of `for v in lo..hi`: it takes every value from `lo` to `hi`, once.
    pub plain: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Read,
    Write,
}

/// Why an access may not happen although every condition of its site holds: the inference
/// leaves out what it does not know, and a site is then more than the body does.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Maybe {
    /// It is under a condition whose value the inference does not know.
    Condition,
    /// It is in a loop of which the inference does not know that it runs once.
    Loop,
}

/// One memory access of the body.
#[derive(Clone, Debug)]
pub struct Site {
    pub id: usize,
    pub mode: Mode,
    pub buf: String,
    /// `None`: the index is not a value the inference knows; the site is any cell.
    pub index: Option<Sym>,
    /// Conditions on the path (those the inference knows).
    pub guards: Vec<Sym>,
    /// `None`: the access happens exactly when the guards hold, for every value of the
    /// binders. Otherwise it may also not happen then, and why.
    pub maybe: Option<Maybe>,
    /// The loop variables the site depends on, outermost first.
    pub binders: Vec<usize>,
    /// Block phase and warp phase of the access.
    pub bp: Sym,
    pub wp: Sym,
    pub span: Span,
    /// One of the two cells of an asynchronous copy (`cp_async`): the access is declared in
    /// every block phase from `bp` to this one, the block phase of the wait that ends the
    /// copy, and in every warp phase of those (`wp` is not used). `None`: a load or a store.
    pub until: Option<Sym>,
    /// Of a copy that a wait ends on every path: the block phase of that wait, written for
    /// the iteration that issued the copy (`until` writes a wait after a loop as the walk
    /// meets it there). Where the wait is one or another, with a phase of its own, by
    /// cases. The copy is the thread's store in that block phase.
    pub lands: Option<Sym>,
    /// A copy that is in flight where a loop with block barriers begins or ends an
    /// iteration.
    pub crosses: bool,
}

impl Site {
    pub fn fn_name(&self) -> String {
        format!("{}_{}", if self.mode == Mode::Write { "wr" } else { "rd" }, self.id)
    }
}

/// A copy of the body whose value the walk for values follows: what each of its cells
/// carries, as a function of the thread that issues it and of the iterations around it.
#[derive(Clone, Debug)]
struct Copied {
    /// The write sites of its cells, in the order of the cells.
    sites: Vec<usize>,
    /// Cell `k` carries cell `src_ix + k` of `src`,
    src: String,
    src_ix: Sym,
    /// or zero where this does not hold (a copy with a source size).
    take: Option<Sym>,
    /// The statement of the body's own block that it is in (`Walker::top`).
    top: usize,
}

/// What an earlier walk found of the whole body (`Walker::known`): its accesses, the
/// copies whose values are followed, and the variables of its loops. A walk numbers them as
/// it meets them, the same in every walk.
#[derive(Clone, Debug)]
struct Known {
    sites: Vec<Site>,
    copied: Vec<Copied>,
    binders: Vec<Binder>,
}

/// A stretch of an iteration of a loop with barriers, verified as a function of its own
/// (`Walker::round`).
#[derive(Clone, Debug, Default)]
pub struct Stretch {
    pub name: String,
    /// The variables of the loops around it and the locals it names, with their types.
    pub params: Vec<(String, String)>,
    /// The type of what it returns: what the locals it assigns hold at its end.
    pub returns: Option<String>,
    pub requires: Vec<String>,
    pub ensures: Vec<String>,
    /// Its statements, and the value it returns.
    pub body: proc_macro2::TokenStream,
}

#[derive(Clone, Debug, Default)]
pub struct Protocol {
    /// The stretches of the iterations that are verified so.
    pub stretches: Vec<Stretch>,
    pub binders: Vec<Binder>,
    pub sites: Vec<Site>,
    pub block: Vec<Sched>,
    pub warp: Vec<Sched>,
    /// The buffers of which the protocol or a proof in the body uses a loaded value. The
    /// kernel stores to none of them (and they are global buffers, as every buffer argument).
    pub quiet: BTreeSet<String>,
    /// The kernel has an operation on asynchronous copies (`Protocol::async_copies`).
    pub async_copies: bool,
    /// The kernel issues copies in a loop without barriers (a family, RFC 0014).
    pub families: bool,
    /// The kernel issues a copy of 16 bytes in two nested loops without barriers. Such a
    /// copy is issued through a function of the expansion (`copy16__`) that says what the
    /// model's rule says in another form: which copies are in flight after it, and that the
    /// others are as they were, instead of the map of the copies in flight with four more
    /// entries.
    pub framed: bool,
    /// The shared arrays of which the body uses that no other lane of the warp stores to a
    /// cell where a thread loads it (`undisturbed` of the model), shown by the kernel's race
    /// proof: every store to such an array is an asynchronous copy. Each has a lemma that
    /// says it (`undisturbed__B`).
    pub undisturbed: BTreeSet<String>,
    /// Walk for values: the loads from a cell of a copy of 16 bytes of the same iteration of
    /// a loop with barriers, where the cell among the four depends on the thread
    /// (`mma::Staged`).
    pub staged: Vec<mma::Staged>,
    /// The multiply-accumulates of the tensor cores, in the order of the walk.
    pub mmas: Vec<Mma>,
    /// VALUES ONLY. The locals that a loop carries from one iteration to the next and whose
    /// values the walk for values derives (RFC 0015, stage 3): one loop of a kernel.
    pub carried: Option<mma::Carried>,
}

/// The loaded values that a value mentions.
fn note_loads(s: &Sym, out: &mut BTreeSet<Sym>) {
    s.walk(&mut |x| {
        if x.is_load() {
            out.insert(x.clone());
        }
    });
}

/// The loaded values that a schedule mentions: the ones a barrier or collective depends on.
fn sched_loads(items: &[Sched], out: &mut BTreeSet<Sym>) {
    for it in items {
        match it {
            Sched::Ev(_) => {}
            Sched::If { cond, then, els, .. } => {
                note_loads(cond, out);
                sched_loads(then, out);
                sched_loads(els, out);
            }
            Sched::Loop { lo, trips, body, .. } => {
                note_loads(lo, out);
                note_loads(trips, out);
                sched_loads(body, out);
            }
        }
    }
}

/// The loaded values that a protocol mentions.
fn loads_of(p: &Protocol, out: &mut BTreeSet<Sym>) {
    let note = note_loads;
    let sched = sched_loads;
    for b in &p.binders {
        for s in [&b.lo, &b.hi, &b.below].into_iter().flatten() {
            note(s, out);
        }
    }
    for s in &p.sites {
        if let Some(ix) = &s.index {
            note(ix, out);
        }
        for g in &s.guards {
            note(g, out);
        }
        note(&s.bp, out);
        note(&s.wp, out);
        if let Some(u) = &s.until {
            note(u, out);
        }
    }
    sched(&p.block, out);
    sched(&p.warp, out);
    for m in &p.mmas {
        note(&m.pos, out);
        for g in &m.guards {
            note(g, out);
        }
    }
}

// ---------------------------------------------------------------------------------------
// Syntactic scans
// ---------------------------------------------------------------------------------------

fn call_name(func: &Expr) -> Option<String> {
    match func {
        Expr::Path(p) if p.qself.is_none() => p.path.get_ident().map(|i| i.to_string()),
        Expr::Paren(p) => call_name(&p.expr),
        _ => None,
    }
}

fn event_of(name: &str) -> Option<Ev> {
    Some(match name {
        "sync_threads" => Ev::Sync,
        "sync_warp" => Ev::WarpSync,
        "shfl" => Ev::Shfl,
        "shfl_xor" => Ev::ShflXor,
        "reduce_sum" => Ev::Reduce,
        mma::CALL => Ev::Mma,
        _ => return None,
    })
}

/// Which levels have an event somewhere in a piece of code.
#[derive(Default, Clone, Copy)]
struct Levels {
    block: bool,
    warp: bool,
}

impl Levels {
    fn any(self) -> bool {
        self.block || self.warp
    }

    /// The level whose group must agree on a guard around this code.
    fn coarsest(self) -> Level {
        if self.block { Level::Block } else { Level::Warp }
    }

    fn of_expr(e: &Expr) -> Levels {
        let mut l = Levels::default();
        l.visit_expr(e);
        l
    }

    fn of_block(b: &Block) -> Levels {
        let mut l = Levels::default();
        l.visit_block(b);
        l
    }
}

impl<'ast> Visit<'ast> for Levels {
    fn visit_expr_call(&mut self, c: &'ast verus_syn::ExprCall) {
        if let Some(ev) = call_name(&c.func).as_deref().and_then(event_of) {
            match ev.level() {
                Level::Block => self.block = true,
                Level::Warp => self.warp = true,
            }
        }
        visit::visit_expr_call(self, c);
    }
}

/// Whether the body of a kernel contains an operation on asynchronous copies.
pub fn has_copies(body: &Block) -> bool {
    CopyOps::of_block(body).any()
}

/// Whether the body of a kernel contains a multiply-accumulate of the tensor cores.
pub fn has_mma(body: &Block) -> bool {
    struct Found(bool);
    impl<'ast> Visit<'ast> for Found {
        fn visit_expr_call(&mut self, c: &'ast verus_syn::ExprCall) {
            if call_name(&c.func).as_deref() == Some(mma::CALL) {
                self.0 = true;
            }
            visit::visit_expr_call(self, c);
        }
    }
    let mut found = Found(false);
    found.visit_block(body);
    found.0
}

/// Which operations on asynchronous copies a piece of code contains.
#[derive(Default, Clone, Copy)]
struct CopyOps {
    issue: bool,
    /// A copy of 16 bytes is issued: four copies in flight for each thread.
    wide: bool,
    commit: bool,
    wait: bool,
}

impl CopyOps {
    fn any(self) -> bool {
        self.issue || self.commit || self.wait
    }

    fn of_block(b: &Block) -> CopyOps {
        let mut c = CopyOps::default();
        c.visit_block(b);
        c
    }
}

impl<'ast> Visit<'ast> for CopyOps {
    fn visit_expr_call(&mut self, c: &'ast verus_syn::ExprCall) {
        match call_name(&c.func).as_deref() {
            Some("cp_async" | "cp_async_zfill") => self.issue = true,
            Some("cp_async16" | "cp_async16_zfill") => {
                self.issue = true;
                self.wide = true;
            }
            Some("cp_async_commit") => self.commit = true,
            Some("cp_async_wait") => self.wait = true,
            _ => {}
        }
        visit::visit_expr_call(self, c);
    }
}

/// `e` as `X << 16`, through parentheses: `X`.
fn shifted_by_16(e: &mut Expr) -> Option<&mut Expr> {
    match e {
        Expr::Paren(p) => shifted_by_16(&mut p.expr),
        Expr::Group(g) => shifted_by_16(&mut g.expr),
        Expr::Binary(b) if matches!(b.op, BinOp::Shl(_)) => {
            let by = match &*b.right {
                Expr::Lit(l) => match &l.lit {
                    Lit::Int(i) => i.base10_parse::<u32>().ok(),
                    _ => None,
                },
                _ => None,
            };
            if by == Some(16) { Some(&mut b.left) } else { None }
        }
        _ => None,
    }
}

/// For Verus, by its bit-vector solver: the two halves of a word (`w >> 16`, `w & 0xffff`:
/// the model's `half`) are the quotient and the remainder that the inference works with.
fn halves_facts(span: Span) -> proc_macro2::TokenStream {
    quote::quote_spanned! {span=>
        assert(forall|w__: u32| #[trigger] (w__ >> 16) == w__ / 65536) by (bit_vector);
        assert(forall|w__: u32| #[trigger] (w__ & 0xffff) == w__ % 65536) by (bit_vector);
    }
}

/// Does the expression assign to anything: to a local, to an element of a register, to a
/// cell? (Asked of the right side of a compound assignment, `Walker::assigning_operand`.)
/// What could assign without showing it counts as well: a `&mut`. (A kernel has no macro,
/// `Missing::Macro`.)
fn assigns(e: &Expr) -> bool {
    struct Assigns(bool);
    impl<'ast> Visit<'ast> for Assigns {
        fn visit_expr(&mut self, e: &'ast Expr) {
            match e {
                Expr::Assign(_) => self.0 = true,
                Expr::Binary(b) if is_assign_op(&b.op) => self.0 = true,
                Expr::Reference(r) if r.mutability.is_some() => self.0 = true,
                _ => visit::visit_expr(self, e),
            }
        }
    }
    let mut found = Assigns(false);
    found.visit_expr(e);
    found.0
}

fn is_assign_op(op: &BinOp) -> bool {
    matches!(
        op,
        BinOp::AddAssign(_)
            | BinOp::SubAssign(_)
            | BinOp::MulAssign(_)
            | BinOp::DivAssign(_)
            | BinOp::RemAssign(_)
            | BinOp::BitXorAssign(_)
            | BinOp::BitAndAssign(_)
            | BinOp::BitOrAssign(_)
            | BinOp::ShlAssign(_)
            | BinOp::ShrAssign(_)
    )
}

/// Is the type `f32` (or `f64`, which is refused where it is used)?
fn float_type(ty: &Type) -> bool {
    matches!(ty, Type::Path(p) if p.path.is_ident("f32") || p.path.is_ident("f64"))
}

fn local_name(e: &Expr) -> Option<String> {
    match e {
        Expr::Path(p) if p.qself.is_none() => p.path.get_ident().map(|i| i.to_string()),
        Expr::Paren(p) => local_name(&p.expr),
        _ => None,
    }
}

/// The local that an assignment to `e` changes: `e` itself, or the register (a local array,
/// RFC 0012) that `e` is an element of. (For a store, that is the name of the buffer,
/// which is no local: nothing is kept for it that an assignment would change.)
fn assigned_name(e: &Expr) -> Option<String> {
    match e {
        Expr::Index(ix) => local_name(&ix.expr),
        Expr::Paren(p) => assigned_name(&p.expr),
        other => local_name(other),
    }
}

/// The locals a piece of code may assign.
#[derive(Default)]
struct Assigned(HashSet<String>);

impl<'ast> Visit<'ast> for Assigned {
    fn visit_expr_assign(&mut self, a: &'ast verus_syn::ExprAssign) {
        if let Some(n) = assigned_name(&a.left) {
            self.0.insert(n);
        }
        visit::visit_expr_assign(self, a);
    }

    fn visit_expr_binary(&mut self, b: &'ast ExprBinary) {
        if is_assign_op(&b.op) {
            if let Some(n) = assigned_name(&b.left) {
                self.0.insert(n);
            }
        }
        visit::visit_expr_binary(self, b);
    }

    // `r.set(k, v)` of vstd assigns an element of the array `r`
    fn visit_expr_method_call(&mut self, m: &'ast verus_syn::ExprMethodCall) {
        if m.method == "set" {
            if let Some(n) = local_name(&m.receiver) {
                self.0.insert(n);
            }
        }
        visit::visit_expr_method_call(self, m);
    }

    fn visit_expr_reference(&mut self, r: &'ast verus_syn::ExprReference) {
        if r.mutability.is_some() {
            if let Some(n) = local_name(&r.expr) {
                self.0.insert(n);
            }
        }
        visit::visit_expr_reference(self, r);
    }
}

/// Is the value one that a generated invariant can state: not a value loaded from memory,
/// not a float, not what an invariant of the author says a local holds?
fn plain_value(s: &Sym) -> bool {
    !s.mentions(&|x| {
        x.is_load()
            || matches!(
                x,
                Sym::At(..)
                    | Sym::Mem(..)
                    | Sym::Spec(..)
                    | Sym::F(..)
                    | Sym::Bits(..)
                    | Sym::Bf16(..)
                    | Sym::Pack16(..)
                    | Sym::Flt(..)
            )
    })
}

/// Where the walk is between two statements of an iteration that is verified in stretches
/// (`Walker::round`).
struct Point {
    /// What holds of the thread there: where it is, what it has in flight, and that it has
    /// stored nothing since the last barrier.
    thread: Vec<String>,
    /// The same without what a copy in flight carries, for a stretch that does nothing to
    /// the copies (`Walker::round`).
    quiet: Vec<String>,
    /// What the locals hold there.
    env: Env,
}

/// The names a piece of code mentions, and whether it has a macro call (whose names are
/// not seen).
#[derive(Default)]
struct Mentioned {
    names: BTreeSet<String>,
    macros: bool,
}

impl<'ast> Visit<'ast> for Mentioned {
    fn visit_expr_path(&mut self, p: &'ast verus_syn::ExprPath) {
        if let (None, Some(id)) = (&p.qself, p.path.get_ident()) {
            self.names.insert(id.to_string());
        }
    }

    fn visit_macro(&mut self, _: &'ast verus_syn::Macro) {
        self.macros = true;
    }
}

/// The names through which a piece of code stores: `NAME[..] = ..`.
#[derive(Default)]
struct Stored(HashSet<String>);

impl<'ast> Visit<'ast> for Stored {
    fn visit_expr_assign(&mut self, a: &'ast verus_syn::ExprAssign) {
        if let Expr::Index(ix) = &*a.left {
            if let Some(n) = local_name(&ix.expr) {
                self.0.insert(n);
            }
        }
        visit::visit_expr_assign(self, a);
    }

    fn visit_expr_binary(&mut self, b: &'ast ExprBinary) {
        if is_assign_op(&b.op) {
            if let Expr::Index(ix) = &*b.left {
                if let Some(n) = local_name(&ix.expr) {
                    self.0.insert(n);
                }
            }
        }
        visit::visit_expr_binary(self, b);
    }
}

/// How often a piece of code assigns one local.
struct CountAssign<'a> {
    name: &'a str,
    n: usize,
}

impl<'ast> Visit<'ast> for CountAssign<'_> {
    fn visit_expr_assign(&mut self, a: &'ast verus_syn::ExprAssign) {
        if local_name(&a.left).as_deref() == Some(self.name) {
            self.n += 1;
        }
        visit::visit_expr_assign(self, a);
    }

    fn visit_expr_binary(&mut self, b: &'ast ExprBinary) {
        if is_assign_op(&b.op) && local_name(&b.left).as_deref() == Some(self.name) {
            self.n += 1;
        }
        visit::visit_expr_binary(self, b);
    }

    fn visit_expr_reference(&mut self, r: &'ast verus_syn::ExprReference) {
        if r.mutability.is_some() && local_name(&r.expr).as_deref() == Some(self.name) {
            self.n += 1;
        }
        visit::visit_expr_reference(self, r);
    }
}

/// How often a piece of code changes one local or an element of it (a register).
struct Changes<'a> {
    name: &'a str,
    n: usize,
}

impl<'ast> Visit<'ast> for Changes<'_> {
    fn visit_expr_assign(&mut self, a: &'ast verus_syn::ExprAssign) {
        if assigned_name(&a.left).as_deref() == Some(self.name) {
            self.n += 1;
        }
        visit::visit_expr_assign(self, a);
    }

    fn visit_expr_binary(&mut self, b: &'ast ExprBinary) {
        if is_assign_op(&b.op) && assigned_name(&b.left).as_deref() == Some(self.name) {
            self.n += 1;
        }
        visit::visit_expr_binary(self, b);
    }

    fn visit_expr_method_call(&mut self, m: &'ast verus_syn::ExprMethodCall) {
        if m.method == "set" && local_name(&m.receiver).as_deref() == Some(self.name) {
            self.n += 1;
        }
        visit::visit_expr_method_call(self, m);
    }

    fn visit_expr_reference(&mut self, r: &'ast verus_syn::ExprReference) {
        if r.mutability.is_some() && local_name(&r.expr).as_deref() == Some(self.name) {
            self.n += 1;
        }
        visit::visit_expr_reference(self, r);
    }
}

/// Is `e` the local `name`, or made of it: does it name that local, or one that the
/// statements before it declare from such a value?
fn made_of(e: &Expr, name: &str, before: &[Stmt]) -> bool {
    let mut from: BTreeSet<String> = [name.to_string()].into();
    let names_one = |from: &BTreeSet<String>, e: &Expr| {
        let mut m = Mentioned::default();
        m.visit_expr(e);
        !m.names.is_disjoint(from)
    };
    for stmt in before {
        let Stmt::Local(l) = stmt else { continue };
        let Some(init) = &l.init else { continue };
        if names_one(&from, &init.expr) {
            let mut bound = Bound::default();
            bound.visit_pat(&l.pat);
            from.extend(bound.0);
        }
    }
    names_one(&from, e)
}

/// How many multiply-accumulates a piece of code has.
struct MmaCalls(usize);

impl<'ast> Visit<'ast> for MmaCalls {
    fn visit_expr_call(&mut self, c: &'ast verus_syn::ExprCall) {
        if call_name(&c.func).as_deref() == Some(mma::CALL) {
            self.0 += 1;
        }
        visit::visit_expr_call(self, c);
    }
}

/// A place where the body gets a proof for Verus's bit-vector solver (`x & m`, `x >> k`,
/// `lo | (hi << 16)`), as the walk for values found it. That walk knows values that the last
/// walk, which writes the body, does not (what a multiply-accumulate returns, what a local
/// holds after a loop): the last walk writes the proof where either of the two knows enough,
/// so that the body can show what the kernel says of its values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lowered {
    No,
    /// `x & m` or `x >> k`, of an `x` of this type.
    Bits(Ty),
    /// `lo | (hi << 16)` of two words, with a `lo` below 2^16.
    Pack,
}

/// An accumulator that the walk for values has found (`Walker::accumulators`).
#[derive(Clone)]
struct Accum {
    /// The number of its instruction.
    id: usize,
    /// The six words of A and B, which may mention the loop variable.
    ab: Vec<Sym>,
    acc: mma::Acc,
}

/// A loop that carries locals (`mma::Carried`), while the walk for values is in it.
#[derive(Clone)]
struct Carrying {
    binder: usize,
    /// What the functions of the loop take.
    sig: mma::Sig,
    /// The conditions on the path at the head of the loop.
    path: Vec<Sym>,
    /// The shuffles met so far whose operand is stated of every lane.
    shuffles: Vec<mma::Shuffle>,
    /// Values that have a name, each with the name: what the thread supplied to a shuffle
    /// is the function of that shuffle at the thread (`names`, in the order of the walk),
    /// and what a local holds last in an iteration is its function of the next iteration
    /// (`ends`, in the order in which they are applied). A value that a local is given has
    /// its parts under these names.
    names: Vec<(Sym, Sym)>,
    ends: Vec<(Sym, Sym)>,
    /// The lane that a shuffle of the loop names is a thread of the block
    /// (`complete_warps`). Where that is not known a shuffle is not followed: what it gives
    /// a lane of a short warp may be anything.
    complete: bool,
    /// While the functions of the loop are looked for (`carried`): the instructions whose
    /// registers it may carry, of which the walk finds what they take.
    sought: Vec<usize>,
    /// Those instructions and the shuffles, in the order of the walk: in one iteration each
    /// is made of what the locals hold at its head and of those before it.
    order: Vec<Step>,
}

/// A step of an iteration that gives a lane what depends on other lanes (`Carrying::order`).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Step {
    /// A multiply-accumulate, by its number.
    Product(usize),
    /// A shuffle, by its place in `Carrying::shuffles`.
    Shuffle(usize),
}

/// Is every warp of a block one of 32 threads where a loop runs, as far as the kernel says
/// it without a proof: the loop has a multiply-accumulate among its statements (`products`),
/// which the model accepts of a complete warp only, or a clause of the launch contract is
/// `block_dim() == N` for a literal multiple of 32, or `block_dim() % 32 == 0`.
fn complete_warps(kernel: &Kernel, products: bool) -> bool {
    fn bare(e: &Expr) -> &Expr {
        match e {
            Expr::Paren(p) => bare(&p.expr),
            _ => e,
        }
    }
    fn literal(e: &Expr) -> Option<i128> {
        match bare(e) {
            Expr::Lit(l) => match &l.lit {
                Lit::Int(i) => i.base10_parse::<i128>().ok(),
                _ => None,
            },
            _ => None,
        }
    }
    fn block_dim(e: &Expr) -> bool {
        matches!(bare(e), Expr::Call(c) if c.args.is_empty() && call_name(&c.func).as_deref() == Some("block_dim"))
    }
    fn says(x: &Expr, y: &Expr) -> bool {
        if block_dim(x) {
            return literal(y).is_some_and(|n| n > 0 && n % 32 == 0);
        }
        match bare(x) {
            Expr::Binary(b) if matches!(b.op, BinOp::Rem(_)) => {
                block_dim(&b.left) && literal(&b.right) == Some(32) && literal(y) == Some(0)
            }
            _ => false,
        }
    }
    products
        || kernel.requires.iter().any(|r| match bare(r) {
            Expr::Binary(b) if matches!(b.op, BinOp::Eq(_)) => {
                says(&b.left, &b.right) || says(&b.right, &b.left)
            }
            _ => false,
        })
}

/// A local that a counted loop advances by the same amount in every iteration:
/// `x += step;` once, at the top level of the body.
#[derive(Clone)]
struct Induction {
    name: String,
    /// Its value when the loop starts.
    start: Val,
    step: Sym,
}

/// A loop whose iterations are numbered by a variable of the protocol.
struct Counted {
    binder: Binder,
    /// What the body sees besides: the loop variable itself, if the binder is it.
    scope: Vec<(String, Slot)>,
    /// Locals with a known value in every iteration, in terms of the binder.
    presets: Vec<(String, Val)>,
    /// The number of the iteration the binder stands for (0 for the first), the number of
    /// iterations, and the binder's value in the first iteration. `None`: not known.
    iter: Option<Sym>,
    trips: Option<Sym>,
    first: Option<Sym>,
    /// The loop's invariants of the form `local == e`, for a local that it assigns.
    kept: Vec<Kept>,
    /// An invariant of the loop names a cell of memory.
    cells: bool,
    /// The registers of four floats that the loop assigns, as they are before it: each may
    /// be an accumulator (`Walker::accumulators`).
    regs: Vec<(String, Reg)>,
    /// The float locals that the loop assigns and that have no invariant of the author, as
    /// they are before it: the loop may carry each (`Walker::carried`).
    floats: Vec<(String, Val)>,
}

/// The names a pattern binds.
#[derive(Default)]
struct Bound(Vec<String>);

impl<'ast> Visit<'ast> for Bound {
    fn visit_pat_ident(&mut self, p: &'ast verus_syn::PatIdent) {
        self.0.push(p.ident.to_string());
        visit::visit_pat_ident(self, p);
    }
}

/// Rewrites the launch queries inside specification code (invariants, assertions, the
/// launch contract), where they are not calls but values of the model.
pub struct SpecQueries<'a> {
    /// What `block_dim()`, `grid_dim()` and `block_idx()` are fields of.
    pub launch: &'a str,
    /// What `thread_idx()` is; `None` where there is no thread (the launch contract).
    pub tid: Option<&'a str>,
    pub errors: Vec<Error>,
}

impl VisitMut for SpecQueries<'_> {
    fn visit_expr_mut(&mut self, e: &mut Expr) {
        visit_mut::visit_expr_mut(self, e);
        let Expr::Call(c) = e else { return };
        let Some(name) = call_name(&c.func) else { return };
        let field = match name.as_str() {
            "block_dim" => "bdim",
            "grid_dim" => "gdim",
            "block_idx" => "bidx",
            "thread_idx" => "",
            _ => return,
        };
        if !c.args.is_empty() {
            self.errors.push(Error::new(c.span(), format!("`{}()` takes no argument", name)));
            return;
        }
        let text = if field.is_empty() {
            match self.tid {
                Some(t) => format!("({})", t),
                None => {
                    self.errors.push(Error::new(
                        c.span(),
                        "the launch contract holds for a whole block; it cannot mention `thread_idx()`",
                    ));
                    return;
                }
            }
        } else {
            format!("({}.{})", self.launch, field)
        };
        match verus_syn::parse_str::<Expr>(&text) {
            Ok(new) => *e = new,
            Err(err) => self.errors.push(Error::new(c.span(), format!("internal error: {}", err))),
        }
    }
}

/// `old(BUF)[INDEX]` or `entry(BUF)[INDEX]`, in a specification of the body: which of the
/// two, and the buffer.
fn cell_query(ix: &verus_syn::ExprIndex) -> Option<(String, &Expr)> {
    let mut callee: &Expr = &ix.expr;
    while let Expr::Paren(p) = callee {
        callee = &p.expr;
    }
    let Expr::Call(c) = callee else { return None };
    let name = call_name(&c.func)?;
    if (name == "old" || name == "entry") && c.args.len() == 1 {
        Some((name, &c.args[0]))
    } else {
        None
    }
}

/// A clause of the launch contract (`requires`) as the expansion states it.
pub struct Clause {
    /// The clause, with every cell of a buffer that it names as the value of the model.
    pub expr: Expr,
    /// It names a cell of a buffer (RFC 0013): it is a fact about what the device holds
    /// when the kernel is launched, and the host is asked for it of that.
    pub contents: bool,
}

/// Rewrites the cells of buffers that a clause of the launch contract names (RFC 0013):
/// `buf[i]`, cell `i` of a buffer argument that the kernel never stores to, as the launch
/// finds it. Nobody stores to such a cell, so it has one value for the whole launch, and that
/// is what every load of it by any thread of any block returns (`GridRun::stable`). A cell of
/// a buffer of `f32` cells is the float with the bits that the model has for it.
struct ContractCells<'a> {
    kernel: &'a Kernel,
    stored: &'a HashSet<String>,
    /// The buffers of which the clauses name a cell.
    named: HashSet<String>,
    /// Did the clause that is being rewritten name one?
    found: bool,
    errors: Vec<Error>,
}

impl VisitMut for ContractCells<'_> {
    fn visit_expr_mut(&mut self, e: &mut Expr) {
        visit_mut::visit_expr_mut(self, e);
        let Expr::Index(ix) = e else { return };
        if let Some((query, buf)) = cell_query(ix) {
            if let Some(b) = local_name(buf).filter(|b| self.kernel.is_buffer(b)) {
                self.errors.push(Error::new(
                    ix.span(),
                    format!(
                        "`{query}({b})[..]` in `requires`: a cell is written `{b}[..]` there, the cell as the launch finds it; a launch contract has no other moment to speak of"
                    ),
                ));
            }
            return;
        }
        let Some(buf) = local_name(&ix.expr).filter(|b| self.kernel.is_buffer(b)) else { return };
        let span = ix.span();
        if self.kernel.shared.iter().any(|s| s.name == buf) {
            self.errors.push(Error::new(
                span,
                format!(
                    "`{buf}[..]` in `requires`: `{buf}` is a shared array of the kernel, which every block gets when it starts; it holds nothing at the launch that a contract could speak of"
                ),
            ));
            return;
        }
        if self.stored.contains(&buf) {
            self.errors.push(Error::unsupported(
                span,
                Missing::StoredContents,
                &format!(
                    "`{buf}[..]` in `requires` is a cell of a buffer argument that the kernel never stores to, as the launch finds it; the kernel stores to `{buf}`"
                ),
            ));
            return;
        }
        self.found = true;
        self.named.insert(buf.clone());
        let b = Ident::new(&buf, span);
        // (an attribute of the cell, `#[trigger]`, stays on what the cell becomes)
        let (idx, attrs) = (&ix.index, &ix.attrs);
        *e = if self.kernel.is_float_buf(&buf) {
            parse_quote_spanned! {span=>
                #(#attrs)* f32_of_bits(launch.run.grid().stable(#b.id(), (#idx) as int))
            }
        } else {
            parse_quote_spanned! {span=>
                #(#attrs)* (launch.run.grid().stable(#b.id(), (#idx) as int))
            }
        };
    }
}

/// The clauses of the launch contract with their cells of buffers rewritten, and the buffers
/// of which they name a cell. The launch queries are left to the expansion (`SpecQueries`).
fn contract_of(
    kernel: &Kernel,
    stored: &HashSet<String>,
) -> (Vec<Clause>, HashSet<String>, Vec<Error>) {
    let mut cells =
        ContractCells { kernel, stored, named: HashSet::new(), found: false, errors: Vec::new() };
    let mut clauses = Vec::new();
    for r in &kernel.requires {
        let mut expr = r.clone();
        cells.found = false;
        cells.visit_expr_mut(&mut expr);
        clauses.push(Clause { expr, contents: cells.found });
    }
    (clauses, cells.named, cells.errors)
}

/// Rewrites the cells of memory that a specification of the body names (an invariant, an
/// assertion): `old(buf)[i]`, cell `i` of a buffer argument that the kernel never stores to,
/// as it was before the launch (every thread of the launch loads that value); `entry(buf)[i]`,
/// cell `i` of a buffer or a shared array in the block's view of memory at the entry of the
/// block phase the thread is in. A cell of a buffer of `f32` cells is the float with the bits
/// that the model has for it.
struct BodyCells<'a> {
    buffer_of: &'a dyn Fn(&Expr) -> Option<String>,
    read_only: &'a dyn Fn(&str) -> bool,
    is_float: &'a dyn Fn(&str) -> bool,
    errors: Vec<Error>,
}

impl VisitMut for BodyCells<'_> {
    fn visit_expr_mut(&mut self, e: &mut Expr) {
        visit_mut::visit_expr_mut(self, e);
        let Expr::Index(ix) = e else { return };
        let Some((query, buf_expr)) = cell_query(ix) else { return };
        let span = ix.span();
        let Some(buf) = (self.buffer_of)(buf_expr) else {
            self.errors.push(Error::new(
                buf_expr.span(),
                format!("`{}(..)[..]` names a cell of a buffer of the kernel", query),
            ));
            return;
        };
        let (b, th, idx) = (Ident::new(&buf, span), Ident::new(TH, span), &ix.index);
        if query == "old" {
            if !(self.read_only)(&buf) {
                self.errors.push(Error::new(
                    buf_expr.span(),
                    format!(
                        "`old({b})[..]` in the body of a kernel is a cell of a buffer argument that the kernel never stores to, as it was before the launch; `{b}` is not such a buffer (`entry({b})[..]` is its cell at the entry of the block phase)",
                        b = buf
                    ),
                ));
                return;
            }
            *e = parse_quote_spanned! {span=>
                (#th@.launch.run.grid().stable(self.#b.id(), (#idx) as int))
            };
        } else {
            *e = parse_quote_spanned! {span=>
                (#th@.launch.run.at(self.#b.id(), (#idx) as int, #th@.cphase, #th@.bphase))
            };
        }
        if (self.is_float)(&buf) {
            let cell = e.clone();
            *e = parse_quote_spanned! {span=> f32_of_bits(#cell) };
        }
    }
}

/// Does a specification name a cell of memory (`old(..)[..]`, `entry(..)[..]`)?
#[derive(Default)]
struct NamesCells(bool);

impl<'ast> Visit<'ast> for NamesCells {
    fn visit_expr_index(&mut self, ix: &'ast verus_syn::ExprIndex) {
        if cell_query(ix).is_some() {
            self.0 = true;
        }
        visit::visit_expr_index(self, ix);
    }
}

/// A loop invariant `NAME == E` about a local that the loop assigns: a candidate for what
/// the inference takes the local to hold at the head of an iteration (`Capture`).
#[derive(Clone)]
struct Kept {
    name: String,
    ty: Ty,
    rhs: Expr,
    /// Which of the loop's invariants it is.
    at: usize,
}

/// Turns the right-hand side of such an invariant into the template of a `Sym::Spec`: the
/// values of the kernel that it mentions become holes, the cells of memory markers. What
/// the expression binds itself (the parameter of a closure, a `let`) and every name that is
/// not the body's (a specification function, a constant) stay as they are. A hole has the
/// type the author sees: `thread_idx()` and the other launch queries are `nat`, a loop
/// variable, a parameter or a local of the kernel has its Rust type (an integer whose type
/// the inference does not know: `int`). `ok` is false if the expression is not one the
/// inference takes: it mentions a local whose value it does not know, or has a form that
/// binds names in other ways.
struct Capture<'a> {
    slot: &'a dyn Fn(&str) -> Option<Slot>,
    read_only: &'a dyn Fn(&str) -> bool,
    is_float: &'a dyn Fn(&str) -> bool,
    /// The block phase at the head of the iteration.
    head_bp: &'a Sym,
    bound: Vec<Vec<String>>,
    args: Vec<Sym>,
    ok: bool,
}

impl Capture<'_> {
    fn arg(&mut self, s: Sym) -> usize {
        match self.args.iter().position(|a| *a == s) {
            Some(k) => k,
            None => {
                self.args.push(s);
                self.args.len() - 1
            }
        }
    }

    fn hole(&mut self, s: Sym, ty: Option<&str>) -> Option<Expr> {
        let k = self.arg(s);
        let text = match ty {
            Some(t) => format!("({}{} as {})", sym::HOLE, k, t),
            None => format!("{}{}", sym::HOLE, k),
        };
        verus_syn::parse_str::<Expr>(&text).ok()
    }

    fn typed(&mut self, v: &Val) -> Option<Expr> {
        match v.ty {
            Ty::Bool | Ty::Lit | Ty::F32 => self.hole(v.sym.clone(), None),
            ty => self.hole(v.sym.clone(), Some(ty.name())),
        }
    }

    fn is_bound(&self, name: &str) -> bool {
        self.bound.iter().any(|scope| scope.iter().any(|n| n == name))
    }

    fn put(&mut self, e: &mut Expr, new: Option<Expr>) {
        match new {
            Some(n) => *e = n,
            None => self.ok = false,
        }
    }
}

impl VisitMut for Capture<'_> {
    fn visit_expr_mut(&mut self, e: &mut Expr) {
        if !self.ok {
            return;
        }
        match e {
            Expr::Macro(_)
            | Expr::Match(_)
            | Expr::Let(_)
            | Expr::Struct(_)
            | Expr::Assign(_)
            | Expr::ForLoop(_)
            | Expr::While(_)
            | Expr::Loop(_) => self.ok = false,
            Expr::Closure(c) => {
                let mut names = Bound::default();
                for p in c.inputs.iter() {
                    names.visit_pat(&p.pat);
                }
                self.bound.push(names.0);
                self.visit_expr_mut(&mut c.body);
                self.bound.pop();
            }
            Expr::Block(b) => {
                self.bound.push(Vec::new());
                for st in b.block.stmts.iter_mut() {
                    match st {
                        Stmt::Local(l) => {
                            if let Some(init) = &mut l.init {
                                if init.diverge.is_some() {
                                    self.ok = false;
                                }
                                self.visit_expr_mut(&mut init.expr);
                            }
                            let mut names = Bound::default();
                            names.visit_pat(&l.pat);
                            if let Some(scope) = self.bound.last_mut() {
                                scope.extend(names.0);
                            }
                        }
                        Stmt::Expr(x, _) => self.visit_expr_mut(x),
                        _ => self.ok = false,
                    }
                }
                self.bound.pop();
            }
            Expr::Index(ix) if cell_query(ix).is_some() => {
                self.visit_expr_mut(&mut ix.index);
                let Some((query, buf_expr)) = cell_query(ix) else { return };
                let buf = match local_name(buf_expr) {
                    Some(b) if !self.is_bound(&b) && (self.slot)(&b) == Some(Slot::Buf) => b,
                    _ => {
                        self.ok = false;
                        return;
                    }
                };
                let idx = quote::ToTokens::to_token_stream(&ix.index).to_string();
                let text = if query == "old" {
                    if !(self.read_only)(&buf) {
                        self.ok = false;
                        return;
                    }
                    format!("({}{}(({}) as int))", sym::STABLE, buf, idx)
                } else {
                    let phase = self.arg(self.head_bp.clone());
                    format!(
                        "({}{}(({}) as int, 0nat, ({}{}) as nat))",
                        sym::AT,
                        buf,
                        idx,
                        sym::HOLE,
                        phase
                    )
                };
                // a cell of a buffer of floats: the float with those bits
                let text =
                    if (self.is_float)(&buf) { format!("f32_of_bits{}", text) } else { text };
                let new = verus_syn::parse_str::<Expr>(&text).ok();
                self.put(e, new);
            }
            Expr::Call(c) => {
                let Some(name) = call_name(&c.func) else {
                    visit_mut::visit_expr_call_mut(self, c);
                    return;
                };
                let query = match name.as_str() {
                    "thread_idx" => Some(Sym::Tid),
                    "block_dim" => Some(Sym::Bdim),
                    "block_idx" => Some(Sym::Bidx),
                    "grid_dim" => Some(Sym::Gdim),
                    _ => None,
                };
                match query {
                    Some(q) => {
                        if !c.args.is_empty() {
                            self.ok = false;
                            return;
                        }
                        let new = self.hole(q, Some("nat"));
                        self.put(e, new);
                    }
                    // a function by its name: its arguments
                    None => {
                        for a in c.args.iter_mut() {
                            self.visit_expr_mut(a);
                        }
                    }
                }
            }
            Expr::Path(p) => {
                if p.qself.is_some() {
                    return;
                }
                let Some(name) = p.path.get_ident().map(|i| i.to_string()) else { return };
                if self.is_bound(&name) {
                    return;
                }
                let new = match (self.slot)(&name) {
                    // not a name of the body
                    None => return,
                    Some(Slot::LoopVar(b, ty)) => self.typed(&Val { sym: Sym::Var(b), ty }),
                    Some(Slot::Val(Some(v)))
                    | Some(Slot::Fixed(Some(v)))
                    | Some(Slot::Float(Some(v))) => self.typed(&v),
                    Some(_) => None,
                };
                self.put(e, new);
            }
            _ => visit_mut::visit_expr_mut(self, e),
        }
    }
}

/// Does the code use a word that a template keeps for itself?
fn has_template_word(ts: proc_macro2::TokenStream) -> bool {
    ts.into_iter().any(|tt| match tt {
        proc_macro2::TokenTree::Ident(i) => sym::template_word(&i.to_string()),
        proc_macro2::TokenTree::Group(g) => has_template_word(g.stream()),
        _ => false,
    })
}

// ---------------------------------------------------------------------------------------
// The walk
// ---------------------------------------------------------------------------------------

#[derive(Clone, PartialEq, Debug)]
struct Val {
    sym: Sym,
    ty: Ty,
}

#[derive(Clone, PartialEq, Debug)]
enum Slot {
    /// A local; `None` when its value is not known.
    Val(Option<Val>),
    Buf,
    LoopVar(usize, Ty),
    /// The variable of a loop with a step: it cannot be assigned, and its value, if the
    /// inference knows it, is `lo + k * step` for the iteration count `k`.
    Fixed(Option<Val>),
    /// A local or a parameter of type `f32`; `None` when its value is not known. (Its type
    /// is known all the same: an operation on it is one on floats.)
    Float(Option<Val>),
    /// A register of several words (RFC 0012): a local array.
    Reg(Reg),
}

/// A register of several words: a fixed-size array of `u32` or of `f32`, with what each
/// element holds if the inference knows it. It is a local of the thread like a `u32`: it is
/// not a buffer, has no footprint and cannot race.
#[derive(Clone, PartialEq, Debug)]
struct Reg {
    float: bool,
    elems: Vec<Option<Val>>,
}

impl Reg {
    /// What an element of a register of floats, or of integers, holds, if `v` is that.
    fn elem(float: bool, v: Option<Val>) -> Option<Val> {
        v.filter(|v| if float { v.ty == Ty::F32 } else { v.ty.is_int() })
    }

    fn forget(&mut self) {
        for x in self.elems.iter_mut() {
            *x = None;
        }
    }

    /// The literal `e` as an index into the register.
    fn index(&self, e: &Expr) -> Option<usize> {
        let mut e = e;
        while let Expr::Paren(p) = e {
            e = &p.expr;
        }
        let Expr::Lit(l) = e else { return None };
        let Lit::Int(i) = &l.lit else { return None };
        i.base10_parse::<usize>().ok().filter(|k| *k < self.elems.len())
    }
}

/// The length of an array type or of `[e; N]`, if it is a literal (and small: a register).
fn register_len(len: &Expr) -> Option<usize> {
    let Expr::Lit(l) = len else { return None };
    let Lit::Int(i) = &l.lit else { return None };
    i.base10_parse::<usize>().ok().filter(|n| *n <= 16)
}

type Env = Vec<HashMap<String, Slot>>;

/// Block phase, position in the block schedule, warp phase, position in the warp schedule.
#[derive(Clone, Debug)]
struct Counters {
    bp: Sym,
    bpc: Sym,
    wp: Sym,
    wpc: Sym,
}

impl Counters {
    fn zero() -> Counters {
        Counters { bp: int(0), bpc: int(0), wp: int(0), wpc: int(0) }
    }
}

/// Where the walk is after a statement of the body's own block.
#[derive(Clone, Debug)]
struct Mark {
    c: Counters,
    /// No copy of the thread is in flight here.
    quiet: bool,
    /// The thread has issued a copy before.
    copies: bool,
    /// The copies in flight here, as statements about the thread (`Walker::flights_text`):
    /// when each is one of a family. What a copy outside a loop carries is known from the
    /// statement that issued it alone, and no statement says it again.
    flights: Option<Vec<String>>,
    /// What the thread has stored since the last block barrier.
    stored: Own,
}

/// What a thread has stored since the last block barrier, where the walk is.
#[derive(Clone, Debug, PartialEq)]
enum Own {
    Nothing,
    /// The copies of families that a wait has ended, and nothing else: when a cell `d__`
    /// is one of theirs (the cases of a disjunction), and what is known of them, as
    /// statements about the thread's stores.
    Copies {
        cells: Vec<String>,
        facts: Vec<String>,
    },
    /// Something else as well.
    Other,
}

/// How the place of the walk relates to the iteration that issued a copy in flight.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Via {
    /// The walk is in that iteration (of every loop around the issue), or after those loops.
    Same,
    /// The copy was issued before the loop with this variable, and the walk is in the
    /// loop's first iteration.
    First(usize),
    /// The copy was issued by the iteration before the one the walk is in, of the loop
    /// with this variable.
    Next(usize),
}

/// A copy of the thread that is in flight where the walk is (`cp_async`), as it is seen
/// from there.
#[derive(Clone, Debug)]
struct InFlight {
    /// Its two sites: the store to the destination, the load of the source.
    wr: usize,
    rd: usize,
    dst: String,
    dst_ix: Sym,
    src: String,
    src_ix: Sym,
    /// When it is in flight: the conditions of its issue and, at the head of a loop
    /// iteration or after a loop, which iteration issued it.
    guards: Vec<Sym>,
    /// `None`: of the open group. Otherwise the number of groups committed after its own.
    group: Option<i128>,
    /// The loop variables of its sites that are not, here, the variables of the iteration
    /// the walk is in: what each is for the iteration that issued the copy.
    at: Vec<(usize, Sym)>,
    via: Via,
    /// In flight at the head of the loop iteration the walk is in: the iteration is to end it.
    head: bool,
    /// A family of copies (RFC 0014): the variables of the loops without barriers around
    /// the issue that this record leaves open, outermost first. The record is then one copy
    /// for every iteration of those loops that has issued it.
    over: Vec<Open>,
    /// The loop variables of its two sites (`Site::binders`), the store's and the load's.
    vars: (Vec<usize>, Vec<usize>),
    /// The block phase of the walk less this is the block phase as the iteration that issued
    /// the copy counts it: after a loop with barriers the walk counts the phases of all its
    /// iterations, of which the copy has seen those up to its own (or none, if it is from
    /// before a loop that did not run).
    shift: Sym,
}

/// A loop variable that a family of copies leaves open (`InFlight::over`).
#[derive(Clone, Debug, PartialEq)]
struct Open {
    b: usize,
    /// The loop is over, so every iteration of it has issued its copy. Otherwise the walk
    /// is in the loop, and the iterations before the one it is in have.
    all: bool,
    /// The variable's name in the generated specification functions (`Binder::name`): a
    /// record made by a walk ahead may be printed before the walk has met the loop.
    name: String,
}

impl InFlight {
    /// The copies that the iterations of the loop with variable `b` (named `name`) issue
    /// as this one: those of every iteration (`all`), or of the iterations before the one
    /// the walk is in.
    fn bound(&self, b: usize, all: bool, name: &str) -> InFlight {
        let mut f = self.clone();
        f.over.insert(0, Open { b, all, name: name.to_string() });
        f
    }

    /// The copy as seen from where the loop variable `b` of its issue is `by`.
    fn at_var(&self, b: usize, by: &Sym) -> InFlight {
        let mut f = self.clone();
        f.dst_ix = f.dst_ix.subst(b, by);
        f.src_ix = f.src_ix.subst(b, by);
        for g in f.guards.iter_mut() {
            *g = g.subst(b, by);
        }
        f.at.retain(|(x, _)| *x != b);
        f.at.push((b, by.clone()));
        f
    }

    /// The copy, in flight only when `g` holds as well. `None`: that is never.
    fn when(mut self, g: Sym) -> Option<InFlight> {
        self.guards.push(g);
        let mut guards: Vec<Sym> = Vec::new();
        for g in std::mem::take(&mut self.guards) {
            match simp(g) {
                Sym::Bool(false) => return None,
                Sym::Bool(true) => {}
                g => {
                    if !guards.contains(&g) {
                        guards.push(g);
                    }
                }
            }
        }
        self.guards = guards;
        Some(self)
    }
}

/// A copy in flight, or a family of them, as specification text (`Walker::flight_text`).
struct FlightText {
    /// The variables a family leaves open, declared: empty for one copy.
    decls: String,
    /// `wr_K_at(..)` of the iteration that issued the copy: the trigger of a family.
    trigger: String,
    /// `rd_K_at(..)` of the same iteration.
    source: String,
    /// When the copy is in flight.
    when: String,
    /// The cell it lands in, as a key of `Thread::flights`.
    cell: String,
    /// The cell it reads, as two arguments, and its group.
    src: String,
    group: String,
    /// A family in a kernel with values: what a copy carries (`val_K(..)`).
    value: Option<String>,
}

impl FlightText {
    /// What is known of the copy in flight to its cell.
    fn known(&self) -> String {
        let mut out = format!(
            "Self::flight_is__({th}.flights()[{}], {}, {})",
            self.cell,
            self.src,
            self.group,
            th = TH
        );
        if let Some(v) = &self.value {
            out.push_str(&format!(" && {}.flights()[{}].value == {}", TH, self.cell, v));
        }
        out
    }
}

/// What `Walker::counted` finds for a loop with copy operations, for the caller that writes
/// the loop.
#[derive(Clone)]
struct LoopFlights {
    /// The copies in flight at the head of an iteration, as invariants.
    invariants: Vec<String>,
    /// Proofs: the copies in flight before the loop; at the end of an iteration, the ones at
    /// the head of the next; the ones after the loop.
    before: proc_macro2::TokenStream,
    at_end: proc_macro2::TokenStream,
    after: proc_macro2::TokenStream,
    /// A proof at the start of the body of a loop with barriers, after the guard of the
    /// loop: the copies in flight at the head, of the thread as it is then.
    at_head: proc_macro2::TokenStream,
    /// The iteration is verified in stretches (`Walker::round`): at its head the thread
    /// has stored nothing since the last barrier, which is then an invariant too.
    stretches: bool,
    /// The iteration is one that may be verified so: the entry of the body gets its name
    /// before the loop (`ENTRY`).
    named_entry: bool,
    /// What the locals from before the loop hold that a stretch is given and no stretch
    /// assigns: the loop, verified from its invariants alone, keeps it for the calls.
    keeps: Vec<String>,
}

#[derive(Clone)]
struct Walker<'k> {
    kernel: &'k Kernel,
    proto: Protocol,
    env: Env,
    /// Known conditions on the way here.
    path: Vec<Sym>,
    /// What on the way here is not in `path` because the inference does not know it,
    /// outermost first.
    maybe: Vec<Maybe>,
    /// Enclosing counted loops, outermost first.
    active: Vec<usize>,
    c: Counters,
    /// The schedules being collected for the innermost enclosing branch or loop.
    block_sched: Vec<Sched>,
    warp_sched: Vec<Sched>,
    errors: Vec<Error>,
    /// Depth of enclosing `while` loops: no event may occur there.
    in_while: usize,
    fresh: usize,
    /// The names the body stores through. A load from a buffer parameter that is not among
    /// them is a value with a name (`Sym::Load`).
    stored: Rc<HashSet<String>>,
    /// The buffer arguments of which the launch contract names a cell (RFC 0013). What
    /// the contract says of a cell is a fact about every load of it, so every load of such a
    /// buffer comes with the proof that it returns the value of the contract.
    contents: Rc<HashSet<String>>,
    /// The loaded values that the protocol or a proof in the body mentions. `None` during
    /// the walks that find them out; in the last walk a load of one of them comes with the
    /// proof that it is that value.
    used: Option<Rc<BTreeSet<Sym>>>,
    /// The loaded values printed into the body so far.
    printed: Rc<RefCell<BTreeSet<Sym>>>,
    /// The loads from buffers the body stores to and from shared arrays, numbered in the
    /// order of the walk: how many there were so far.
    scoped_seq: usize,
    /// First walk: what each of them is.
    scoped_log: Vec<ScopedLoad>,
    /// Later walks: the buffer of each and how its value is named; `None` in the first walk.
    scopes: Option<Rc<Vec<(String, Option<Scope>)>>>,
    /// The walk for values (`crate::values`): every load has a name, also one from a cell
    /// the kernel may store to (`Sym::At`). The protocol of that walk is thrown away.
    value_mode: bool,
    /// Walk for values: the buffers this thread has stored to since the last block barrier.
    /// A load from one of them may return the thread's own store, and gets no name. (A copy
    /// counts from its issue.)
    stored_now: HashSet<String>,
    /// Walk for values: of those, the buffers that hold a store of the thread: a plain store,
    /// or a copy that a wait has ended. (Not a copy that is still in flight.)
    landed_now: HashSet<String>,
    /// Walk for values: what each store stores, by write site.
    value_log: Vec<(usize, Option<Val>)>,
    /// Walk for values: the first thing met that the values are not followed through.
    value_refusal: Option<values::NotFollowed>,
    /// Last walk: the kernel's values, if the inference follows them. The body then shows,
    /// before every block barrier and at its end, that the thread keeps the promise of the
    /// phase.
    plan: Option<Rc<Plan>>,
    /// Last walk, kernel with values: what is known about the thread's stores of the
    /// current block phase (specification text over the body's names), for the invariants
    /// of the loops that follow: after a store, its cell is among the thread's stores.
    coverage: Vec<String>,
    /// The buffers the thread has stored to in the current block phase.
    phase_bufs: Vec<String>,
    /// What the thread has stored in the current block phase, for the pieces of the body.
    own: Own,
    /// The kernel has an operation on asynchronous copies somewhere.
    copies: bool,
    /// The copies of the thread that are in flight where the walk is.
    flights: Vec<InFlight>,
    /// The two sites of every copy: the store, the load.
    copy_sites: Vec<(usize, usize)>,
    /// Walk for values: the copies whose value is followed.
    copied: Vec<Copied>,
    /// Last walk: how many multiply-accumulates so far take a word from a cell that a
    /// thread of the block stored in the block phase before (`mma::Mma::origins`).
    staged_seen: usize,
    /// The words of multiply-accumulates of which the body has said, at the load of their
    /// cell, what the cell holds (`staged_back`): the instruction and the word's origin.
    at_load: Vec<(usize, usize)>,
    /// How many blocks the walk is inside: 1 in the block of the body itself.
    depth: usize,
    /// Where the walk is after each statement of the body's own block (`cuts_of`).
    marks: Vec<Mark>,
    /// The statement of the body's own block that the walk is in.
    top: usize,
    /// Walk for values: where the body will be cut (`Cut::at`), as an earlier walk has it.
    cut_at: Rc<Vec<usize>>,
    /// Walk for values, the second time: the accesses and the copies of the whole body, as
    /// the first time found them. A load in a loop finds there the copy that the loop
    /// issues after it, which is what the load of the next iteration reads (`origin`).
    known: Option<Rc<Known>>,
    /// By the store site of a copy: where its flight ends, as cases over the site's own loop
    /// variables, each a condition, the block phase of the wait as the walk counts it there,
    /// and the same phase as the iteration that issued the copy counts it
    /// (`InFlight::shift`). The first that holds applies; if none does, no wait ends the
    /// copy.
    ends: HashMap<usize, Vec<(Sym, Sym, Sym)>>,
    /// Depth of enclosing branches, and of enclosing counted loops without block barriers.
    cond_depth: usize,
    flat_loops: usize,
    /// From `counted` to the caller that writes the loop.
    loop_flights: Option<LoopFlights>,
    /// How many loops with barriers the walk is inside whose iteration is verified in
    /// stretches (`round`).
    in_round: usize,
    /// The last barrier that restates the copies in flight after it, as a statement without
    /// that: for a stretch that does nothing to the copies (`round`).
    barrier_alone: Option<Expr>,
    /// The type of each local, where its declaration shows it: a stretch takes the locals
    /// it names as arguments. `None`: declared twice with two types, or not shown.
    types: HashMap<String, Option<String>>,
    /// Is a loop invariant `local == e` taken as what the local holds? (Not in the second
    /// attempt of the walk for values, after a first in which such a value reached the
    /// place or the condition of an access: the protocol does not know it there.)
    capture: bool,
    /// From `counted` to the caller that writes the loop: the invariants taken (which of
    /// the loop's, the local, what it holds at the head of an iteration).
    kept_out: Vec<(usize, String, Val)>,
    /// How many of the enclosing loops have such an invariant, or one that names a cell of
    /// memory: a load in them comes with what its cell held a phase back (`step_back`).
    kept_depth: usize,
    /// Walk for values: the accumulators found so far (RFC 0012), by instruction.
    accs: Vec<Accum>,
    /// From `counted` to the caller that writes the loop: the accumulators of that loop.
    accs_out: Vec<Accum>,
    /// Walk for values: what the locals hold between the statements of each iteration that
    /// is verified in stretches (`round`), in the order of the walk.
    round_log: Vec<Vec<Env>>,
    /// Last walk: the same, from the walk for values; and how many such iterations so far.
    round_values: Option<Rc<Vec<Vec<Env>>>>,
    /// Of the iteration that `round` has just cut into stretches: what the loop has to
    /// keep for their calls (`LoopFlights::keeps`).
    round_keeps: Vec<String>,
    round_seq: usize,
    /// Last walk, kernel with values: what the body has shown, where the walk is, of the
    /// cells that its loads read: what each held when the block entered the phase, as
    /// statements about the launch. A stretch of an iteration ensures those it has shown
    /// (`round`).
    learned: Vec<String>,
    /// The clauses of the launch contract that compare two values the inference knows
    /// (`1 <= n`). The protocol does not use them; they decide which wait ends a copy where
    /// that depends on whether a loop runs (`finish_copies`).
    facts: Rc<Vec<Sym>>,
    /// The places of `Lowered`, numbered in the order of the walk: how many there were so
    /// far.
    lower_seq: usize,
    /// Walk for values: what each of them is.
    lower_log: Vec<Lowered>,
    /// Last walk: the same, from the walk for values.
    lowerings: Option<Rc<Vec<Lowered>>>,
    /// Walk for values: the loop that carries locals, while the walk is in it.
    carrying: Option<Carrying>,
    /// Walk for values: the loop of which a multiply-accumulate that accumulates into no
    /// register may be stated for every iteration (`mma::InLoop`), with the conditions on
    /// the path at its head, while the walk is in it.
    looping: Option<(mma::InLoop, Vec<Sym>)>,
    /// From `counted` to the caller that writes the loop: the locals that the loop carries.
    carried_out: Option<mma::Carried>,
    /// How many shuffles the walk has met: a shuffle is known by its number.
    shfl_seq: usize,
}

/// The interval for which the value of a load is named, when the cell is one that the kernel
/// may store to at another time.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Scope {
    /// The block phase: the same value in every thread of the block (`Sym::BlockLoad`).
    Block,
    /// The warp phase: the same value in every lane of the warp (`Sym::WarpLoad`).
    Warp,
}

/// A load from a buffer the body stores to or from a shared array, as the first walk saw it.
#[derive(Clone, Debug)]
struct ScopedLoad {
    buf: String,
    /// Its value, named for the block phase.
    name: Sym,
    bp: Sym,
    wp: Sym,
}

/// How each of those loads is named, from the first walk, in which every one of them has
/// the name of its block phase.
///
///  - A value that no barrier and no collective depends on is not named: it stays an
///    unknown value, and the kernel has nothing to prove at the load.
///  - A value that the block schedule mentions must be the same in the whole block.
///  - A value that only the warp schedule mentions must be the same in the warp. It is named
///    for the block phase all the same (then it is also one value where an index uses it),
///    unless the body has a store to that buffer in the same block phase and another warp
///    phase: a warp barrier is then what separates the store from the load, and only the
///    warp phase can be free of stores (WarpDRF, Figure 4).
///
/// The choice decides what the body has to prove at the load, never whether a wrong kernel
/// verifies: the model checks the proof.
fn scopes_of(first: &Walker) -> Vec<(String, Option<Scope>)> {
    let (mut in_block, mut in_warp) = (BTreeSet::new(), BTreeSet::new());
    sched_loads(&first.proto.block, &mut in_block);
    sched_loads(&first.proto.warp, &mut in_warp);
    first
        .scoped_log
        .iter()
        .map(|l| {
            let scope = if in_block.contains(&l.name) {
                Some(Scope::Block)
            } else if in_warp.contains(&l.name) {
                let apart_by_warp_barrier = first.proto.sites.iter().any(|s| {
                    s.mode == Mode::Write && s.buf == l.buf && s.bp == l.bp && s.wp != l.wp
                });
                Some(if apart_by_warp_barrier { Scope::Warp } else { Scope::Block })
            } else {
                None
            };
            (l.buf.clone(), scope)
        })
        .collect()
}

/// Can a protocol name the value? Not what a loop invariant says a local holds (`Sym::Spec`):
/// that is a value for what a store stores, and where an access is, or whether it happens,
/// is then something the inference does not know.
fn named(s: &Sym) -> bool {
    !s.mentions(&|x| matches!(x, Sym::Spec(..)))
}

fn uniform(s: &Sym, level: Level) -> bool {
    match level {
        Level::Block => !s.mentions(&|x| matches!(x, Sym::Tid | Sym::Warp)),
        Level::Warp => !s.mentions(&|x| matches!(x, Sym::Tid)),
    }
}

/// Give every token of `ts` the span `span` (generated code is reported at the place of the
/// kernel it was generated for).
pub fn respan(ts: proc_macro2::TokenStream, span: Span) -> proc_macro2::TokenStream {
    ts.into_iter()
        .map(|tt| match tt {
            proc_macro2::TokenTree::Group(g) => {
                let mut ng = proc_macro2::Group::new(g.delimiter(), respan(g.stream(), span));
                ng.set_span(span);
                proc_macro2::TokenTree::Group(ng)
            }
            mut other => {
                other.set_span(span);
                other
            }
        })
        .collect()
}

fn parse_expr(text: &str, span: Span, errors: &mut Vec<Error>) -> Expr {
    let parsed = text
        .parse::<proc_macro2::TokenStream>()
        .ok()
        .map(|ts| respan(ts, span))
        .map(verus_syn::parse2::<Expr>);
    match parsed {
        Some(Ok(e)) => e,
        _ => match verus_syn::parse_str::<Expr>(text) {
            Ok(e) => e,
            Err(err) => {
                errors.push(Error::new(
                    span,
                    format!("internal error: cannot parse generated `{}`: {}", text, err),
                ));
                parse_quote!(true)
            }
        },
    }
}

impl<'k> Walker<'k> {
    fn err(&mut self, span: Span, msg: impl Into<String>) {
        self.errors.push(Error::new(span, msg));
    }

    fn unsupported(&mut self, span: Span, capability: Missing, what: &str) {
        self.errors.push(Error::unsupported(span, capability, what));
    }

    /// `x op= e` on numbers is `e`, then the value of `x`, then the operation: Rust evaluates
    /// the right side first. The inference takes `x` as it is before `e`, and so does the
    /// assignment that it writes for a float (`x = f_op(x, e)`). The two orders differ only
    /// where `e` changes `x`, and a right side that assigns to anything, or may (`assigns`),
    /// is refused: `true` then.
    fn assigning_operand(&mut self, right: &Expr) -> bool {
        let refused = assigns(right);
        if refused {
            self.unsupported(
                right.span(),
                Missing::CompoundOperand,
                "a compound assignment whose right side assigns to something, or has a `&mut`, which may: the right side is evaluated before the left is read; assign the right side to a local first",
            );
        }
        refused
    }

    fn lookup(&self, name: &str) -> Option<&Slot> {
        self.env.iter().rev().find_map(|scope| scope.get(name))
    }

    /// A float that a local is given, in a loop that carries locals: its parts that have a
    /// name, under that name (`Carrying`).
    fn named(&self, v: Option<Val>) -> Option<Val> {
        let (Some(c), Some(x)) = (&self.carrying, &v) else { return v };
        if x.ty != Ty::F32 {
            return v;
        }
        let mut sym = x.sym.clone();
        for (from, to) in c.names.iter().chain(c.ends.iter()) {
            sym = sym.replace(&|part| (part == from).then(|| to.clone()));
        }
        Some(Val { sym, ty: Ty::F32 })
    }

    fn bind(&mut self, name: String, slot: Slot) {
        let slot = match slot {
            Slot::Float(v) => Slot::Float(self.named(v)),
            Slot::Reg(mut r) if r.float && self.carrying.is_some() => {
                for x in r.elems.iter_mut() {
                    *x = self.named(x.take());
                }
                Slot::Reg(r)
            }
            other => other,
        };
        let ty = match &slot {
            Slot::Val(Some(v)) | Slot::Fixed(Some(v)) if v.ty != Ty::Lit => {
                Some(v.ty.name().to_string())
            }
            Slot::Float(_) => Some("f32".to_string()),
            Slot::Reg(r) => {
                Some(format!("[{}; {}]", if r.float { "f32" } else { "u32" }, r.elems.len()))
            }
            _ => None,
        };
        let ty = match self.types.get(&name) {
            Some(known) if *known != ty => None,
            _ => ty,
        };
        self.types.insert(name.clone(), ty);
        self.env.last_mut().expect("scope").insert(name, slot);
    }

    fn kill(&mut self, names: &HashSet<String>) {
        for scope in self.env.iter_mut() {
            for (k, slot) in scope.iter_mut() {
                if names.contains(k) {
                    match slot {
                        Slot::Val(v) | Slot::Float(v) => *v = None,
                        Slot::Reg(r) => r.forget(),
                        _ => {}
                    }
                }
            }
        }
    }

    fn assign(&mut self, name: &str, v: Option<Val>, span: Span) {
        let v = self.named(v);
        let mut problem = None;
        for scope in self.env.iter_mut().rev() {
            if let Some(slot) = scope.get_mut(name) {
                match slot {
                    Slot::Val(x) => *x = v.filter(|v| v.ty != Ty::F32),
                    Slot::Float(x) => *x = v.filter(|v| v.ty == Ty::F32),
                    // (a register that is assigned as a whole: `set_reg`)
                    Slot::Reg(r) => r.forget(),
                    Slot::LoopVar(..) | Slot::Fixed(_) => {
                        problem = Some("the variable of a counted loop cannot be assigned")
                    }
                    Slot::Buf => problem = Some("a buffer cannot be assigned"),
                }
                break;
            }
        }
        if let Some(p) = problem {
            self.err(span, p);
        }
    }

    fn buffer_of(&self, e: &Expr) -> Option<String> {
        let name = local_name(e)?;
        match self.lookup(&name) {
            Some(Slot::Buf) => Some(name),
            _ => None,
        }
    }

    /// Is `buf` a buffer parameter that the body never stores to?
    fn read_only(&self, buf: &str) -> bool {
        !self.stored.contains(buf)
            && self.kernel.params.iter().any(|p| p.kind == ParamKind::Buf && p.name == buf)
    }

    /// The name of the value loaded from cell `index` of a buffer the body stores to, or of
    /// a shared array, in the current phases; `None` if it is not a value the inference
    /// knows (`scopes_of`).
    fn scoped_load(&mut self, buf: &str, index: &Sym) -> Option<Sym> {
        let k = self.scoped_seq;
        self.scoped_seq += 1;
        let (ix, bp, wp) =
            (Box::new(index.clone()), Box::new(self.c.bp.clone()), Box::new(self.c.wp.clone()));
        match &self.scopes {
            None => {
                let name = Sym::BlockLoad(buf.to_string(), ix, bp);
                self.scoped_log.push(ScopedLoad {
                    buf: buf.to_string(),
                    name: name.clone(),
                    bp: self.c.bp.clone(),
                    wp: self.c.wp.clone(),
                });
                Some(name)
            }
            Some(scopes) => match scopes.get(k) {
                Some((b, Some(Scope::Block))) if b == buf => {
                    Some(Sym::BlockLoad(buf.to_string(), ix, bp))
                }
                Some((b, Some(Scope::Warp))) if b == buf => {
                    Some(Sym::WarpLoad(buf.to_string(), ix, bp, wp))
                }
                _ => None,
            },
        }
    }

    /// What the functions of `sig` take before the iteration and the thread, as the body
    /// passes it: the buffers as the threads of `launch` load them.
    fn prefix_text(&self, sig: &mma::Sig, launch: &str) -> String {
        let (prefix, args) = sig.prefix();
        let binders = &self.proto.binders;
        let var = |v: usize| binders[v].exec.to_string();
        let tid = format!("{}@.tid", TH);
        sym::expand(
            &prefix,
            &args,
            &Names { launch, tid: &tid, warp: None, var: &var, param_prefix: "self." },
        )
    }

    /// Last walk: the calls of the lemmas that open the functions of the locals that a loop
    /// carries, for the thread of the body: what each local holds at the head of the
    /// iteration `at`, and, with `during`, what the thread supplies to the shuffles of that
    /// iteration.
    fn carried_calls(
        &mut self,
        c: &mma::Carried,
        at: &str,
        during: Option<&str>,
        span: Span,
    ) -> proc_macro2::TokenStream {
        let Some(plan) = self.plan.clone() else { return proc_macro2::TokenStream::new() };
        let sig = mma::Sig::carried(self.kernel, c);
        let prefix = self.prefix_text(&sig, &format!("{}@.launch", TH));
        let tid = format!("{}@.tid", TH);
        let mut texts: Vec<String> = Vec::new();
        for m in &plan.mmas {
            if c.accs.contains(&m.id) && m.acc.as_ref().is_some_and(|a| a.next.is_some()) {
                texts.push(format!("Self::mma_{}_acc_is({prefix}{at}, {tid})", m.id));
            }
        }
        if !c.locals.is_empty() {
            texts.push(format!("Self::m_at_is({prefix}{at}, {tid})"));
        }
        if let (Some(v), false) = (during, c.shuffles.is_empty()) {
            texts.push(format!("Self::shfl_is({prefix}{v}, {tid})"));
        }
        let calls: Vec<Expr> =
            texts.iter().map(|t| parse_expr(t, span, &mut self.errors)).collect();
        quote::quote_spanned! {span=> proof { #(#calls;)* } }
    }

    /// Last walk: the loop that carries locals, if the walk is in it.
    fn carrying_here(&self) -> Option<mma::Carried> {
        let c = self.plan.as_ref()?.carried.as_ref()?;
        self.active.contains(&c.binder).then(|| c.clone())
    }

    /// Can a stretch say of a float that it holds `v`: in a loop that carries locals, a
    /// value over the launch, the thread, the iteration and the functions of the loop, whose
    /// loads the body shows to be what the value names.
    fn float_stated(&self, v: &Val) -> bool {
        let Some(c) = self.carrying_here() else { return false };
        v.ty == Ty::F32
            && self.word(&v.sym, Some(c.binder))
            && !v.sym.mentions(&|x| {
                x.is_load() && self.used.as_ref().is_some_and(|used| !used.contains(x))
            })
    }

    /// Names for printing a value inside the kernel body.
    fn body_text(&self, s: &Sym) -> String {
        let binders = &self.proto.binders;
        self.body_text_with(s, &|v: usize| binders[v].exec.to_string())
    }

    /// The same, with the loop variables under the names `var` gives them.
    fn body_text_with(&self, s: &Sym, var: &dyn Fn(usize) -> String) -> String {
        s.walk(&mut |x| {
            if x.is_load() {
                self.printed.borrow_mut().insert(x.clone());
            }
        });
        let launch = format!("{}@.launch", TH);
        let tid = format!("{}@.tid", TH);
        sym::verus(s, &Names { launch: &launch, tid: &tid, warp: None, var, param_prefix: "self." })
    }

    /// The variable of a loop of the body, also of one that this walk has not reached yet.
    fn binder_at(&self, b: usize) -> Option<&Binder> {
        self.proto.binders.get(b).or_else(|| self.known.as_ref().and_then(|k| k.binders.get(b)))
    }

    /// A site of the body, also one that this walk has not reached yet (`known`).
    fn site_at(&self, id: usize) -> Option<&Site> {
        self.proto.sites.get(id).or_else(|| self.known.as_ref().and_then(|k| k.sites.get(id)))
    }

    fn lower_bound(&self, v: usize) -> Option<Sym> {
        self.proto.binders.get(v).and_then(|b| b.lo.clone())
    }

    /// The expression of a `Sym::Spec`, as the author wrote it, over the names of the body.
    fn body_template(&self, s: &Sym) -> Option<String> {
        let s = match s {
            Sym::F(F::Kept, inner) => inner.first()?,
            other => other,
        };
        let Sym::Spec(template, args) = s else { return None };
        for a in args {
            a.walk(&mut |x| {
                if x.is_load() {
                    self.printed.borrow_mut().insert(x.clone());
                }
            });
        }
        let binders = &self.proto.binders;
        let var = |v: usize| binders[v].exec.to_string();
        let launch = format!("{}@.launch", TH);
        let tid = format!("{}@.tid", TH);
        Some(sym::expand(
            template,
            args,
            &Names { launch: &launch, tid: &tid, warp: None, var: &var, param_prefix: "self." },
        ))
    }

    /// The invariants `local == e` of a loop, at the head of an iteration (the loop's scope
    /// is open, `head_bp` is the block phase there): those whose `e` the inference takes as
    /// what the local holds. In the walk for values the local then holds it.
    fn capture(&mut self, kept: &[Kept], head_bp: &Sym) -> Vec<(usize, String, Val)> {
        let mut out: Vec<(usize, String, Val)> = Vec::new();
        if !self.capture {
            return out;
        }
        for k in kept {
            if has_template_word(quote::ToTokens::to_token_stream(&k.rhs)) {
                continue;
            }
            let mut e = k.rhs.clone();
            let (template, args) = {
                let slot = |n: &str| self.lookup(n).cloned();
                let read_only = |b: &str| self.read_only(b);
                let is_float = |b: &str| self.kernel.is_float_buf(b);
                let mut c = Capture {
                    slot: &slot,
                    read_only: &read_only,
                    is_float: &is_float,
                    head_bp,
                    bound: Vec::new(),
                    args: Vec::new(),
                    ok: true,
                };
                c.visit_expr_mut(&mut e);
                if !c.ok {
                    continue;
                }
                (quote::ToTokens::to_token_stream(&e).to_string(), c.args)
            };
            let sym = Sym::Spec(template, args);
            let sym = if k.ty == Ty::F32 { Sym::F(F::Kept, vec![sym]) } else { sym };
            let v = Val { sym, ty: k.ty };
            if self.value_mode {
                self.set_local(&k.name, Some(v.clone()));
            }
            out.push((k.at, k.name.clone(), v));
        }
        out
    }

    /// What a load found, for the statement at the end of the stretch that the load is in
    /// (`learned`). A load under conditions was made only where they hold, and the proof at
    /// the load only there: the statement is under the same conditions, and there is none
    /// where a condition has no name.
    fn learn(&mut self, fact: String) {
        if self.maybe.contains(&Maybe::Condition) {
            return;
        }
        let when: Vec<String> = self.path.iter().map(|g| self.body_text(g)).collect();
        self.learned.push(match when.is_empty() {
            true => fact,
            false => format!("(({}) ==> {})", when.join(") && ("), fact),
        });
    }

    /// Walk for values, at a load from a shared array that has no name of its own: is the
    /// cell one that a copy of 16 bytes of the same iteration of a loop with barriers
    /// staged, and which of the four cells of the copy it is a matter of the thread? Then
    /// what the thread loads is one value, whichever cell it is, and the kernel gets a lemma
    /// that says so (`mma::Staged`). Not under a condition.
    fn note_staged(&mut self, buf: &str, index: &Sym, span: Span) {
        let found = RefCell::new(Vec::new());
        let bp = self.c.bp.clone();
        if !self.path.is_empty() || self.origin(buf, index, &bp, &found).is_none() {
            return;
        }
        let found = found.into_inner();
        let [o] = found.as_slice() else { return };
        if o.value.is_none() || o.which.as_int().is_some() {
            return;
        }
        let [b] = o.bp.vars()[..] else { return };
        let binder = &self.proto.binders[b];
        let (true, Some(lo), Some(hi)) = (binder.plain, binder.lo.clone(), binder.hi.clone())
        else {
            return;
        };
        if !self.proto.staged.iter().any(|s| s.origin == *o) {
            self.proto.staged.push(mma::Staged { span, origin: o.clone(), binder: b, lo, hi });
        }
    }

    /// At a load from a shared array in a loop with barriers, of a cell that copies of the
    /// same iteration staged (RFC 0015, stage 2): what the thread loaded is what the copy
    /// carried. The cell is one that a multiply-accumulate of the loop takes a word from
    /// (`mma::Origin` with a block phase that moves with the loop), or one of the four of a
    /// copy of 16 bytes, which one depending on the thread (`mma::Staged`). The phase of the
    /// copy is over (`left_phase`), no other lane stores to the cell while this one loads
    /// it (`undisturbed__B`), and the cell then holds what the kernel's lemma says: the
    /// lemma about any cell of the tile where the copies stage one (`tile_S`, at the cell
    /// of this load), and otherwise the lemma of this load (`mma_K_from_J`, `staged_J`).
    /// Said here, where the load is, and not where the instruction is: there the four
    /// loads of a fragment and the product are in one proof. Returns the call on the
    /// handle and the proof, as `step_back`.
    fn staged_back(
        &mut self,
        buf: &str,
        n: usize,
        index: Option<&Sym>,
        span: Span,
    ) -> Option<(proc_macro2::TokenStream, proc_macro2::TokenStream)> {
        let plan = self.plan.clone()?;
        let index = index?;
        let before = simp(sub(self.c.bp.clone(), int(1)));
        let here = |o: &mma::Origin| {
            o.buf == buf
                && o.index == *index
                && o.bp == before
                && o.bp.as_int().is_none()
                && o.value.is_some()
        };
        let of_a_product = plan.mmas.iter().find_map(|m| {
            let (binder, _, _) = m.looped()?;
            if m.words.is_none() || !self.active.contains(&binder) {
                return None;
            }
            let j = m.origins.iter().position(here)?;
            Some((format!("mma_{}_from_{}", m.id, j), binder, &m.origins[j], Some((m.id, j))))
        });
        let of_a_load = || {
            let j = plan
                .staged
                .iter()
                .position(|s| self.active.contains(&s.binder) && here(&s.origin))?;
            let s = &plan.staged[j];
            Some((format!("staged_{}", j), s.binder, &s.origin, None))
        };
        let (lemma, binder, o, word) = of_a_product.or_else(of_a_load)?;
        let copies_only = self
            .proto
            .sites
            .iter()
            .filter(|x| x.mode == Mode::Write && x.buf == buf)
            .all(|x| x.until.is_some());
        if !copies_only {
            return None;
        }
        self.proto.undisturbed.insert(buf.to_string());
        let (cell, phase, value) =
            (self.body_text(index), self.body_text(&o.bp), self.body_text(o.value.as_ref()?));
        match word {
            Some(word) => self.at_load.push(word),
            // (a local holds what was loaded: the stretch says what that is)
            None => self.learn(format!(
                "({th}@.launch.run.at(self.{buf}.id(), {cell}, 0, (({phase}) + 1) as nat) as int) == {value}",
                th = TH
            )),
        }
        let th = Ident::new(TH, span);
        let b = Ident::new(buf, span);
        let ld = Ident::new(&format!("ld__{}", n), span);
        let v = self.proto.binders[binder].exec.clone();
        let (quiet, from) =
            (Ident::new(&format!("undisturbed__{}", buf), span), Ident::new(&lemma, span));
        // (of a tile: the lemma about any cell of it, at the cell of this load)
        let tile = o.tile.as_ref().map(|_| Ident::new(&mma::tile_name(o), span));
        let cell = parse_expr(&cell, span, &mut self.errors);
        let bp = parse_expr(&phase, span, &mut self.errors);
        let value = parse_expr(&value, span, &mut self.errors);
        let line = self.site_at(o.sites[0]).map_or(0, |s| s.span.start().line);
        let msg = match &o.first {
            None => format!(
                "the kernel inference takes what the thread loads from `{}` here to be what the copy at line {} carried, in the same iteration; that could not be shown",
                buf, line
            ),
            Some(f) => format!(
                "the kernel inference takes what the thread loads from `{}` here to be what the copy at line {} carried, in the iteration before, or in the first iteration the copy at line {}; that could not be shown",
                buf,
                line,
                self.site_at(f.sites[0]).map_or(0, |s| s.span.start().line)
            ),
        };
        let left = quote::quote_spanned! {span=>
            #th.left_phase(Ghost((#bp) as nat), Ghost(self.#b.id()), Ghost(#cell));
        };
        let held = match tile {
            Some(tile) => {
                quote::quote_spanned! {span=> self.#tile(#th@.launch, #cell, (#v as int)); }
            }
            None => quote::quote_spanned! {span=> self.#from(#th@.launch, #th@.tid, (#v as int)); },
        };
        let proof = quote::quote_spanned! {span=>
            self.#quiet(#th@, #cell);
            #held
            #[verifier::custom_err(#msg)]
            assert((#ld as int) == #value);
        };
        Some((left, proof))
    }

    /// In a loop with an invariant `local == e`, at a load from a buffer the kernel stores
    /// to: what the cell held when the block entered the phase, one phase back. The
    /// invariant is in terms of the memory before the launch (or of another phase); the load
    /// returns the cell as the block phase found it; what connects the two is the store of
    /// the phase before, by the one thread that may have stored to the cell, or the absence
    /// of one (`step` of the model, which the handle gives for a phase the thread has
    /// left). Returns the call on the handle and the proof by cases over the stores.
    fn step_back(
        &mut self,
        buf: &str,
        idx: &Ident,
        index: Option<&Sym>,
        span: Span,
    ) -> Option<(proc_macro2::TokenStream, proc_macro2::TokenStream)> {
        let plan = self.plan.clone()?;
        if self.kept_depth == 0 || self.read_only(buf) {
            return None;
        }
        let t = plan.transitions.iter().find(|t| t.buf == buf)?;
        // the phase is not the first: with every loop variable counted from its lower bound,
        // `bp - 1` is a sum of non-negative terms
        let bp = self.c.bp.clone();
        let mut before = sub(bp.clone(), int(1));
        for b in &self.active {
            if let Some(lo) = self.lower_bound(*b) {
                before = before.subst(*b, &add(lo, Sym::Var(*b)));
            }
        }
        if !sym::nonneg(&before, &|_| Some(int(0))) {
            return None;
        }
        let binders = &self.proto.binders;
        let var = |v: usize| binders.get(v).map(|b| b.name.clone()).unwrap_or_default();
        // The stores to the buffer, solved for any cell and any phase; or, with a copy in
        // the rounds of a loop among them, the ones that may have stored to the cell of
        // this load in the phase before this one (RFC 0015).
        let (cases, me, quiet) = match crate::ensures::step_cases(t, &plan, &var) {
            Some(cases) => (cases, String::new(), String::new()),
            None => {
                let index = index?;
                let (origins, complete) = values::origins(&plan, buf, index, &bp);
                if origins.is_empty() {
                    return None;
                }
                let names = self.exec_names();
                let (cases, held) =
                    crate::ensures::load_cases(buf, &origins, complete, &plan, &|v| names(v));
                // the same as statements about the launch, for the stretch the load is in
                let (phase, cell) = (self.body_text(&bp), self.body_text(index));
                for fact in held {
                    self.learn(format!(
                        "({{ let l__ = {th}@.launch; let t__: nat = {th}@.tid; let p__: int = {phase}; let i__: int = {cell}; {fact} }})",
                        th = TH
                    ));
                }
                // The load returns what the phase before left only if no other lane of
                // the warp stores to the cell in another warp phase of this block phase
                // (`undisturbed` of the model). A copy is declared in every warp phase, so
                // that is a statement about the cells and the phases of the copies; the
                // kernel's race proof has it, and the solver is not left to find it again
                // (it is arithmetic with remainders, and what it costs depends on the seed).
                let msg = "the kernel inference takes what this load returns to be what the block phase before left in the cell; that no other thread of the warp stores to the cell in this block phase could not be shown";
                let quiet = format!(
                    "{{ let c__ = {th}@.cphase; let b__ = {th}@.bphase; let w__ = {th}@.wphase; assert forall|t2__: nat, q2__: nat| t2__ < l__.bdim && t2__ != t__ && q2__ != w__ implies !#[trigger] self.wr(l__, c__, b__, q2__, t2__, self.{buf}.id(), i__) by {{ if self.wr(l__, c__, b__, q2__, t2__, self.{buf}.id(), i__) {{ assert(self.wr(l__, c__, b__, w__, t2__, self.{buf}.id(), i__)); self.race_free(l__, t2__, c__, b__, w__, t__, c__, b__, w__, self.{buf}.id(), i__); }} }} #[verifier::custom_err({msg:?})] assert({th}@.undisturbed(self.{buf}.id(), i__)); }} ",
                    th = TH
                );
                (cases, format!("let t__: nat = {}@.tid; ", TH), quiet)
            }
        };
        let phase = self.body_text(&bp);
        let left = parse_expr(&format!("Ghost((({}) - 1) as nat)", phase), span, &mut self.errors);
        let proof = parse_expr(
            &format!(
                "{{ let l__ = {th}@.launch; {me}let p__: int = {phase}; let i__: int = {idx} as int; {quiet}{cases} }}",
                th = TH
            ),
            span,
            &mut self.errors,
        );
        let (b, th) = (Ident::new(buf, span), Ident::new(TH, span));
        Some((
            quote::quote_spanned! {span=>
                #th.left_phase(#left, Ghost(self.#b.id()), Ghost(#idx as int));
            },
            quote::quote_spanned! {span=> #proof },
        ))
    }

    /// Verus's default solver mode does not reason about a product of two unknowns: it only
    /// recognises `a * b` as another `a * b`. The protocol prints the factors of a product in
    /// the order of the inference; the kernel may compute it in the other
    /// (`block_idx() * block_dim()` is `bdim * bidx` in the footprint). The statements
    /// returned tell Verus, for every such product in `values`, that the two orders are equal.
    fn product_hints(&mut self, values: &[Sym], span: Span) -> proc_macro2::TokenStream {
        let mut products: BTreeSet<Sym> = BTreeSet::new();
        for v in values {
            v.walk(&mut |x| {
                if let Sym::Mul(a, b) = x {
                    if a.as_int().is_none() && b.as_int().is_none() {
                        products.insert(x.clone());
                    }
                }
            });
        }
        let mut out = proc_macro2::TokenStream::new();
        for p in &products {
            let Sym::Mul(a, b) = p else { continue };
            let (ta, tb) = (self.body_text(a), self.body_text(b));
            let fact =
                parse_expr(&format!("{} * {} == {} * {}", ta, tb, tb, ta), span, &mut self.errors);
            out.extend(quote::quote_spanned! {span=> assert(#fact) by (nonlinear_arith); });
        }
        out
    }

    // ---- sites ------------------------------------------------------------------------

    /// Record an access. Returns the site and the statement that shows the model where the
    /// access is in the footprint (the values of the loop variables).
    /// Walk for values: a loop may load in one iteration what it stored in another, so a
    /// load from a buffer that the loop stores to gets no name. Not so in a loop with block
    /// barriers of which no block phase reaches from one iteration into the next
    /// (`phase_at_loop_edge`): there a load is from the memory at the entry of its phase.
    fn note_loop_stores(&mut self, e: &Expr) {
        if self.value_mode && !Levels::of_expr(e).block {
            let mut st = Stored::default();
            st.visit_expr(e);
            self.landed_now.extend(st.0.iter().cloned());
            self.stored_now.extend(st.0);
        }
    }

    /// Walk for values, at the head and at the end of an iteration of a loop with block
    /// barriers: the thread has no store in the block phase it is in. (Then the stores of
    /// one phase are the stores of one iteration, or of the code before or after the loop.)
    /// A kernel in which it has one is not followed. A copy that is in flight there is not
    /// a store yet: it is one where its wait is (RFC 0015).
    fn phase_at_loop_edge(&mut self, span: Span) {
        if !self.value_mode || self.value_refusal.is_some() {
            return;
        }
        let mut bufs: Vec<&String> = self.landed_now.iter().collect();
        bufs.sort();
        if let Some(buf) = bufs.first() {
            self.value_refusal = Some(values::NotFollowed::new(
                values::Kind::PhaseAcrossLoop,
                format!(
                    "a store to `{}` in a block phase that goes on across the head or the end of an iteration of the loop with barriers at line {}",
                    buf,
                    span.start().line
                ),
            ));
        }
    }

    /// A block phase inside the kernel body, as a `nat`.
    fn phase_expr(&mut self, bp: &Sym, span: Span) -> Expr {
        match bp.as_int() {
            Some(k) => {
                let k = proc_macro2::Literal::i128_unsuffixed(k);
                parse_quote_spanned! {span=> #k }
            }
            None => {
                let text = format!("(({}) as nat)", self.body_text(bp));
                parse_expr(&text, span, &mut self.errors)
            }
        }
    }

    /// A value inside the kernel body, with the loop variable `v` under another name (for a
    /// statement about every iteration).
    fn body_text_at(&self, s: &Sym, v: usize, name: &str) -> String {
        let binders = &self.proto.binders;
        let var = |w: usize| if w == v { name.to_string() } else { binders[w].exec.to_string() };
        let launch = format!("{}@.launch", TH);
        let tid = format!("{}@.tid", TH);
        sym::verus(
            s,
            &Names { launch: &launch, tid: &tid, warp: None, var: &var, param_prefix: "self." },
        )
    }

    /// Before a block barrier and at the end of the body, in a kernel with values: every
    /// cell this thread may store to in block phase `bp` holds, when the thread leaves the
    /// phase, a value that the kernel promises for it (`Protocol::next`). The promise is,
    /// for every thread that may store to the cell, what that thread's stores promise
    /// (`mine`). Another thread cannot store to a cell this thread may store to (the
    /// kernel's own race proof). For this thread, the cell is among its stores, and
    /// everything it stored is what its stores promise: Verus has seen the stores, and the
    /// loops carry both facts in their invariants.
    fn keeps_promise(&mut self, bp: &Sym, span: Span) -> proc_macro2::TokenStream {
        // A phase with a conditional in it (after a loop that may not run) gets a name: the
        // phase is in the triggers below, and a trigger cannot contain `if`.
        let conditional = bp.mentions(&|x| matches!(x, Sym::Ite(..)));
        let phase = self.phase_expr(bp, span);
        let (named, bp): (proc_macro2::TokenStream, Expr) = if conditional {
            (
                quote::quote_spanned! {span=> let bp__: nat = #phase; },
                parse_quote_spanned! {span=> bp__ },
            )
        } else {
            (proc_macro2::TokenStream::new(), phase)
        };
        let th = Ident::new(TH, span);
        quote::quote_spanned! {span=>
            proof {
                let l__ = #th@.launch;
                let t__ = #th@.tid;
                #named
                assert forall|buf__: nat, i__: int, q__: nat| #[trigger] self.wr(l__, 0, #bp, q__, t__, buf__, i__) implies self.next(
                    l__,
                    0,
                    #bp,
                    buf__,
                    i__,
                    #th.leaves(buf__, i__),
                ) by {
                    assert forall|t2__: nat, q2__: nat| t2__ < l__.bdim && #[trigger] self.wr(l__, 0, #bp, q2__, t2__, buf__, i__) implies self.mine(
                        l__,
                        t2__,
                        #bp,
                        buf__,
                        i__,
                        #th.leaves(buf__, i__),
                    ) by {
                        if t2__ != t__ {
                            self.race_free(l__, t__, 0, #bp, q__, t2__, 0, #bp, q2__, buf__, i__);
                        }
                    }
                }
            }
        }
    }

    fn site(
        &mut self,
        mode: Mode,
        buf: String,
        index: Option<Val>,
        span: Span,
    ) -> (usize, Option<Stmt>) {
        let index = index.filter(|v| v.ty != Ty::Bool).map(|v| v.sym);
        let mut guards = self.path.clone();
        let mut maybe = self.maybe.first().copied();
        // The loop variables the site depends on, directly or through the range of another.
        let mut used: Vec<usize> = Vec::new();
        let note = |s: &Sym, used: &mut Vec<usize>| {
            for v in s.vars() {
                if !used.contains(&v) {
                    used.push(v);
                }
            }
        };
        if let Some(ix) = &index {
            note(ix, &mut used);
        }
        for g in &guards {
            note(g, &mut used);
        }
        note(&self.c.bp, &mut used);
        note(&self.c.wp, &mut used);
        // A loop the site does not depend on still has to execute at least once.
        for &b in self.active.iter().rev() {
            let binder = &self.proto.binders[b];
            if used.contains(&b) {
                if let Some(lo) = &binder.lo {
                    note(lo, &mut used);
                }
                if let Some(hi) = &binder.hi {
                    note(hi, &mut used);
                }
            } else if let (Some(lo), Some(hi)) = (&binder.lo, &binder.hi) {
                let nonempty = cmp(CmpOp::Lt, lo.clone(), hi.clone());
                if nonempty != Sym::Bool(true) {
                    note(&nonempty, &mut used);
                    guards.push(nonempty);
                }
            } else {
                // whether the loop runs at all is not known
                maybe = maybe.or(Some(Maybe::Loop));
            }
        }
        let binders: Vec<usize> =
            self.active.iter().copied().filter(|b| used.contains(b)).collect();
        let id = self.proto.sites.len();
        let site = Site {
            id,
            mode,
            buf,
            index,
            guards,
            maybe,
            binders: binders.clone(),
            bp: self.c.bp.clone(),
            wp: self.c.wp.clone(),
            span,
            until: None,
            lands: None,
            crosses: false,
        };
        // What the body shows the model before the access: products in either order, and
        // where the access is in the footprint (the values of the loop variables).
        let hints = {
            let mut values: Vec<Sym> = site.guards.clone();
            values.extend(site.index.iter().cloned());
            for b in &binders {
                let binder = &self.proto.binders[*b];
                values.extend([binder.lo.clone(), binder.hi.clone()].into_iter().flatten());
            }
            self.product_hints(&values, span)
        };
        let at_fact = if binders.is_empty() {
            proc_macro2::TokenStream::new()
        } else {
            let at = Ident::new(&format!("{}_at", site.fn_name()), span);
            let th = Ident::new(TH, span);
            let vars: Vec<&Ident> = binders.iter().map(|b| &self.proto.binders[*b].exec).collect();
            quote::quote_spanned! {span=>
                assert(self.#at(#th@.launch, #th@.tid #(, #vars as int)*));
            }
        };
        let witness = if hints.is_empty() && at_fact.is_empty() {
            None
        } else {
            Some(parse_quote_spanned! {span=> proof { #hints #at_fact } })
        };
        self.proto.sites.push(site);
        (id, witness)
    }

    // ---- asynchronous copies -----------------------------------------------------------

    /// A copy in flight as specification text, with the loop variables of the walk under the
    /// names `var` gives them. For a family, the variables it leaves open have names of
    /// their own (`decls`) and `when` says that an iteration has issued its copy: it is one
    /// of the loop's and the conditions of the copy hold (`wr_K_at`), and it is before the
    /// one the walk is in if the loop is not over.
    fn flight_text(&self, f: &InFlight, var: &dyn Fn(usize) -> String) -> FlightText {
        let name = |b: usize| match f.over.iter().find(|o| o.b == b) {
            Some(o) => format!("{}__q", o.name),
            None => var(b),
        };
        let text = |s: &Sym| self.body_text_with(s, &name);
        // A family that another iteration of a loop with barriers issued (the one before
        // the iteration the walk is in, or the last): that iteration has a name of its own
        // as well, and `when` says which it is. The trigger of the family then has no
        // arithmetic in it, which the solver would have to match as it is written.
        let earlier: Vec<(usize, String)> = if f.over.is_empty() {
            Vec::new()
        } else {
            f.at.iter().map(|(b, _)| (*b, format!("{}__p", self.proto.binders[*b].name))).collect()
        };
        // the iteration that issued the copy, for the specification functions of a site
        let at = |mode: &str, site: usize, vars: &[usize]| -> String {
            let args: String = vars
                .iter()
                .map(|b| {
                    if let Some((_, p)) = earlier.iter().find(|(x, _)| x == b) {
                        return format!(", {}", p);
                    }
                    let v =
                        f.at.iter()
                            .find(|(x, _)| x == b)
                            .map(|(_, s)| s.clone())
                            .unwrap_or(Sym::Var(*b));
                    format!(", {}", text(&v))
                })
                .collect();
            format!("self.{}_{}_at({th}@.launch, {th}@.tid{})", mode, site, args, th = TH)
        };
        let issued = at("wr", f.wr, &f.vars.0);
        let mut when: Vec<String> = Vec::new();
        if !f.over.is_empty() {
            when.push(issued.clone());
            for ((_, p), (_, by)) in earlier.iter().zip(&f.at) {
                when.push(format!("{} == {}", p, text(by)));
            }
            for o in &f.over {
                if !o.all {
                    when.push(format!(
                        "{} < {}",
                        name(o.b),
                        self.body_text_with(&Sym::Var(o.b), var)
                    ));
                }
            }
        }
        when.extend(f.guards.iter().map(&text));
        let cell = format!("(self.{}.id(), {})", f.dst, text(&f.dst_ix));
        let group = match f.group {
            None => "None::<nat>".to_string(),
            Some(k) => format!("Some({}nat)", k),
        };
        // a family in a kernel with values: what a copy carries is what the thread's store
        // of it stores (of one copy, the model's rule for the wait says it)
        // (and of one copy that is in flight where a loop with barriers begins or ends an
        // iteration: the invariant of the loop has to say it, RFC 0015; and where an
        // iteration is cut into stretches between its issue and its wait: the stretch of
        // the wait has to be told it)
        let followed = match &self.plan {
            Some(plan) => plan
                .stores
                .iter()
                .any(|s| s.site == f.wr && (!f.over.is_empty() || s.crossing || self.in_round > 0)),
            None => false,
        };
        let value = followed.then(|| {
            issued.replacen(&format!("self.wr_{}_at(", f.wr), &format!("self.val_{}(", f.wr), 1)
        });
        FlightText {
            decls: earlier
                .iter()
                .map(|(_, p)| format!("{}: int", p))
                .chain(f.over.iter().map(|o| format!("{}: int", name(o.b))))
                .collect::<Vec<_>>()
                .join(", "),
            trigger: issued,
            source: at("rd", f.rd, &f.vars.1),
            when: if when.is_empty() { "true".to_string() } else { when.join(" && ") },
            cell,
            src: format!("self.{}.id(), {}", f.src, text(&f.src_ix)),
            group,
            value,
        }
    }

    /// The copies `flights` as specification text: when a copy is in flight to cell `d__`
    /// (a disjunction), what is known of each, and whether the disjunction is said to be
    /// exactly the cells with a copy in flight (`true`) or to hold of every such cell
    /// (`false`). With a family among them it is the second, and each fact says in addition
    /// that its copy is in flight. That is the same statement, in a form in which a
    /// quantifier over the iterations of a family is never something to refute for a cell.
    fn flights_text(
        &self,
        flights: &[InFlight],
        var: &dyn Fn(usize) -> String,
    ) -> (String, Vec<String>, bool) {
        self.flights_text_of(flights, var, true)
    }

    /// `flights_text`, with what a copy carries (`values`) or without.
    fn flights_text_of(
        &self,
        flights: &[InFlight],
        var: &dyn Fn(usize) -> String,
        values: bool,
    ) -> (String, Vec<String>, bool) {
        let exact = flights.iter().all(|f| f.over.is_empty());
        let mut cells = Vec::new();
        let mut facts = Vec::new();
        for f in flights {
            let mut t = self.flight_text(f, var);
            if !values {
                t.value = None;
            }
            let known = if exact {
                t.known()
            } else {
                format!("{}.flights().contains_key({}) && {}", TH, t.cell, t.known())
            };
            if t.decls.is_empty() {
                cells.push(format!("({} && d__ == {})", t.when, t.cell));
                facts.push(format!("({}) ==> {}", t.when, known));
            } else {
                cells.push(format!(
                    "(exists|{}| #![trigger {}] {} && d__ == {})",
                    t.decls, t.trigger, t.when, t.cell
                ));
                facts.push(format!(
                    "forall|{}| #![trigger {}] {} ==> {}",
                    t.decls, t.trigger, t.when, known
                ));
            }
        }
        let domain = if cells.is_empty() { "false".to_string() } else { cells.join(" || ") };
        (domain, facts, exact)
    }

    /// The statement about the cells with a copy in flight, as a loop invariant.
    fn flights_invariant(domain: &str, exact: bool) -> String {
        format!(
            "forall|d__: (nat, int)| #![trigger {th}.flights().contains_key(d__)] {th}.flights().contains_key(d__) {} ({domain})",
            if exact { "<==>" } else { "==>" },
            th = TH
        )
    }

    /// A proof that the copies in flight are the ones `flights_text` printed.
    fn flights_proof(
        &mut self,
        domain: &str,
        facts: &[String],
        exact: bool,
        none: bool,
        span: Span,
    ) -> proc_macro2::TokenStream {
        if none {
            // (`=~=` cannot be written in `quote!`: its tokens would not be rejoined)
            let empty = parse_expr(
                &format!("{}.flights() =~= Map::<(nat, int), Flight>::empty()", TH),
                span,
                &mut self.errors,
            );
            return quote::quote_spanned! {span=>
                proof {
                    assert(#empty);
                }
            };
        }
        // (in a block: on its own the statement does not parse as an expression)
        let cells = parse_expr(
            &format!(
                "{{ assert forall|d__: (nat, int)| #[trigger] {th}.flights().contains_key(d__) {} ({domain}) by {{}} }}",
                if exact { "<==>" } else { "implies" },
                th = TH
            ),
            span,
            &mut self.errors,
        );
        // A statement about a family names the thread and the launch, in a trigger. They
        // are what they were when the function was entered (the body, or a stretch of an
        // iteration), which the solver does not look up by itself for a term that only a
        // trigger has: said first.
        let same = if exact {
            proc_macro2::TokenStream::new()
        } else {
            let th = Ident::new(TH, span);
            quote::quote_spanned! {span=>
                assert(#th@.launch == old(#th)@.launch);
                assert(#th@.tid == old(#th)@.tid);
            }
        };
        let mut out = quote::quote_spanned! {span=> #same #cells };
        for f in facts {
            let fact = parse_expr(f, span, &mut self.errors);
            out.extend(quote::quote_spanned! {span=> assert(#fact); });
        }
        quote::quote_spanned! {span=> proof { #out } }
    }

    /// After an operation on copies: which copies of the thread are in flight now. The
    /// model's rules for the operation prove it from the same statement before.
    fn flights_fact(&mut self, span: Span) -> proc_macro2::TokenStream {
        if !self.copies {
            return proc_macro2::TokenStream::new();
        }
        let flights = self.flights.clone();
        let (domain, facts, exact) = self.flights_text(&flights, &self.exec_names());
        self.flights_proof(&domain, &facts, exact, flights.is_empty(), span)
    }

    /// The loop variables under the names they have in the kernel body.
    fn exec_names(&self) -> impl Fn(usize) -> String + use<> {
        let names: Vec<String> = self.proto.binders.iter().map(|b| b.exec.to_string()).collect();
        move |v: usize| names[v].clone()
    }

    /// Before a block barrier: for each copy in flight, where its two cells are in the
    /// footprints (the iteration that issued it). The model then finds the copy declared in
    /// the block phase after the barrier.
    fn flights_declared(&mut self, span: Span) -> proc_macro2::TokenStream {
        let flights = self.flights.clone();
        let mut out = proc_macro2::TokenStream::new();
        for f in &flights {
            let t = self.flight_text(f, &self.exec_names());
            let shown = if t.decls.is_empty() {
                format!("if {} {{ assert({}); assert({}); }}", t.when, t.trigger, t.source)
            } else {
                // a family: an iteration that has issued its copy is one of the source's site
                format!(
                    "{{ assert forall|{}| #![trigger {}] {} implies {} by {{}} }}",
                    t.decls, t.trigger, t.when, t.source
                )
            };
            let stmt = parse_expr(&shown, span, &mut self.errors);
            out.extend(quote::quote_spanned! {span=> #stmt });
        }
        if out.is_empty() {
            out
        } else {
            quote::quote_spanned! {span=> proof { #out } }
        }
    }

    /// A loop without copy operations, in a kernel with copies: the copies in flight are the
    /// same throughout. A name for them before the loop, and the invariant that says so.
    fn flights_kept(&mut self, span: Span) -> (proc_macro2::TokenStream, Option<Expr>) {
        if !self.copies {
            return (proc_macro2::TokenStream::new(), None);
        }
        let n = self.fresh;
        self.fresh += 1;
        let (fl, th) = (Ident::new(&format!("fl__{}", n), span), Ident::new(TH, span));
        (
            quote::quote_spanned! {span=> let ghost #fl = #th.flights(); },
            Some(parse_quote_spanned! {span=> #th.flights() == #fl }),
        )
    }

    /// Is the walk under a condition, or in a loop without block barriers?
    fn conditional(&self) -> bool {
        self.cond_depth > 0 || self.flat_loops > 0 || self.in_while > 0 || !self.maybe.is_empty()
    }

    /// `&BUF[INDEX]`, an argument of `cp_async`: the buffer and the index.
    fn copy_cell<'e>(&self, e: &'e mut Expr) -> Option<(String, &'e mut Expr)> {
        let mut e = e;
        while let Expr::Paren(p) = e {
            e = &mut p.expr;
        }
        let Expr::Reference(r) = e else { return None };
        if r.mutability.is_some() {
            return None;
        }
        let mut cell: &mut Expr = &mut r.expr;
        while let Expr::Paren(p) = cell {
            cell = &mut p.expr;
        }
        let Expr::Index(ix) = cell else { return None };
        let buf = self.buffer_of(&ix.expr)?;
        Some((buf, &mut ix.index))
    }

    /// `cp_async(&DST[I], &SRC[J])`: start a copy of cell `J` of the buffer `SRC` to cell
    /// `I` of the shared array `DST`. It is two sites, the store and the load, declared from
    /// this block phase to the one of the wait that ends the copy, and a copy in flight, of
    /// the open group. In a kernel whose values are followed the copy is a store, at that
    /// wait, of what a load of the source returns here.
    ///
    /// Its other forms (RFC 0014): `cp_async_zfill(.., .., COND)` carries zero where `COND`
    /// is false, and is a copy in everything else: the two sites are declared whatever
    /// `COND` is. `cp_async16` and `cp_async16_zfill` are four such copies, of the cells
    /// from `I` and from `J`, issued by one call.
    fn cp_async(&mut self, name: &str, mut args: Vec<Expr>, span: Span) -> Option<Expr> {
        let (cells, fill): (i128, bool) = match name {
            "cp_async" => (1, false),
            "cp_async_zfill" => (1, true),
            "cp_async16" => (4, false),
            _ => (4, true),
        };
        let form = if fill {
            format!(
                "the arguments of `{name}` are the destination cell, the source cell and the condition under which the copy takes its source: `{name}(&s[i], &x[j], cond)`"
            )
        } else {
            format!(
                "the arguments of `{name}` are the destination cell and the source cell: `{name}(&s[i], &x[j])`"
            )
        };
        if args.len() != if fill { 3 } else { 2 } {
            self.err(span, form);
            return None;
        }
        let mut take_arg = if fill { args.pop() } else { None };
        let (mut src_arg, mut dst_arg) = (args.pop()?, args.pop()?);
        let Some((dst, dst_index)) = self.copy_cell(&mut dst_arg) else {
            self.err(span, form);
            return None;
        };
        let Some((src, src_index)) = self.copy_cell(&mut src_arg) else {
            self.err(span, form);
            return None;
        };
        let shared = self.kernel.shared.iter().any(|s| s.name == dst);
        let global = self.kernel.params.iter().any(|p| p.kind == ParamKind::Buf && p.name == src);
        if !shared || !global {
            self.unsupported(
                span,
                Missing::AsyncKind,
                "a copy whose destination is not a shared array of the kernel (`shared_buf`), or whose source is not a buffer argument",
            );
            return None;
        }
        if self.kernel.is_float_buf(&dst) != self.kernel.is_float_buf(&src) {
            self.unsupported(
                span,
                Missing::TypedBuffers,
                "a copy between a buffer of `f32` cells and a buffer of `u32` cells",
            );
            return None;
        }
        if Levels::of_expr(dst_index).any()
            || Levels::of_expr(src_index).any()
            || take_arg.as_ref().is_some_and(|t| Levels::of_expr(t).any())
        {
            self.unsupported(
                span,
                Missing::ConditionalEvent,
                "a barrier or warp collective inside an index of a copy",
            );
            return None;
        }
        // In a loop without barriers the copy is a family, one for every iteration: of a
        // `for` loop whose bounds are known, and to a cell that its variable moves (or two
        // iterations would copy to one cell). The loops may be nested: the body is then
        // verified in pieces (`cuts_of`), or the proofs would have too little to spare.
        let around: Vec<usize> =
            self.active[self.active.len().saturating_sub(self.flat_loops)..].to_vec();
        let counted = |b: &usize| {
            let binder = &self.proto.binders[*b];
            binder.plain && binder.lo.is_some() && binder.hi.is_some()
        };
        if self.in_while > 0 || !around.iter().all(counted) {
            self.unsupported(
                span,
                Missing::AsyncLoop,
                &format!(
                    "`{name}` in a loop without barriers that is not `for v in lo..hi` with bounds the kernel inference knows"
                ),
            );
            return None;
        }
        let dst_val = self.expr(dst_index).filter(|v| v.ty != Ty::Bool);
        let src_val = self.expr(src_index).filter(|v| v.ty != Ty::Bool);
        let (Some(dst_val), Some(src_val)) = (dst_val, src_val) else {
            self.err(
                span,
                "the kernel inference must know the two cells of a copy; an index here is a value it does not know (it depends on memory the kernel stores to, on a variable assigned in a loop, or on an operation it does not follow)",
            );
            return None;
        };
        let fixed = around
            .iter()
            .find(|b| !dst_val.sym.mentions(&|x| matches!(x, Sym::Var(v) if v == *b)))
            .map(|b| self.proto.binders[*b].exec.to_string());
        if let Some(v) = fixed {
            self.unsupported(
                span,
                Missing::AsyncLoop,
                &format!(
                    "`{name}` in the loop over `{v}` to a cell that does not depend on `{v}`: every iteration would copy to the same cell"
                ),
            );
            return None;
        }
        // Whether the copy takes its source says what it carries, not where it is: a condition
        // the inference does not know leaves a copy whose value is not followed.
        let take_val = match take_arg.as_mut() {
            Some(t) => self.expr(t).filter(|v| v.ty == Ty::Bool),
            None => None,
        };
        if !self.maybe.is_empty() {
            self.err(
                span,
                "the kernel inference must know when a copy is issued; this one is under a condition whose value it does not know",
            );
            return None;
        }
        let n = self.fresh;
        self.fresh += 1;
        let (d, s, t, c) = (
            Ident::new(&format!("dst__{}", n), span),
            Ident::new(&format!("src__{}", n), span),
            Ident::new(&format!("take__{}", n), span),
            Ident::new(&format!("c__{}", n), span),
        );
        let (db, sb, th) = (Ident::new(&dst, span), Ident::new(&src, span), Ident::new(TH, span));
        let (mut shown, mut quiet, mut value) = (
            proc_macro2::TokenStream::new(),
            proc_macro2::TokenStream::new(),
            proc_macro2::TokenStream::new(),
        );
        let mut cell_sites: Vec<usize> = Vec::new();
        for k in 0..cells {
            let dst_ix = add(dst_val.sym.clone(), int(k));
            let src_ix = add(src_val.sym.clone(), int(k));
            let (wr, shown_wr) = self.site(
                Mode::Write,
                dst.clone(),
                Some(Val { sym: dst_ix.clone(), ty: dst_val.ty.clone() }),
                span,
            );
            let (rd, shown_rd) = self.site(
                Mode::Read,
                src.clone(),
                Some(Val { sym: src_ix.clone(), ty: src_val.ty.clone() }),
                span,
            );
            shown.extend(quote::quote_spanned! {span=> #shown_wr #shown_rd });
            // until the walk has seen the wait that ends the copy (`finish_copies`)
            self.proto.sites[wr].until = Some(self.c.bp.clone());
            self.proto.sites[rd].until = Some(self.c.bp.clone());
            self.copy_sites.push((wr, rd));
            cell_sites.push(wr);
            // what the copy carries: what a load of the source returns here, if that is a
            // value with a name, or zero where the copy does not take its source
            let loaded = Sym::Load(src.clone(), Box::new(src_ix.clone()));
            let carried = match (fill, &take_val) {
                (false, _) => Some(loaded),
                (true, Some(take)) => Some(ite(take.sym.clone(), loaded, int(0))),
                (true, None) => None,
            };
            if self.value_mode {
                let value = match (&carried, self.read_only(&src)) {
                    (Some(carried), true) => Some(Val { sym: carried.clone(), ty: Ty::U32 }),
                    _ => None,
                };
                self.value_log.push((wr, value));
                self.stored_now.insert(dst.clone());
            }
            let followed =
                self.plan.as_ref().is_some_and(|p| p.stores.iter().any(|s| s.site == wr));
            self.flights.push(InFlight {
                wr,
                rd,
                dst: dst.clone(),
                dst_ix,
                src: src.clone(),
                src_ix,
                guards: self.path.clone(),
                group: None,
                at: Vec::new(),
                via: Via::Same,
                head: false,
                over: Vec::new(),
                vars: (self.proto.sites[wr].binders.clone(), self.proto.sites[rd].binders.clone()),
                shift: int(0),
            });
            if let (true, Some(carried)) = (followed, carried) {
                // as for a load whose value the result mentions
                self.proto.quiet.insert(src.clone());
                let lemma = Ident::new(&format!("quiet__{}", src), span);
                let msg = format!(
                    "the kernel inference uses the value that the copy takes from `{}` as one that every thread of the launch gets; that needs that no thread stores to `{}`, which could not be shown",
                    src, src
                );
                let kk = proc_macro2::Literal::i128_unsuffixed(k);
                quiet.extend(quote::quote_spanned! {span=>
                    proof {
                        self.#lemma();
                        #[verifier::custom_err(#msg)]
                        assert(#th@.grid_quiescent(self.#sb.id(), #s as int + #kk));
                    }
                });
                let loaded = parse_expr(&self.body_text(&carried), span, &mut self.errors);
                let got: Expr = if cells == 1 {
                    parse_quote_spanned! {span=> #c@ }
                } else {
                    parse_quote_spanned! {span=> #c@[#kk] }
                };
                value.extend(quote::quote_spanned! {span=>
                    proof {
                        assert((#got as int) == #loaded);
                    }
                });
            }
        }
        if self.value_mode && self.read_only(&src) && (!fill || take_val.is_some()) {
            self.copied.push(Copied {
                sites: cell_sites,
                src: src.clone(),
                src_ix: src_val.sym.clone(),
                take: take_val.as_ref().filter(|_| fill).map(|t| t.sym.clone()),
                top: self.top,
            });
        }
        let fact = self.flights_fact(span);
        let nested = around.len() > 1 || (!around.is_empty() && self.in_round > 0);
        let (take, call): (proc_macro2::TokenStream, Expr) = match (cells, take_arg) {
            (1, None) => (
                proc_macro2::TokenStream::new(),
                parse_quote_spanned! {span=> #db.cp_async(#d, #sb, #s, #th) },
            ),
            (1, Some(cond)) => (
                quote::quote_spanned! {span=> let #t = #cond; },
                parse_quote_spanned! {span=> #db.cp_async_zfill(#d, #sb, #s, #t, #th) },
            ),
            // In two nested loops the solver looks every cell of the invariants up in the
            // map of the copies in flight after its four new entries, again in every branch
            // of its search: under six seeds the loops of one such fetch took 16 to 37
            // units, and 2 to 5 with the same rule stated as a frame (`Protocol::framed`).
            // The same for a loop of copies in an iteration that is verified in stretches.
            (_, None) if nested => {
                self.proto.framed = true;
                (
                    proc_macro2::TokenStream::new(),
                    parse_quote_spanned! {span=> self.copy16__(#db, #d, #sb, #s, true, #th) },
                )
            }
            (_, Some(cond)) if nested => {
                self.proto.framed = true;
                (
                    quote::quote_spanned! {span=> let #t = #cond; },
                    parse_quote_spanned! {span=> self.copy16__(#db, #d, #sb, #s, #t, #th) },
                )
            }
            (_, None) => (
                proc_macro2::TokenStream::new(),
                parse_quote_spanned! {span=> #db.cp_async16(#d, #sb, #s, true, #th) },
            ),
            (_, Some(cond)) => (
                quote::quote_spanned! {span=> let #t = #cond; },
                parse_quote_spanned! {span=> #db.cp_async16(#d, #sb, #s, #t, #th) },
            ),
        };
        Some(parse_quote_spanned! {span=> {
            let #d = #dst_index;
            let #s = #src_index;
            #take
            #shown
            #quiet
            let #c = #call;
            #value
            #fact
        }})
    }

    /// `cp_async_commit()`: the copies of the open group are now of the most recent group,
    /// and every committed group is one group older.
    fn cp_commit(&mut self, args: Vec<Expr>, span: Span) -> Option<Expr> {
        if !args.is_empty() {
            self.err(span, "`cp_async_commit` takes no argument");
            return None;
        }
        if self.conditional() {
            self.unsupported(
                span,
                Missing::AsyncConditional,
                "`cp_async_commit` under a condition or in a loop without barriers",
            );
            return None;
        }
        for f in self.flights.iter_mut() {
            f.group = Some(f.group.map_or(0, |k| k + 1));
        }
        let fact = self.flights_fact(span);
        let th = Ident::new(TH, span);
        Some(parse_quote_spanned! {span=> {
            #th.cp_async_commit();
            #fact
        }})
    }

    /// `cp_async_wait(n)`: every copy of a committed group but the most recent `n` is
    /// complete. Its flight ends here: in this block phase, as seen from the iteration that
    /// issued it.
    fn cp_wait(&mut self, args: Vec<Expr>, span: Span) -> Option<Expr> {
        if args.len() != 1 {
            self.err(
                span,
                "`cp_async_wait` takes the number of groups that may stay in flight: `cp_async_wait(0)`",
            );
            return None;
        }
        let mut arg: &Expr = &args[0];
        while let Expr::Paren(p) = arg {
            arg = &p.expr;
        }
        let groups = match arg {
            Expr::Lit(l) => match &l.lit {
                Lit::Int(i) if i.suffix().is_empty() || i.suffix() == "u32" => {
                    i.base10_parse::<i128>().ok()
                }
                _ => None,
            },
            _ => None,
        };
        let Some(groups) = groups else {
            self.unsupported(
                span,
                Missing::AsyncWaitForm,
                "an argument of `cp_async_wait` that is not a literal",
            );
            return None;
        };
        if self.conditional() {
            self.unsupported(
                span,
                Missing::AsyncConditional,
                "`cp_async_wait` under a condition or in a loop without barriers",
            );
            return None;
        }
        let phase = self.c.bp.clone();
        let mut landed: Vec<String> = Vec::new();
        // the copies in flight just before the wait, for the proofs of what it ends
        let before = format!("fl__{}", self.fresh);
        for f in std::mem::take(&mut self.flights) {
            if !f.group.is_some_and(|g| g >= groups) {
                self.flights.push(f);
                continue;
            }
            // A family in a kernel with values: every copy of it is now a store of the
            // thread, of what the copy carried.
            let t = self.flight_text(&f, &self.exec_names());
            // for the pieces of the body: what the copies of a family are as stores
            let family = !t.decls.is_empty();
            let known = t.value.as_ref().filter(|_| family).map(|v| {
                format!(
                    "forall|{}| #![trigger {}] {} ==> {th}.stores().contains_key({cell}) && {th}.stores()[{cell}] == {v}",
                    t.decls,
                    t.trigger,
                    t.when,
                    cell = t.cell,
                    th = TH
                )
            });
            let cell = format!(
                "(exists|{}| #![trigger {}] {} && d__ == {})",
                t.decls, t.trigger, t.when, t.cell
            );
            self.own = match (std::mem::replace(&mut self.own, Own::Other), family) {
                (Own::Other, _) | (_, false) => Own::Other,
                (Own::Nothing, true) => {
                    Own::Copies { cells: vec![cell], facts: known.into_iter().collect() }
                }
                (Own::Copies { mut cells, mut facts }, true) => {
                    cells.push(cell);
                    facts.extend(known);
                    Own::Copies { cells, facts }
                }
            };
            if let (false, Some(v)) = (t.decls.is_empty(), &t.value) {
                // each step of it spelled out: the copy was in flight with that value, so the
                // wait ends it, so it is a store of that value
                landed.push(format!(
                    "{{ assert forall|{}| #![trigger {}] {} implies {th}.stores().contains_key({cell}) && {th}.stores()[{cell}] == {v} by {{ assert({before}.contains_key({cell}) && {before}[{cell}].value == {v}); assert(ends({before}, {cell}, {groups}nat)); assert({th}.stores().contains_key({cell})); }} }}",
                    t.decls,
                    t.trigger,
                    t.when,
                    cell = t.cell,
                    th = TH
                ));
                self.coverage.push(format!(
                    "forall|{}| #![trigger {}] {} ==> {th}.stores().contains_key({})",
                    t.decls,
                    t.trigger,
                    t.when,
                    t.cell,
                    th = TH
                ));
            }
            let own = |p: Sym| simp(sub(p, f.shift.clone()));
            let case = match f.via {
                Via::Same => Some((Sym::Bool(true), phase.clone(), own(phase.clone()))),
                Via::First(b) | Via::Next(b) => {
                    let binder = &self.proto.binders[b];
                    // the iteration the walk is in, as seen from the copy's own
                    let here = match f.via {
                        Via::First(_) => binder.lo.clone(),
                        _ => Some(add(Sym::Var(b), int(1))),
                    };
                    match (here, binder.hi.clone()) {
                        (Some(v), Some(hi)) => {
                            let at = phase.subst(b, &v);
                            Some((cmp(CmpOp::Lt, v.clone(), hi), at.clone(), own(at)))
                        }
                        _ => None,
                    }
                }
            };
            if let Some(case) = case {
                self.ends.entry(f.wr).or_default().push(case);
            }
            if self.value_mode {
                self.stored_now.insert(f.dst.clone());
                self.landed_now.insert(f.dst.clone());
            }
            // A kernel with values: from here on the copy is a store of the thread.
            if let Some(plan) = self.plan.clone() {
                if let Some(s) = plan.stores.iter().find(|s| s.site == f.wr) {
                    if !self.phase_bufs.contains(&f.dst) {
                        self.phase_bufs.push(f.dst.clone());
                    }
                    if s.binders.is_empty() {
                        let fact = format!(
                            "self.wr_{k}_at({th}@.launch, {th}@.tid) ==> {th}.stores().contains_key((self.{buf}.id(), {idx}))",
                            k = f.wr,
                            th = TH,
                            buf = f.dst,
                            idx = self.body_text(&s.index)
                        );
                        self.coverage.push(fact);
                    }
                }
            }
        }
        let fact = self.flights_fact(span);
        let mut stored = proc_macro2::TokenStream::new();
        for text in &landed {
            let stmt = parse_expr(text, span, &mut self.errors);
            stored.extend(quote::quote_spanned! {span=> proof { #stmt } });
        }
        let (th, n) = (Ident::new(TH, span), &args[0]);
        let snapshot = if landed.is_empty() {
            proc_macro2::TokenStream::new()
        } else {
            self.fresh += 1;
            let before = Ident::new(&before, span);
            quote::quote_spanned! {span=> let ghost #before = #th.flights(); }
        };
        Some(parse_quote_spanned! {span=> {
            #snapshot
            #th.cp_async_wait(#n);
            #stored
            #fact
        }})
    }

    /// At the end of a walk: the block phase up to which each copy is declared. It is the
    /// phase of the wait that ends the copy; of a copy that no wait ends, the last phase of
    /// the kernel (the model then rejects the kernel for the copy it has not waited for,
    /// and for nothing else).
    fn finish_copies(&mut self) {
        let last = self.c.bp.clone();
        for (wr, rd) in self.copy_sites.clone() {
            // what the conditions of the site itself decide
            let guards = self.proto.sites[wr].guards.clone();
            let decided = |s: Sym| {
                simp(s.replace(&|x| if guards.contains(x) { Some(Sym::Bool(true)) } else { None }))
            };
            // and, for the block phase in which the copy is a store, the launch contract
            let facts = self.facts.clone();
            let under_contract =
                |s: Sym| simp(s.replace(&|x| sym::decided_by(x, &facts).map(Sym::Bool)));
            let mut until = last.clone();
            let mut lands = last.clone();
            let mut ended = false;
            if let Some(cases) = self.ends.get(&wr) {
                for (when, phase, own) in cases.iter().rev() {
                    until = ite(when.clone(), phase.clone(), until);
                    lands = ite(when.clone(), own.clone(), lands);
                    // (a copy issued only where the loop has another iteration, and ended
                    // by that iteration; a copy from before a loop that the contract says
                    // runs, ended by its first iteration)
                    ended |= under_contract(decided(when.clone())) == Sym::Bool(true);
                }
            }
            // a copy that may stay in flight is not a store whose value is followed
            if !ended {
                for (site, value) in self.value_log.iter_mut() {
                    if *site == wr {
                        *value = None;
                    }
                }
            }
            let (until, lands) = (decided(until), under_contract(decided(lands)));
            self.proto.sites[wr].until = Some(until.clone());
            self.proto.sites[rd].until = Some(until);
            self.proto.sites[wr].lands = ended.then_some(lands);
        }
    }

    fn event(&mut self, ev: Ev, span: Span) {
        if self.in_while > 0 {
            self.unsupported(
                span,
                Missing::WhileBarrier,
                "a barrier or warp collective inside a `while` loop; use `for v in lo..hi`",
            );
            return;
        }
        match ev.level() {
            Level::Block => {
                self.block_sched.push(Sched::Ev(ev));
                self.c.bpc = add(self.c.bpc.clone(), int(1));
                if ev == Ev::Sync {
                    self.c.bp = add(self.c.bp.clone(), int(1));
                    self.stored_now.clear();
                    self.landed_now.clear();
                    self.coverage.clear();
                    self.phase_bufs.clear();
                    self.own = Own::Nothing;
                }
            }
            Level::Warp => {
                self.warp_sched.push(Sched::Ev(ev));
                self.c.wpc = add(self.c.wpc.clone(), int(1));
                if ev == Ev::WarpSync {
                    self.c.wp = add(self.c.wp.clone(), int(1));
                }
            }
        }
    }

    // ---- statements -------------------------------------------------------------------

    /// Walk a block. Its value, if it ends in an expression whose value is known.
    fn block(&mut self, b: &mut Block) -> Option<Val> {
        self.env.push(HashMap::new());
        self.depth += 1;
        let mut value = None;
        let n = b.stmts.len();
        for (i, stmt) in b.stmts.iter_mut().enumerate() {
            if self.depth == 1 {
                self.top = i;
            }
            match &mut *stmt {
                Stmt::Expr(e, None) if i + 1 == n => value = self.expr(e),
                other => self.stmt(other),
            }
            // Verus's parser refuses a block right after the body of a loop that has clauses
            // (it may be a clause that lacks its parentheses), and a store expands to a
            // block: a loop that is a statement ends in `;`.
            if let Stmt::Expr(Expr::While(_) | Expr::ForLoop(_), semi @ None) = stmt {
                *semi = Some(Default::default());
            }
            if self.depth == 1 {
                let flights = self.flights.clone();
                let stated = flights.iter().all(|f| !f.over.is_empty()).then(|| {
                    let (domain, mut facts, exact) =
                        self.flights_text(&flights, &self.exec_names());
                    if !flights.is_empty() {
                        facts.insert(0, Self::flights_invariant(&domain, exact));
                    }
                    facts
                });
                self.marks.push(Mark {
                    c: self.c.clone(),
                    quiet: flights.is_empty(),
                    copies: !self.copy_sites.is_empty(),
                    flights: stated,
                    stored: self.own.clone(),
                });
            }
        }
        self.depth -= 1;
        self.env.pop();
        value
    }

    fn stmt(&mut self, stmt: &mut Stmt) {
        match stmt {
            Stmt::Local(local) => {
                let mut bound = Bound::default();
                bound.visit_pat(&local.pat);
                if local.ghost.is_some() || local.tracked.is_some() {
                    if let Some(init) = &mut local.init {
                        self.spec(&mut init.expr);
                    }
                    for n in bound.0 {
                        self.bind(n, Slot::Val(None));
                    }
                    return;
                }
                // `let x = e;` or `let x: T = e;` keeps the value; any other pattern does not.
                let (simple, declared): (bool, Option<&Type>) = match &local.pat {
                    Pat::Ident(p) => (p.by_ref.is_none() && p.subpat.is_none(), None),
                    Pat::Type(pt) => match &*pt.pat {
                        Pat::Ident(p) => (p.by_ref.is_none() && p.subpat.is_none(), Some(&*pt.ty)),
                        _ => (false, None),
                    },
                    _ => (false, None),
                };
                let simple = simple && bound.0.len() == 1;
                let mut value = None;
                let mut float = false;
                // a register: an array literal, the result of `mma_bf16`, or by its type
                let mut register = None;
                if let Some(init) = &mut local.init {
                    if let Some((_, div)) = &init.diverge {
                        self.unsupported(div.span(), Missing::EarlyExit, "`let ... else`");
                    }
                    if simple {
                        register = self.register(&mut init.expr);
                    }
                    if register.is_none() {
                        float = self.is_float(&init.expr);
                        value = self.expr(&mut init.expr);
                    }
                }
                if let (true, None, Some(Type::Array(a))) = (simple, &register, declared) {
                    if let Some(len) = register_len(&a.len) {
                        register = Some(Reg { float: float_type(&a.elem), elems: vec![None; len] });
                    }
                }
                for n in &bound.0 {
                    if self.active.iter().any(|b| self.proto.binders[*b].exec == n) {
                        self.err(
                            local.pat.span(),
                            format!(
                                "`{}` is the variable of an enclosing loop; choose another name",
                                n
                            ),
                        );
                    }
                }
                if let Some(reg) = register {
                    self.bind(bound.0[0].clone(), Slot::Reg(reg));
                    return;
                }
                if simple {
                    let type_name = declared.and_then(|ty| match ty {
                        Type::Path(p) => p.path.get_ident().map(|i| i.to_string()),
                        _ => None,
                    });
                    if type_name.as_deref() == Some("f64") {
                        self.unsupported(
                            local.pat.span(),
                            Missing::FloatOperation,
                            "a local of type `f64` (the model has the operations on `f32`)",
                        );
                    }
                    // a float local: its type is kept with or without a value
                    let float = match type_name.as_deref() {
                        Some(t) => t == "f32",
                        None => float || value.as_ref().is_some_and(|v| v.ty == Ty::F32),
                    };
                    if float {
                        let value = value.filter(|v| v.ty == Ty::F32);
                        self.bind(bound.0[0].clone(), Slot::Float(value));
                        return;
                    }
                    if let Some(ty) = declared {
                        let declared = match ty {
                            Type::Path(p) => {
                                p.path.get_ident().and_then(|i| Ty::from_name(&i.to_string()))
                            }
                            _ => None,
                        };
                        value = match (value, declared) {
                            (Some(v), Some(t)) if Ty::unify(v.ty, t).is_some() => {
                                Some(Val { sym: v.sym, ty: t })
                            }
                            _ => None,
                        };
                    }
                    self.bind(bound.0[0].clone(), Slot::Val(value));
                } else {
                    for n in bound.0 {
                        self.bind(n, Slot::Val(None));
                    }
                }
            }
            Stmt::Expr(e, _) => {
                self.expr(e);
            }
            Stmt::Item(item) => {
                self.unsupported(item.span(), Missing::NestedItem, "an item inside a kernel body")
            }
            Stmt::Macro(_) => {}
        }
    }

    /// Specification code inside the body: only the launch queries are rewritten.
    fn spec(&mut self, e: &mut Expr) {
        let mut errors = {
            let buffer_of = |x: &Expr| self.buffer_of(x);
            let read_only = |b: &str| self.read_only(b);
            let is_float = |b: &str| self.kernel.is_float_buf(b);
            let mut cells = BodyCells {
                buffer_of: &buffer_of,
                read_only: &read_only,
                is_float: &is_float,
                errors: Vec::new(),
            };
            cells.visit_expr_mut(e);
            cells.errors
        };
        self.errors.append(&mut errors);
        let launch = format!("{}@.launch", TH);
        let tid = format!("{}@.tid", TH);
        let mut q = SpecQueries { launch: &launch, tid: Some(&tid), errors: Vec::new() };
        q.visit_expr_mut(e);
        self.errors.append(&mut q.errors);
    }

    // ---- expressions ------------------------------------------------------------------

    /// Lower `e` in place, record its accesses and events in evaluation order, and return its
    /// value if the inference knows it.
    fn expr(&mut self, e: &mut Expr) -> Option<Val> {
        let span = e.span();
        if let Some(done) = self.float(e, span) {
            return done;
        }
        match e {
            Expr::Lit(l) => match &l.lit {
                Lit::Int(i) => {
                    let ty =
                        if i.suffix().is_empty() { Ty::Lit } else { Ty::from_name(i.suffix())? };
                    Some(Val { sym: int(i.base10_parse::<i128>().ok()?), ty })
                }
                Lit::Bool(b) => Some(Val { sym: Sym::Bool(b.value), ty: Ty::Bool }),
                _ => None,
            },
            Expr::Paren(p) => self.expr(&mut p.expr),
            Expr::Group(g) => self.expr(&mut g.expr),
            Expr::Path(_) => {
                let name = local_name(e)?;
                match self.lookup(&name)? {
                    Slot::Val(v) | Slot::Fixed(v) | Slot::Float(v) => v.clone(),
                    Slot::LoopVar(b, ty) => Some(Val { sym: Sym::Var(*b), ty: *ty }),
                    Slot::Buf | Slot::Reg(_) => None,
                }
            }
            Expr::Unary(u) => match u.op {
                UnOp::Not(_) => {
                    let v = self.expr(&mut u.expr)?;
                    if v.ty == Ty::Bool {
                        Some(Val { sym: not(v.sym), ty: Ty::Bool })
                    } else {
                        None
                    }
                }
                UnOp::Deref(_) | UnOp::Neg(_) => {
                    self.expr(&mut u.expr);
                    None
                }
                _ => {
                    // `proof { .. }`, `forall`, `exists`, `choose`: specification code
                    self.spec(e);
                    None
                }
            },
            Expr::Binary(b) if matches!(b.op, BinOp::BitAnd(_)) => {
                let site = self.lowering_site();
                let l = self.expr(&mut b.left);
                let r = self.expr(&mut b.right);
                // `x & (2^k - 1)` is `x % 2^k`: the tracked integer types are unsigned. What
                // is masked, the mask, whether the mask is the left operand, the type: as
                // this walk knows them, or the mask alone where the walk for values knew
                // the rest.
                let (value, mask, mask_left, ty) = match (l, r, self.replayed(site)) {
                    (Some(l), Some(r), _) => {
                        let ty = Ty::unify(l.ty, r.ty).filter(|ty| ty.is_int())?;
                        match (l.sym.as_int(), r.sym.as_int()) {
                            (_, Some(m)) => (Some(l.sym), m, false, ty),
                            (Some(m), _) => (Some(r.sym), m, true, ty),
                            _ => return None,
                        }
                    }
                    (None, Some(m), Lowered::Bits(ty)) => (None, m.sym.as_int()?, false, ty),
                    (Some(m), None, Lowered::Bits(ty)) => (None, m.sym.as_int()?, true, ty),
                    _ => return None,
                };
                if mask < 0 || (mask + 1) & mask != 0 || mask + 1 >= (1i128 << ty.bits()) {
                    return None;
                }
                self.lowered(site, Lowered::Bits(ty));
                let value_expr = if mask_left { (*b.right).clone() } else { (*b.left).clone() };
                // The kernel keeps its `&`; Verus is shown, by its bit-vector solver, that the
                // result is the remainder the inference works with.
                let n = self.fresh;
                self.fresh += 1;
                let (a, m) = (
                    Ident::new(&format!("and__{}", n), span),
                    Ident::new(&format!("masked__{}", n), span),
                );
                let mask_lit = proc_macro2::Literal::i128_unsuffixed(mask);
                let modulus = proc_macro2::Literal::i128_unsuffixed(mask + 1);
                *e = parse_quote_spanned! {span=> ({
                    let #a = #value_expr;
                    let #m = #a & #mask_lit;
                    proof {
                        assert(#m == #a % #modulus) by (bit_vector)
                            requires
                                #m == #a & #mask_lit,
                        ;
                    }
                    #m
                })};
                let value = value?;
                Some(Val { sym: simp(Sym::Mod(Box::new(value), Box::new(int(mask + 1)))), ty })
            }
            // `x >> k` is `x / 2^k`, in the same way.
            Expr::Binary(b) if matches!(b.op, BinOp::Shr(_)) => {
                let site = self.lowering_site();
                let l = self.expr(&mut b.left);
                let k = self.expr(&mut b.right).and_then(|r| r.sym.as_int())?;
                let (value, ty) = match (l, self.replayed(site)) {
                    (Some(l), _) => (Some(l.sym), l.ty),
                    (None, Lowered::Bits(ty)) => (None, ty),
                    _ => return None,
                };
                if !ty.is_int() || !(0..64).contains(&k) {
                    return None;
                }
                let quotient = |v: Sym| simp(Sym::Div(Box::new(v), Box::new(int(1i128 << k))));
                if ty == Ty::Lit {
                    // (of a literal: nothing that the body has to show)
                    return value.map(|v| Val { sym: quotient(v), ty });
                }
                if k >= ty.bits() as i128 {
                    return None;
                }
                self.lowered(site, Lowered::Bits(ty));
                let n = self.fresh;
                self.fresh += 1;
                let (a, q) = (
                    Ident::new(&format!("shr__{}", n), span),
                    Ident::new(&format!("shifted__{}", n), span),
                );
                let by = proc_macro2::Literal::i128_unsuffixed(k);
                let divisor = proc_macro2::Literal::i128_unsuffixed(1i128 << k);
                let value_expr = (*b.left).clone();
                *e = parse_quote_spanned! {span=> ({
                    let #a = #value_expr;
                    let #q = #a >> #by;
                    proof {
                        assert(#q == #a / #divisor) by (bit_vector)
                            requires
                                #q == #a >> #by,
                        ;
                    }
                    #q
                })};
                value.map(|v| Val { sym: quotient(v), ty })
            }
            // `lo | (hi << 16)`, in either order, with a `lo` that is one element of 16 bits:
            // the word with the two elements (the model's `pack16`, RFC 0012). The
            // kernel keeps its operators; Verus is shown, by its bit-vector solver, that the
            // word is the model's.
            Expr::Binary(b) if matches!(b.op, BinOp::BitOr(_)) => {
                let hi_left = shifted_by_16(&mut b.left).is_some();
                let hi_right = shifted_by_16(&mut b.right).is_some();
                if hi_left == hi_right {
                    self.expr(&mut b.left);
                    self.expr(&mut b.right);
                    return None;
                }
                let site = self.lowering_site();
                // in the order of evaluation; of the shifted operand, what is shifted
                let (l, r) = if hi_left {
                    let l = shifted_by_16(&mut b.left).and_then(|x| self.expr(x));
                    (l, self.expr(&mut b.right))
                } else {
                    let l = self.expr(&mut b.left);
                    (l, shifted_by_16(&mut b.right).and_then(|x| self.expr(x)))
                };
                let (lo, hi) = if hi_left { (r, l) } else { (l, r) };
                // Two words, the lower one below 2^16: as this walk knows them, or as the
                // walk for values did.
                let word = |v: &Val| Ty::unify(v.ty, Ty::U32) == Some(Ty::U32);
                let value = match (lo, hi) {
                    (Some(lo), Some(hi)) if word(&lo) && word(&hi) && sym::is16(&lo.sym) => {
                        Some(sym::pack16(lo.sym, hi.sym))
                    }
                    _ => None,
                };
                if value.is_none() && self.replayed(site) != Lowered::Pack {
                    return None;
                }
                self.lowered(site, Lowered::Pack);
                let n = self.fresh;
                self.fresh += 1;
                let (first, second, w) = (
                    Ident::new(&format!("first__{}", n), span),
                    Ident::new(&format!("second__{}", n), span),
                    Ident::new(&format!("packed__{}", n), span),
                );
                let (first_expr, second_expr) = if hi_left {
                    (shifted_by_16(&mut b.left).map(|x| x.clone())?, (*b.right).clone())
                } else {
                    ((*b.left).clone(), shifted_by_16(&mut b.right).map(|x| x.clone())?)
                };
                let (lo_id, hi_id) = if hi_left { (&second, &first) } else { (&first, &second) };
                *e = parse_quote_spanned! {span=> ({
                    let #first: u32 = #first_expr;
                    let #second: u32 = #second_expr;
                    let #w = #lo_id | (#hi_id << 16);
                    proof {
                        assert(#lo_id > 0xffff || #w == (#lo_id & 0xffff) | ((#hi_id & 0xffff) << 16)) by (bit_vector)
                            requires
                                #w == #lo_id | (#hi_id << 16),
                        ;
                    }
                    #w
                })};
                value.map(|sym| Val { sym, ty: Ty::U32 })
            }
            Expr::Binary(b) => self.binary(b, span),
            Expr::Cast(c) => {
                let v = self.expr(&mut c.expr)?;
                let to = match &*c.ty {
                    Type::Path(p) => {
                        p.path.get_ident().and_then(|i| Ty::from_name(&i.to_string()))?
                    }
                    _ => return None,
                };
                // a cast that cannot lose bits keeps the value
                if to.is_int() && v.ty.is_int() && (v.ty == Ty::Lit || to.bits() >= v.ty.bits()) {
                    Some(Val { sym: v.sym, ty: to })
                } else {
                    None
                }
            }
            Expr::Index(ix) => {
                // an element of a register: what it holds, at a literal index
                if let Some((_, reg)) = self.reg_of(&ix.expr) {
                    return match reg.index(&ix.index) {
                        Some(k) => reg.elems[k].clone(),
                        None => {
                            self.expr(&mut ix.index);
                            None
                        }
                    };
                }
                let Some(buf) = self.buffer_of(&ix.expr) else {
                    self.expr(&mut ix.expr);
                    self.expr(&mut ix.index);
                    return None;
                };
                let index = self.expr(&mut ix.index).filter(|v| named(&v.sym));
                // Nobody writes a cell of a buffer parameter that the kernel never stores to,
                // so the value loaded from a known cell has a name. From any other buffer it
                // has one where a barrier or a collective depends on it.
                let loaded = match &index {
                    Some(v) if v.ty != Ty::Bool => {
                        if self.read_only(&buf) {
                            Some(Sym::Load(buf.clone(), Box::new(v.sym.clone())))
                        } else {
                            let scoped = self.scoped_load(&buf, &v.sym);
                            if scoped.is_none()
                                && self.value_mode
                                && !self.stored_now.contains(&buf)
                            {
                                Some(Sym::At(
                                    buf.clone(),
                                    Box::new(v.sym.clone()),
                                    Box::new(self.c.bp.clone()),
                                ))
                            } else {
                                scoped
                            }
                        }
                    }
                    _ => None,
                };
                let cell = index.as_ref().filter(|v| v.ty != Ty::Bool).map(|v| v.sym.clone());
                if let (Some(Sym::At(..)), Some(cell)) = (&loaded, &cell) {
                    self.note_staged(&buf, cell, span);
                }
                let (_, witness) = self.site(Mode::Read, buf.clone(), index, span);
                let n = self.fresh;
                self.fresh += 1;
                let idx = Ident::new(&format!("idx__{}", n), span);
                let (b, th) = (Ident::new(&buf, span), Ident::new(TH, span));
                let index_expr = &ix.index;
                let used = match (&loaded, &self.used) {
                    (Some(l), Some(used)) => used.contains(l),
                    _ => false,
                };
                // The result mentions this value: show the model that the load is it.
                let proof: Option<proc_macro2::TokenStream> = match (&loaded, used) {
                    (Some(Sym::Load(..)), true) => {
                        self.proto.quiet.insert(buf.clone());
                        let quiet = Ident::new(&format!("quiet__{}", buf), span);
                        let msg = format!(
                            "the kernel inference uses the value loaded from `{}` as one that every thread of the launch gets; that needs that no thread stores to `{}`, which could not be shown",
                            buf, buf
                        );
                        Some(quote::quote_spanned! {span=>
                            self.#quiet();
                            #[verifier::custom_err(#msg)]
                            assert(#th@.grid_quiescent(self.#b.id(), #idx as int));
                        })
                    }
                    (Some(Sym::BlockLoad(..)), true) => {
                        let msg = format!(
                            "a barrier or a warp collective depends on the value loaded from `{}` here, so every thread of the block must get the same value; that needs that no thread can store to this cell while the block is between the same two barriers, which could not be shown",
                            buf
                        );
                        Some(quote::quote_spanned! {span=>
                            #[verifier::custom_err(#msg)]
                            assert(#th@.block_quiescent(self.#b.id(), #idx as int));
                        })
                    }
                    (Some(Sym::WarpLoad(..)), true) => {
                        let msg = format!(
                            "a warp collective or warp barrier depends on the value loaded from `{}` here, so every lane of the warp must get the same value; that needs that no thread can store to this cell at the same time (a lane of the warp in the same warp phase, a thread of another warp in the same block phase), which could not be shown",
                            buf
                        );
                        Some(quote::quote_spanned! {span=>
                            #[verifier::custom_err(#msg)]
                            assert(#th@.quiescent(self.#b.id(), #idx as int));
                        })
                    }
                    // What the launch contract says of the cell is a fact about this load.
                    _ if self.contents.contains(&buf) => {
                        self.proto.quiet.insert(buf.clone());
                        let quiet = Ident::new(&format!("quiet__{}", buf), span);
                        let msg = format!(
                            "the launch contract of the kernel says what `{}` holds; a load of it returns that only if no thread stores to `{}`, which could not be shown",
                            buf, buf
                        );
                        Some(quote::quote_spanned! {span=>
                            self.#quiet();
                            #[verifier::custom_err(#msg)]
                            assert(#th@.grid_quiescent(self.#b.id(), #idx as int));
                        })
                    }
                    _ => None,
                };
                let back = self
                    .staged_back(&buf, n, cell.as_ref(), span)
                    .or_else(|| self.step_back(&buf, &idx, cell.as_ref(), span));
                if proof.is_some() || back.is_some() {
                    let ld = Ident::new(&format!("ld__{}", n), span);
                    let proof = proof.unwrap_or_default();
                    let (left, cases) = back.unwrap_or_default();
                    *e = parse_quote_spanned! {span=> ({
                        let #idx = #index_expr;
                        #witness
                        let #ld = #b.read(#idx, #th);
                        #left
                        proof {
                            #proof
                            #cases
                        }
                        #ld
                    })};
                } else {
                    *e = parse_quote_spanned! {span=> ({
                        let #idx = #index_expr;
                        #witness
                        #b.read(#idx, #th)
                    })};
                }
                if self.kernel.is_float_buf(&buf) {
                    // a cell of a buffer of floats: its bits, read as a float
                    let lowered = e.clone();
                    *e = parse_quote_spanned! {span=> uint_as_float(#lowered) };
                    return loaded.map(|sym| Val { sym: of_bits(sym), ty: Ty::F32 });
                }
                loaded.map(|sym| Val { sym, ty: Ty::U32 })
            }
            Expr::Assign(a) => {
                if let Expr::Index(ix) = &mut *a.left {
                    if let Some(buf) = self.buffer_of(&ix.expr) {
                        // Rust evaluates the assigned value before the place. Both orders
                        // give the same accesses; they could differ only in the order of
                        // events, so an event inside the index is not accepted.
                        if Levels::of_expr(&ix.index).any() {
                            self.unsupported(
                                ix.index.span(),
                                Missing::ConditionalEvent,
                                "a barrier or warp collective inside the index of a store",
                            );
                        }
                        let stored_value = self.expr(&mut a.right);
                        // what a cell holds is an integer: of a float, its bits
                        let float_cell = self.kernel.is_float_buf(&buf);
                        let stored_value = match (float_cell, stored_value) {
                            (true, Some(v)) if v.ty == Ty::F32 => {
                                Some(Val { sym: bits(v.sym), ty: Ty::U32 })
                            }
                            (false, Some(v)) if v.ty != Ty::F32 => Some(v),
                            _ => None,
                        };
                        let index = self.expr(&mut ix.index);
                        let (site, witness) = self.site(Mode::Write, buf.clone(), index, span);
                        self.own = Own::Other;
                        if self.value_mode {
                            self.value_log.push((site, stored_value));
                            self.stored_now.insert(buf.clone());
                            self.landed_now.insert(buf.clone());
                        }
                        // The value as the promise of the phase states it: products in
                        // either order, as for an index.
                        let value_hints = match self.plan.clone() {
                            Some(plan) => match plan.stores.iter().find(|s| s.site == site) {
                                Some(s) => self.product_hints(std::slice::from_ref(&s.value), span),
                                None => proc_macro2::TokenStream::new(),
                            },
                            None => proc_macro2::TokenStream::new(),
                        };
                        let value_hints = if value_hints.is_empty() {
                            value_hints
                        } else {
                            quote::quote_spanned! {span=> proof { #value_hints } }
                        };
                        let n = self.fresh;
                        self.fresh += 1;
                        let (idx, val) = (
                            Ident::new(&format!("idx__{}", n), span),
                            Ident::new(&format!("val__{}", n), span),
                        );
                        let (b, th) = (Ident::new(&buf, span), Ident::new(TH, span));
                        // What the thread's stores of the phase are, for the loops that
                        // follow (their invariants have to carry it).
                        let mut promised = proc_macro2::TokenStream::new();
                        if let Some(plan) = self.plan.clone() {
                            if let Some(s) = plan.stores.iter().find(|s| s.site == site) {
                                if !self.phase_bufs.contains(&buf) {
                                    self.phase_bufs.push(buf.clone());
                                }
                                if s.binders.is_empty() {
                                    let fact = format!(
                                        "self.wr_{k}_at({th}@.launch, {th}@.tid) ==> {th}.stores().contains_key((self.{buf}.id(), {idx}))",
                                        k = site,
                                        th = TH,
                                        idx = self.body_text(&s.index)
                                    );
                                    self.coverage.push(fact);
                                } else if s.round.is_none() {
                                    // In a loop without barriers: this store keeps the
                                    // promise for its own cell (two iterations store to two
                                    // cells). Said here, so that the invariant of the loop
                                    // finds it.
                                    let bp = self.phase_expr(&s.bp, span);
                                    promised = quote::quote_spanned! {span=>
                                        proof {
                                            assert(self.mine(#th@.launch, #th@.tid, #bp, self.#b.id(), #idx as int, #val));
                                        }
                                    };
                                }
                            }
                        }
                        let (index_expr, value_expr) = (&ix.index, &a.right);
                        let value_expr = if float_cell {
                            quote::quote_spanned! {span=> float_as_uint(#value_expr) }
                        } else {
                            quote::quote! { #value_expr }
                        };
                        *e = parse_quote_spanned! {span=> {
                            let #val = #value_expr;
                            let #idx = #index_expr;
                            #witness
                            #value_hints
                            #b.write(#idx, #val, #th);
                            #promised
                        }};
                        return None;
                    }
                    // an element of a register
                    if let Some((name, reg)) = self.reg_of(&ix.expr) {
                        let v = self.expr(&mut a.right);
                        let k = reg.index(&ix.index);
                        if k.is_none() {
                            self.expr(&mut ix.index);
                        }
                        self.set_reg_elem(&name, k, v);
                        return None;
                    }
                }
                if let Some((name, _)) = self.reg_of(&a.left) {
                    // a register as a whole
                    let reg = self.register(&mut a.right);
                    if reg.is_none() {
                        self.expr(&mut a.right);
                    }
                    self.set_reg(&name, reg);
                } else if let Some(name) = local_name(&a.left) {
                    let v = self.expr(&mut a.right);
                    self.assign(&name, v, span);
                } else {
                    self.expr(&mut a.left);
                    self.expr(&mut a.right);
                }
                None
            }
            Expr::Call(_) => self.call(e, span),
            Expr::MethodCall(m) => {
                let recv = self.expr(&mut m.receiver);
                let args: Vec<Option<Val>> = m.args.iter_mut().map(|a| self.expr(a)).collect();
                // a method of an array may change it (`r.set(k, v)` of vstd)
                if let Some((name, reg)) = self.reg_of(&m.receiver) {
                    match (m.method == "set", m.args.first(), args.get(1)) {
                        (true, Some(k), Some(v)) if args.len() == 2 => {
                            self.set_reg_elem(&name, reg.index(k), v.clone())
                        }
                        _ => self.set_reg(&name, None),
                    }
                    return None;
                }
                let op = match m.method.to_string().as_str() {
                    "wrapping_add" => WrapOp::Add,
                    "wrapping_sub" => WrapOp::Sub,
                    "wrapping_mul" => WrapOp::Mul,
                    _ => return None,
                };
                if args.len() != 1 {
                    return None;
                }
                let (a, b) = (recv?, args.into_iter().next()??);
                let ty = Ty::unify(a.ty, b.ty)?;
                if ty == Ty::Bool || ty == Ty::Lit {
                    return None;
                }
                Some(Val { sym: Sym::Wrap(op, ty, Box::new(a.sym), Box::new(b.sym)), ty })
            }
            Expr::If(_) => self.if_expr(e),
            Expr::Block(b) => {
                if let Some(l) = &b.label {
                    self.unsupported(l.span(), Missing::EarlyExit, "a labelled block");
                }
                self.block(&mut b.block)
            }
            Expr::ForLoop(_) => {
                self.note_loop_stores(e);
                self.for_loop(e);
                None
            }
            Expr::While(_) => {
                self.note_loop_stores(e);
                self.while_loop(e);
                None
            }
            Expr::Reference(r) => {
                if r.mutability.is_some() {
                    if let Some(name) = local_name(&r.expr) {
                        self.assign(&name, None, span);
                    }
                }
                self.expr(&mut r.expr);
                None
            }
            Expr::Field(f) => {
                self.expr(&mut f.base);
                None
            }
            Expr::Tuple(t) => {
                for el in t.elems.iter_mut() {
                    self.expr(el);
                }
                None
            }
            Expr::Array(a) => {
                for el in a.elems.iter_mut() {
                    self.expr(el);
                }
                None
            }
            Expr::Repeat(r) => {
                self.expr(&mut r.expr);
                None
            }
            Expr::Struct(s) => {
                for f in s.fields.iter_mut() {
                    self.expr(&mut f.expr);
                }
                if let Some(rest) = &mut s.rest {
                    self.expr(rest);
                }
                None
            }
            Expr::Assert(_) | Expr::Assume(_) | Expr::AssertForall(_) | Expr::RevealHide(_) => {
                self.spec(e);
                None
            }
            Expr::Macro(_) => None,
            Expr::Return(_) => {
                self.unsupported(span, Missing::EarlyExit, "`return`");
                None
            }
            Expr::Break(_) | Expr::Continue(_) => {
                self.unsupported(span, Missing::EarlyExit, "`break` and `continue`");
                None
            }
            Expr::Loop(_) => {
                self.unsupported(
                    span,
                    Missing::GeneralLoop,
                    "`loop`; use `for v in lo..hi` or `while`",
                );
                None
            }
            Expr::Closure(_) => {
                self.unsupported(span, Missing::Closure, "a closure");
                None
            }
            Expr::Match(_) => {
                self.unsupported(span, Missing::Match, "`match`");
                None
            }
            Expr::Let(_) => {
                self.unsupported(span, Missing::Match, "`if let`");
                None
            }
            _ => {
                self.unsupported(span, Missing::Expression, "this form of expression");
                None
            }
        }
    }

    // ---- registers and the multiply-accumulate of the tensor cores (RFC 0012) -------

    /// The local `e`, if it is a register: its name and what it holds.
    fn reg_of(&self, e: &Expr) -> Option<(String, Reg)> {
        let name = local_name(e)?;
        match self.lookup(&name) {
            Some(Slot::Reg(r)) => Some((name, r.clone())),
            _ => None,
        }
    }

    /// The register `name` is assigned as a whole: `reg`, if that is one of its kind that
    /// the inference has; otherwise what it holds is not known.
    fn set_reg(&mut self, name: &str, reg: Option<Reg>) {
        let reg = match reg {
            Some(mut r) if r.float && self.carrying.is_some() => {
                for x in r.elems.iter_mut() {
                    *x = self.named(x.take());
                }
                Some(r)
            }
            other => other,
        };
        for scope in self.env.iter_mut().rev() {
            if let Some(slot) = scope.get_mut(name) {
                if let Slot::Reg(old) = slot {
                    match reg {
                        Some(r) if r.float == old.float && r.elems.len() == old.elems.len() => {
                            *old = r
                        }
                        _ => old.forget(),
                    }
                }
                return;
            }
        }
    }

    /// Element `k` of the register `name` is assigned `v`. `k` is `None`: an element that
    /// the inference does not know.
    fn set_reg_elem(&mut self, name: &str, k: Option<usize>, v: Option<Val>) {
        let v = self.named(v);
        for scope in self.env.iter_mut().rev() {
            if let Some(slot) = scope.get_mut(name) {
                if let Slot::Reg(r) = slot {
                    match k {
                        Some(k) if k < r.elems.len() => r.elems[k] = Reg::elem(r.float, v),
                        _ => r.forget(),
                    }
                }
                return;
            }
        }
    }

    /// The next place of `Lowered`.
    fn lowering_site(&mut self) -> usize {
        let site = self.lower_seq;
        self.lower_seq += 1;
        if self.value_mode {
            self.lower_log.push(Lowered::No);
        }
        site
    }

    /// This walk gives the place `site` its proof.
    fn lowered(&mut self, site: usize, what: Lowered) {
        if let (true, Some(slot)) = (self.value_mode, self.lower_log.get_mut(site)) {
            *slot = what;
        }
    }

    /// What the walk for values made of the place `site`.
    fn replayed(&self, site: usize) -> Lowered {
        self.lowerings.as_ref().and_then(|l| l.get(site).copied()).unwrap_or(Lowered::No)
    }

    /// A register, where one is expected: an array literal, `[e; N]` with a literal `N`, a
    /// local that is a register, the result of `mma_bf16`. `e` is lowered in place. `None`:
    /// `e` is none of these, and is not touched.
    fn register(&mut self, e: &mut Expr) -> Option<Reg> {
        let span = e.span();
        match e {
            Expr::Paren(p) => self.register(&mut p.expr),
            Expr::Group(g) => self.register(&mut g.expr),
            Expr::Array(a) => {
                // (asked of the elements as the author wrote them)
                let float = a.elems.iter().any(|el| self.is_float(el));
                let mut elems = Vec::new();
                for el in a.elems.iter_mut() {
                    let v = self.expr(el);
                    elems.push(Reg::elem(float, v));
                }
                Some(Reg { float, elems })
            }
            Expr::Repeat(r) => {
                let len = register_len(&r.len)?;
                let float = self.is_float(&r.expr);
                let v = self.expr(&mut r.expr);
                // As the literal with that many elements: Rust's `[e; N]` is a function of
                // the library to Verus, and kernel code calls device operations only.
                let n = self.fresh;
                self.fresh += 1;
                let x = Ident::new(&format!("rep__{}", n), span);
                let (elem, copies) = (&r.expr, std::iter::repeat_n(&x, len));
                *e = parse_quote_spanned! {span=> ({
                    let #x = #elem;
                    [#(#copies),*]
                })};
                Some(Reg { float, elems: vec![Reg::elem(float, v); len] })
            }
            Expr::Path(_) => self.reg_of(e).map(|(_, reg)| reg),
            Expr::Call(c) => {
                let name = call_name(&c.func).filter(|n| self.lookup(n).is_none());
                if name.as_deref() == Some(mma::CALL) { Some(self.mma(e, span)) } else { None }
            }
            _ => None,
        }
    }

    /// Is the loop that the walk for values has entered one of which the words of a
    /// multiply-accumulate can be stated for every iteration? A `for v in lo..hi` (`plain`)
    /// outside every other loop, at one place of the schedule of its warp under conditions
    /// the warp agrees on, with bounds that are the same for the block.
    fn iterations_stated(&self, plain: bool, lo: &Sym, hi: &Sym) -> bool {
        self.value_mode
            && self.capture
            && plain
            && self.active.len() == 1
            && self.in_while == 0
            && self.maybe.is_empty()
            && self.path.iter().all(|g| named(g) && uniform(g, Level::Warp) && g.vars().is_empty())
            && [lo, hi].iter().all(|s| uniform(s, Level::Block) && self.word(s, None))
    }

    /// Is the word of a multiply-accumulate in a loop a value of one iteration: made of
    /// nothing that a register or a local of the loop holds at the head of an iteration?
    /// The functions of an accumulator and of a carried local are defined by recursion on
    /// the iteration, and those of an instruction that accumulates into nothing are kept out
    /// of it. What an earlier instruction of that kind computed may be named.
    fn of_one_iteration(&self, w: &Sym) -> bool {
        !w.mentions(&|x| match x {
            Sym::Spec(template, _) if mma::derived(template) => !mma::result_of(template)
                .and_then(|j| self.proto.mmas.get(j))
                .is_some_and(|m| m.words.is_some() && m.acc.is_none()),
            _ => false,
        })
    }

    /// The accumulators of a loop (RFC 0012), asked in the walk for values where the
    /// body of the loop is about to be walked: the loop variable `b` is in scope and the
    /// counters are those of the head of an iteration. `regs` are the registers of four
    /// floats that the loop assigns, as they were before it.
    ///
    /// A register is one if `r = mma_bf16(r, a, b);` is a statement of the body, nothing
    /// else in the body changes or rebinds `r`, the loop is a `for v in lo..hi` outside
    /// every other loop, at one place of the schedule of its warp under conditions the warp
    /// agrees on, with bounds that are the same for the block, and what the lanes supply as
    /// A and B can be stated of every lane in every iteration. From the head of the first
    /// iteration on the register then holds `mma_K_acc`, a function of the iteration.
    fn accumulators(
        &mut self,
        body: &Block,
        regs: &[(String, Reg)],
        b: usize,
        plain: bool,
        lo: &Sym,
        hi: &Sym,
    ) -> Vec<Accum> {
        let stated = self.iterations_stated(plain, lo, hi);
        if !stated || regs.is_empty() {
            return Vec::new();
        }
        let (trips, _) = self.trips(lo, hi);
        let end = add(lo.clone(), trips);
        // By the syntax: the statements `r = mma_bf16(r, .., ..);` of the body, each with
        // the number its instruction will have.
        let mut rebound = Bound::default();
        rebound.visit_block(body);
        let mut candidates: Vec<(String, Vec<Sym>, usize)> = Vec::new();
        let mut seen = 0;
        for stmt in &body.stmts {
            let before = seen;
            let mut calls = MmaCalls(0);
            calls.visit_stmt(stmt);
            seen += calls.0;
            let Stmt::Expr(Expr::Assign(a), Some(_)) = stmt else { continue };
            let (Some(name), Expr::Call(c)) = (local_name(&a.left), &*a.right) else { continue };
            if call_name(&c.func).as_deref() != Some(mma::CALL)
                || c.args.len() != 3
                || local_name(&c.args[0]).as_ref() != Some(&name)
                || calls.0 != 1
                || rebound.0.contains(&name)
            {
                continue;
            }
            let mut changes = Changes { name: &name, n: 0 };
            changes.visit_block(body);
            let Some((_, init)) = regs.iter().find(|(n, _)| *n == name) else { continue };
            let init: Vec<Sym> = init.elems.iter().flatten().map(|v| v.sym.clone()).collect();
            if changes.n == 1 && init.len() == 4 && init.iter().all(|w| self.word(w, None)) {
                candidates.push((name, init, self.proto.mmas.len() + before));
            }
        }
        if candidates.is_empty() {
            return Vec::new();
        }
        // What each supplies as A and B, and where it is in the schedule: from a walk of the
        // body on a copy, in which the registers hold what the inference does not know.
        let mut probe = self.clone();
        probe.block(&mut body.clone());
        let mut out = Vec::new();
        for (name, init, id) in candidates {
            let Some(m) = probe.proto.mmas.get(id) else { continue };
            let Some(ab) = m.ab.clone() else { continue };
            let advances = sym::var_coeff(&m.pos, b).is_some_and(|c| c > 0);
            if m.guards == self.path
                && m.pos.vars() == [b]
                && advances
                && ab.iter().all(|w| self.word(w, Some(b)))
            {
                let acc = mma::Acc::plain(name, b, lo.clone(), end.clone(), init);
                out.push(Accum { id, ab, acc });
            }
        }
        out
    }

    /// The locals that a loop carries (RFC 0015, stage 3), asked where `accumulators` is and
    /// of the same loops: floats that the loop assigns (`floats`, as they are before it)
    /// and registers that a multiply-accumulate of the loop accumulates into and that the
    /// iteration may assign besides, before the instruction (what was accumulated so far,
    /// rescaled) or after it (`regs`). `accs` are the accumulators of RFC 0012 among them:
    /// `None` where the loop carries nothing else.
    ///
    /// What a local holds at the head of an iteration is a function of the iteration and
    /// the thread. The body is walked on a copy with each local holding that function of
    /// the iteration, and what the local holds at the end is the function of the next
    /// iteration. A local of which the walk loses track is not carried: the walk is made
    /// again without it. The functions take what the values mention, which the walk shows
    /// only at its end: it is made again where that is more than the functions were given.
    ///
    /// The same walk finds what each of those instructions takes (`Carrying::sought`). Its
    /// words may be made of what the locals hold and the shuffles give in the iteration:
    /// the weights of a round relative to the maximum that the round has found.
    ///
    /// Returns the registers as accumulators, the locals, and the names of the last values
    /// (`Carrying::ends`).
    #[allow(clippy::too_many_arguments)]
    fn carried(
        &mut self,
        body: &Block,
        regs: &[(String, Reg)],
        floats: &[(String, Val)],
        b: usize,
        plain: bool,
        lo: &Sym,
        hi: &Sym,
        accs: &[Accum],
    ) -> Option<(Vec<Accum>, mma::Carried, Vec<(Sym, Sym)>, bool)> {
        let stated = self.iterations_stated(plain, lo, hi)
            && self.proto.carried.is_none()
            && self.carrying.is_none();
        if !stated {
            return None;
        }
        let (trips, _) = self.trips(lo, hi);
        let end = add(lo.clone(), trips);
        let mut rebound = Bound::default();
        rebound.visit_block(body);
        // By the syntax: `r = mma_bf16(c, .., ..);`, once among the statements of the body,
        // where `c` is `r` or is made of it.
        let mut registers: Vec<(String, Vec<Sym>, usize)> = Vec::new();
        let mut twice: Vec<String> = Vec::new();
        let mut seen = 0;
        for (k, stmt) in body.stmts.iter().enumerate() {
            let before = seen;
            let mut calls = MmaCalls(0);
            calls.visit_stmt(stmt);
            seen += calls.0;
            let Stmt::Expr(Expr::Assign(a), Some(_)) = stmt else { continue };
            let (Some(name), Expr::Call(c)) = (local_name(&a.left), &*a.right) else { continue };
            if call_name(&c.func).as_deref() != Some(mma::CALL)
                || c.args.len() != 3
                || !made_of(&c.args[0], &name, &body.stmts[..k])
                || calls.0 != 1
                || rebound.0.contains(&name)
            {
                continue;
            }
            let Some((_, init)) = regs.iter().find(|(n, _)| *n == name) else { continue };
            let init: Vec<Sym> = init.elems.iter().flatten().map(|v| v.sym.clone()).collect();
            if init.len() != 4 || !init.iter().all(|w| self.word(w, None)) {
                continue;
            }
            if registers.iter().any(|(n, _, _)| *n == name) {
                twice.push(name);
                continue;
            }
            registers.push((name, init, self.proto.mmas.len() + before));
        }
        registers.retain(|(n, _, _)| !twice.contains(n));
        let complete = complete_warps(self.kernel, self.products_of_all(body));
        let mut locals: Vec<(String, Sym)> = floats
            .iter()
            .filter(|(n, v)| !rebound.0.contains(n) && mma::can_carry(n) && self.word(&v.sym, None))
            .map(|(n, v)| (n.clone(), v.sym.clone()))
            .collect();
        let at = Sym::Var(b);
        let mut mentions: Vec<Sym> = Vec::new();
        for _ in 0..12 {
            // (nothing but the accumulators there were: they stay what they are)
            let only_plain = registers.iter().all(|(n, _, _)| accs.iter().any(|a| a.acc.reg == *n));
            if locals.is_empty() && only_plain {
                return None;
            }
            let ids: Vec<usize> = registers.iter().map(|(_, _, id)| *id).collect();
            let mut base: Vec<Sym> = vec![lo.clone()];
            base.extend(locals.iter().map(|(_, init)| init.clone()));
            base.extend(registers.iter().flat_map(|(_, init, _)| init.iter().cloned()));
            let mut all = base.clone();
            all.extend(mentions.iter().cloned());
            let shell = mma::Carried {
                binder: b,
                lo: lo.clone(),
                end: end.clone(),
                locals: Vec::new(),
                shuffles: Vec::new(),
                accs: ids.clone(),
                mentions: all,
                names: Vec::new(),
            };
            let sig = mma::Sig::carried(self.kernel, &shell);
            let mut probe = self.clone();
            for (name, _, id) in &registers {
                let s = sig.numbered(*id);
                let elems = (0..4).map(|e| Some(Val { sym: s.acc(e, &at), ty: Ty::F32 })).collect();
                probe.set_reg(name, Some(Reg { float: true, elems }));
            }
            for (name, _) in &locals {
                probe.set_local(name, Some(Val { sym: sig.local_at(name, &at), ty: Ty::F32 }));
            }
            probe.carrying = Some(Carrying {
                binder: b,
                sig: sig.clone(),
                path: self.path.clone(),
                shuffles: Vec::new(),
                names: Vec::new(),
                ends: Vec::new(),
                complete,
                sought: ids.clone(),
                order: Vec::new(),
            });
            probe.block(&mut body.clone());
            let (mut shuffles, order) =
                probe.carrying.take().map(|c| (c.shuffles, c.order)).unwrap_or_default();
            // What the walk made of each local. One that it lost track of is not carried.
            let mut dropped = false;
            let mut reg_ends: Vec<Vec<Sym>> = Vec::new();
            // (what the instruction of a register takes: the six words of A and B, and C)
            let takes = |id: usize| -> Option<(Vec<Sym>, Vec<Sym>)> {
                let m = probe.proto.mmas.get(id).filter(|m| m.words.is_some())?;
                Some((m.ab.clone()?, m.c.clone()?))
            };
            registers.retain(|(name, _, id)| {
                let product = order.contains(&Step::Product(*id)) && takes(*id).is_some();
                let ends: Vec<Sym> = match probe.lookup(name) {
                    Some(Slot::Reg(r)) if r.float => {
                        r.elems.iter().flatten().map(|v| v.sym.clone()).collect()
                    }
                    _ => Vec::new(),
                };
                let kept = product && ends.len() == 4 && ends.iter().all(|w| self.word(w, Some(b)));
                if kept {
                    reg_ends.push(ends);
                } else {
                    dropped = true;
                }
                kept
            });
            let mut local_ends: Vec<Sym> = Vec::new();
            locals.retain(|(name, _)| {
                let last = match probe.lookup(name) {
                    Some(Slot::Float(Some(v))) if self.word(&v.sym, Some(b)) => Some(v.sym.clone()),
                    _ => None,
                };
                dropped |= last.is_none();
                local_ends.extend(last.clone());
                last.is_some()
            });
            if dropped {
                mentions.clear();
                continue;
            }
            let taken: Vec<(Vec<Sym>, Vec<Sym>)> =
                registers.iter().filter_map(|(_, _, id)| takes(*id)).collect();
            let mut found = base;
            found.extend(local_ends.iter().cloned());
            found.extend(reg_ends.iter().flatten().cloned());
            found.extend(taken.iter().flat_map(|(ab, c)| ab.iter().chain(c).cloned()));
            found.extend(shuffles.iter().map(|sh| sh.operand.clone()));
            let wider = mma::Sig::carried(
                self.kernel,
                &mma::Carried { mentions: found.clone(), ..shell.clone() },
            );
            if wider.passed() != sig.passed() {
                mentions = found;
                continue;
            }
            // The functions. The floats in the order of the size of their last values, so
            // that the last value of one names the function of a smaller one where it
            // contains that one's last value.
            let size = |x: &Sym| {
                let mut n = 0usize;
                x.walk(&mut |_| n += 1);
                n
            };
            let mut by_size: Vec<usize> = (0..locals.len()).collect();
            by_size.sort_by_key(|k| size(&local_ends[*k]));
            let next_at = add(at.clone(), int(1));
            let under = |x: &Sym, names: &[(Sym, Sym)]| {
                let mut x = x.clone();
                for (from, to) in names.iter().rev() {
                    x = x.replace(&|part| (part == from).then(|| to.clone()));
                }
                x
            };
            let mut names: Vec<(Sym, Sym)> = Vec::new();
            let mut carried_locals: Vec<mma::Local> = Vec::new();
            for &k in &by_size {
                let (name, init) = &locals[k];
                let last = &local_ends[k];
                carried_locals.push(mma::Local {
                    name: name.clone(),
                    init: init.clone(),
                    next: under(last, &names),
                });
                let has_name = matches!(last, Sym::F(F::Kept, _))
                    || names.iter().any(|(from, _)| from == last);
                if !has_name {
                    names.push((last.clone(), sig.local_at(name, &next_at)));
                }
            }
            // What decreases within an iteration: first what the locals hold at its head, then
            // the instructions and the shuffles in the order of the walk.
            let mut place = locals.len() + registers.len();
            let mut products: HashMap<usize, usize> = HashMap::new();
            for step in &order {
                match step {
                    Step::Product(id) => {
                        products.insert(*id, place);
                        place += mma::PLACES;
                    }
                    Step::Shuffle(k) => {
                        shuffles[*k].rank = place;
                        place += 1;
                    }
                }
            }
            let mut out: Vec<Accum> = Vec::new();
            let mut ends: Vec<(Sym, Sym)> = names.iter().rev().cloned().collect();
            let names = ends.clone();
            for (j, (last, (ab, c))) in reg_ends.iter().zip(taken).enumerate() {
                let (name, init, id) = &registers[j];
                let next: Vec<Sym> = last
                    .iter()
                    .map(|x| {
                        names.iter().fold(x.clone(), |x, (from, to)| {
                            x.replace(&|part| (part == from).then(|| to.clone()))
                        })
                    })
                    .collect();
                let s = sig.numbered(*id);
                for (e, x) in next.iter().enumerate() {
                    if !matches!(x, Sym::F(F::Kept, _)) {
                        ends.push((x.clone(), s.acc(e, &next_at)));
                    }
                }
                let at_head = (0..4).all(|e| c[e] == s.acc(e, &at));
                let acc = mma::Acc {
                    reg: name.clone(),
                    binder: b,
                    lo: lo.clone(),
                    end: end.clone(),
                    init: init.clone(),
                    next: Some(next),
                    also: found.clone(),
                    taken: (!at_head).then_some(c),
                    linked: !ab.iter().all(|w| probe.of_one_iteration(w)),
                    rank: (locals.len() + j, products[id]),
                };
                out.push(Accum { id: *id, ab, acc });
            }
            let system = mma::Carried {
                binder: b,
                lo: lo.clone(),
                end,
                locals: carried_locals,
                shuffles,
                accs: ids,
                mentions: found,
                names,
            };
            return Some((out, system, ends, complete));
        }
        None
    }

    /// Is a multiply-accumulate among the statements of `body` itself, where every thread
    /// that runs the iteration executes it?
    fn products_of_all(&self, body: &Block) -> bool {
        body.stmts.iter().any(|stmt| {
            let found = match stmt {
                Stmt::Expr(Expr::Assign(a), _) => Some(&*a.right),
                Stmt::Local(l) => l.init.as_ref().map(|i| &*i.expr),
                _ => None,
            };
            matches!(found, Some(Expr::Call(c)) if call_name(&c.func).as_deref() == Some(mma::CALL))
        })
    }

    /// Can the word of a multiply-accumulate be stated of every lane (`mma::expressible`; in
    /// the loop of variable `var`, for every iteration)? A cell as it is when the block
    /// starts is then one of a buffer argument: a shared array holds nothing known there.
    fn word(&self, w: &Sym, var: Option<usize>) -> bool {
        mma::expressible_in(w, var)
            && !w.mentions(&|x| matches!(x, Sym::At(b, ..) if !self.kernel.params.iter().any(|p| p.kind == ParamKind::Buf && p.name == b.as_str())))
    }

    /// Walk for values: the word `w` of a multiply-accumulate, with every cell in it that
    /// the thread loaded in a block phase after the first followed back to the store of the
    /// block phase before that the cell has its value from, if that is found. The cell is
    /// then what the thread of that store stored, which a lane can state of another lane
    /// where it cannot state what the other lane found in memory. A cell whose store is not
    /// found stays as it is, and the word is then not one that is stated. `origins`: the
    /// cells followed back.
    fn through_stores(&self, w: &Sym, origins: &RefCell<Vec<mma::Origin>>) -> Sym {
        w.replace(&|x| match x {
            Sym::At(buf, i, bp) => self.origin(buf, i, bp, origins),
            _ => None,
        })
    }

    /// The store that cell `i` of `buf` has its value from when the block enters block phase
    /// `bp`, and what it stored. It is a store of the block phase before, or an asynchronous
    /// copy that a wait of that phase ended, and the only one of them whose index names a
    /// thread for the cell:
    ///
    ///  - a store outside every loop at an index `e + thread_idx()` or `m * thread_idx() + e`;
    ///  - a store in loops at an index `m * thread_idx() + a * v + e` (`sym::thread_and_iterations_of`);
    ///  - a copy at such an index, of which the cell may be any of its cells: of a copy of
    ///    16 bytes the four lanes of a group of a warp load one each
    ///    (`sym::thread_iterations_and_cell_of`). The copy carries a cell of a buffer nobody
    ///    stores to, or zero where it does not take its source.
    ///
    /// In a loop with barriers `bp` moves with the variable of the loop (RFC 0015, stage 2):
    /// the store is then one of the same iteration, in the block phase before the load's
    /// whatever the iteration is. Or the tile is fetched one iteration ahead: the store is a
    /// copy of the iteration before, which a wait of the load's iteration ends, and in the
    /// first iteration a copy from before the loop. The two are followed where they are
    /// alike: the same thread and the same cell of its copy, and what the copy of an
    /// iteration carries is, for the iteration before the first, what the copy before the
    /// loop carries. The cell is then one value whatever the iteration is, with the
    /// iteration before as that of the store (`mma::Origin::vars`) and the copy before the
    /// loop beside it (`mma::Origin::first`); a lemma about it has the two as cases. A
    /// store to the buffer that may be in that phase otherwise, from another iteration or
    /// from outside the loop, and the cell is not followed.
    ///
    /// The walk meets the load before the copy that the same iteration issues after it,
    /// and has the wait that ends a copy only at its end: where a copy crosses iterations
    /// the walk for values is made twice, the second time with every access and copy of
    /// the first (`known`).
    ///
    /// Nothing here is taken on trust: the body shows that the thread named executes the
    /// store and is the only one that may store to the cell (`mma`).
    fn origin(
        &self,
        buf: &str,
        i: &Sym,
        bp: &Sym,
        origins: &RefCell<Vec<mma::Origin>>,
    ) -> Option<Sym> {
        // the phase of the load: a constant after the first, or `c * v + d` for the variable
        // `v` of a loop with barriers around the load
        let round: Option<(usize, i128)> = match bp.as_int() {
            Some(p) if p >= 1 => None,
            Some(_) => return None,
            None => match bp.vars().as_slice() {
                [b] if self.active.contains(b) => match sym::var_coeff(bp, *b) {
                    Some(c) if c > 0 => Some((*b, c)),
                    _ => return None,
                },
                _ => return None,
            },
        };
        let before = simp(sub(bp.clone(), int(1)));
        if round.is_some() {
            // (the phase is not the first in any iteration)
            let mut least = before.clone();
            for b in &self.active {
                if let Some(lo) = self.lower_bound(*b) {
                    least = least.subst(*b, &add(lo, Sym::Var(*b)));
                }
            }
            if !sym::nonneg(&least, &|_| Some(int(0))) {
                return None;
            }
        }
        // (a copy to the buffer that is in flight here: what its cell holds is not followed)
        if self.flights.iter().any(|f| f.dst == buf) {
            return None;
        }
        // The stores to the buffer that are the thread's in the block phase before the
        // load's: `there`. Where a tile is fetched one iteration ahead they are of the
        // iteration before the load's (`ahead`), and in the first iteration of before the
        // loop (`first`). A copy is the thread's store in the block phase of the wait that
        // ends it, as the iteration that issued it counts that phase (`Site::lands`).
        let mut there: Vec<&Site> = Vec::new();
        let (mut ahead, mut first): (Vec<&Site>, Vec<&Site>) = (Vec::new(), Vec::new());
        // (with the accesses that the body has after this load, where they are known, and
        // every copy with the wait that ends it: this walk has that only at its end,
        // `finish_copies`, and until then a copy as ended in the phase that issues it)
        let walked = self.proto.sites.len();
        let known = self.known.as_ref().filter(|k| {
            let same =
                |a: &Site, b: &Site| (a.mode, &a.buf, &a.index) == (b.mode, &b.buf, &b.index);
            self.value_mode
                && k.sites.len() >= walked
                && self.proto.sites.iter().zip(&k.sites).all(|(a, b)| same(a, b))
        });
        let copies = || {
            let later = known.iter().flat_map(|k| k.copied.iter().filter(|c| c.sites[0] >= walked));
            self.copied.iter().chain(later)
        };
        let stores = match known {
            Some(k) => k.sites.iter(),
            None => self.proto.sites.iter(),
        };
        // Where is a store that moves with the loop of the load, by its phase `at`? In the
        // phase before the load's in the load's iteration, in the one before, in none, or
        // (`None`) in another: not followed.
        #[derive(PartialEq, Clone, Copy)]
        enum Round {
            Same,
            Before,
            Never,
        }
        let place = |at: &Sym, b: usize, c: i128| -> Option<Round> {
            // (a store whose phase does not move as the load's does: it may be in the phase
            // before the load's in some iteration)
            if at.vars() != [b] || sym::var_coeff(at, b) != Some(c) {
                return None;
            }
            match sym::const_diff(at, &before)? {
                0 => Some(Round::Same),
                k if k == c => Some(Round::Before),
                k if k % c == 0 => None,
                _ => Some(Round::Never),
            }
        };
        for s in stores.filter(|s| s.mode == Mode::Write && s.buf == buf) {
            let at = s.until.as_ref().unwrap_or(&s.bp);
            let found = match round {
                None => {
                    // (a store in a phase that is not a constant: not followed)
                    s.bp.as_int()?;
                    (Some(at.as_int()?) == before.as_int()).then_some(&mut there)
                }
                Some((b, c)) if s.binders.contains(&b) => {
                    // (a wait that is one or another, in the next iteration or after the
                    // loop: the phase as the iteration of the copy counts it)
                    let at = match &s.lands {
                        Some(lands) if sym::var_coeff(at, b) != Some(c) => lands,
                        _ => at,
                    };
                    if s.bp.vars() != [b] {
                        return None;
                    }
                    let found = match at {
                        // The wait of the next iteration, or the one after the loop, and
                        // the two are not the same phase of an iteration: the copy of the
                        // iteration before the load's is ended by the load's own, since
                        // there is one.
                        Sym::Ite(when, next, after) => {
                            let (next, after) = (place(next, b, c)?, place(after, b, c)?);
                            let lo = self.lower_bound(b)?;
                            let hi = self.binder_at(b)?.hi.clone()?;
                            let facts = [
                                sym::cmp(CmpOp::Lt, lo, Sym::Var(b)),
                                sym::cmp(CmpOp::Lt, Sym::Var(b), hi),
                            ];
                            let when = simp(when.subst(b, &sub(Sym::Var(b), int(1))));
                            let ended = sym::decided_by(&when, &facts) == Some(true);
                            match (next, after) {
                                (x, y) if x == y => x,
                                (Round::Before, Round::Never) if ended => Round::Before,
                                _ => return None,
                            }
                        }
                        at => place(at, b, c)?,
                    };
                    match found {
                        Round::Same => Some(&mut there),
                        Round::Before => Some(&mut ahead),
                        Round::Never => None,
                    }
                }
                // A store outside the loop, in a phase that does not move: it is in the
                // phase before the load's in one iteration at most, and followed where
                // that is the first.
                Some((b, c)) => {
                    s.bp.as_int()?;
                    let at = s.lands.as_ref().unwrap_or(at).as_int()?;
                    let k = at - simp(before.subst(b, &int(0))).as_int()?;
                    let lo = self.lower_bound(b)?.as_int()?;
                    match (k.rem_euclid(c) == 0, k.div_euclid(c)) {
                        (false, _) => None,
                        (true, r) if r < lo => None,
                        (true, r) if r == lo => Some(&mut first),
                        _ => return None,
                    }
                }
            };
            if let Some(list) = found {
                if s.maybe.is_some() {
                    return None;
                }
                list.push(s);
            }
        }
        // (one iteration ahead: every iteration has the copy of the one before, and the
        // first that of before the loop; anything else is not followed)
        if !there.is_empty() && !(ahead.is_empty() && first.is_empty()) {
            return None;
        }
        if ahead.is_empty() != first.is_empty() {
            return None;
        }
        // the loops around a store whose iteration the cell names: not the loop with
        // barriers, whose iteration is the load's
        let flat_of = |s: &Site| -> Vec<usize> {
            s.binders.iter().copied().filter(|v| round.is_none_or(|(b, _)| *v != b)).collect()
        };
        // is the iteration one of its loop, as far as constant bounds say?
        let inside = |binders: &[usize], iterations: &[i128]| {
            binders.iter().zip(iterations).all(|(b, r)| {
                let Some(b) = self.binder_at(*b) else { return false };
                b.lo.as_ref().and_then(|lo| lo.as_int()).is_none_or(|lo| lo <= *r)
                    && b.hi.as_ref().and_then(|hi| hi.as_int()).is_none_or(|hi| *r < hi)
            })
        };
        // The stores of `list` that name a thread for the cell, each with what it stored.
        // `back`: they are of the iteration before the load's, and everything of the store
        // is taken there. `None`: one of them is not followed.
        let named_of = |list: &[&Site], back: bool| -> Option<Vec<(mma::Origin, Sym)>> {
            // (a value of the store's iteration, for the iteration of the load)
            let shifted = |x: &Sym| match (back, round) {
                (true, Some((b, _))) => simp(x.subst(b, &sub(Sym::Var(b), int(1)))),
                _ => x.clone(),
            };
            // what the store has for a thread and an iteration (the iterations are
            // constants: the thread is put in after them)
            let there_at = |s: &Site, x: &Sym, thread: &Sym, iterations: &[i128]| {
                let flat = flat_of(s);
                let x = shifted(x).replace(&|y| match y {
                    Sym::Var(v) => flat.iter().position(|b| b == v).map(|k| int(iterations[k])),
                    _ => None,
                });
                values::at_thread(&x, thread)
            };
            let mut named: Vec<(mma::Origin, Sym)> = Vec::new();
            for s in list {
                let index = shifted(s.index.as_ref()?);
                let index = &index;
                let flat = flat_of(s);
                let mut tile = None;
                let (sites, thread, vars, which, value, copy) = match copies()
                    .find(|c| c.sites.contains(&s.id))
                {
                    // (a copy is looked at once, at its first cell)
                    Some(c) if c.sites[0] != s.id => continue,
                    Some(c) => {
                        let cells = c.sites.len() as i128;
                        let Some((thread, vars, which)) =
                            sym::thread_iterations_and_cell_of(index, &flat, cells, i)
                        else {
                            continue;
                        };
                        // Not followed: a cell that moves with a loop of the load, staged
                        // by a copy in a loop, where the body is not cut between the two
                        // (`Cut`). The body then verifies with too little to spare: a trial
                        // took 27 to 46 units of the solver under five seeds and more than
                        // 100 under a sixth (RFC 0014). Cut, it takes 5 to 11.
                        let apart = self.cut_at.iter().any(|at| c.top < *at && *at <= self.top);
                        if !vars.is_empty() && !i.vars().is_empty() && !apart {
                            return None;
                        }
                        let from = add(there_at(s, &c.src_ix, &thread, &vars), which.clone());
                        let loaded = Sym::Load(c.src.clone(), Box::new(from));
                        let value = match &c.take {
                            Some(take) => ite(there_at(s, take, &thread, &vars), loaded, int(0)),
                            None => loaded,
                        };
                        tile = self.tile_of(s, c, index, &shifted(&c.src_ix), &flat);
                        (c.sites.clone(), thread, vars, which, value, true)
                    }
                    // (a copy whose value is not followed)
                    None if s.until.is_some() => return None,
                    None => {
                        let (thread, vars) = if flat.is_empty() {
                            match sym::thread_of(index, i) {
                                Some(thread) => (thread, Vec::new()),
                                None => continue,
                            }
                        } else {
                            match sym::thread_and_iterations_of(index, &flat, i) {
                                Some(found) => found,
                                None => continue,
                            }
                        };
                        let stored =
                            self.value_log.iter().find(|(site, _)| *site == s.id)?.1.as_ref()?;
                        let value = there_at(s, &stored.sym, &thread, &vars);
                        (vec![s.id], thread, vars, int(0), value, false)
                    }
                };
                if !inside(&flat, &vars) {
                    continue;
                }
                // (as the word will be printed: the body states the same text)
                let (thread, value) = (simp(thread), simp(value));
                // the iteration of every loop around the store: for the loop with barriers
                // the load's own, or the one before it
                let vars: Vec<Sym> = s
                    .binders
                    .iter()
                    .map(|v| match flat.iter().position(|b| b == v) {
                        Some(k) => int(vars[k]),
                        None => shifted(&Sym::Var(*v)),
                    })
                    .collect();
                named.push((
                    mma::Origin {
                        buf: buf.to_string(),
                        index: i.clone(),
                        bp: before.clone(),
                        sites,
                        which,
                        thread,
                        vars,
                        value: copy.then(|| value.clone()),
                        tile,
                        round: round.map(|(b, _)| b).filter(|b| s.binders.contains(b)),
                        first: None,
                    },
                    value,
                ));
            }
            Some(named)
        };
        let named = match (ahead.is_empty(), round) {
            (true, _) => named_of(&there, false)?,
            // Fetched one iteration ahead: the copy of the iteration before, and in the
            // first iteration the copy of before the loop. Followed where the two are
            // alike: the same thread and the same cell of its copy, and the value of the
            // one is that of the other in the iteration before the first.
            (false, Some((b, _))) => {
                let (a, f) = (named_of(&ahead, true)?, named_of(&first, false)?);
                let ([(a, value)], [(f, first_value)]) = (a.as_slice(), f.as_slice()) else {
                    return None;
                };
                let lo = self.lower_bound(b)?;
                let at_first = |x: &Sym| simp(x.subst(b, &lo));
                if a.value.is_none() || f.value.is_none() {
                    return None;
                }
                // (a condition of the copy that the bounds of the loop decide for every
                // iteration of the load: a copy that takes its source while there is a
                // tile after this one took the source of every tile that is loaded)
                let hi = self.binder_at(b)?.hi.clone()?;
                let mut facts: Vec<Sym> = self.facts.to_vec();
                facts.push(sym::cmp(CmpOp::Le, lo.clone(), Sym::Var(b)));
                facts.push(sym::cmp(CmpOp::Lt, Sym::Var(b), hi));
                let decided =
                    |x: &Sym| simp(x.replace(&|y| sym::decided_by(y, &facts).map(Sym::Bool)));
                let (value, first_value) = (&decided(value), &decided(first_value));
                if a.thread != f.thread || a.which != f.which || at_first(value) != *first_value {
                    return None;
                }
                let tile = match (&a.tile, &f.tile) {
                    (Some(x), Some(y))
                        if (&x.first, x.cells, &x.src) == (&y.first, y.cells, &y.src)
                            && at_first(&x.src_first) == y.src_first =>
                    {
                        Some(x.clone())
                    }
                    _ => None,
                };
                let first = Some(mma::First { sites: f.sites.clone(), vars: f.vars.clone() });
                let value_of = Some(value.clone());
                vec![(mma::Origin { tile, first, value: value_of, ..a.clone() }, value.clone())]
            }
            (false, None) => return None,
        };
        let [(origin, value)] = named.as_slice() else { return None };
        if !origins.borrow().contains(origin) {
            origins.borrow_mut().push(origin.clone());
        }
        // (what that thread stored may be a cell that it loaded)
        Some(self.through_stores(value, origins))
    }

    /// Do the copies that the threads of the block issue at a statement lie side by side,
    /// and their sources too (`mma::Tile`)? `s` is the write site of the first cell of the
    /// copy, `index` its cell and `src_ix` the cell it takes (both in the iteration that
    /// the load asks about), `flat` the loops without barriers around it. The kernel then
    /// has one lemma about any cell of the tile, and a load from the tile uses it: what the
    /// load has to show for it is that its cell is one of the tile, which is a comparison,
    /// where the lemma of a load of its own (`mma_K_from_J`, `staged_J`) names the thread
    /// of the copy and the cell among its four.
    ///
    /// Not a tile: a copy under a condition or in a loop without barriers, one that leaves
    /// cells between the copies of two threads, one with a source size (zeros where it
    /// does not take its source), and one whose source is not laid out as its destination
    /// is. A load from what such copies stage keeps the lemma of its own.
    fn tile_of(
        &self,
        s: &Site,
        c: &Copied,
        index: &Sym,
        src_ix: &Sym,
        flat: &[usize],
    ) -> Option<mma::Tile> {
        if !flat.is_empty() || !s.guards.is_empty() || s.maybe.is_some() || c.take.is_some() {
            return None;
        }
        // (the variable of a loop with barriers is a parameter of the lemma, with its bounds)
        let bounded =
            |b: &usize| self.binder_at(*b).is_some_and(|b| b.lo.is_some() && b.hi.is_some());
        if !s.binders.iter().all(bounded) {
            return None;
        }
        let cells = c.sites.len() as i128;
        Some(mma::Tile {
            first: sym::rows_from(index, cells)?,
            cells,
            src: c.src.clone(),
            src_first: sym::rows_from(src_ix, cells)?,
        })
    }

    /// `mma_bf16(c, a, b)`: an event of the warp schedule, and the thread's fragment of the
    /// result.
    ///
    /// In the walk for values, of an instruction whose ten words can be stated of every lane
    /// (`mma::Mma::words`), the result is, element by element, `mma_K_d` at the lane's row
    /// and column; of any other it is four floats the inference does not know. In the last
    /// walk the call comes with what the model asks of a lane when the kernel says what
    /// the lanes supply (`mma_inv`): that its own ten words are that, and afterwards the
    /// lemma that the device computed `mma_K_d` from the words of the warp.
    ///
    /// An instruction in a loop is one of these if it is an accumulator that `accumulators`
    /// found at the head of the loop: its words are then stated for every iteration. So are
    /// those of an instruction of such a loop that accumulates into no register, where they
    /// are values of the iteration alone (`mma::InLoop`).
    fn mma(&mut self, e: &mut Expr, span: Span) -> Reg {
        let unknown = Reg { float: true, elems: vec![None; 4] };
        let Expr::Call(c) = e else { return unknown };
        if c.args.len() != 3 {
            for a in c.args.iter_mut() {
                self.expr(a);
            }
            self.err(
                span,
                "`mma_bf16(c, a, b)` takes three registers: the lane's fragment of C (`[f32; 4]`), of A (`[u32; 4]`) and of B (`[u32; 2]`)",
            );
            return unknown;
        }
        // the operands, in the order of evaluation
        let mut operands: Vec<Option<Reg>> = Vec::new();
        for a in c.args.iter_mut() {
            let reg = self.register(a);
            if reg.is_none() {
                self.expr(a);
            }
            operands.push(reg);
        }
        // the ten words: registers 0 to 3 of A, 4 and 5 of B, the bits of the four of C
        let mut each: Vec<Option<Sym>> = Vec::new();
        for (which, float, len) in [(1usize, false, 4usize), (2, false, 2), (0, true, 4)] {
            let reg = operands[which].as_ref().filter(|r| r.float == float && r.elems.len() == len);
            for k in 0..len {
                each.push(
                    reg.and_then(|r| r.elems[k].as_ref())
                        .map(|v| if float { bits(v.sym.clone()) } else { v.sym.clone() }),
                );
            }
        }
        // (a word loaded from a cell that another thread stored in the block phase before)
        let origins: RefCell<Vec<mma::Origin>> = RefCell::new(Vec::new());
        if self.value_mode {
            for w in each.iter_mut().flatten() {
                *w = self.through_stores(w, &origins);
            }
        }
        let origins = origins.into_inner();
        let ab: Option<Vec<Sym>> = each[..6].iter().cloned().collect();
        let c_floats: Option<Vec<Sym>> = operands[0]
            .as_ref()
            .filter(|r| r.float)
            .and_then(|r| r.elems.iter().map(|v| v.as_ref().map(|v| v.sym.clone())).collect());
        let words: Option<Vec<Sym>> = each.into_iter().collect();
        let id = self.proto.mmas.len();
        let pos = self.c.wpc.clone();
        let guards = self.path.clone();
        // Is it one whose words the kernel states of every lane? Outside every loop, and
        // where the warp is at one place of its schedule under conditions it agrees on.
        let stated = self.value_mode
            && self.capture
            && self.active.is_empty()
            && self.in_while == 0
            && self.maybe.is_empty()
            && pos.vars().is_empty()
            && guards.iter().all(|g| named(g) && uniform(g, Level::Warp) && g.vars().is_empty());
        // Or an instruction of a loop, at one place of every iteration under the conditions
        // of the head of the loop, whose words can be stated for every iteration.
        let in_iteration = match (&self.looping, &words) {
            (Some((lp, path)), Some(ws))
                if self.value_mode
                    && self.capture
                    && self.active == [lp.binder]
                    && self.in_while == 0
                    && self.maybe.is_empty()
                    && guards == *path
                    && pos.vars() == [lp.binder]
                    && sym::var_coeff(&pos, lp.binder).is_some_and(|c| c > 0)
                    && ws.iter().all(|w| self.word(w, Some(lp.binder))) =>
            {
                Some(lp.clone())
            }
            _ => None,
        };
        // While the locals that the loop carries are looked for: one of the instructions that
        // accumulate into a register that it may carry, whatever its words are made of.
        let sought = self.carrying.as_ref().is_some_and(|c| c.sought.contains(&id));
        // One that accumulates into no register: its words are values of the iteration alone.
        let in_loop = in_iteration.clone().filter(|_| {
            !sought
                && !self.accs.iter().any(|a| a.id == id)
                && words.iter().flatten().all(|w| self.of_one_iteration(w))
        });
        // Or an accumulator of the loop it is in: found at the head of the loop, from where
        // the register holds `mma_K_acc`. Here it has to be the instruction that was meant.
        let (words, acc) = match self.accs.iter().find(|a| a.id == id).cloned() {
            // (of a register that the loop carries: what the instruction takes is stated as
            // the walk in `carried` found it, without the names that the last values of the
            // locals have by now, and the body proves that the thread supplies that)
            Some(a) if a.acc.next.is_some() => {
                let sig = mma::Sig::looped(self.kernel, id, &a.ab, &a.acc);
                (words.map(|_| sig.acc_words(&a.ab, &a.acc)), Some(a.acc))
            }
            Some(a) => {
                let sig = mma::Sig::looped(self.kernel, id, &a.ab, &a.acc);
                if words.as_ref() == Some(&sig.acc_words(&a.ab, &a.acc)) && guards == self.path {
                    (words, Some(a.acc))
                } else {
                    self.err(
                        span,
                        "internal error: this multiply-accumulate is not the accumulator of its loop that the kernel inference took it for",
                    );
                    (None, None)
                }
            }
            None if in_loop.is_some() => (words, None),
            None if sought => (words.filter(|_| in_iteration.is_some()), None),
            None => (words.filter(|ws| stated && ws.iter().all(|w| self.word(w, None))), None),
        };
        self.event(Ev::Mma, span);
        let result = match (&words, &acc) {
            (Some(ws), Some(acc)) => {
                let sig = mma::Sig::looped(self.kernel, id, &ws[..6], acc);
                let at = Sym::Var(acc.binder);
                let elems = (0..4)
                    .map(|k| Some(Val { sym: sig.fragment(k, &at, acc), ty: Ty::F32 }))
                    .collect();
                Reg { float: true, elems }
            }
            // (what `carried` asks about: the lane's fragment, by the name that it will have)
            (Some(_), None) if sought => {
                if let Some(c) = self.carrying.as_mut() {
                    c.order.push(Step::Product(id));
                }
                let at = self.carrying.as_ref().map(|c| (c.sig.numbered(id), Sym::Var(c.binder)));
                let elems = (0..4)
                    .map(|k| at.as_ref().map(|(s, v)| Val { sym: s.frag(k, v), ty: Ty::F32 }))
                    .collect();
                Reg { float: true, elems }
            }
            // (in a loop: the result of the iteration)
            (Some(ws), None) if in_loop.is_some() => {
                let sig = mma::Sig::in_loop(self.kernel, id, ws);
                let at = in_loop.as_ref().map(|lp| Sym::Var(lp.binder));
                let elems = (0..4)
                    .map(|k| Some(Val { sym: sig.result_at(k, at.as_ref()), ty: Ty::F32 }))
                    .collect();
                Reg { float: true, elems }
            }
            (Some(ws), None) => {
                let sig = mma::Sig::of(self.kernel, id, ws);
                let elems = (0..4).map(|k| Some(Val { sym: sig.result(k), ty: Ty::F32 })).collect();
                Reg { float: true, elems }
            }
            _ => unknown,
        };
        let origins = if words.is_some() { origins } else { Vec::new() };
        self.proto.mmas.push(Mma {
            id,
            span,
            pos,
            guards,
            words,
            acc,
            in_loop,
            ab,
            c: c_floats,
            origins,
        });

        let th = Ident::new(TH, span);
        let Expr::Call(c) = e else { return result };
        let args: Vec<Expr> = c.args.iter().cloned().collect();
        // what the kernel says of the lanes, from the walk for values
        let (said, looped, origins, any, planned_pos) = match &self.plan {
            Some(plan) => (
                plan.mmas.get(id).and_then(|m| m.words.clone()),
                plan.mmas.get(id).and_then(|m| m.acc.clone()),
                plan.mmas.get(id).map(|m| m.origins.clone()).unwrap_or_default(),
                plan.mmas.iter().any(|m| m.words.is_some()),
                plan.mmas.get(id).map(|m| m.pos.clone()),
            ),
            None => (None, None, Vec::new(), false, None),
        };
        if !any {
            *e = parse_quote_spanned! {span=> #th.mma_bf16(#(#args),*) };
            return result;
        }
        let n = self.fresh;
        self.fresh += 1;
        let name = |what: &str| Ident::new(&format!("mma_{}__{}", what, n), span);
        let (mc, ma, mb, md, l, t, p, s) = (
            name("c"),
            name("a"),
            name("b"),
            name("d"),
            name("l"),
            name("t"),
            name("p"),
            name("s"),
        );
        let (c_arg, a_arg, b_arg) = (&args[0], &args[1], &args[2]);
        // (in a loop: the lemma is about one iteration, and is given where the warp is)
        let of_iteration: Option<usize> = self
            .plan
            .as_ref()
            .and_then(|plan| plan.mmas.get(id))
            .and_then(|m| m.looped().map(|(binder, _, _)| binder));
        let (iteration, place) = match of_iteration {
            Some(binder) => {
                let v = self.proto.binders[binder].exec.clone();
                (
                    quote::quote_spanned! {span=> (#v as int), #p, },
                    quote::quote_spanned! {span=> let ghost #p = #th@.wpc; },
                )
            }
            None => (proc_macro2::TokenStream::new(), proc_macro2::TokenStream::new()),
        };
        // A cell that a word was loaded from holds what the thread of the store of the block
        // phase before stored: that phase is over (`left_phase`), the thread executes the
        // store, and it is the only one that may store to the cell (the kernel's race proof).
        let (mut left, mut stored) =
            (proc_macro2::TokenStream::new(), proc_macro2::TokenStream::new());
        if !origins.is_empty() {
            self.staged_seen += 1;
        }
        for (j, o) in origins.iter().enumerate() {
            // (said where the cell was loaded: `staged_back`)
            if self.at_load.contains(&(id, j)) {
                continue;
            }
            let b = Ident::new(&o.buf, span);
            let cell = parse_expr(&self.body_text(&o.index), span, &mut self.errors);
            let thread = parse_expr(&self.body_text(&o.thread), span, &mut self.errors);
            let bp = parse_expr(&self.body_text(&o.bp), span, &mut self.errors);
            let first = self.site_at(o.sites[0]);
            let copy = first.is_some_and(|s| s.until.is_some());
            let msg = format!(
                "the kernel inference takes what the thread loaded from `{}` for this multiply-accumulate to be what a thread of the block stored there in the block phase before (the {} at line {}); that there is such a thread and that it executes that {} could not be shown",
                o.buf,
                if copy { "copy" } else { "store" },
                first.map_or(0, |s| s.span.start().line),
                if copy { "copy" } else { "store" },
            );
            left.extend(quote::quote_spanned! {span=>
                #th.left_phase(Ghost((#bp) as nat), Ghost(self.#b.id()), Ghost(#cell));
            });
            // A cell that an iteration of a loop with barriers staged by copies: no other
            // lane of the warp stores to it in another warp phase of the load's block
            // phase, which is what the load needs to return what the phase before left
            // (`undisturbed` of the model). A copy is declared in every warp phase, so the
            // kernel's race proof has it, and the solver is not left to find it from the
            // footprints of all the copies (as at a load of stage 1 of RFC 0015).
            let copies_only = self
                .proto
                .sites
                .iter()
                .filter(|x| x.mode == Mode::Write && x.buf == o.buf)
                .all(|x| x.until.is_some());
            // (in a lemma of the buffer: four such proofs in the query of the instruction
            // took the stretch of `KM26` with the product from 2.7 to 10.7 units of the
            // solver, depending on the seed)
            if o.bp.as_int().is_none() && copies_only {
                self.proto.undisturbed.insert(o.buf.clone());
                let lemma = Ident::new(&format!("undisturbed__{}", o.buf), span);
                stored.extend(quote::quote_spanned! {span=>
                    self.#lemma(#s, #cell);
                });
            }
            // Where the copies of a tile left the cell: the kernel's lemma about any cell
            // of the tile (`tile_S`).
            if o.tile.is_some() {
                let tile = Ident::new(&mma::tile_name(o), span);
                // (in a loop with barriers: the lemma is about one iteration)
                let vars: Vec<Ident> =
                    o.round.iter().map(|b| self.proto.binders[*b].exec.clone()).collect();
                stored.extend(quote::quote_spanned! {span=>
                    self.#tile(#l, #cell #(, (#vars as int))*);
                });
                continue;
            }
            // Where a copy left the cell: the kernel's lemma for this word (`mma_K_from_J`).
            if o.value.is_some() {
                let from = Ident::new(&format!("mma_{}_from_{}", id, j), span);
                // (in a loop: the lemma is about one iteration)
                let at = match of_iteration {
                    Some(binder) => {
                        let v = self.proto.binders[binder].exec.clone();
                        quote::quote_spanned! {span=> , (#v as int) }
                    }
                    None => proc_macro2::TokenStream::new(),
                };
                stored.extend(quote::quote_spanned! {span=>
                    self.#from(#l, #t #at);
                });
                continue;
            }
            let texts: Vec<String> = o.vars.iter().map(|r| self.body_text(r)).collect();
            let vars: Vec<Expr> =
                texts.iter().map(|x| parse_expr(x, span, &mut self.errors)).collect();
            let site = o.sites[0];
            let (wr, wr_at, held) = (
                Ident::new(&format!("wr_{}", site), span),
                Ident::new(&format!("wr_{}_at", site), span),
                Ident::new(&format!("held_{}", site), span),
            );
            // the iteration of a store in a loop, by name: the footprint asks for one
            let iteration = if vars.is_empty() {
                proc_macro2::TokenStream::new()
            } else {
                quote::quote_spanned! {span=>
                    #[verifier::custom_err(#msg)]
                    assert(0 <= #thread && self.#wr_at(#l, (#thread) as nat #(, #vars)*));
                }
            };
            stored.extend(quote::quote_spanned! {span=>
                #iteration
                #[verifier::custom_err(#msg)]
                assert(0 <= #thread && self.#wr(#l, 0, (#bp) as nat, 0, (#thread) as nat, self.#b.id(), #cell));
                self.#held(#l, (#thread) as nat, (#bp) as nat, #cell #(, #vars)*);
            });
        }
        // What the thread supplies is made of what the loop carries: the lemmas that say what
        // the instruction takes. (What the locals hold and what the shuffles of the iteration
        // are given is said where the iteration or its stretch begins: `carried_calls`.)
        if let (Some(acc), Some(ws), Some(system)) = (&looped, &said, self.carrying_here()) {
            let mut open: Vec<&str> = Vec::new();
            if acc.linked {
                open.push("ab_is");
            }
            if acc.taken.is_some() {
                open.push("held_is");
            }
            if !open.is_empty() {
                let now = format!("({} as int)", self.proto.binders[system.binder].exec);
                let sig = mma::Sig::looped(self.kernel, id, &ws[..6], acc);
                let prefix = self.prefix_text(&sig, &l.to_string());
                for what in open {
                    let call = format!("Self::{}({prefix}{now}, {t})", sig.item(what));
                    let call = parse_expr(&call, span, &mut self.errors);
                    stored.extend(quote::quote_spanned! {span=> #call; });
                }
            }
        }
        let (hints, kept) = match &said {
            Some(ws) => {
                let lemma = Ident::new(&format!("mma_{}_kept", id), span);
                // what the lane received: the device's function of what the 32 lanes supplied
                let calls: Vec<proc_macro2::TokenStream> = (0..4usize)
                    .map(|k| {
                        let k = proc_macro2::Literal::usize_unsuffixed(k);
                        quote::quote_spanned! {span=>
                            self.#lemma(#l, #iteration #t / 32, mma_row(#t % 32, #k), mma_col(#t % 32, #k));
                        }
                    })
                    .collect();
                // The hypothesis of the lemma, from what the model gives a lane after the
                // instruction. The model states it at `warp()` and `wpc` of the thread's state,
                // the lemma at `tid / 32` and at the position as the kernel's footprint has it:
                // the step is written out here, one instance of the model's fact for each lane
                // and register, so that no solver has to find it.
                let at: Expr = match (of_iteration, planned_pos.as_ref().and_then(|x| x.as_int())) {
                    (Some(_), _) => parse_quote_spanned! {span=> #p },
                    (None, Some(k)) => {
                        let k = proc_macro2::Literal::i128_unsuffixed(k);
                        parse_quote_spanned! {span=> #k }
                    }
                    (None, None) => {
                        let text =
                            planned_pos.as_ref().map(|x| self.body_text(x)).unwrap_or_default();
                        parse_expr(&format!("(({}) as nat)", text), span, &mut self.errors)
                    }
                };
                let supplied = quote::quote_spanned! {span=>
                    assert forall|lane__: nat, slot__: nat| lane__ < 32 && slot__ < 10 implies
                        self.mma_inv(#l, #t / 32, #at, lane__, slot__, #[trigger] #l.run.mma_operand(#t / 32, #at, lane__, slot__)) by {
                        assert(#s.wpc == #at);
                        assert(#s.warp() == #t / 32);
                        assert(#s.mma_ok(lane__, slot__, #s.launch.run.mma_operand(#s.warp(), #s.wpc, lane__, slot__)));
                    }
                };
                // (an accumulator: the register of the next iteration is that fragment)
                let carried: Vec<proc_macro2::TokenStream> = match &looped {
                    // (a register that the loop carries: the lane's fragment by its name)
                    Some(acc) if acc.next.is_some() => {
                        let sig = mma::Sig::looped(self.kernel, id, &ws[..6], acc);
                        let prefix = self.prefix_text(&sig, &l.to_string());
                        let v = self.proto.binders[acc.binder].exec.clone();
                        let msg = "the kernel inference takes what this multiply-accumulate returns to be the lane's fragment of what the kernel says the device computes; that could not be shown";
                        (0..4usize)
                            .map(|k| {
                                let of = |what: &str| {
                                    format!(
                                        "Self::{}({prefix}({v} as int), {t}, {k})",
                                        sig.item(what)
                                    )
                                };
                                let call = parse_expr(&of("frag_d"), span, &mut self.errors);
                                let frag = parse_expr(&of("frag"), span, &mut self.errors);
                                let k = proc_macro2::Literal::usize_unsuffixed(k);
                                quote::quote_spanned! {span=>
                                    #call;
                                    #[verifier::custom_err(#msg)]
                                    assert(#md@[#k] == #frag);
                                }
                            })
                            .collect()
                    }
                    Some(acc) => {
                        let lemma = Ident::new(&format!("mma_{}_carried", id), span);
                        let v = self.proto.binders[acc.binder].exec.clone();
                        (0..4usize)
                            .map(|k| {
                                let k = proc_macro2::Literal::usize_unsuffixed(k);
                                quote::quote_spanned! {span=>
                                    self.#lemma(#l, (#v as int), #t, #k);
                                }
                            })
                            .collect()
                    }
                    None => Vec::new(),
                };
                (
                    self.product_hints(ws, span),
                    quote::quote_spanned! {span=> proof { #supplied #(#calls)* #(#carried)* } },
                )
            }
            None => (proc_macro2::TokenStream::new(), proc_macro2::TokenStream::new()),
        };
        *e = parse_quote_spanned! {span=> ({
            let #mc = #c_arg;
            let #ma = #a_arg;
            let #mb = #b_arg;
            let ghost #l = #th@.launch;
            let ghost #t = #th@.tid;
            #place
            #left
            let ghost #s = #th@;
            proof {
                assert(#t == (#t / 32) * 32 + #t % 32);
                #stored
                #hints
                assert forall|s__: nat| s__ < 10 implies #th@.mma_ok(#th@.lane(), s__, #[trigger] mma_word(#mc, #ma, #mb, s__)) by {}
            }
            let #md = #th.mma_bf16(#mc, #ma, #mb);
            #kept
            #md
        })};
        result
    }

    // ---- floats (RFC 0011) -----------------------------------------------------------

    /// Is `e`, as the author wrote it, a float? Asked of an expression before it is lowered:
    /// the walk keeps no type for a value that it does not know. `inner`: the names that the
    /// blocks inside the expression have bound so far, each with whether it is a float.
    fn float_in(&self, e: &Expr, inner: &mut Vec<(String, bool)>) -> bool {
        match e {
            Expr::Lit(l) => matches!(l.lit, Lit::Float(_)),
            Expr::Paren(p) => self.float_in(&p.expr, inner),
            Expr::Group(g) => self.float_in(&g.expr, inner),
            Expr::Path(_) => match local_name(e) {
                Some(name) => match inner.iter().rev().find(|(n, _)| *n == name) {
                    Some((_, float)) => *float,
                    None => matches!(self.lookup(&name), Some(Slot::Float(_))),
                },
                None => false,
            },
            Expr::Index(ix) => match self.reg_of(&ix.expr) {
                Some((_, reg)) => reg.float,
                None => self.buffer_of(&ix.expr).is_some_and(|b| self.kernel.is_float_buf(&b)),
            },
            Expr::Unary(u) => matches!(u.op, UnOp::Neg(_)) && self.float_in(&u.expr, inner),
            Expr::Binary(b) => {
                matches!(
                    b.op,
                    BinOp::Add(_) | BinOp::Sub(_) | BinOp::Mul(_) | BinOp::Div(_) | BinOp::Rem(_)
                ) && (self.float_in(&b.left, inner) || self.float_in(&b.right, inner))
            }
            Expr::Cast(c) => float_type(&c.ty),
            Expr::MethodCall(m) => {
                matches!(m.method.to_string().as_str(), "max" | "exp2" | "log2" | "sqrt")
                    && self.float_in(&m.receiver, inner)
            }
            Expr::Call(c) => match call_name(&c.func) {
                Some(name) if self.lookup(&name).is_none() => {
                    name == "uint_as_float"
                        || name == "bf16_to_f"
                        || FOp::from_exec(&name).is_some()
                        // a shuffle gives what a lane sent
                        || (matches!(name.as_str(), "shfl" | "shfl_xor")
                            && c.args.first().is_some_and(|v| self.float_in(v, inner)))
                }
                _ => false,
            },
            Expr::If(i) => {
                self.float_block(&i.then_branch, inner)
                    || i.else_branch.as_ref().is_some_and(|(_, els)| self.float_in(els, inner))
            }
            Expr::Block(b) => self.float_block(&b.block, inner),
            _ => false,
        }
    }

    /// The same of the value of a block: of its last expression, with the locals of the
    /// block in scope.
    fn float_block(&self, b: &Block, inner: &mut Vec<(String, bool)>) -> bool {
        let depth = inner.len();
        let mut result = false;
        let n = b.stmts.len();
        for (i, stmt) in b.stmts.iter().enumerate() {
            match stmt {
                Stmt::Local(l) => {
                    let (name, declared) = match &l.pat {
                        Pat::Ident(p) => (Some(p.ident.to_string()), None),
                        Pat::Type(pt) => match &*pt.pat {
                            Pat::Ident(p) => (Some(p.ident.to_string()), Some(&*pt.ty)),
                            _ => (None, None),
                        },
                        _ => (None, None),
                    };
                    if let Some(name) = name {
                        let float = match declared {
                            Some(ty) => float_type(ty),
                            None => {
                                l.init.as_ref().is_some_and(|init| self.float_in(&init.expr, inner))
                            }
                        };
                        inner.push((name, float));
                    }
                }
                Stmt::Expr(e, None) if i + 1 == n => result = self.float_in(e, inner),
                _ => {}
            }
        }
        inner.truncate(depth);
        result
    }

    fn is_float(&self, e: &Expr) -> bool {
        self.float_in(e, &mut Vec::new())
    }

    /// A float literal, as Verus reads it in a specification: `2.0f32`, `-1.5f32`.
    fn float_literal(
        &mut self,
        f: &verus_syn::LitFloat,
        negative: bool,
        span: Span,
    ) -> Option<Val> {
        if f.suffix() == "f64" {
            self.unsupported(
                span,
                Missing::FloatOperation,
                "an `f64` literal (the model has the operations on `f32`)",
            );
            return None;
        }
        let mut digits = f.base10_digits().to_string();
        if digits.ends_with('.') {
            digits.push('0');
        }
        let text = format!("{}{}f32", if negative { "-" } else { "" }, digits);
        Some(Val { sym: Sym::F(F::Lit(text), Vec::new()), ty: Ty::F32 })
    }

    /// The device's `a < b` on two floats, a condition, if both are known.
    fn float_lt(a: Option<Val>, b: Option<Val>) -> Option<Val> {
        let a = a.filter(|v| v.ty == Ty::F32)?;
        let b = b.filter(|v| v.ty == Ty::F32)?;
        Some(Val { sym: flt(a.sym, b.sym), ty: Ty::Bool })
    }

    /// The float value of an operation of the model on these operands, if all are known.
    fn float_op(op: FOp, operands: Vec<Option<Val>>) -> Option<Val> {
        let mut syms = Vec::new();
        for v in operands {
            let v = v.filter(|v| v.ty == Ty::F32)?;
            syms.push(v.sym);
        }
        Some(Val { sym: Sym::F(F::Op(op), syms), ty: Ty::F32 })
    }

    /// The forms of an expression that are about floats: a literal, an operation of Rust on
    /// floats. `e` is lowered in place (an operation becomes the model's function of its
    /// name, which evaluates the operands in the same order) and the result is its value, if
    /// the inference knows it. `None`: `e` is not one of these forms. An operation that the
    /// model has no name for is refused.
    fn float(&mut self, e: &mut Expr, span: Span) -> Option<Option<Val>> {
        match e {
            Expr::Lit(l) => {
                let Lit::Float(f) = &l.lit else { return None };
                Some(self.float_literal(f, false, span))
            }
            Expr::Unary(u) if matches!(u.op, UnOp::Neg(_)) => {
                let mut operand: &Expr = &u.expr;
                while let Expr::Paren(p) = operand {
                    operand = &p.expr;
                }
                if let Expr::Lit(l) = operand {
                    if let Lit::Float(f) = &l.lit {
                        return Some(self.float_literal(f, true, span));
                    }
                }
                if !self.is_float(&u.expr) {
                    return None;
                }
                self.expr(&mut u.expr);
                self.unsupported(
                    span,
                    Missing::FloatOperation,
                    "the negation of a float value (a literal may be negative: `-1.0`)",
                );
                Some(None)
            }
            Expr::Cast(c) => {
                if !float_type(&c.ty) && !self.is_float(&c.expr) {
                    return None;
                }
                self.expr(&mut c.expr);
                self.unsupported(
                    span,
                    Missing::FloatOperation,
                    "a cast to or from a float (`uint_as_float(u)` and `float_as_uint(x)` are the same bits as the other type)",
                );
                Some(None)
            }
            Expr::MethodCall(m) => {
                if !self.is_float(&m.receiver) {
                    return None;
                }
                let method = m.method.to_string();
                let op = match method.as_str() {
                    "max" => Some(FOp::Max),
                    "exp2" => Some(FOp::Exp2),
                    "log2" => Some(FOp::Log2),
                    "sqrt" => Some(FOp::Sqrt),
                    _ => None,
                };
                let mut operands = vec![self.expr(&mut m.receiver)];
                for a in m.args.iter_mut() {
                    operands.push(self.expr(a));
                }
                let Some(op) = op else {
                    self.unsupported(
                        span,
                        Missing::FloatOperation,
                        &format!(
                            "the method `{}` of a float (the model names `max`, `exp2`, `log2` and `sqrt`)",
                            method
                        ),
                    );
                    return Some(None);
                };
                if operands.len() != op.arity() {
                    self.err(
                        span,
                        format!(
                            "`{}` of a float takes {}",
                            method,
                            if op.arity() == 1 { "no argument" } else { "one argument" }
                        ),
                    );
                    return Some(None);
                }
                let f = Ident::new(op.exec(), span);
                let (receiver, rest) = (&m.receiver, m.args.iter());
                *e = parse_quote_spanned! {span=> #f(#receiver #(, #rest)*) };
                Some(Self::float_op(op, operands))
            }
            Expr::Binary(b) => {
                if !(self.is_float(&b.left) || self.is_float(&b.right)) {
                    return None;
                }
                // a compound assignment to an element of a register of floats, as to a local
                if let (true, Expr::Index(ix)) = (is_assign_op(&b.op), &*b.left) {
                    if let Some((name, reg)) = self.reg_of(&ix.expr).filter(|(_, r)| r.float) {
                        let op = match &b.op {
                            BinOp::AddAssign(_) => Some(FOp::Add),
                            BinOp::SubAssign(_) => Some(FOp::Sub),
                            BinOp::MulAssign(_) => Some(FOp::Mul),
                            BinOp::DivAssign(_) => Some(FOp::Div),
                            _ => None,
                        };
                        let k = reg.index(&ix.index);
                        let refused = self.assigning_operand(&b.right);
                        let right = self.expr(&mut b.right);
                        if refused {
                            self.set_reg(&name, None);
                            return Some(None);
                        }
                        let (Some(op), Some(k)) = (op, k) else {
                            self.set_reg(&name, None);
                            self.unsupported(
                                span,
                                Missing::FloatOperation,
                                "this compound assignment to an element of a register of floats (the model names `+`, `-`, `*` and `/`, and the element is one at a literal index; otherwise write `r[i] = r[i] + v`)",
                            );
                            return Some(None);
                        };
                        let new = Self::float_op(op, vec![reg.elems[k].clone(), right]);
                        self.set_reg_elem(&name, Some(k), new);
                        let f = Ident::new(op.exec(), span);
                        let (left, right) = (&b.left, &b.right);
                        *e = parse_quote_spanned! {span=> #left = #f(#left, #right) };
                        return Some(None);
                    }
                }
                // (a compound assignment to a cell is refused where every such store is)
                if is_assign_op(&b.op) && local_name(&b.left).is_none() {
                    return None;
                }
                enum Form {
                    Op(FOp),
                    Lt,
                    Gt,
                    Assign(FOp),
                    Unnamed(&'static str),
                }
                let form = match &b.op {
                    BinOp::Add(_) => Form::Op(FOp::Add),
                    BinOp::Sub(_) => Form::Op(FOp::Sub),
                    BinOp::Mul(_) => Form::Op(FOp::Mul),
                    BinOp::Div(_) => Form::Op(FOp::Div),
                    BinOp::Lt(_) => Form::Lt,
                    BinOp::Gt(_) => Form::Gt,
                    BinOp::AddAssign(_) => Form::Assign(FOp::Add),
                    BinOp::SubAssign(_) => Form::Assign(FOp::Sub),
                    BinOp::MulAssign(_) => Form::Assign(FOp::Mul),
                    BinOp::DivAssign(_) => Form::Assign(FOp::Div),
                    BinOp::Le(_) | BinOp::Ge(_) | BinOp::Eq(_) | BinOp::Ne(_) => Form::Unnamed(
                        "`<=`, `>=`, `==` and `!=` on floats (the model has `<`; `float_as_uint(a) == float_as_uint(b)` compares the bits)",
                    ),
                    _ => Form::Unnamed("this operator on floats"),
                };
                match form {
                    Form::Unnamed(what) => {
                        self.expr(&mut b.left);
                        self.expr(&mut b.right);
                        self.unsupported(span, Missing::FloatOperation, what);
                        Some(None)
                    }
                    Form::Op(op) => {
                        let operands = vec![self.expr(&mut b.left), self.expr(&mut b.right)];
                        let f = Ident::new(op.exec(), span);
                        let (left, right) = (&b.left, &b.right);
                        *e = parse_quote_spanned! {span=> #f(#left, #right) };
                        Some(Self::float_op(op, operands))
                    }
                    // A comparison of floats is the device's, by its name in the model.
                    Form::Lt => {
                        let l = self.expr(&mut b.left);
                        let r = self.expr(&mut b.right);
                        let (left, right) = (&b.left, &b.right);
                        *e = parse_quote_spanned! {span=> f_lt(#left, #right) };
                        Some(Self::float_lt(l, r))
                    }
                    // `a > b` is `b < a`, with `a` evaluated first as written
                    Form::Gt => {
                        let l = self.expr(&mut b.left);
                        let r = self.expr(&mut b.right);
                        let n = self.fresh;
                        self.fresh += 1;
                        let (x, y) = (
                            Ident::new(&format!("gt_left__{}", n), span),
                            Ident::new(&format!("gt_right__{}", n), span),
                        );
                        let (left, right) = (&b.left, &b.right);
                        *e = parse_quote_spanned! {span=> ({
                            let #x = #left;
                            let #y = #right;
                            f_lt(#y, #x)
                        })};
                        Some(Self::float_lt(r, l))
                    }
                    Form::Assign(op) => {
                        let name = local_name(&b.left)?;
                        if self.assigning_operand(&b.right) {
                            self.expr(&mut b.right);
                            self.assign(&name, None, span);
                            return Some(None);
                        }
                        let old = match self.lookup(&name) {
                            Some(Slot::Float(v)) => v.clone(),
                            _ => None,
                        };
                        let new = Self::float_op(op, vec![old, self.expr(&mut b.right)]);
                        self.assign(&name, new, span);
                        let f = Ident::new(op.exec(), span);
                        let (left, right) = (&b.left, &b.right);
                        *e = parse_quote_spanned! {span=> #left = #f(#left, #right) };
                        Some(None)
                    }
                }
            }
            _ => None,
        }
    }

    fn binary(&mut self, b: &mut ExprBinary, span: Span) -> Option<Val> {
        match &b.op {
            BinOp::And(_) | BinOp::Or(_) => {
                let is_and = matches!(b.op, BinOp::And(_));
                let l = self.expr(&mut b.left).filter(|v| v.ty == Ty::Bool);
                if Levels::of_expr(&b.right).any() {
                    self.unsupported(
                        b.right.span(),
                        Missing::ConditionalEvent,
                        "a barrier or warp collective on the right of `&&` or `||`; use `if`",
                    );
                }
                // the right operand runs only when the left one allows it
                let guard = l.as_ref().map(|v| &v.sym).filter(|c| named(c));
                match guard {
                    Some(c) => self.path.push(if is_and { c.clone() } else { not(c.clone()) }),
                    None => self.maybe.push(Maybe::Condition),
                }
                self.cond_depth += 1;
                let r = self.expr(&mut b.right).filter(|v| v.ty == Ty::Bool);
                self.cond_depth -= 1;
                match guard {
                    Some(_) => {
                        self.path.pop();
                    }
                    None => {
                        self.maybe.pop();
                    }
                }
                let (l, r) = (l?, r?);
                let s = if is_and {
                    Sym::And(Box::new(l.sym), Box::new(r.sym))
                } else {
                    Sym::Or(Box::new(l.sym), Box::new(r.sym))
                };
                Some(Val { sym: simp(s), ty: Ty::Bool })
            }
            BinOp::Add(_) | BinOp::Sub(_) | BinOp::Mul(_) | BinOp::Div(_) | BinOp::Rem(_) => {
                let l = self.expr(&mut b.left);
                let r = self.expr(&mut b.right);
                let (l, r) = (l?, r?);
                let ty = Ty::unify(l.ty, r.ty)?;
                if !ty.is_int() {
                    return None;
                }
                let s = match &b.op {
                    BinOp::Add(_) => add(l.sym, r.sym),
                    BinOp::Sub(_) => sub(l.sym, r.sym),
                    BinOp::Mul(_) => mul(l.sym, r.sym),
                    BinOp::Div(_) => {
                        if l.sym == Sym::Tid && r.sym == Sym::Int(32) {
                            Sym::Warp
                        } else {
                            simp(Sym::Div(Box::new(l.sym), Box::new(r.sym)))
                        }
                    }
                    _ => simp(Sym::Mod(Box::new(l.sym), Box::new(r.sym))),
                };
                Some(Val { sym: s, ty })
            }
            BinOp::Lt(_)
            | BinOp::Le(_)
            | BinOp::Gt(_)
            | BinOp::Ge(_)
            | BinOp::Eq(_)
            | BinOp::Ne(_) => {
                let l = self.expr(&mut b.left);
                let r = self.expr(&mut b.right);
                let (l, r) = (l?, r?);
                if Ty::unify(l.ty, r.ty)? == Ty::F32 {
                    return None;
                }
                let op = match &b.op {
                    BinOp::Lt(_) => CmpOp::Lt,
                    BinOp::Le(_) => CmpOp::Le,
                    BinOp::Gt(_) => CmpOp::Gt,
                    BinOp::Ge(_) => CmpOp::Ge,
                    BinOp::Eq(_) => CmpOp::Eq,
                    _ => CmpOp::Ne,
                };
                if l.ty == Ty::Bool && !matches!(op, CmpOp::Eq | CmpOp::Ne) {
                    return None;
                }
                let s = if l.ty == Ty::Bool {
                    // booleans: keep the comparison as it is written
                    Sym::Cmp(op, Box::new(l.sym), Box::new(r.sym))
                } else {
                    cmp(op, l.sym, r.sym)
                };
                Some(Val { sym: s, ty: Ty::Bool })
            }
            op if is_assign_op(op) => {
                if let Expr::Index(ix) = &*b.left {
                    if self.buffer_of(&ix.expr).is_some() {
                        self.unsupported(
                            span,
                            Missing::CompoundStore,
                            "a compound assignment to a buffer cell; write `b[i] = b[i] + v`",
                        );
                        return None;
                    }
                }
                // an element of a register: what it holds then is not followed
                if let Expr::Index(ix) = &mut *b.left {
                    if let Some((name, reg)) = self.reg_of(&ix.expr) {
                        let k = reg.index(&ix.index);
                        if k.is_none() {
                            self.expr(&mut ix.index);
                        }
                        self.expr(&mut b.right);
                        self.set_reg_elem(&name, k, None);
                        return None;
                    }
                }
                let Some(name) = local_name(&b.left) else {
                    self.expr(&mut b.left);
                    self.expr(&mut b.right);
                    return None;
                };
                if self.reg_of(&b.left).is_some() {
                    self.expr(&mut b.right);
                    self.set_reg(&name, None);
                    return None;
                }
                let refused = self.assigning_operand(&b.right);
                let old = match self.lookup(&name) {
                    Some(Slot::Val(v)) => v.clone(),
                    _ => None,
                };
                let r = self.expr(&mut b.right);
                let new = match (old.filter(|_| !refused), r, op) {
                    (Some(o), Some(r), BinOp::AddAssign(_)) => Ty::unify(o.ty, r.ty)
                        .filter(|t| t.is_int())
                        .map(|ty| Val { sym: add(o.sym, r.sym), ty }),
                    (Some(o), Some(r), BinOp::SubAssign(_)) => Ty::unify(o.ty, r.ty)
                        .filter(|t| t.is_int())
                        .map(|ty| Val { sym: sub(o.sym, r.sym), ty }),
                    (Some(o), Some(r), BinOp::MulAssign(_)) => Ty::unify(o.ty, r.ty)
                        .filter(|t| t.is_int())
                        .map(|ty| Val { sym: mul(o.sym, r.sym), ty }),
                    _ => None,
                };
                self.assign(&name, new, span);
                None
            }
            _ => {
                self.expr(&mut b.left);
                self.expr(&mut b.right);
                None
            }
        }
    }

    fn call(&mut self, e: &mut Expr, span: Span) -> Option<Val> {
        let Expr::Call(c) = e else { return None };
        let name = call_name(&c.func);
        // a local of the same name hides the built-in
        let builtin = name.as_deref().filter(|n| self.lookup(n).is_none());
        let th = Ident::new(TH, span);
        let arity = |n: usize, c: &verus_syn::ExprCall, errors: &mut Vec<Error>| {
            if c.args.len() != n {
                errors.push(Error::new(
                    c.span(),
                    format!("this takes {} argument{}", n, if n == 1 { "" } else { "s" }),
                ));
                false
            } else {
                true
            }
        };
        match builtin {
            Some(q @ ("thread_idx" | "block_idx" | "block_dim" | "grid_dim")) => {
                if !arity(0, c, &mut self.errors) {
                    return None;
                }
                let (method, s) = match q {
                    "thread_idx" => ("thread_idx", Sym::Tid),
                    "block_idx" => ("block_idx", Sym::Bidx),
                    "block_dim" => ("block_dim", Sym::Bdim),
                    _ => ("grid_dim", Sym::Gdim),
                };
                let method = Ident::new(method, span);
                *e = parse_quote_spanned! {span=> #th.#method()};
                Some(Val { sym: s, ty: Ty::U32 })
            }
            Some(q @ ("sync_threads" | "sync_warp" | "shfl" | "shfl_xor" | "reduce_sum")) => {
                let ev = event_of(q).expect("event");
                let n = match ev {
                    Ev::Sync | Ev::WarpSync => 0,
                    Ev::Reduce => 1,
                    Ev::Shfl | Ev::ShflXor => 2,
                    // (not one of the names of this arm: `Walker::mma`)
                    Ev::Mma => 3,
                };
                if !arity(n, c, &mut self.errors) {
                    return None;
                }
                // A shuffle moves 32 bits: of a float, its bits. A sum is of integers.
                let shuffle = matches!(ev, Ev::Shfl | Ev::ShflXor);
                let float = shuffle && self.is_float(&c.args[0]);
                if ev == Ev::Reduce && self.is_float(&c.args[0]) {
                    self.unsupported(
                        span,
                        Missing::FloatOperation,
                        "the sum of floats across lanes (`reduce_sum` of an `f32`: the model's sum is of integers and wraps)",
                    );
                    return None;
                }
                if shuffle && self.is_float(&c.args[1]) {
                    self.unsupported(
                        span,
                        Missing::FloatOperation,
                        "a float as the lane or the mask of a shuffle",
                    );
                    return None;
                }
                let operands: Vec<Option<Val>> = c.args.iter_mut().map(|a| self.expr(a)).collect();
                let phase = self.c.bp.clone();
                // (a shuffle is known by its number in the order of the walk)
                let number = self.shfl_seq;
                self.shfl_seq += shuffle as usize;
                let place = self.c.wpc.clone();
                self.event(ev, span);
                let method = Ident::new(q, span);
                // In a loop that carries locals a shuffle of a float by a constant mask
                // gives the thread what the lane that the mask names supplied (RFC 0015,
                // stage 3): the walk for values has it, and the last walk writes the proof.
                let given = if ev == Ev::ShflXor && float && self.value_mode {
                    self.shuffled(number, &operands, &place, span)
                } else {
                    None
                };
                let followed = if ev == Ev::ShflXor && float && !self.value_mode {
                    self.carrying_here().and_then(|c| {
                        c.shuffles.iter().find(|sh| sh.id == number).cloned().map(|sh| (c, sh))
                    })
                } else {
                    None
                };
                let call: Expr = if let Some((system, sh)) = &followed {
                    let (sent, rest) = (&c.args[0], c.args.iter().skip(1));
                    self.shuffle_proved(system, sh, sent, rest.cloned().collect(), span)
                } else if float {
                    let (sent, rest) = (&c.args[0], c.args.iter().skip(1));
                    parse_quote_spanned! {span=>
                        uint_as_float(#th.#method(float_as_uint(#sent) #(, #rest)*))
                    }
                } else {
                    let args = c.args.iter();
                    parse_quote_spanned! {span=> #th.#method(#(#args),*)}
                };
                // before a block barrier: the promise of the phase, and where the copies in
                // flight are declared
                let mut before = proc_macro2::TokenStream::new();
                let mut after = proc_macro2::TokenStream::new();
                if ev == Ev::Sync {
                    before.extend(self.flights_declared(span));
                    if self.plan.is_some() {
                        before.extend(self.keeps_promise(&phase, span));
                    }
                    // A family in flight across the barrier: the statement about it names
                    // the thread and the launch, which are what they were, and the solver
                    // does not look that up by itself for a term that only a trigger has.
                    // Said here, and the statement again of the thread after the barrier.
                    if self.flights.iter().any(|f| !f.over.is_empty()) {
                        let n = self.fresh;
                        self.fresh += 1;
                        let name = |what: &str| Ident::new(&format!("{}__{}", what, n), span);
                        let (launch, tid, fl) = (name("launch"), name("tid"), name("fl"));
                        before.extend(quote::quote_spanned! {span=>
                            let ghost #launch = #th@.launch;
                            let ghost #tid = #th@.tid;
                            let ghost #fl = #th.flights();
                        });
                        let fact = self.flights_fact(span);
                        let same = quote::quote_spanned! {span=>
                            ;
                            proof {
                                assert(#th@.launch == #launch);
                                assert(#th@.tid == #tid);
                                assert(#th.flights() == #fl);
                            }
                        };
                        // (the barrier of a stretch that does nothing to the copies: `round`)
                        if self.in_round > 0 {
                            self.barrier_alone = Some(parse_quote_spanned! {span=> {
                                #before
                                #call
                                #same
                            }});
                        }
                        after = quote::quote_spanned! {span=> #same #fact };
                    }
                }
                *e = if before.is_empty() {
                    call
                } else {
                    parse_quote_spanned! {span=> {
                        #before
                        #call
                        #after
                    }}
                };
                given
            }
            Some(mma::CALL) => {
                // (its result, a register, is of use where one is expected: `register`)
                self.mma(e, span);
                None
            }
            Some(
                q @ ("cp_async" | "cp_async_zfill" | "cp_async16" | "cp_async16_zfill"
                | "cp_async_commit" | "cp_async_wait"),
            ) => {
                let args: Vec<Expr> = c.args.iter().cloned().collect();
                let lowered = match q {
                    "cp_async_commit" => self.cp_commit(args, span),
                    "cp_async_wait" => self.cp_wait(args, span),
                    _ => self.cp_async(q, args, span),
                };
                if let Some(lowered) = lowered {
                    *e = lowered;
                }
                None
            }
            Some("shared_buf") => {
                self.err(span, "a shared array is declared at the top of the kernel body: `let NAME = shared_buf(LEN);`");
                None
            }
            // The two conversions of the model: the same bits as the other type.
            Some("uint_as_float") => {
                if !arity(1, c, &mut self.errors) {
                    return None;
                }
                let u = self.expr(&mut c.args[0]).filter(|u| u.ty.is_int())?;
                Some(Val { sym: of_bits(u.sym), ty: Ty::F32 })
            }
            Some("float_as_uint") => {
                if !arity(1, c, &mut self.errors) {
                    return None;
                }
                let x = self.expr(&mut c.args[0]).filter(|x| x.ty == Ty::F32)?;
                Some(Val { sym: bits(x.sym), ty: Ty::U32 })
            }
            // The two conversions between a float and its BF16 pattern (RFC 0012).
            Some("f_to_bf16") => {
                if !arity(1, c, &mut self.errors) {
                    return None;
                }
                let x = self.expr(&mut c.args[0]).filter(|x| x.ty == Ty::F32)?;
                Some(Val { sym: sym::bf16(x.sym), ty: Ty::U32 })
            }
            Some("bf16_to_f") => self.of_bf16(e, span),
            // The comparison of the model, written by its name.
            Some("f_lt") => {
                if !arity(2, c, &mut self.errors) {
                    return None;
                }
                let a = self.expr(&mut c.args[0]);
                let b = self.expr(&mut c.args[1]);
                Self::float_lt(a, b)
            }
            // An operation of the model, written by its name.
            Some(q) if FOp::from_exec(q).is_some() => {
                let op = FOp::from_exec(q)?;
                if !arity(op.arity(), c, &mut self.errors) {
                    return None;
                }
                let operands: Vec<Option<Val>> = c.args.iter_mut().map(|a| self.expr(a)).collect();
                Self::float_op(op, operands)
            }
            _ => {
                for a in c.args.iter_mut() {
                    self.expr(a);
                }
                None
            }
        }
    }

    /// Walk for values, in a loop that carries locals: what the shuffle numbered `id` gives
    /// the thread, if what a thread supplies can be stated of every lane. The shuffle is by
    /// a constant mask below 32, at one place of the iteration, under the conditions of the
    /// loop, and its operand is a float over the launch, the thread, the iteration and the
    /// functions of the loop. The lane that the mask names then supplied the same function
    /// of itself (`shfl_N`), and the thread's operand is known by that name from here on.
    fn shuffled(
        &mut self,
        id: usize,
        operands: &[Option<Val>],
        place: &Sym,
        span: Span,
    ) -> Option<Val> {
        let c = self.carrying.as_ref()?;
        let b = c.binder;
        let x = operands.first()?.as_ref().filter(|v| v.ty == Ty::F32)?;
        let mask = operands
            .get(1)?
            .as_ref()
            .and_then(|v| v.sym.as_int())
            .filter(|m| (0..32).contains(m))?;
        let here = c.complete
            && self.active == [b]
            && self.in_while == 0
            && self.maybe.is_empty()
            && self.path == c.path
            && place.vars() == [b]
            && sym::var_coeff(place, b).is_some_and(|k| k > 0)
            && self.word(&x.sym, Some(b));
        if !here {
            return None;
        }
        let at = Sym::Var(b);
        let operand = self.named(Some(x.clone()))?.sym;
        let (own, result) = (c.sig.supplied(id, &at), c.sig.shuffled(id, mask, &at));
        let c = self.carrying.as_mut()?;
        c.order.push(Step::Shuffle(c.shuffles.len()));
        c.shuffles.push(mma::Shuffle {
            id,
            span,
            pos: place.clone(),
            mask,
            operand: operand.clone(),
            rank: 0,
        });
        // (a value that is a function of the loop already keeps its name)
        if !matches!(operand, Sym::F(F::Kept, _)) {
            c.names.push((operand.clone(), own.clone()));
            let rename = |v: &mut Option<Val>| {
                if let Some(v) = v {
                    v.sym = v.sym.replace(&|part| (*part == operand).then(|| own.clone()));
                }
            };
            for scope in self.env.iter_mut() {
                for slot in scope.values_mut() {
                    match slot {
                        Slot::Float(v) => rename(v),
                        Slot::Reg(r) if r.float => r.elems.iter_mut().for_each(rename),
                        _ => {}
                    }
                }
            }
        }
        Some(Val { sym: result, ty: Ty::F32 })
    }

    /// Last walk: the shuffle `sh` of a loop that carries locals, with its proof. The thread
    /// shows that what it supplies is what the kernel says every lane supplies (the model's
    /// `operand_inv`, as a lane shows `mma_inv` of its words), and is given the same of the
    /// lane that the mask names: what it receives is the function of the shuffle at that
    /// lane.
    fn shuffle_proved(
        &mut self,
        system: &mma::Carried,
        sh: &mma::Shuffle,
        sent: &Expr,
        rest: Vec<Expr>,
        span: Span,
    ) -> Expr {
        let th = Ident::new(TH, span);
        let name = |what: &str| Ident::new(&format!("shf_{}__{}", what, sh.id), span);
        let (x, v, s, r) = (name("x"), name("v"), name("s"), name("r"));
        let sig = mma::Sig::carried(self.kernel, system);
        let var = self.proto.binders[system.binder].exec.clone();
        let own = self.body_text(&sig.supplied(sh.id, &Sym::Var(system.binder)));
        let own = parse_expr(&own, span, &mut self.errors);
        let place = parse_expr(&self.body_text(&sh.pos), span, &mut self.errors);
        let mask = proc_macro2::Literal::i128_unsuffixed(sh.mask);
        let other = format!(
            "Self::{}({}({} as int), {s}.warp() * 32 + xor_lane({s}.lane(), {}))",
            mma::shfl_name(sh.id),
            self.prefix_text(&sig, &format!("{}.launch", s)),
            var,
            sh.mask
        );
        let other = parse_expr(&other, span, &mut self.errors);
        let line = sh.span.start().line;
        let supplies = format!(
            "the kernel inference takes what the thread supplies to the shuffle at line {} to be `{}` of the iteration and the thread; that could not be shown",
            line,
            mma::shfl_name(sh.id)
        );
        let exists = format!(
            "the kernel inference takes the shuffle at line {} to give the thread what another lane of its warp supplied; that the lane which the mask names is a thread of the block could not be shown (the block is to be made of complete warps)",
            line
        );
        parse_quote_spanned! {span=>
            uint_as_float(({
                let #x: f32 = #sent;
                proof {
                    #[verifier::custom_err(#supplies)]
                    assert(#x == #own);
                }
                let #v = float_as_uint(#x);
                let ghost #s = #th@;
                proof {
                    assert(#s.wpc == #place);
                    #[verifier::custom_err(#supplies)]
                    assert(#s.operand_ok(#s.lane(), #v));
                    Self::xor_in_warp(#s.lane(), #mask);
                    #[verifier::custom_err(#exists)]
                    assert(32 * #s.warp() + xor_lane(#s.lane(), #mask) < #s.launch.bdim);
                }
                let #r = #th.shfl_xor(#v #(, #rest)*);
                proof {
                    assert(#s.operand_ok(xor_lane(#s.lane(), #mask), #r));
                    lemma_f32_of_its_bits(#other);
                }
                #r
            }))
        }
    }

    /// `bf16_to_f(h)`: the float that a BF16 pattern stands for (RFC 0012). Where `h`
    /// is one half of a word, the value is stated with the model's `half`, and Verus is
    /// shown what the halves are in the arithmetic that the inference works with.
    fn of_bf16(&mut self, e: &mut Expr, span: Span) -> Option<Val> {
        let Expr::Call(c) = e else { return None };
        if c.args.len() != 1 {
            self.errors.push(Error::new(c.span(), "this takes 1 argument".to_string()));
            return None;
        }
        let h = self.expr(&mut c.args[0]);
        // The pattern is often a half of a word. Whatever the walk knows of it, the body
        // has to show that it is below 2^16, and the kernel states it with `half`.
        let n = self.fresh;
        self.fresh += 1;
        let x = Ident::new(&format!("bf16__{}", n), span);
        let (func, arg) = (&c.func, &c.args[0]);
        let facts = halves_facts(span);
        *e = parse_quote_spanned! {span=> ({
            let #x: u32 = #arg;
            proof {
                #facts
            }
            #func(#x)
        })};
        let h = h.filter(|h| h.ty.is_int())?;
        Some(Val { sym: sym::of_bf16(h.sym), ty: Ty::F32 })
    }

    fn merge_env(a: Env, b: Env, cond: Option<&Sym>) -> Env {
        a.into_iter()
            .zip(b)
            .map(|(sa, sb)| {
                sa.into_iter()
                    .map(|(k, va)| {
                        let merged = match (va, sb.get(&k)) {
                            (x, Some(y)) if x == *y => x,
                            // (a literal assigned in one branch has no type of its own)
                            (Slot::Val(Some(x)), Some(Slot::Val(Some(y)))) => {
                                match (cond, Ty::unify(x.ty, y.ty)) {
                                    (Some(c), Some(ty)) => Slot::Val(Some(Val {
                                        sym: ite(c.clone(), x.sym, y.sym.clone()),
                                        ty,
                                    })),
                                    _ => Slot::Val(None),
                                }
                            }
                            (Slot::Val(_), _) => Slot::Val(None),
                            (Slot::Float(Some(x)), Some(Slot::Float(Some(y)))) => match cond {
                                Some(c) => Slot::Float(Some(Val {
                                    sym: ite(c.clone(), x.sym, y.sym.clone()),
                                    ty: Ty::F32,
                                })),
                                None => Slot::Float(None),
                            },
                            (Slot::Float(_), _) => Slot::Float(None),
                            (Slot::Reg(x), Some(Slot::Reg(y)))
                                if x.float == y.float && x.elems.len() == y.elems.len() =>
                            {
                                let elems =
                                    x.elems
                                        .into_iter()
                                        .zip(&y.elems)
                                        .map(|(a, b)| match (a, b, cond) {
                                            (Some(a), Some(b), _) if a == *b => Some(a),
                                            (Some(a), Some(b), Some(c)) => Ty::unify(a.ty, b.ty)
                                                .map(|ty| Val {
                                                    sym: ite(c.clone(), a.sym, b.sym.clone()),
                                                    ty,
                                                }),
                                            _ => None,
                                        })
                                        .collect();
                                Slot::Reg(Reg { float: x.float, elems })
                            }
                            (Slot::Reg(mut x), _) => {
                                x.forget();
                                Slot::Reg(x)
                            }
                            (other, _) => other,
                        };
                        (k, merged)
                    })
                    .collect()
            })
            .collect()
    }

    fn else_branch(&mut self, e: &mut Expr) -> Option<Val> {
        match e {
            Expr::Block(b) => self.block(&mut b.block),
            Expr::If(_) => self.if_expr(e),
            other => self.expr(other),
        }
    }

    /// A branch. Its value, if it has one the inference knows: `if c { a } else { b }`.
    fn if_expr(&mut self, e: &mut Expr) -> Option<Val> {
        let Expr::If(i) = e else { return None };
        if let Expr::Let(l) = &*i.cond {
            self.unsupported(l.span(), Missing::Match, "`if let`");
            return None;
        }
        let cond_span = i.cond.span();
        let cond = self.expr(&mut i.cond).filter(|v| v.ty == Ty::Bool).map(|v| v.sym);
        let mut levels = Levels::of_block(&i.then_branch);
        if let Some((_, els)) = &i.else_branch {
            let l = Levels::of_expr(els);
            levels.block |= l.block;
            levels.warp |= l.warp;
        }
        let base_env = self.env.clone();

        if !levels.any() {
            // what the accesses of the two branches are declared under; the condition may
            // also be a value only, and then it chooses between the values of the branches
            let guard = cond.as_ref().filter(|c| named(c));
            match guard {
                Some(c) => self.path.push(c.clone()),
                None => self.maybe.push(Maybe::Condition),
            }
            self.cond_depth += 1;
            let v_then = self.block(&mut i.then_branch);
            if guard.is_some() {
                self.path.pop();
            }
            let env_then = std::mem::replace(&mut self.env, base_env);
            if let Some(c) = guard {
                self.path.push(not(c.clone()));
            }
            let v_else = match &mut i.else_branch {
                Some((_, els)) => self.else_branch(els),
                None => None,
            };
            self.cond_depth -= 1;
            match guard {
                Some(_) => {
                    self.path.pop();
                }
                None => {
                    self.maybe.pop();
                }
            }
            let env_else = std::mem::take(&mut self.env);
            self.env = Self::merge_env(env_then, env_else, cond.as_ref());
            // the value of the whole: the one or the other
            return match (cond, v_then, v_else) {
                (Some(c), Some(a), Some(b)) => {
                    let ty = Ty::unify(a.ty, b.ty)?;
                    Some(Val { sym: ite(c, a.sym, b.sym), ty })
                }
                _ => None,
            };
        }

        // The branch encloses a barrier or a collective: its guard must be uniform.
        let level = levels.coarsest();
        let group = if level == Level::Block { "block" } else { "warp" };
        let Some(c) = cond.filter(named) else {
            self.err(
                cond_span,
                format!(
                    "this branch contains a barrier or a warp collective, so every thread of the {} must take it the same way; the value of its condition is not known to the kernel inference (it depends on memory or on a variable assigned in a loop)",
                    group
                ),
            );
            return None;
        };
        if !uniform(&c, level) {
            self.err(
                cond_span,
                format!(
                    "this branch contains a barrier or a warp collective, so every thread of the {} must take it the same way; its condition depends on the thread index",
                    group
                ),
            );
            return None;
        }
        if self.in_while > 0 {
            self.unsupported(
                cond_span,
                Missing::WhileBarrier,
                "a barrier or warp collective inside a `while` loop; use `for v in lo..hi`",
            );
            return None;
        }
        let th = Ident::new(TH, cond_span);
        let declare = Ident::new(
            if level == Level::Block { "uniform_block" } else { "uniform_warp" },
            cond_span,
        );
        let old = &i.cond;
        let hints = self.product_hints(std::slice::from_ref(&c), cond_span);
        let wrapped: Expr = if hints.is_empty() {
            parse_quote_spanned! {cond_span=> #th.#declare(#old)}
        } else {
            parse_quote_spanned! {cond_span=> #th.#declare({ proof { #hints } #old })}
        };
        *i.cond = wrapped;
        match level {
            Level::Block => self.c.bpc = add(self.c.bpc.clone(), int(1)),
            Level::Warp => self.c.wpc = add(self.c.wpc.clone(), int(1)),
        }
        let outer_block = std::mem::take(&mut self.block_sched);
        let outer_warp = std::mem::take(&mut self.warp_sched);
        let base_c = self.c.clone();

        self.cond_depth += 1;
        self.path.push(c.clone());
        self.block(&mut i.then_branch);
        self.path.pop();
        let then_block = std::mem::take(&mut self.block_sched);
        let then_warp = std::mem::take(&mut self.warp_sched);
        let env_then = std::mem::replace(&mut self.env, base_env);
        let c_then = std::mem::replace(&mut self.c, base_c);

        self.path.push(not(c.clone()));
        if let Some((_, els)) = &mut i.else_branch {
            self.else_branch(els);
        }
        self.path.pop();
        self.cond_depth -= 1;
        let else_block = std::mem::replace(&mut self.block_sched, outer_block);
        let else_warp = std::mem::replace(&mut self.warp_sched, outer_warp);
        let env_else = std::mem::take(&mut self.env);
        let c_else = self.c.clone();

        if levels.block {
            self.block_sched.push(Sched::If {
                cond: c.clone(),
                guarded: level == Level::Block,
                then: then_block,
                els: else_block,
            });
        }
        if levels.warp {
            self.warp_sched.push(Sched::If {
                cond: c.clone(),
                guarded: level == Level::Warp,
                then: then_warp,
                els: else_warp,
            });
        }
        let join = |a: Sym, b: Sym| if a == b { a } else { ite(c.clone(), a, b) };
        self.c = Counters {
            bp: join(c_then.bp, c_else.bp),
            bpc: join(c_then.bpc, c_else.bpc),
            wp: join(c_then.wp, c_else.wp),
            wpc: join(c_then.wpc, c_else.wpc),
        };
        self.env = Self::merge_env(env_then, env_else, Some(&c));
        None
    }

    /// What a loop that is verified from its invariants alone (`#[verifier::loop_isolation(true)]`)
    /// is told of where it stands, whatever it does: which launch and thread this is (the
    /// entry of the body), where the loops around it are, and the conditions on the way to
    /// it. `None`: one of them is not known to the inference.
    fn standing(&self) -> Option<Vec<String>> {
        if !self.maybe.is_empty() {
            return None;
        }
        // In an iteration that is verified in stretches the state at the entry of the body
        // has a name (`ENTRY`): a stretch is a function, and what its thread was when the
        // function was entered is the entry of the body in everything but the counters.
        let mut texts = if self.in_round > 0 {
            vec![
                format!("{}@.at_entry(*self)", ENTRY),
                format!(
                    "{e}@ == (State {{ bphase: {e}@.bphase, bpc: {e}@.bpc, wphase: {e}@.wphase, wpc: {e}@.wpc, ..old({th})@ }})",
                    e = ENTRY,
                    th = TH
                ),
            ]
        } else {
            vec![format!("old({})@.at_entry(*self)", TH)]
        };
        for &b in &self.active {
            let binder = &self.proto.binders[b];
            let (true, Some(l), Some(h)) = (binder.plain, &binder.lo, &binder.hi) else {
                return None;
            };
            if !plain_value(l) || !plain_value(h) {
                return None;
            }
            texts.push(format!(
                "{} <= ({v} as int) && ({v} as int) < {}",
                self.body_text(l),
                self.body_text(h),
                v = binder.exec
            ));
        }
        for g in &self.path {
            if !plain_value(g) {
                return None;
            }
            texts.push(self.body_text(g));
        }
        Some(texts)
    }

    /// The same of the names a piece of code mentions, as they are in `env`: what a name of
    /// the kernel's arguments is, and what a local holds. `None`: a local holds something
    /// the inference does not know, and `all` asks for every one.
    fn named_facts(&self, env: &Env, names: &BTreeSet<String>, all: bool) -> Option<Vec<String>> {
        let mut texts = Vec::new();
        for name in names {
            match env.iter().rev().find_map(|scope| scope.get(name)) {
                // (a name of the code itself, or of a function)
                None | Some(Slot::LoopVar(..)) => {}
                Some(Slot::Buf) if self.kernel.is_buffer(name) => {
                    texts.push(format!("{n} == self.{n}", n = name));
                }
                Some(Slot::Val(Some(v)) | Slot::Fixed(Some(v))) if plain_value(&v.sym) => {
                    let holds = self.body_text(&v.sym);
                    texts.push(match v.ty {
                        Ty::Bool => format!("{} == ({})", name, holds),
                        _ => format!("({} as int) == {}", name, holds),
                    });
                }
                Some(_) if all => return None,
                Some(_) => {}
            }
        }
        Some(texts)
    }

    /// What the locals `names` hold at a point of an iteration that is verified in stretches:
    /// what the walk knows of them there (`env`), and, in a kernel with values, of a local
    /// of which it knows nothing what the walk for values has for it at that point
    /// (`followed`): a value over the launch, the thread and the memory that the block
    /// phases found, as the values of the stores are.
    fn local_facts(
        &self,
        env: &Env,
        followed: Option<&Env>,
        names: &BTreeSet<String>,
    ) -> Vec<String> {
        let mut texts = Vec::new();
        for name in names {
            let one: BTreeSet<String> = [name.clone()].into_iter().collect();
            let known = self.named_facts(env, &one, false).unwrap_or_default();
            if !known.is_empty() {
                texts.extend(known);
                continue;
            }
            let slot = followed.and_then(|f| f.iter().rev().find_map(|scope| scope.get(name)));
            let v = match slot {
                Some(Slot::Val(Some(v))) => v,
                Some(Slot::Reg(reg)) => {
                    texts.extend(self.reg_facts(name, reg));
                    continue;
                }
                // (a float, in a loop that carries locals: RFC 0015, stage 3)
                Some(Slot::Float(Some(v))) if self.float_stated(v) => {
                    texts.push(format!("{} == {}", name, self.body_text(&v.sym)));
                    continue;
                }
                _ => continue,
            };
            if !self.stated(v) {
                continue;
            }
            texts.push(format!("({} as int) == {}", name, self.body_text(&v.sym)));
        }
        texts
    }

    /// Can a stretch say of a local that it holds `v`: an integer over the launch, the
    /// thread and the memory that the block phases found. (A value loaded from a buffer
    /// nobody stores to is then printed: its load shows that it is that.)
    fn stated(&self, v: &Val) -> bool {
        let stated = v.ty.is_int()
            && !v.sym.mentions(&|x| {
                matches!(
                    x,
                    Sym::F(..)
                        | Sym::Flt(..)
                        | Sym::Bits(..)
                        | Sym::Bf16(..)
                        | Sym::Pack16(..)
                        | Sym::BlockLoad(..)
                        | Sym::WarpLoad(..)
                )
            });
        if stated {
            v.sym.walk(&mut |x| {
                if x.is_load() {
                    self.printed.borrow_mut().insert(x.clone());
                }
            });
        }
        stated
    }

    /// What a register holds, element by element, as a stretch can say it (RFC 0015, stage
    /// 2): a word of integers as a local of integers (`stated`); of floats, the
    /// accumulator of a loop around the stretch, which holds `mma_K_acc` of the iteration
    /// before its instruction and of the next iteration after it (the body shows the
    /// second where the instruction is, by `mma_K_carried`).
    fn reg_facts(&self, name: &str, reg: &Reg) -> Vec<String> {
        let mut texts = Vec::new();
        for (e, elem) in reg.elems.iter().enumerate() {
            let Some(v) = elem else { continue };
            if !reg.float {
                if self.stated(v) {
                    texts.push(format!("({}@[{}] as int) == {}", name, e, self.body_text(&v.sym)));
                }
                continue;
            }
            // (the accumulators as the walk for values found them)
            let Some(plan) = &self.plan else { continue };
            // (in a loop that carries locals: the element as the walk for values has it)
            if self.float_stated(v) {
                texts.push(format!("{}@[{}] == {}", name, e, self.body_text(&v.sym)));
                continue;
            }
            for m in &plan.mmas {
                let (Some(acc), Some(ws)) = (&m.acc, &m.words) else { continue };
                if acc.reg != name || !self.active.contains(&acc.binder) {
                    continue;
                }
                let sig = mma::Sig::looped(self.kernel, m.id, &ws[..6], acc);
                let here = Sym::Var(acc.binder);
                let at = if v.sym == sig.acc(e, &here) {
                    here
                } else if v.sym == sig.result_at(e, Some(&here)) {
                    add(here, int(1))
                } else {
                    continue;
                };
                texts.push(format!("{}@[{}] == {}", name, e, self.body_text(&sig.acc(e, &at))));
            }
        }
        texts
    }

    /// A loop without barriers that issues copies, in an iteration that is verified in
    /// stretches (`round`): the loop is verified on its own, from its invariants alone, so
    /// that what the iteration has established about the copies in flight is not weighed
    /// again at every copy of the loop. This is what the loop is told of where it stands
    /// (`standing`), its own bounds, and what the locals its body names hold. `None`: one
    /// of them is not known to the inference, and the loop is verified with everything
    /// before it, as any other loop.
    fn isolation(
        &self,
        body: &Block,
        var: &Ident,
        lo: &Sym,
        hi: &Sym,
        assigned: &HashSet<String>,
    ) -> Option<Vec<String>> {
        if !assigned.is_empty() || !plain_value(lo) || !plain_value(hi) {
            return None;
        }
        let mut texts = self.standing()?;
        let (trips, _) = self.trips(lo, hi);
        texts.push(format!("({}__lo as int) == {}", var, self.body_text(lo)));
        texts.push(format!("({}__hi as int) == {}", var, self.body_text(&add(lo.clone(), trips))));
        let mut named = Mentioned::default();
        named.visit_block(body);
        if named.macros {
            return None;
        }
        texts.extend(self.named_facts(&self.env, &named.names, true)?);
        Some(texts)
    }

    /// Where the walk is, as a statement about the thread that one stretch of an iteration
    /// ends with and the next begins with (`round`): where the thread is, what it has in
    /// flight, and that it has stored nothing since the last barrier. `None`: it has.
    fn point(&mut self) -> Option<Point> {
        if !matches!(self.own, Own::Nothing) {
            return None;
        }
        let c = self.c.clone();
        let mut thread = vec![
            self.state_text(&c)
                .replace(&format!("..old({})@ }})", TH), &format!("..{}@ }})", ENTRY)),
        ];
        let mut quiet = thread.clone();
        let flights = self.flights.clone();
        let (domain, facts, exact) = self.flights_text(&flights, &self.exec_names());
        thread.push(Self::flights_invariant(&domain, exact));
        thread.extend(facts);
        let (domain, facts, exact) = self.flights_text_of(&flights, &self.exec_names(), false);
        quiet.push(Self::flights_invariant(&domain, exact));
        quiet.extend(facts);
        let stores = format!("{}.stores() == Map::<(nat, int), u32>::empty()", TH);
        thread.push(stores.clone());
        quiet.push(stores);
        Some(Point { thread, quiet, env: self.env.clone() })
    }

    /// The body of a loop with barriers that begins an iteration with the copies of a loop
    /// in flight (RFC 0014, a pipelined fetch). It is walked as any block. Then it is
    /// verified in stretches: from one barrier to the next, and a statement that issues
    /// copies on its own. Every statement about the copies in flight that an iteration
    /// makes on its way stays with the solver to the end of the iteration otherwise, each a
    /// choice among the copies wherever a cell is looked up: as one query, the body of a
    /// kernel with two fetches and four barriers in an iteration took 31 to 74 units of the
    /// solver under six seeds, against a limit of 30; in stretches 8 to 11, and no stretch
    /// more than 1.2.
    ///
    /// A stretch is a function of its own (`Stretch`), called where its statements were.
    /// It requires where the walk was when the stretch began (`point`) and what the locals
    /// it names hold, and ensures where the walk is at its end and what the locals it
    /// assigns hold; it takes the locals it names as arguments and returns those it assigns.
    /// A barrier is in such a function as it is in the body: every thread of the block
    /// calls the function (it is `block(convergent)` for the participation check, which
    /// rejects a barrier in a loop that is there for the proof only). Returns whether the
    /// body was cut so; it is not when something a stretch needs is not known here.
    fn round(&mut self, body: &mut Block, span: Span) -> bool {
        let original = body.stmts.clone();
        self.in_round += 1;
        let standing = self.standing();
        self.env.push(HashMap::new());
        self.depth += 1;
        let n = body.stmts.len();
        let mut points: Vec<Option<Point>> = vec![self.point()];
        // (walk for values) what the locals hold at each point; (last walk) how much the
        // body has shown there of the cells its loads read
        let mut envs: Vec<Env> = vec![self.env.clone()];
        let mut shown: Vec<usize> = vec![self.learned.len()];
        // a statement that is a barrier, without what it restates of the copies in flight
        let mut alone: Vec<Option<Expr>> = Vec::new();
        for (i, stmt) in body.stmts.iter_mut().enumerate() {
            self.barrier_alone = None;
            match &mut *stmt {
                Stmt::Expr(e, None) if i + 1 == n => {
                    self.expr(e);
                }
                other => self.stmt(other),
            }
            alone.push(self.barrier_alone.take().filter(|_| is_call(&original[i], "sync_threads")));
            // (in a stretch another statement follows: `block` on loops)
            if let Stmt::Expr(_, semi @ None) = stmt {
                *semi = Some(Default::default());
            }
            points.push(self.point());
            envs.push(self.env.clone());
            shown.push(self.learned.len());
        }
        self.depth -= 1;
        self.env.pop();
        self.in_round -= 1;
        let seq = self.round_seq;
        self.round_seq += 1;
        if self.value_mode {
            self.round_log.push(envs);
        }
        // A kernel with values: what a local holds where a stretch begins and ends is what
        // the walk for values has for it there (what the invariant of the author says of
        // it at the head of the iteration, and what the iteration has made of that).
        let followed: Option<Vec<Env>> = match (&self.plan, &self.round_values) {
            (Some(_), Some(all)) => match all.get(seq) {
                Some(envs) if envs.len() == n + 1 => Some(envs.clone()),
                _ => return false,
            },
            (Some(_), None) => return false,
            _ => None,
        };
        let (Some(standing), true, true) = (standing, points[0].is_some(), points[n].is_some())
        else {
            return false;
        };
        // A name of the kernel's arguments is in a stretch what it is in the body, unless
        // the body gives the name to something else somewhere.
        let mut rebound = Bound::default();
        rebound.visit_block(&self.kernel.body);
        let mut reassigned = Assigned::default();
        reassigned.visit_block(&self.kernel.body);
        let of_kernel = |name: &str| {
            self.kernel.params.iter().any(|p| p.name == name)
                || self.kernel.shared.iter().any(|x| x.name == name)
        };
        // (a store to a buffer counts as an assignment for `Assigned`: not that)
        let scalar = |name: &str| {
            self.kernel.params.iter().any(|p| p.name == name && p.kind != ParamKind::Buf)
        };
        if rebound.0.iter().any(|x| of_kernel(x)) || reassigned.0.iter().any(|x| scalar(x)) {
            return false;
        }
        // A local that the body declares is not cut off from a statement that names it.
        let mentions: Vec<Mentioned> = original
            .iter()
            .map(|s| {
                let mut m = Mentioned::default();
                m.visit_stmt(s);
                m
            })
            .collect();
        let together = |k: usize| {
            original[..k].iter().any(|s| {
                let Stmt::Local(local) = s else { return false };
                let mut bound = Bound::default();
                bound.visit_pat(&local.pat);
                mentions[k..]
                    .iter()
                    .any(|m| m.macros || bound.0.iter().any(|x| m.names.contains(x)))
            })
        };
        let ends_stretch = |s: &Stmt| match s {
            Stmt::Expr(e, _) => {
                is_call(s, "sync_threads") || {
                    let mut ops = CopyOps::default();
                    ops.visit_expr(e);
                    ops.issue && !ops.commit && !ops.wait && !Levels::of_expr(e).any()
                }
            }
            _ => false,
        };
        let mut cuts = vec![0];
        for k in 1..n {
            if points[k].is_some() && ends_stretch(&original[k - 1]) && !together(k) {
                cuts.push(k);
            }
        }
        cuts.push(n);
        // Every stretch first: the body is cut only if each of them can be a function.
        let loops: Vec<Binder> =
            self.active.iter().map(|b| self.proto.binders[*b].clone()).collect();
        let mut made: Vec<(Stretch, Stmt)> = Vec::new();
        let mut any_quiet = false;
        let th = Ident::new(TH, span);
        let entry = Ident::new(ENTRY, span);
        for w in cuts.windows(2) {
            let (a, b) = (w[0], w[1]);
            let (Some(before), Some(after)) = (&points[a], &points[b]) else { unreachable!() };
            let mut named = BTreeSet::new();
            let (mut assigned, mut bound) = (Assigned::default(), Bound::default());
            for (s, m) in original[a..b].iter().zip(&mentions[a..b]) {
                if m.macros {
                    return false;
                }
                named.extend(m.names.iter().cloned());
                assigned.visit_stmt(s);
                bound.visit_stmt(s);
            }
            // the arguments: the variables of the loops around it (what it requires
            // speaks of them) and the locals that it names
            let mut params: Vec<(String, String)> = Vec::new();
            for binder in loops.iter() {
                if binder.ty == Ty::Lit {
                    return false;
                }
                params.push((binder.exec.to_string(), binder.ty.name().to_string()));
            }
            for name in &named {
                if params.iter().any(|(x, _)| x == name) {
                    continue;
                }
                let ty = match before.env.iter().rev().find_map(|scope| scope.get(name)) {
                    // (a name of the stretch itself, or of a function)
                    None => continue,
                    Some(_) if of_kernel(name) => continue,
                    Some(Slot::LoopVar(..)) => return false,
                    Some(Slot::Val(_) | Slot::Float(_) | Slot::Reg(_)) => {
                        match self.types.get(name) {
                            Some(Some(ty)) => ty.clone(),
                            _ => return false,
                        }
                    }
                    Some(_) => return false,
                };
                params.push((name.clone(), ty));
            }
            // what it returns: the locals from before it that it assigns
            let results: Vec<(String, String)> =
                params.iter().filter(|(x, _)| assigned.0.contains(x)).cloned().collect();
            // (a local of the stretch with the name of one from before it: the value at the
            // end would be taken for the outer one's)
            if results.iter().any(|(x, _)| bound.0.contains(x)) {
                return false;
            }
            let passed: BTreeSet<String> = params.iter().map(|(x, _)| x.clone()).collect();
            // A stretch that issues no copy, commits none and waits for none: the copies
            // in flight at its end are those at its start, which is all it says of them at
            // its end, and it is not told what they carry. Said in full at both ends, with
            // what each copy carries and again after the barrier, the stretch with a
            // product of a kernel that fetches two tiles ahead took 6 to 26 units of the
            // solver under six seeds, of a limit of 30; so it takes 6 to 10. The function
            // that calls it has the full statement from before the call.
            // (where no copy in flight has a value that the kernel names, the statement
            // in full is what it was)
            let quiet = before.thread != before.quiet
                && before.thread[1..] == after.thread[1..]
                && original[a..b].iter().all(|s| {
                    let mut ops = CopyOps::default();
                    ops.visit_stmt(s);
                    !ops.any()
                });
            let mut requires: Vec<String> = standing.iter().map(|t| at_call(t)).collect();
            let entered = if quiet { &before.quiet } else { &before.thread };
            requires.extend(entered.iter().map(|t| at_call(t)));
            requires.extend(
                self.local_facts(&before.env, followed.as_ref().map(|f| &f[a]), &passed)
                    .iter()
                    .map(|t| at_call(t)),
            );
            let mut ensures: Vec<String> = if quiet {
                let (place, stores) = (&after.thread[0], &after.thread[after.thread.len() - 1]);
                vec![
                    at_exit(place),
                    format!("final({th}).flights() == old({th}).flights()", th = TH),
                    at_exit(stores),
                ]
            } else {
                after.thread.iter().map(|t| at_exit(t)).collect()
            };
            // what the stretch has shown of the cells it loaded from
            ensures.extend(self.learned[shown[a]..shown[b]].iter().map(|t| at_exit(t)));
            // what a returned local holds, said of the result
            for (k, (x, _)) in results.iter().enumerate() {
                let one: BTreeSet<String> = [x.clone()].into_iter().collect();
                let out =
                    if results.len() == 1 { "out__".to_string() } else { format!("out__.{}", k) };
                for t in self.local_facts(&after.env, followed.as_ref().map(|f| &f[b]), &one) {
                    // (`named_facts` begins with the name, in parentheses or not)
                    // (or with an element of a register: `reg_facts`)
                    let forms = [
                        (format!("({} as int)", x), format!("({} as int)", out)),
                        (format!("{} ==", x), format!("{} ==", out)),
                        (format!("({}@[", x), format!("({}@[", out)),
                        (format!("{}@[", x), format!("{}@[", out)),
                    ];
                    let Some(said) = forms.iter().find_map(|(from, to)| {
                        t.strip_prefix(from.as_str()).map(|rest| format!("{}{}", to, rest))
                    }) else {
                        continue;
                    };
                    ensures.push(at_exit(&said));
                }
            }
            let name = format!("stretch_{}", self.proto.stretches.len() + made.len());
            let f = Ident::new(&name, span);
            let args: Vec<Ident> = params.iter().map(|(x, _)| Ident::new(x, span)).collect();
            let outs: Vec<Ident> = results.iter().map(|(x, _)| Ident::new(x, span)).collect();
            let mut piece: Vec<Stmt> = body.stmts[a..b].to_vec();
            if let (true, Some(Stmt::Expr(e, _)), Some(barrier)) =
                (quiet, piece.last_mut(), &alone[b - 1])
            {
                *e = barrier.clone();
            }
            let value = match outs.len() {
                0 => quote::quote_spanned! {span=> },
                1 => {
                    let x = &outs[0];
                    quote::quote_spanned! {span=> #x }
                }
                _ => quote::quote_spanned! {span=> (#(#outs),*) },
            };
            // (in a loop that carries locals: what each holds where the iteration has
            // assigned it last is its function of the next iteration, and what a thread
            // supplies to a shuffle the function of that one; the functions are folded. Said
            // once, at the start: said again at each of the eight shuffles of a kernel, the
            // stretch that has them took 10 to 22 units of the solver under six seeds, and
            // 7 to 18 so under eighteen.)
            let opened = match self.carrying_here().filter(|_| !self.value_mode) {
                Some(c) => {
                    let v = self.proto.binders[c.binder].exec.clone();
                    let (next, now) = (format!("({} as int) + 1", v), format!("({} as int)", v));
                    self.carried_calls(&c, &next, Some(&now), span)
                }
                None => proc_macro2::TokenStream::new(),
            };
            let inner = quote::quote_spanned! {span=>
                #(let mut #outs = #outs;)*
                #opened
                #(#piece)*
                #value
            };
            let returns = match results.len() {
                0 => None,
                1 => Some(results[0].1.clone()),
                _ => Some(format!(
                    "({})",
                    results.iter().map(|(_, t)| t.clone()).collect::<Vec<_>>().join(", ")
                )),
            };
            let call: Stmt = match outs.len() {
                0 => parse_quote_spanned! {span=> self.#f(#th, #entry #(, #args)*); },
                1 => {
                    let x = &outs[0];
                    parse_quote_spanned! {span=> #x = self.#f(#th, #entry #(, #args)*); }
                }
                _ => {
                    let ks: Vec<proc_macro2::Literal> =
                        (0..outs.len()).map(proc_macro2::Literal::usize_unsuffixed).collect();
                    parse_quote_spanned! {span=> {
                        let out__ = self.#f(#th, #entry #(, #args)*);
                        #(#outs = out__.#ks;)*
                    } }
                }
            };
            made.push((Stretch { name, params, returns, requires, ensures, body: inner }, call));
            any_quiet |= quiet;
        }
        // What the loop keeps for the calls: the locals from before it that a stretch is
        // given and that the iteration does not assign, as they are at its head.
        let mut assigned = Assigned::default();
        for s in &original {
            assigned.visit_stmt(s);
        }
        let mut given: BTreeSet<String> = BTreeSet::new();
        for (stretch, _) in &made {
            given.extend(stretch.params.iter().map(|(x, _)| x.clone()));
        }
        given.retain(|x| !assigned.0.contains(x));
        if let Some(head) = &points[0] {
            self.round_keeps =
                self.local_facts(&head.env, followed.as_ref().map(|f| &f[0]), &given);
        }
        // After a stretch that says of the copies only that they are the same, the next one
        // is called with what the stretch before it said of them, which names the thread
        // and the launch in its triggers: said after each call that they are those of the
        // entry (as in `flights_proof`; without it the call is not shown).
        let same: Option<Stmt> = any_quiet.then(|| {
            parse_quote_spanned! {span=>
                proof {
                    assert(#th@.launch == #entry@.launch);
                    assert(#th@.tid == #entry@.tid);
                }
            }
        });
        let mut stmts: Vec<Stmt> = Vec::new();
        for (stretch, call) in made {
            self.proto.stretches.push(stretch);
            stmts.push(call);
            stmts.extend(same.clone());
        }
        body.stmts = stmts;
        true
    }

    /// Number of iterations of `lo..hi`, and whether the bound must be clamped at run time
    /// (when `lo <= hi` is not evident).
    fn trips(&self, lo: &Sym, hi: &Sym) -> (Sym, bool) {
        let le = cmp(CmpOp::Le, lo.clone(), hi.clone());
        let lower = |v: usize| self.lower_bound(v);
        if le == Sym::Bool(true) {
            (sub(hi.clone(), lo.clone()), false)
        } else if lo.as_int() == Some(0) && sym::nonneg(hi, &lower) {
            (hi.clone(), false)
        } else {
            (ite(le, sub(hi.clone(), lo.clone()), int(0)), true)
        }
    }

    /// The induction variables of a counted loop with body `body`, among the locals the body
    /// assigns. (Faial's inference recognises the same shape: examples/drf/drf-loop-body-induct.)
    fn inductions(&self, body: &Block, assigned: &HashSet<String>) -> Vec<Induction> {
        let mut out = Vec::new();
        for name in assigned {
            let Some(Slot::Val(Some(start))) = self.lookup(name) else { continue };
            if start.ty == Ty::Bool {
                continue;
            }
            let mut count = CountAssign { name, n: 0 };
            count.visit_block(body);
            if count.n != 1 {
                continue;
            }
            // `x += E;` or `x = x + E;` or `x = E + x;`, a statement of the body itself
            let mut step_expr: Option<Expr> = None;
            for stmt in &body.stmts {
                let Stmt::Expr(e, _) = stmt else { continue };
                match e {
                    Expr::Binary(b)
                        if matches!(b.op, BinOp::AddAssign(_))
                            && local_name(&b.left).as_deref() == Some(name.as_str()) =>
                    {
                        step_expr = Some((*b.right).clone());
                    }
                    Expr::Assign(a) if local_name(&a.left).as_deref() == Some(name.as_str()) => {
                        if let Expr::Binary(b) = &*a.right {
                            if matches!(b.op, BinOp::Add(_)) {
                                if local_name(&b.left).as_deref() == Some(name.as_str()) {
                                    step_expr = Some((*b.right).clone());
                                } else if local_name(&b.right).as_deref() == Some(name.as_str()) {
                                    step_expr = Some((*b.left).clone());
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            let Some(mut step_expr) = step_expr else { continue };
            // the step: a value the loop does not change, computed without touching memory
            let mut probe = self.clone();
            probe.kill(assigned);
            let before = (
                probe.proto.sites.len(),
                probe.errors.len(),
                probe.block_sched.len(),
                probe.warp_sched.len(),
            );
            let Some(step) = probe.expr(&mut step_expr) else { continue };
            let after = (
                probe.proto.sites.len(),
                probe.errors.len(),
                probe.block_sched.len(),
                probe.warp_sched.len(),
            );
            if before != after {
                continue;
            }
            let Some(ty) = Ty::unify(start.ty, step.ty) else { continue };
            if ty == Ty::Bool {
                continue;
            }
            out.push(Induction {
                name: name.clone(),
                start: Val { sym: start.sym.clone(), ty },
                step: step.sym,
            });
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    /// Give a local a value, whatever it had.
    fn set_local(&mut self, name: &str, v: Option<Val>) {
        for scope in self.env.iter_mut().rev() {
            if let Some(slot) = scope.get_mut(name) {
                if let Slot::Val(x) | Slot::Float(x) = slot {
                    *x = v;
                }
                return;
            }
        }
    }

    /// A kernel with values, a loop with block barriers: at the head of an iteration the
    /// thread has no store in its block phase (`phase_at_loop_edge`).
    fn no_stores_invariant(&mut self, span: Span) -> Expr {
        let text = format!("{}.stores() == Map::<(nat, int), u32>::empty()", TH);
        parse_expr(&text, span, &mut self.errors)
    }

    /// A block phase inside the kernel body, as text.
    fn phase_text(&self, bp: &Sym) -> String {
        match bp.as_int() {
            Some(k) => k.to_string(),
            None => format!("(({}) as nat)", self.body_text(bp)),
        }
    }

    /// The loop invariant that says where the thread is in its phases and schedules.
    fn state_invariant(&mut self, h: &Counters, span: Span) -> Expr {
        let text = self.state_text(h);
        parse_expr(&text, span, &mut self.errors)
    }

    fn state_text(&self, h: &Counters) -> String {
        format!(
            "{th}@ == (State {{ bphase: ({}) as nat, bpc: ({}) as nat, wphase: ({}) as nat, wpc: ({}) as nat, ..old({th})@ }})",
            self.body_text(&h.bp),
            self.body_text(&h.bpc),
            self.body_text(&h.wp),
            self.body_text(&h.wpc),
            th = TH
        )
    }

    /// Walk the body of a counted loop. If the body contains events, the counters inside are
    /// `at entry + iteration * per_iteration`; they are returned as they are at the head of
    /// an iteration, for the loop invariant. `None`: an error was reported.
    fn counted(
        &mut self,
        body: &mut Block,
        c: Counted,
        levels: Levels,
        span: Span,
    ) -> Option<Option<Counters>> {
        let b = self.proto.binders.len();
        let scope: HashMap<String, Slot> = c.scope.iter().cloned().collect();
        if !levels.any() {
            // A loop without barriers that issues copies issues a family of them (RFC 0014):
            // at the head of iteration `v` the copies of the iterations before are in
            // flight, with those from before the loop, and after the loop the copies of
            // every iteration. What one iteration issues is found on a copy of the walk.
            let family = self.copies && CopyOps::of_block(body).issue;
            self.proto.binders.push(c.binder);
            self.active.push(b);
            self.env.push(scope);
            for (name, v) in &c.presets {
                self.set_local(name, Some(v.clone()));
            }
            let head_bp = self.c.bp.clone();
            let kept = self.capture(&c.kept, &head_bp);
            let deep = (!kept.is_empty() || c.cells) as usize;
            self.kept_depth += deep;
            self.flat_loops += 1;
            let before = self.flights.len();
            let name = self.proto.binders[b].name.clone();
            if family {
                self.proto.families = true;
                let mut probe = self.clone();
                probe.flights.clear();
                probe.block(&mut body.clone());
                let earlier: Vec<InFlight> =
                    probe.flights.iter().map(|f| f.bound(b, false, &name)).collect();
                self.flights.extend(earlier);
            }
            let head = self.flights.clone();
            self.block(body);
            self.flat_loops -= 1;
            self.kept_depth -= deep;
            self.env.pop();
            self.active.pop();
            self.kept_out = kept;
            if family {
                let issued: Vec<InFlight> =
                    self.flights.drain(head.len().min(self.flights.len())..).collect();
                self.flights.truncate(before);
                self.flights.extend(issued.iter().map(|f| f.bound(b, true, &name)));
                let (domain, facts, exact) = self.flights_text(&head, &self.exec_names());
                let after = self.flights_fact(span);
                let mut invariants = vec![Self::flights_invariant(&domain, exact)];
                invariants.extend(facts);
                self.loop_flights = Some(LoopFlights {
                    invariants,
                    before: proc_macro2::TokenStream::new(),
                    at_end: proc_macro2::TokenStream::new(),
                    after,
                    at_head: proc_macro2::TokenStream::new(),
                    stretches: false,
                    named_entry: false,
                    keeps: Vec::new(),
                });
            }
            return Some(None);
        }
        let level = levels.coarsest();
        let (Some(iter), Some(trips), Some(first)) = (c.iter, c.trips, c.first) else {
            self.err(span, "internal error: a loop with events whose bounds are not known");
            return None;
        };
        if self.in_while > 0 {
            self.unsupported(
                span,
                Missing::WhileBarrier,
                "a barrier or warp collective inside a `while` loop",
            );
            return None;
        }
        // A loop without block barriers and with warp barriers or collectives is one in
        // which no operation on copies is accepted. In a loop with block barriers a copy may
        // be in flight from one iteration to the next: that is worked out for a plain `for`
        // loop that is in no other loop.
        let flat = !levels.block;
        if flat && self.copies && CopyOps::of_block(body).issue {
            self.unsupported(
                span,
                Missing::AsyncLoop,
                "a copy issued in a loop without block barriers that has a warp barrier or a warp collective",
            );
            return None;
        }
        let crossing = !flat && CopyOps::of_block(body).any();
        let bounds = match (&c.binder.lo, &c.binder.hi) {
            (Some(lo), Some(hi)) => Some((lo.clone(), hi.clone())),
            _ => None,
        };
        let (plain, for_accs) = (c.binder.plain, bounds.clone());
        let bounded = bounds.is_some();
        if crossing && !(c.binder.plain && self.active.is_empty() && bounds.is_some()) {
            self.unsupported(
                span,
                Missing::AsyncLoopForm,
                "a copy operation in a loop with barriers that is not a `for v in lo..hi` loop outside every other loop",
            );
            return None;
        }
        // How far does one iteration advance the counters? Measure it on a copy.
        let mut dry = self.clone();
        dry.flat_loops += flat as usize;
        dry.c = Counters::zero();
        dry.block_sched.clear();
        dry.warp_sched.clear();
        dry.proto.binders.push(c.binder.clone());
        dry.active.push(b);
        dry.env.push(scope.clone());
        for (name, v) in &c.presets {
            dry.set_local(name, Some(v.clone()));
        }
        let mut body_copy = body.clone();
        dry.block(&mut body_copy);
        if dry.errors.len() > self.errors.len() {
            self.errors = dry.errors;
            return None;
        }
        let deltas = [dry.c.bp.as_int(), dry.c.bpc.as_int(), dry.c.wp.as_int(), dry.c.wpc.as_int()];
        let [Some(d_bp), Some(d_bpc), Some(d_wp), Some(d_wpc)] = deltas else {
            self.unsupported(
                span,
                Missing::NestedBarrierLoops,
                "a loop whose iterations do not all execute the same, literal, number of barriers and collectives (for example a barrier loop nested in it with a bound that is not a literal)",
            );
            return None;
        };
        let guard_b = (level == Level::Block) as i128;
        let guard_w = (level == Level::Warp) as i128;
        let (per_b, per_w) = (d_bpc + guard_b, d_wpc + guard_w);

        self.proto.binders.push(c.binder);
        let entry = self.c.clone();
        let at_head = Counters {
            bp: add(entry.bp.clone(), mul(iter.clone(), int(d_bp))),
            bpc: add(entry.bpc.clone(), mul(iter.clone(), int(per_b))),
            wp: add(entry.wp.clone(), mul(iter.clone(), int(d_wp))),
            wpc: add(entry.wpc.clone(), mul(iter.clone(), int(per_w))),
        };
        self.c = Counters {
            bpc: add(at_head.bpc.clone(), int(guard_b)),
            wpc: add(at_head.wpc.clone(), int(guard_w)),
            ..at_head.clone()
        };
        let outer_block = std::mem::take(&mut self.block_sched);
        let outer_warp = std::mem::take(&mut self.warp_sched);
        self.active.push(b);
        self.env.push(scope);
        for (name, v) in &c.presets {
            self.set_local(name, Some(v.clone()));
        }
        // The copies in flight at the head of iteration `v`: in the first iteration the ones
        // from before the loop, in a later one those that the iteration before issued and
        // left in flight. What an iteration leaves is found on a copy, as the deltas were:
        // it depends on the body alone (a wait ends a copy by the number of its group).
        let mut crossed: Option<(Vec<InFlight>, Vec<InFlight>, Sym, Sym)> = None;
        // (the copies of a loop are in flight where an iteration begins)
        let mut families = false;
        if let (true, Some((lo, hi))) = (crossing, bounds) {
            let mut probe = self.clone();
            probe.flights.clear();
            probe.block(&mut body.clone());
            families = self.flights.iter().chain(probe.flights.iter()).any(|f| !f.over.is_empty());
            // the block phase at the head of an iteration is the one the iteration before
            // ended in: what that one issued there counts here too
            self.stored_now.extend(probe.stored_now.iter().cloned());
            let before = std::mem::take(&mut self.flights);
            let v = Sym::Var(b);
            let mut head: Vec<InFlight> = Vec::new();
            for f in &before {
                if let Some(mut h) = f.clone().when(cmp(CmpOp::Eq, v.clone(), lo.clone())) {
                    h.via = Via::First(b);
                    h.head = true;
                    head.push(h);
                }
            }
            for f in &probe.flights {
                let earlier = f.at_var(b, &sub(v.clone(), int(1)));
                if let Some(mut h) = earlier.when(cmp(CmpOp::Lt, lo.clone(), v.clone())) {
                    h.via = Via::Next(b);
                    h.head = true;
                    head.push(h);
                }
            }
            self.flights = head.clone();
            crossed = Some((before, head, lo, hi));
        }
        let kept = self.capture(&c.kept, &at_head.bp);
        let deep = (!kept.is_empty() || c.cells) as usize;
        self.kept_depth += deep;
        self.flat_loops += flat as usize;
        if levels.block {
            self.phase_at_loop_edge(span);
        }
        // The loop of which an instruction that accumulates into no register may be stated
        // for every iteration: one in which a register may be an accumulator.
        let outer_looping = self.looping.take();
        if let Some((lo, hi)) = &for_accs {
            if self.iterations_stated(plain, lo, hi) {
                let (trips, _) = self.trips(lo, hi);
                let end = add(lo.clone(), trips);
                self.looping =
                    Some((mma::InLoop { binder: b, lo: lo.clone(), end }, self.path.clone()));
            }
        }
        // The registers the loop accumulates into: at the head of an iteration each holds
        // what the iterations before computed.
        let accs = match &for_accs {
            Some((lo, hi)) => self.accumulators(body, &c.regs, b, plain, lo, hi),
            None => Vec::new(),
        };
        // The locals that the loop carries besides (RFC 0015, stage 3): the registers that
        // the iteration assigns again after their instruction, and floats.
        let system = match &for_accs {
            Some((lo, hi)) => self.carried(body, &c.regs, &c.floats, b, plain, lo, hi, &accs),
            None => None,
        };
        let (accs, system) = match system {
            Some((accs, system, ends, complete)) => (accs, Some((system, ends, complete))),
            None => (accs, None),
        };
        for a in &accs {
            let sig = mma::Sig::looped(self.kernel, a.id, &a.ab, &a.acc);
            let elems =
                (0..4).map(|e| Some(Val { sym: sig.acc(e, &Sym::Var(b)), ty: Ty::F32 })).collect();
            self.set_reg(&a.acc.reg, Some(Reg { float: true, elems }));
        }
        let carried = system.map(|(system, ends, complete)| {
            let sig = mma::Sig::carried(self.kernel, &system);
            for l in &system.locals {
                let head = Val { sym: sig.local_at(&l.name, &Sym::Var(b)), ty: Ty::F32 };
                self.set_local(&l.name, Some(head));
            }
            self.carrying = Some(Carrying {
                binder: b,
                sig,
                path: self.path.clone(),
                shuffles: Vec::new(),
                names: Vec::new(),
                ends,
                complete,
                sought: Vec::new(),
                order: Vec::new(),
            });
            system
        });
        self.accs.extend(accs.iter().cloned());
        // An iteration that issues a copy and has a multiply-accumulate is verified in
        // stretches as well (RFC 0015, stage 2), and so is one that issues copies of 16
        // bytes. In one query, what the body says of the copies in flight is weighed again
        // with everything it says of the product, or of the loads from the four cells of
        // each copy: in trials the body of `KM26` then took 7.6 to 13.9 units of the solver
        // under six seeds and 52,608 instantiations of quantifiers, and a sum of four cells
        // of such copies 4.9 to 18.5 units.
        let mut products = MmaCalls(0);
        products.visit_block(body);
        let ops = CopyOps::of_block(body);
        let in_stretches =
            families || (crossing && bounded && ops.issue && (products.0 > 0 || ops.wide));
        let stretches = if in_stretches {
            self.round(body, span)
        } else {
            self.block(body);
            false
        };
        if levels.block {
            self.phase_at_loop_edge(span);
        }
        if let Some((_, head, _, _)) = &crossed {
            for f in head {
                self.proto.sites[f.wr].crosses = true;
            }
        }
        self.flat_loops -= flat as usize;
        self.kept_depth -= deep;
        self.env.pop();
        self.active.pop();
        self.looping = outer_looping;
        if carried.is_some() {
            self.carrying = None;
            self.proto.carried = carried.clone();
        }
        // the block phases of all iterations, which the walk counts after the loop
        let all_rounds = mul(trips.clone(), int(d_bp));
        let body_block = std::mem::replace(&mut self.block_sched, outer_block);
        let body_warp = std::mem::replace(&mut self.warp_sched, outer_warp);
        if levels.block {
            self.block_sched.push(Sched::Loop {
                binder: b,
                lo: first.clone(),
                trips: trips.clone(),
                guarded: level == Level::Block,
                per_iter: per_b,
                body: body_block,
            });
        }
        if levels.warp {
            self.warp_sched.push(Sched::Loop {
                binder: b,
                lo: first,
                trips: trips.clone(),
                guarded: level == Level::Warp,
                per_iter: per_w,
                body: body_warp,
            });
        }
        self.c = Counters {
            bp: add(entry.bp, mul(trips.clone(), int(d_bp))),
            bpc: add(add(entry.bpc, mul(trips.clone(), int(per_b))), int(guard_b)),
            wp: add(entry.wp, mul(trips.clone(), int(d_wp))),
            wpc: add(add(entry.wpc, mul(trips, int(per_w))), int(guard_w)),
        };
        if let Some((before, head, lo, hi)) = crossed {
            let left = std::mem::take(&mut self.flights);
            // every copy that was in flight at the head has to be ended by the iteration
            let mut long = false;
            for f in left.iter().filter(|f| f.head) {
                long = true;
                let line = self.proto.sites[f.wr].span.start().line;
                self.unsupported(
                    span,
                    Missing::AsyncLongFlight,
                    &format!(
                        "a copy that is in flight at the head of an iteration of this loop and that the iteration does not end (the copy issued at line {})",
                        line
                    ),
                );
            }
            if long {
                return None;
            }
            // for the invariant: the copies at the head of iteration `v`; at the end of an
            // iteration, the same of iteration `v + 1`
            let names = self.exec_names();
            let (domain, facts, exact) = self.flights_text(&head, &names);
            let next = format!("({} + 1)", self.proto.binders[b].exec);
            let (domain_next, facts_next, _) =
                self.flights_text(&head, &|v: usize| if v == b { next.clone() } else { names(v) });
            let at_end =
                self.flights_proof(&domain_next, &facts_next, exact, head.is_empty(), span);
            let at_head = if exact {
                proc_macro2::TokenStream::new()
            } else {
                self.flights_proof(&domain, &facts, exact, head.is_empty(), span)
            };
            // after the loop: the copies from before it if it did not run, and what its last
            // iteration left
            let runs = cmp(CmpOp::Lt, lo.clone(), hi.clone());
            let last = sub(hi, int(1));
            // the phases of the iterations up to the one that issued a copy, as that
            // iteration counts them
            let own_rounds = mul(sub(add(Sym::Var(b), int(1)), lo.clone()), int(d_bp));
            let mut after: Vec<InFlight> = Vec::new();
            for f in &before {
                if let Some(mut f) = f.clone().when(not(runs.clone())) {
                    f.shift = simp(add(f.shift, all_rounds.clone()));
                    after.push(f);
                }
            }
            for f in &left {
                if let Some(mut f) = f.at_var(b, &last).when(runs.clone()) {
                    f.shift = simp(sub(add(f.shift, all_rounds.clone()), own_rounds.clone()));
                    after.push(f);
                }
            }
            self.flights = before;
            let before_fact = self.flights_fact(span);
            self.flights = after;
            let after_fact = self.flights_fact(span);
            let mut invariants = vec![Self::flights_invariant(&domain, exact)];
            invariants.extend(facts);
            self.loop_flights = Some(LoopFlights {
                invariants,
                before: before_fact,
                at_end,
                after: after_fact,
                at_head,
                stretches,
                named_entry: in_stretches,
                keeps: std::mem::take(&mut self.round_keeps),
            });
        }
        self.kept_out = kept;
        self.accs_out = accs;
        self.carried_out = carried;
        Some(Some(at_head))
    }

    fn for_loop(&mut self, e: &mut Expr) {
        if let Expr::ForLoop(f) = &*e {
            let mut it: &Expr = &f.expr;
            while let Expr::Paren(p) = it {
                it = &p.expr;
            }
            if matches!(it, Expr::MethodCall(m) if m.method == "step_by") {
                return self.stride_loop(e);
            }
        }
        let Expr::ForLoop(f) = e else { return };
        let span = f.for_token.span();
        if let Some(l) = &f.label {
            self.unsupported(l.span(), Missing::EarlyExit, "a labelled loop");
        }
        if let Some(n) = &f.expr_name {
            self.unsupported(
                n.0.span(),
                Missing::IteratorName,
                "a named iterator (`for x in it: ..`)",
            );
        }
        if f.invariant_except_break.is_some() || f.ensures.is_some() {
            self.unsupported(
                span,
                Missing::LoopEnsures,
                "`invariant_except_break` and `ensures` on a counted loop",
            );
        }
        let var = match &*f.pat {
            Pat::Ident(p) if p.by_ref.is_none() && p.subpat.is_none() && p.mutability.is_none() => {
                p.ident.clone()
            }
            other => {
                self.err(
                    other.span(),
                    "the variable of a counted loop is a plain name: `for v in lo..hi`",
                );
                return;
            }
        };
        if self.active.iter().any(|b| self.proto.binders[*b].exec == var) {
            self.err(
                var.span(),
                format!(
                    "`{}` is already the variable of an enclosing loop; choose another name",
                    var
                ),
            );
            return;
        }
        // `lo..hi`, possibly in parentheses
        let mut range_expr: &mut Expr = &mut f.expr;
        while let Expr::Paren(p) = range_expr {
            range_expr = &mut p.expr;
        }
        let Expr::Range(range) = range_expr else {
            self.unsupported(
                f.expr.span(),
                Missing::Stride,
                "a counted loop over anything but `lo..hi` (step 1)",
            );
            return;
        };
        let (Some(start), Some(end), RangeLimits::HalfOpen(_)) =
            (&mut range.start, &mut range.end, &range.limits)
        else {
            self.unsupported(
                range.span(),
                Missing::Stride,
                "a counted loop over anything but `lo..hi` (step 1)",
            );
            return;
        };
        let lo = self.expr(start).filter(|v| v.ty != Ty::Bool);
        let hi = self.expr(end).filter(|v| v.ty != Ty::Bool);
        let (lo_expr, hi_expr) = ((**start).clone(), (**end).clone());
        let ty = match (&lo, &hi) {
            (Some(a), Some(b)) => Ty::unify(a.ty, b.ty).unwrap_or(Ty::Lit),
            (Some(a), None) | (None, Some(a)) => a.ty,
            (None, None) => Ty::Lit,
        };
        let (lo_sym, hi_sym) = (lo.map(|v| v.sym), hi.map(|v| v.sym));

        let levels = Levels::of_block(&f.body);
        let mut assigned = Assigned::default();
        assigned.visit_block(&f.body);
        let inductions: Vec<Induction> =
            if lo_sym.is_some() { self.inductions(&f.body, &assigned.0) } else { Vec::new() };
        // The invariants `local == e` about a local the loop assigns (RFC 0007, a value
        // kept in a local): what the local holds at the head of an iteration.
        let mut kept: Vec<Kept> = Vec::new();
        if let (Some(inv), true) = (&f.invariant, lo_sym.is_some() && hi_sym.is_some()) {
            for (at, user) in inv.exprs.exprs.iter().enumerate() {
                let Expr::Binary(b) = user else { continue };
                if !matches!(b.op, BinOp::Eq(_)) {
                    continue;
                }
                let Some(name) = local_name(&b.left) else { continue };
                if !assigned.0.contains(&name)
                    || inductions.iter().any(|i| i.name == name)
                    || kept.iter().any(|k| k.name == name)
                {
                    continue;
                }
                let Some(Slot::Val(Some(v)) | Slot::Float(Some(v))) = self.lookup(&name) else {
                    continue;
                };
                if v.ty == Ty::Bool || v.ty == Ty::Lit {
                    continue;
                }
                kept.push(Kept { name, ty: v.ty, rhs: (*b.right).clone(), at });
            }
        }
        // The registers of four floats the loop assigns, as they are before it.
        let mut regs: Vec<(String, Reg)> = assigned
            .0
            .iter()
            .filter_map(|n| match self.lookup(n) {
                Some(Slot::Reg(r))
                    if r.float && r.elems.len() == 4 && r.elems.iter().all(|x| x.is_some()) =>
                {
                    Some((n.clone(), r.clone()))
                }
                _ => None,
            })
            .collect();
        regs.sort_by(|a, b| a.0.cmp(&b.0));
        // The float locals the loop assigns, likewise: those that have no invariant of the
        // author, which says what the local holds where there is one.
        let mut floats: Vec<(String, Val)> = assigned
            .0
            .iter()
            .filter(|n| !kept.iter().any(|k| k.name == **n))
            .filter_map(|n| match self.lookup(n) {
                Some(Slot::Float(Some(v))) => Some((n.clone(), v.clone())),
                _ => None,
            })
            .collect();
        floats.sort_by(|a, b| a.0.cmp(&b.0));
        self.kill(&assigned.0);

        // a name for the variable in specification functions, distinct from their parameters
        let reserved = ["l", "cp", "bp", "wp", "tid", "buf", "i", "k", "warp", "self"];
        let mut name = var.to_string();
        if reserved.contains(&name.as_str()) || self.proto.binders.iter().any(|b| b.name == name) {
            name = format!("{}_{}", name, self.proto.binders.len());
        }
        let binder = Binder {
            name,
            exec: var.clone(),
            ty,
            lo: lo_sym.clone(),
            hi: hi_sym.clone(),
            below: None,
            plain: true,
        };

        let level = if levels.any() { Some(levels.coarsest()) } else { None };
        if let Some(level) = level {
            let group = if level == Level::Block { "block" } else { "warp" };
            let (Some(lo_s), Some(hi_s)) = (&lo_sym, &hi_sym) else {
                self.err(
                    f.expr.span(),
                    format!(
                        "this loop contains a barrier or a warp collective, so every thread of the {} must run it the same number of times; its bounds are not known to the kernel inference",
                        group
                    ),
                );
                return;
            };
            if !uniform(lo_s, level) || !uniform(hi_s, level) {
                self.err(
                    f.expr.span(),
                    format!(
                        "this loop contains a barrier or a warp collective, so every thread of the {} must run it the same number of times; its bounds depend on the thread index",
                        group
                    ),
                );
                return;
            }
        }
        // The body, as iteration `v - lo` of the loop.
        let this_loop = self.proto.binders.len();
        let (iter, trips, clamp) = match (&lo_sym, &hi_sym) {
            (Some(lo_s), Some(hi_s)) => {
                let (trips, clamp) = self.trips(lo_s, hi_s);
                (Some(sub(Sym::Var(this_loop), lo_s.clone())), Some(trips), clamp)
            }
            _ => (None, None, true),
        };
        let presets: Vec<(String, Val)> = match &lo_sym {
            Some(lo_s) => inductions
                .iter()
                .map(|i| {
                    let value = add(
                        i.start.sym.clone(),
                        mul(sub(Sym::Var(this_loop), lo_s.clone()), i.step.clone()),
                    );
                    (i.name.clone(), Val { sym: value, ty: i.start.ty })
                })
                .collect(),
            None => Vec::new(),
        };
        let counted = Counted {
            binder,
            scope: vec![(var.to_string(), Slot::LoopVar(this_loop, ty))],
            presets,
            iter,
            trips,
            first: lo_sym.clone(),
            kept,
            cells: {
                let mut names = NamesCells::default();
                if let Some(inv) = &f.invariant {
                    for user in inv.exprs.exprs.iter() {
                        names.visit_expr(user);
                    }
                }
                names.0
            },
            regs,
            floats,
        };
        let (staged_before, block_barriers) = (self.staged_seen, levels.block);
        // (the outermost loop without barriers of an iteration verified in stretches)
        let isolation = match (&lo_sym, &hi_sym) {
            (Some(lo_s), Some(hi_s))
                if level.is_none()
                    && self.flat_loops == 0
                    && self.in_round > 0
                    && self.copies
                    && CopyOps::of_block(&f.body).issue =>
            {
                self.isolation(&f.body, &var, lo_s, hi_s, &assigned.0)
            }
            _ => None,
        };
        let Some(head) = self.counted(&mut f.body, counted, levels, span) else { return };
        let staged = self.staged_seen > staged_before && !block_barriers;
        let crossing = self.loop_flights.take();
        let kept = std::mem::take(&mut self.kept_out);
        let accs = std::mem::take(&mut self.accs_out);
        let carried = self.carried_out.take();
        self.kill(&assigned.0);
        // After the loop a float that it carries holds what its function says of the value
        // that the variable has then.
        if let Some(c) = &carried {
            let sig = mma::Sig::carried(self.kernel, c);
            for l in &c.locals {
                let after = Val { sym: sig.local_at(&l.name, &c.end), ty: Ty::F32 };
                self.set_local(&l.name, Some(after));
            }
        }
        // After the loop an accumulator holds what `mma_K_acc` says of the value that the
        // variable has then.
        for a in &accs {
            let sig = mma::Sig::looped(self.kernel, a.id, &a.ab, &a.acc);
            let elems =
                (0..4).map(|e| Some(Val { sym: sig.acc(e, &a.acc.end), ty: Ty::F32 })).collect();
            self.set_reg(&a.acc.reg, Some(Reg { float: true, elems }));
        }
        // After the loop the local holds what its invariant says of the variable's last
        // value.
        if let (true, Some(lo_s), Some(hi_s)) = (self.value_mode, &lo_sym, &hi_sym) {
            let (trips, _) = self.trips(lo_s, hi_s);
            let end = add(lo_s.clone(), trips);
            for (_, name, v) in &kept {
                let after = Val { sym: v.sym.subst(this_loop, &end), ty: v.ty };
                self.set_local(name, Some(after));
            }
        }
        // After the loop an induction variable has advanced once per iteration.
        let mut induction_invariants: Vec<Expr> = Vec::new();
        let mut induction_hints = proc_macro2::TokenStream::new();
        if let Some(lo_s) = &lo_sym {
            for i in &inductions {
                let at =
                    |v: Sym| add(i.start.sym.clone(), mul(sub(v, lo_s.clone()), i.step.clone()));
                let (now, next) = (at(Sym::Var(this_loop)), at(add(Sym::Var(this_loop), int(1))));
                let x = Ident::new(&i.name, span);
                let now_expr = parse_expr(&self.body_text(&now), span, &mut self.errors);
                induction_invariants.push(parse_quote_spanned! {span=> (#x as int) == #now_expr });
                if i.step.as_int().is_none() {
                    // one more step: a fact about a product
                    let identity = parse_expr(
                        &format!(
                            "{} == {} + {}",
                            self.body_text(&next),
                            self.body_text(&now),
                            self.body_text(&i.step)
                        ),
                        span,
                        &mut self.errors,
                    );
                    induction_hints.extend(quote::quote_spanned! {span=>
                        proof { assert(#identity) by (nonlinear_arith); }
                    });
                }
                if let Some(hi_s) = &hi_sym {
                    let (trips, _) = self.trips(lo_s, hi_s);
                    let after = add(i.start.sym.clone(), mul(trips, i.step.clone()));
                    self.set_local(&i.name, Some(Val { sym: after, ty: i.start.ty }));
                }
            }
        }

        // The lowered loop.
        let th = Ident::new(TH, span);
        let (v_lo, v_hi) = (format_ident!("{}__lo", var), format_ident!("{}__hi", var));
        let hi_init: Expr = if clamp {
            parse_quote_spanned! {span=> {
                let h__ = #hi_expr;
                if h__ < #v_lo { #v_lo } else { h__ }
            }}
        } else {
            hi_expr
        };
        let cond: Expr = match level {
            None => parse_quote_spanned! {span=> #var < #v_hi },
            Some(Level::Block) => parse_quote_spanned! {span=> #th.uniform_block(#var < #v_hi)},
            Some(Level::Warp) => parse_quote_spanned! {span=> #th.uniform_warp(#var < #v_hi)},
        };
        let mut invariants: Vec<Expr> =
            vec![parse_quote_spanned! {span=> #v_lo <= #var && #var <= #v_hi }];
        // Without events in the body the thread is, in every iteration, where it was at
        // the entry. The invariant is still needed: a store takes the handle mutably.
        let h = head.clone().unwrap_or_else(|| self.c.clone());
        invariants.push(self.state_invariant(&h, span));
        invariants.append(&mut induction_invariants);
        // An accumulator of this loop (RFC 0012): what its register holds at the head
        // of an iteration.
        if let Some(plan) = self.plan.clone() {
            for m in &plan.mmas {
                let (Some(acc), Some(ws)) = (&m.acc, &m.words) else { continue };
                if acc.binder != this_loop {
                    continue;
                }
                let sig = mma::Sig::looped(self.kernel, m.id, &ws[..6], acc);
                for e in 0..4 {
                    let holds = self.body_text(&sig.acc(e, &Sym::Var(this_loop)));
                    let text = format!("{}@[{}] == {}", acc.reg, e, holds);
                    invariants.push(parse_expr(&text, span, &mut self.errors));
                }
            }
        }
        // The floats that this loop carries (RFC 0015, stage 3): what each holds at the head
        // of an iteration. The functions are folded: their lemmas say what they are before
        // the loop, and at the head of the iteration what they are in it and at the next
        // (which each stretch of an iteration says again, at its start).
        let mut carried_before = proc_macro2::TokenStream::new();
        let mut carried_at_head = proc_macro2::TokenStream::new();
        let system =
            self.plan.as_ref().and_then(|p| p.carried.clone()).filter(|c| c.binder == this_loop);
        if let Some(c) = &system {
            let sig = mma::Sig::carried(self.kernel, c);
            for l in &c.locals {
                let holds = self.body_text(&sig.local_at(&l.name, &Sym::Var(this_loop)));
                let text = format!("{} == {}", l.name, holds);
                invariants.push(parse_expr(&text, span, &mut self.errors));
            }
            let first = self.body_text(&c.lo);
            carried_before = self.carried_calls(c, &first, None, span);
            let (next, now) = (format!("({} as int) + 1", var), format!("({} as int)", var));
            carried_at_head = self.carried_calls(c, &next, Some(&now), span);
        }
        // A kernel with values and stores in this loop: what the loop keeps true of the
        // thread's stores of the block phase.
        if self.plan.is_some() && levels.block {
            invariants.push(self.no_stores_invariant(span));
        }
        if let (Some(plan), None) = (self.plan.clone(), &head) {
            // (a copy issued in the loop is a store of the thread at the wait, after it)
            let here: Vec<&values::Store> = plan
                .stores
                .iter()
                .filter(|s| s.binders == [this_loop] && self.proto.sites[s.site].until.is_none())
                .collect();
            if !here.is_empty() {
                let phase = self.c.bp.clone();
                let bp = self.phase_text(&phase);
                let mut texts: Vec<String> = Vec::new();
                // everything stored is what the thread's stores promise
                texts.push(format!(
                    "forall|buf__: nat, i__: int| #![trigger {th}.stores().contains_key((buf__, i__))] {th}.stores().contains_key((buf__, i__)) ==> self.mine({th}@.launch, {th}@.tid, {bp}, buf__, i__, {th}.stores()[(buf__, i__)])",
                    th = TH
                ));
                // nothing is stored to a buffer the thread has no store to in this phase
                let bufs: String = self
                    .phase_bufs
                    .iter()
                    .map(|b| format!("buf__ == self.{}.id()", b))
                    .collect::<Vec<_>>()
                    .join(" || ");
                texts.push(format!(
                    "forall|buf__: nat, i__: int| #![trigger {th}.stores().contains_key((buf__, i__))] {th}.stores().contains_key((buf__, i__)) ==> ({bufs})",
                    th = TH
                ));
                // the cells of the stores before the loop, and of its iterations so far
                texts.extend(self.coverage.iter().cloned());
                for s in &here {
                    let idx = self.body_text_at(&s.index, this_loop, "j__");
                    let fact = |upto: &str| {
                        format!(
                            "forall|j__: int| #![trigger self.wr_{k}_at({th}@.launch, {th}@.tid, j__)] self.wr_{k}_at({th}@.launch, {th}@.tid, j__){upto} ==> {th}.stores().contains_key((self.{b}.id(), {idx}))",
                            k = s.site,
                            th = TH,
                            b = s.buf
                        )
                    };
                    texts.push(fact(&format!(" && j__ < ({} as int)", var)));
                    self.coverage.push(fact(""));
                }
                for t in texts {
                    invariants.push(parse_expr(&t, span, &mut self.errors));
                }
            }
        }
        // Asynchronous copies. A loop with copy operations: which copies are in flight at
        // the head of an iteration. Any other loop of a kernel with copies: the same ones
        // throughout.
        let (mut flights_at_end, mut flights_after) =
            (proc_macro2::TokenStream::new(), proc_macro2::TokenStream::new());
        let mut flights_at_head = proc_macro2::TokenStream::new();
        // A loop that issues copies and stores nothing: the handle changes in it and what
        // the thread has stored does not (the piece of the body that ends after the loop
        // says what the thread has stored, `cuts_of`). The same of a loop with a
        // multiply-accumulate on a cell that was staged in the block phase before, in a
        // kernel with values: a load of the cell in a later iteration returns what the cell
        // held at the entry of the phase because the thread has still not stored to it.
        let mut stores_before = proc_macro2::TokenStream::new();
        if (crossing.is_some() && head.is_none()) || (staged && self.plan.is_some()) {
            let mut stored = Stored::default();
            stored.visit_block(&f.body);
            if stored.0.is_empty() {
                let n = self.fresh;
                self.fresh += 1;
                let st = Ident::new(&format!("st__{}", n), span);
                stores_before = quote::quote_spanned! {span=> let ghost #st = #th.stores(); };
                invariants.push(parse_quote_spanned! {span=> #th.stores() == #st });
            }
        }
        let mut isolated = proc_macro2::TokenStream::new();
        let mut named_entry = proc_macro2::TokenStream::new();
        let flights_before = match crossing {
            Some(lf) => {
                if lf.named_entry {
                    let entry = Ident::new(ENTRY, span);
                    named_entry = quote::quote_spanned! {span=>
                        let #entry: Ghost<State<Self>> = Ghost(old(#th)@);
                    };
                }
                if let (Some(context), None) = (&isolation, &head) {
                    isolated = quote::quote_spanned! {span=> #[verifier::loop_isolation(true)] };
                    for t in context {
                        invariants.push(parse_expr(t, span, &mut self.errors));
                    }
                }
                for t in &lf.invariants {
                    invariants.push(parse_expr(t, span, &mut self.errors));
                }
                flights_at_end = lf.at_end;
                flights_at_head = lf.at_head;
                if lf.stretches {
                    invariants.push(parse_expr(
                        &format!("{}.stores() == Map::<(nat, int), u32>::empty()", TH),
                        span,
                        &mut self.errors,
                    ));
                }
                // A kernel with values: an iteration in stretches is a row of calls, each
                // with what the one before ensures. It is verified from the invariants of
                // the loop alone. With everything the body said of the copies before the
                // loop in the same query, the body of a kernel with two fetches in an
                // iteration (`KC54`) took 16 to 26 units of the solver under three seeds,
                // of the 30 it has; verified so, 9 to 13 under six.
                if let (true, true, Some(lo_s), Some(hi_s)) =
                    (lf.stretches, self.plan.is_some(), &lo_sym, &hi_sym)
                {
                    isolated = quote::quote_spanned! {span=> #[verifier::loop_isolation(true)] };
                    let (trips, _) = self.trips(lo_s, hi_s);
                    let texts = [
                        format!("old({})@.at_entry(*self)", TH),
                        format!("{}@ == old({})@", ENTRY, TH),
                        format!("({}__lo as int) == {}", var, self.body_text(lo_s)),
                        format!(
                            "({}__hi as int) == {}",
                            var,
                            self.body_text(&add(lo_s.clone(), trips))
                        ),
                    ];
                    for t in texts.iter().chain(&lf.keeps) {
                        invariants.push(parse_expr(t, span, &mut self.errors));
                    }
                }
                let after = lf.after;
                // (a block may not follow the body of a loop with clauses)
                flights_after = quote::quote_spanned! {span=> ; #after };
                lf.before
            }
            None => {
                let (name, kept) = self.flights_kept(span);
                invariants.extend(kept);
                name
            }
        };
        if let Some(inv) = &mut f.invariant {
            for (at, mut user) in inv.exprs.exprs.iter().cloned().enumerate() {
                // An invariant that says what a local holds is printed from the same text
                // as the value of a store of that local, so that the two are one term.
                let taken = kept
                    .iter()
                    .find(|(k, _, _)| *k == at)
                    .and_then(|(_, name, v)| Some((name, self.body_template(&v.sym)?)));
                match taken {
                    Some((name, text)) => {
                        let at_user = user.span();
                        let x = Ident::new(name, at_user);
                        let rhs = parse_expr(&text, at_user, &mut self.errors);
                        invariants.push(parse_quote_spanned! {at_user=> #x == (#rhs) });
                    }
                    None => {
                        self.spec(&mut user);
                        invariants.push(user);
                    }
                }
            }
        }
        let body = &f.body;
        *e = parse_quote_spanned! {span=> {
            let #v_lo = #lo_expr;
            let #v_hi = #hi_init;
            let mut #var = #v_lo;
            #named_entry
            #flights_before
            #stores_before
            #carried_before
            #isolated
            while #cond
                invariant
                    #(#invariants,)*
                decreases #v_hi - #var,
            {
                #flights_at_head
                #carried_at_head
                #body
                #induction_hints
                #flights_at_end
                #var = #var + 1;
            }
            #flights_after
        }};
    }

    /// `for v in (lo..hi).step_by(step)`: `v` takes the values `lo`, `lo + step`, ... below
    /// `hi`. The sites inside are indexed by the iteration count `k`: `v == lo + k * step`.
    fn stride_loop(&mut self, e: &mut Expr) {
        let Expr::ForLoop(f) = e else { return };
        let span = f.for_token.span();
        if let Some(l) = &f.label {
            self.unsupported(l.span(), Missing::EarlyExit, "a labelled loop");
        }
        if let Some(n) = &f.expr_name {
            self.unsupported(
                n.0.span(),
                Missing::IteratorName,
                "a named iterator (`for x in it: ..`)",
            );
        }
        if f.invariant_except_break.is_some() || f.ensures.is_some() {
            self.unsupported(
                span,
                Missing::LoopEnsures,
                "`invariant_except_break` and `ensures` on a counted loop",
            );
        }
        let var = match &*f.pat {
            Pat::Ident(p) if p.by_ref.is_none() && p.subpat.is_none() && p.mutability.is_none() => {
                p.ident.clone()
            }
            other => {
                self.err(
                    other.span(),
                    "the variable of a counted loop is a plain name: `for v in (lo..hi).step_by(s)`",
                );
                return;
            }
        };
        let mut it: &mut Expr = &mut f.expr;
        while let Expr::Paren(p) = it {
            it = &mut p.expr;
        }
        let Expr::MethodCall(m) = it else { return };
        if m.args.len() != 1 || m.turbofish.is_some() {
            self.err(m.span(), "`step_by` takes the step");
            return;
        }
        let mut recv: &mut Expr = &mut m.receiver;
        while let Expr::Paren(p) = recv {
            recv = &mut p.expr;
        }
        let Expr::Range(range) = recv else {
            self.err(m.receiver.span(), "a loop with a step is `for v in (lo..hi).step_by(s)`");
            return;
        };
        let (Some(start), Some(end), RangeLimits::HalfOpen(_)) =
            (&mut range.start, &mut range.end, &range.limits)
        else {
            self.err(range.span(), "a loop with a step is `for v in (lo..hi).step_by(s)`");
            return;
        };
        let lo = self.expr(start).filter(|v| v.ty != Ty::Bool);
        let hi = self.expr(end).filter(|v| v.ty != Ty::Bool);
        let (lo_expr, hi_expr) = ((**start).clone(), (**end).clone());
        let step = self.expr(&mut m.args[0]).filter(|v| v.ty != Ty::Bool);
        let step_expr = m.args[0].clone();
        if Levels::of_block(&f.body).any() {
            self.unsupported(
                span,
                Missing::StrideBarrier,
                "a barrier or warp collective inside a loop with a step",
            );
            return;
        }
        let mut ty = Ty::Lit;
        for v in [&lo, &hi, &step].into_iter().flatten() {
            ty = Ty::unify(ty, v.ty).unwrap_or(ty);
        }
        let hi_sym = hi.map(|v| v.sym);
        let clamp = match (&lo, &hi_sym) {
            (Some(l), Some(h)) => self.trips(&l.sym, h).1,
            _ => true,
        };
        let mut assigned = Assigned::default();
        assigned.visit_block(&f.body);
        self.kill(&assigned.0);

        let v_k = Ident::new(&format!("{}__k", var), var.span());
        self.flat_loops += 1;
        // (value of the variable, the same one iteration later, the step), for the invariant
        let mut value_texts: Option<(String, String, String)> = None;
        match (&lo, &step) {
            (Some(lo), Some(step)) => {
                let b = self.proto.binders.len();
                let mut name = format!("{}_k", var);
                if self.proto.binders.iter().any(|x| x.name == name) {
                    name = format!("{}_{}", name, b);
                }
                self.proto.binders.push(Binder {
                    name,
                    exec: v_k.clone(),
                    ty: Ty::Lit,
                    lo: Some(int(0)),
                    hi: None,
                    below: hi_sym.clone(),
                    plain: false,
                });
                let value = add(lo.sym.clone(), mul(Sym::Var(b), step.sym.clone()));
                let next = value.subst(b, &add(Sym::Var(b), int(1)));
                value_texts = Some((
                    self.body_text(&value),
                    self.body_text(&next),
                    self.body_text(&step.sym),
                ));
                self.active.push(b);
                self.env.push(HashMap::from([(
                    var.to_string(),
                    Slot::Fixed(Some(Val { sym: value.clone(), ty })),
                )]));
                // inside the body the variable is below the upper bound
                if let Some(h) = &hi_sym {
                    self.path.push(cmp(CmpOp::Lt, value, h.clone()));
                }
                self.block(&mut f.body);
                if hi_sym.is_some() {
                    self.path.pop();
                }
                self.env.pop();
                self.active.pop();
            }
            _ => {
                // the values the variable takes are not known
                self.env.push(HashMap::from([(var.to_string(), Slot::Fixed(None))]));
                self.block(&mut f.body);
                self.env.pop();
            }
        }
        self.flat_loops -= 1;
        self.kill(&assigned.0);

        let (v_lo, v_hi, v_step) = (
            format_ident!("{}__lo", var),
            format_ident!("{}__hi", var),
            format_ident!("{}__step", var),
        );
        let hi_init: Expr = if clamp {
            parse_quote_spanned! {span=> {
                let h__ = #hi_expr;
                if h__ < #v_lo { #v_lo } else { h__ }
            }}
        } else {
            hi_expr
        };
        let mut invariants: Vec<Expr> = vec![
            parse_quote_spanned! {span=> #v_lo <= #var && #var <= #v_hi },
            parse_quote_spanned! {span=> 0 < #v_step },
            parse_quote_spanned! {span=> 0 <= #v_k },
        ];
        // No events in a loop with a step: the thread stays where it is, and a store in the
        // body takes the handle mutably.
        let here = self.c.clone();
        invariants.push(self.state_invariant(&here, span));
        let (flights_name, flights_kept) = self.flights_kept(span);
        invariants.extend(flights_kept);
        let mut advance = proc_macro2::TokenStream::new();
        if let Some((value, next, step)) = &value_texts {
            invariants.push(parse_expr(
                &format!(
                    "{var} == {hi} || ({var} as int) == {value}",
                    var = var,
                    hi = v_hi,
                    value = value
                ),
                span,
                &mut self.errors,
            ));
            // one more step: a fact about a product, which the default solver mode needs told
            let identity =
                parse_expr(&format!("{} == {} + {}", next, value, step), span, &mut self.errors);
            advance = quote::quote_spanned! {span=> assert(#identity) by (nonlinear_arith); };
        }
        if let Some(inv) = &mut f.invariant {
            for mut user in inv.exprs.exprs.iter().cloned() {
                self.spec(&mut user);
                invariants.push(user);
            }
        }
        let body = &f.body;
        *e = parse_quote_spanned! {span=> {
            let #v_lo = #lo_expr;
            let #v_hi = #hi_init;
            let #v_step = #step_expr;
            #[verifier::custom_err("the step of a counted loop must be positive")]
            assert(0 < #v_step);
            let ghost mut #v_k: int = 0;
            let mut #var = #v_lo;
            #flights_name
            while #var < #v_hi
                invariant
                    #(#invariants,)*
                decreases #v_hi - #var,
            {
                #body
                proof {
                    #advance
                    #v_k = #v_k + 1;
                }
                if #v_hi - #var <= #v_step {
                    #var = #v_hi;
                } else {
                    #var = #var + #v_step;
                }
            }
        }};
    }

    /// `while x < c { ..; x = x / d; .. }` and its relatives: a loop over a local that starts
    /// at a literal, is compared with a literal and is advanced once per iteration by a literal.
    /// The values the local takes are then known when the kernel is expanded: its name, its
    /// type, and the values, the last of which fails the condition.
    fn literal_values(&self, w: &verus_syn::ExprWhile) -> Option<(String, Ty, Vec<i128>)> {
        fn strip(mut e: &Expr) -> &Expr {
            while let Expr::Paren(p) = e {
                e = &p.expr;
            }
            e
        }
        fn lit(e: &Expr) -> Option<i128> {
            match strip(e) {
                Expr::Lit(l) => match &l.lit {
                    Lit::Int(i) => i.base10_parse::<i128>().ok(),
                    _ => None,
                },
                _ => None,
            }
        }
        // `v op k`, one step of the local
        fn apply(op: &BinOp, v: i128, k: i128) -> Option<i128> {
            match op {
                BinOp::Add(_) | BinOp::AddAssign(_) => v.checked_add(k),
                BinOp::Sub(_) | BinOp::SubAssign(_) => v.checked_sub(k),
                BinOp::Mul(_) | BinOp::MulAssign(_) => v.checked_mul(k),
                BinOp::Div(_) | BinOp::DivAssign(_) if k > 0 => Some(v / k),
                BinOp::Shr(_) | BinOp::ShrAssign(_) if (0..64).contains(&k) => Some(v >> k),
                BinOp::Shl(_) | BinOp::ShlAssign(_) if (0..64).contains(&k) => {
                    v.checked_shl(k as u32)
                }
                _ => None,
            }
        }
        let Expr::Binary(c) = strip(&w.cond) else { return None };
        let op = match &c.op {
            BinOp::Lt(_) => CmpOp::Lt,
            BinOp::Le(_) => CmpOp::Le,
            BinOp::Gt(_) => CmpOp::Gt,
            BinOp::Ge(_) => CmpOp::Ge,
            BinOp::Ne(_) => CmpOp::Ne,
            _ => return None,
        };
        // the local on one side of the comparison, the literal on the other
        let (name, bound, local_left) =
            match (local_name(&c.left), lit(&c.right), lit(&c.left), local_name(&c.right)) {
                (Some(n), Some(k), _, _) => (n, k, true),
                (_, _, Some(k), Some(n)) => (n, k, false),
                _ => return None,
            };
        let holds = |v: i128| if local_left { op.eval(v, bound) } else { op.eval(bound, v) };
        let Some(Slot::Val(Some(start))) = self.lookup(&name) else { return None };
        let (first, ty) = (start.sym.as_int()?, start.ty);
        if ty == Ty::Bool {
            return None;
        }
        // one assignment to it, a statement of the body: `x = x op k;` or `x op= k;`
        let mut count = CountAssign { name: &name, n: 0 };
        count.visit_block(&w.body);
        if count.n != 1 {
            return None;
        }
        let mut step: Option<(BinOp, i128)> = None;
        for stmt in &w.body.stmts {
            let Stmt::Expr(e, _) = stmt else { continue };
            match e {
                Expr::Binary(b)
                    if is_assign_op(&b.op)
                        && local_name(&b.left).as_deref() == Some(name.as_str()) =>
                {
                    step = Some((b.op.clone(), lit(&b.right)?));
                }
                Expr::Assign(a) if local_name(&a.left).as_deref() == Some(name.as_str()) => {
                    let Expr::Binary(b) = strip(&a.right) else { return None };
                    if local_name(&b.left).as_deref() != Some(name.as_str()) {
                        return None;
                    }
                    step = Some((b.op.clone(), lit(&b.right)?));
                }
                _ => {}
            }
        }
        let (step_op, step_by) = step?;
        let limit = 1i128 << ty.bits();
        let mut values = vec![first];
        while holds(values[values.len() - 1]) {
            if values.len() > 64 {
                return None;
            }
            let next = apply(&step_op, values[values.len() - 1], step_by)?;
            if !(0..limit).contains(&next) {
                return None;
            }
            values.push(next);
        }
        Some((name, ty, values))
    }

    /// A loop whose variable takes values known at expansion time (`literal_values`) is a
    /// counted loop over its iteration count `k`, in which the variable is the k-th of those
    /// values. That is how `while offset > 0 { v = v + shfl_xor(v, offset); offset = offset / 2; }`
    /// can contain collectives: every lane runs it the same, literal, number of times.
    ///
    /// The loop is kept as written. The expansion adds the count as a ghost variable and the
    /// invariant that ties the variable to it; if the values computed here were wrong, that
    /// invariant would not verify. Returns false if the loop is not of this shape.
    fn literal_while(&mut self, e: &mut Expr) -> bool {
        let values = match &*e {
            Expr::While(w) => self.literal_values(w),
            _ => None,
        };
        let Some((name, ty, values)) = values else { return false };
        let Expr::While(w) = e else { return false };
        let span = w.while_token.span();
        if let Some(l) = &w.label {
            self.unsupported(l.span(), Missing::EarlyExit, "a labelled loop");
        }
        let levels = Levels::of_block(&w.body);
        let level = if levels.any() { Some(levels.coarsest()) } else { None };
        let trips = values.len() - 1;
        let mut assigned = Assigned::default();
        assigned.visit_block(&w.body);
        assigned.0.remove(&name);
        self.kill(&assigned.0);
        // the condition compares a local with a literal: lowering it records nothing
        self.expr(&mut w.cond);

        let b = self.proto.binders.len();
        let k = Ident::new(&format!("{}__k", name), span);
        let mut binder_name = format!("{}_k", name);
        if self.proto.binders.iter().any(|x| x.name == binder_name) {
            binder_name = format!("{}_{}", binder_name, b);
        }
        let binder = Binder {
            name: binder_name,
            exec: k.clone(),
            ty: Ty::Lit,
            lo: Some(int(0)),
            hi: Some(int(trips as i128)),
            below: None,
            plain: false,
        };
        // the variable in iteration k (and, at k == trips, after the loop)
        let mut table = int(values[trips]);
        for i in (0..trips).rev() {
            table = ite(cmp(CmpOp::Eq, Sym::Var(b), int(i as i128)), int(values[i]), table);
        }
        let counted = Counted {
            binder,
            scope: Vec::new(),
            presets: vec![(name.clone(), Val { sym: table.clone(), ty })],
            iter: Some(Sym::Var(b)),
            trips: Some(int(trips as i128)),
            first: Some(int(0)),
            kept: Vec::new(),
            cells: {
                let mut names = NamesCells::default();
                if let Some(inv) = &w.invariant {
                    for user in inv.exprs.exprs.iter() {
                        names.visit_expr(user);
                    }
                }
                names.0
            },
            regs: Vec::new(),
            floats: Vec::new(),
        };
        let Some(head) = self.counted(&mut w.body, counted, levels, span) else { return true };
        self.kill(&assigned.0);
        self.set_local(&name, Some(Val { sym: int(values[trips]), ty }));

        let th = Ident::new(TH, span);
        let x = Ident::new(&name, span);
        let trips_lit = proc_macro2::Literal::usize_unsuffixed(trips);
        let table_expr = parse_expr(&self.body_text(&table), span, &mut self.errors);
        let mut invariants: Vec<Expr> = vec![
            parse_quote_spanned! {span=> 0 <= #k && #k <= #trips_lit },
            parse_quote_spanned! {span=> (#x as int) == #table_expr },
        ];
        // Without events in the body the thread is, in every iteration, where it was at
        // the entry. The invariant is still needed: a store takes the handle mutably.
        let h = head.clone().unwrap_or_else(|| self.c.clone());
        invariants.push(self.state_invariant(&h, span));
        if self.plan.is_some() && levels.block {
            invariants.push(self.no_stores_invariant(span));
        }
        let (flights_name, flights_kept) = self.flights_kept(span);
        invariants.extend(flights_kept);
        if let Some(inv) = &mut w.invariant {
            for mut user in inv.exprs.exprs.iter().cloned() {
                self.spec(&mut user);
                invariants.push(user);
            }
        }
        let cond = &w.cond;
        let guard: Expr = match level {
            None => (**cond).clone(),
            Some(Level::Block) => parse_quote_spanned! {span=> #th.uniform_block(#cond)},
            Some(Level::Warp) => parse_quote_spanned! {span=> #th.uniform_warp(#cond)},
        };
        let body = &w.body;
        *e = parse_quote_spanned! {span=> {
            let ghost mut #k: int = 0;
            #flights_name
            while #guard
                invariant
                    #(#invariants,)*
                decreases #trips_lit - #k,
            {
                #body
                proof {
                    #k = #k + 1;
                }
            }
        }};
        true
    }

    fn while_loop(&mut self, e: &mut Expr) {
        if self.literal_while(e) {
            return;
        }
        let Expr::While(w) = e else { return };
        let span = w.while_token.span();
        if let Some(l) = &w.label {
            self.unsupported(l.span(), Missing::EarlyExit, "a labelled loop");
        }
        let mut levels = Levels::of_expr(&w.cond);
        let lb = Levels::of_block(&w.body);
        levels.block |= lb.block;
        levels.warp |= lb.warp;
        if levels.any() {
            self.unsupported(
                span,
                Missing::WhileBarrier,
                "a barrier or warp collective inside a `while` loop; use `for v in lo..hi`",
            );
            return;
        }
        let mut assigned = Assigned::default();
        assigned.visit_expr(&w.cond);
        assigned.visit_block(&w.body);
        self.kill(&assigned.0);
        self.in_while += 1;
        // A condition the inference knows is over values the loop does not change, so it
        // holds throughout the body.
        let cond = self.expr(&mut w.cond).filter(|v| v.ty == Ty::Bool).map(|v| v.sym);
        let cond = cond.filter(named);
        if let Some(c) = &cond {
            self.path.push(c.clone());
        }
        // how often the body runs is not known, not even whether it runs
        self.maybe.push(Maybe::Loop);
        self.block(&mut w.body);
        self.maybe.pop();
        if cond.is_some() {
            self.path.pop();
        }
        self.in_while -= 1;
        self.kill(&assigned.0);
        let mut clauses: Vec<&mut Expr> = Vec::new();
        if let Some(c) = &mut w.invariant {
            clauses.extend(c.exprs.exprs.iter_mut());
        }
        if let Some(c) = &mut w.invariant_except_break {
            clauses.extend(c.exprs.exprs.iter_mut());
        }
        if let Some(c) = &mut w.invariant_ensures {
            clauses.extend(c.exprs.exprs.iter_mut());
        }
        if let Some(c) = &mut w.ensures {
            clauses.extend(c.exprs.exprs.iter_mut());
        }
        if let Some(c) = &mut w.decreases {
            clauses.extend(c.exprs.exprs.iter_mut());
        }
        let launch = format!("{}@.launch", TH);
        let tid = format!("{}@.tid", TH);
        let mut q = SpecQueries { launch: &launch, tid: Some(&tid), errors: Vec::new() };
        for c in clauses {
            q.visit_expr_mut(c);
        }
        self.errors.append(&mut q.errors);
        // The loop has no events, so the thread stays where it is. It has to be said: a store
        // in the body takes the handle mutably.
        let here = self.c.clone();
        let state = self.state_invariant(&here, span);
        match &mut w.invariant {
            Some(c) => c.exprs.exprs.push(state),
            None => {
                let carrier: Expr = parse_quote_spanned! {span=> while true invariant #state, {} };
                if let Expr::While(carrier) = carrier {
                    w.invariant = carrier.invariant;
                }
            }
        }
        // a kernel with copies: the ones in flight are the same throughout the loop
        let (flights_name, flights_kept) = self.flights_kept(span);
        if let Some(kept) = flights_kept {
            if let Some(c) = &mut w.invariant {
                c.exprs.exprs.push(kept);
            }
            let whole = e.clone();
            *e = parse_quote_spanned! {span=> {
                #flights_name
                #whole
            }};
        }
    }
}

fn is_return(e: &Expr) -> bool {
    matches!(e, Expr::Return(r) if r.expr.is_none())
}

/// An early exit at the top of the body, `if c { ..; return; } REST`, means: the rest runs
/// only when `c` is false. It is rewritten into exactly that, `if c { .. } else { REST }`, so
/// that the rest is analysed under the negated condition (and, if it contains a barrier, the
/// condition is required to be uniform like any other guard around a barrier). A `return`
/// anywhere else (inside a loop, in a nested branch) stays and is rejected by the walk.
///
/// Where the `if` has an `else`, the rest comes after it in the new `else`, and the `else`
/// that was written stays the block it is: what it binds ends with it, so a name of the rest
/// is the one it was. It is not searched for exits either. A `return` in it would have to
/// skip the rest as well, which no rewriting of the block alone does: it stays, and the walk
/// rejects it.
fn early_exits(stmts: Vec<Stmt>) -> Vec<Stmt> {
    let mut out = Vec::new();
    let mut iter = stmts.into_iter();
    while let Some(stmt) = iter.next() {
        match stmt {
            // a `return` that ends the body: nothing follows
            Stmt::Expr(e, _) if is_return(&e) => return out,
            Stmt::Expr(Expr::If(mut i), _)
                if matches!(i.then_branch.stmts.last(), Some(Stmt::Expr(e, _)) if is_return(e))
                    && !matches!(*i.cond, Expr::Let(_)) =>
            {
                i.then_branch.stmts.pop();
                i.then_branch.stmts = early_exits(std::mem::take(&mut i.then_branch.stmts));
                let rest: Vec<Stmt> = early_exits(iter.collect());
                let els: Expr = match i.else_branch.take() {
                    None => parse_quote!({ #(#rest)* }),
                    // (a block or another `if`: a statement of its own without a `;`)
                    Some((_, written)) => parse_quote!({ #written #(#rest)* }),
                };
                i.else_branch = Some((Default::default(), Box::new(els)));
                out.push(Stmt::Expr(Expr::If(i), None));
                return out;
            }
            other => out.push(other),
        }
    }
    out
}

/// The result of the inference: the protocol and the body rewritten against the model.
pub struct Inferred {
    pub protocol: Protocol,
    pub body: Block,
    /// Where the body is cut into functions that are verified one by one (`cuts_of`), in
    /// the order of the body.
    pub cuts: Vec<Cut>,
    /// The kernel's values (`crate::values`), or why the inference does not follow them.
    pub values: Result<Plan, NotFollowed>,
    /// The block phase in which every thread ends: the number of block barriers it executes.
    pub last_bp: Sym,
    /// The clauses of the launch contract, in the order written.
    pub contract: Vec<Clause>,
}

/// A place where the body of the kernel is cut in two, between two statements of the body's
/// own block. What comes before goes into a function of its own, and what comes after is
/// verified with what that function ensures in place of all it did: where the thread is in
/// its schedules, what it has stored since the last barrier and what it has in flight.
///
/// The places: after a block barrier at which the thread has no copy in flight (it has no
/// store of its own in the new block phase); after a loop that issued copies (they are in
/// flight); and after a wait that ended the copies of a loop (they are stores of the
/// thread).
#[derive(Clone, Debug)]
pub struct Cut {
    /// How many statements of the body come before.
    pub at: usize,
    /// The cut is after a block barrier.
    pub barrier: bool,
    /// Where the function before the cut ends, for its documentation.
    pub what: &'static str,
    /// Where the thread is in its phases and schedules after them, as a postcondition.
    pub state: Expr,
    /// What it has stored since the last barrier and what it has in flight, likewise.
    pub thread: Vec<Expr>,
    /// The statements before that what comes after repeats: each is a `let` of a value
    /// that is a function of the thread and the launch alone (`pure_let`), so it is the
    /// same value again, and nothing happens twice.
    pub repeat: Vec<usize>,
}

/// Is the value of the expression a function of the thread and the launch alone, with no
/// access to a buffer and no operation of the device? `names`: the locals that are.
fn pure_expr(e: &Expr, names: &BTreeSet<String>) -> bool {
    let tail = |b: &Block| match b.stmts.as_slice() {
        [Stmt::Expr(e, None)] => pure_expr(e, names),
        _ => false,
    };
    match e {
        Expr::Lit(_) => true,
        Expr::Path(p) if p.qself.is_none() => {
            p.path.get_ident().is_some_and(|i| names.contains(&i.to_string()))
        }
        Expr::Paren(p) => pure_expr(&p.expr, names),
        Expr::Unary(u) => pure_expr(&u.expr, names),
        Expr::Cast(c) => pure_expr(&c.expr, names),
        Expr::Binary(b) => pure_expr(&b.left, names) && pure_expr(&b.right, names),
        Expr::Call(c) => {
            c.args.is_empty()
                && matches!(
                    call_name(&c.func).as_deref(),
                    Some("thread_idx" | "block_idx" | "block_dim" | "grid_dim")
                )
        }
        Expr::If(i) => {
            pure_expr(&i.cond, names)
                && tail(&i.then_branch)
                && match &i.else_branch {
                    Some((_, e)) => match &**e {
                        Expr::Block(b) => tail(&b.block),
                        other => pure_expr(other, names),
                    },
                    None => false,
                }
        }
        _ => false,
    }
}

/// `let x = e;` or `let x: T = e;` with `x` not assignable and `e` a `pure_expr`: its name.
fn pure_let(stmt: &Stmt, names: &BTreeSet<String>) -> Option<String> {
    let Stmt::Local(local) = stmt else { return None };
    if local.ghost.is_some() || local.tracked.is_some() {
        return None;
    }
    let ident = |p: &Pat| match p {
        Pat::Ident(p) if p.by_ref.is_none() && p.mutability.is_none() && p.subpat.is_none() => {
            Some(p.ident.to_string())
        }
        _ => None,
    };
    let name = match &local.pat {
        Pat::Type(pt) => ident(&pt.pat)?,
        other => ident(other)?,
    };
    let init = local.init.as_ref()?;
    (init.diverge.is_none() && pure_expr(&init.expr, names)).then_some(name)
}

/// Is the statement `sync_threads();`?
fn is_block_barrier(stmt: &Stmt) -> bool {
    match stmt {
        Stmt::Expr(Expr::Call(c), _) => {
            c.args.is_empty() && call_name(&c.func).as_deref() == Some("sync_threads")
        }
        _ => false,
    }
}

/// Is the statement a call of the function `name`?
fn is_call(stmt: &Stmt, name: &str) -> bool {
    match stmt {
        Stmt::Expr(Expr::Call(c), _) => call_name(&c.func).as_deref() == Some(name),
        _ => false,
    }
}

/// A statement about the thread where the walk is (`TH`), as one about the thread when the
/// function returns: a postcondition.
fn at_exit(text: &str) -> String {
    of_thread(text, "final")
}

/// The same about the thread when the function is entered: a precondition.
fn at_call(text: &str) -> String {
    of_thread(text, "old")
}

fn of_thread(text: &str, when: &str) -> String {
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut out = String::with_capacity(text.len() + 64);
    let mut rest = text;
    while let Some(at) = rest.find(TH) {
        let end = at + TH.len();
        let whole = !rest[..at].chars().next_back().is_some_and(word)
            && !rest[end..].chars().next().is_some_and(word);
        // (`old(th__)` is the thread at the entry already)
        let entered = out.ends_with("old(") || rest[..at].ends_with("old(");
        out.push_str(&rest[..at]);
        if whole && !entered {
            out.push_str(&format!("{}({})", when, TH));
        } else {
            out.push_str(TH);
        }
        rest = &rest[end..];
    }
    out.push_str(rest);
    out
}

/// Does the name occur in the tokens?
fn names_any(tokens: proc_macro2::TokenStream, names: &BTreeSet<String>) -> bool {
    tokens.into_iter().any(|t| match t {
        proc_macro2::TokenTree::Ident(i) => names.contains(&i.to_string()),
        proc_macro2::TokenTree::Group(g) => names_any(g.stream(), names),
        _ => false,
    })
}

/// The cuts of a body (`Cut`). `plain`: the statements of the body as the author wrote them;
/// `walked`: as the walk left them, with what it added at the end; `marks`: where the walk
/// was after each of the author's statements.
///
/// A body is cut where the proofs after a barrier would otherwise be checked together with
/// everything the model says of the copies before it, which costs the solver many times
/// what either part costs alone (RFC 0014). So only after a copy; and only where the two
/// parts share nothing but the thread and the arguments of the kernel: a local that is
/// declared before and named after has to be one that the part after can compute again
/// (`Cut::repeat`). `params`: the arguments of the kernel.
///
/// The copies of loops are cut off twice more, for the same reason: the loops that issue
/// them from the commit and the wait, and those from the proof at the barrier. Each of
/// the three costs the solver a fraction of what they cost together, and with two nested
/// loops together they cost more than a limit can be set for.
fn cuts_of(
    plain: &[Stmt],
    walked: &[Stmt],
    marks: &[Mark],
    params: &BTreeSet<String>,
    errors: &mut Vec<Error>,
) -> Vec<Cut> {
    let mut cuts = Vec::new();
    if marks.len() != plain.len() {
        return cuts;
    }
    // the locals so far that are functions of the thread and the launch, the statements
    // that declare them, and the other names declared so far
    let (mut pure, mut repeat) = (params.clone(), Vec::new());
    let mut other: BTreeSet<String> = BTreeSet::new();
    // Where the walk was before the statement. And: since the last barrier of the body's
    // own block, no statement had a block barrier inside (after a loop with barriers the
    // walk knows the thread's stores as an iteration leaves them, and the loop may have
    // had none).
    let start = Mark {
        c: Counters::zero(),
        quiet: true,
        copies: false,
        flights: Some(Vec::new()),
        stored: Own::Nothing,
    };
    let mut straight = true;
    for (i, mark) in marks.iter().enumerate() {
        let before = if i == 0 { &start } else { &marks[i - 1] };
        if is_block_barrier(&plain[i]) {
            straight = true;
        } else if before.c.bp != mark.c.bp || before.c.bpc != mark.c.bpc {
            straight = false;
        }
        if let Stmt::Local(local) = &walked[i] {
            let mut bound = Bound::default();
            bound.visit_pat(&local.pat);
            match pure_let(&plain[i], &pure) {
                Some(name) if bound.0 == [name.clone()] => {
                    other.remove(&name);
                    pure.insert(name);
                    repeat.push(i);
                }
                _ => {
                    for name in bound.0 {
                        pure.remove(&name);
                        other.insert(name);
                    }
                }
            }
        }
        if i + 1 == plain.len() {
            continue;
        }
        let barrier = is_block_barrier(&plain[i]) && mark.quiet && mark.copies;
        // the copies of a loop are in flight now (the statement issued some of them), or
        // are stores of the thread now
        let waits = is_call(&plain[i], "cp_async_wait");
        let issued = !waits
            && !is_call(&plain[i], "cp_async_commit")
            && before.flights != mark.flights
            && mark.flights.as_ref().is_some_and(|f| !f.is_empty());
        let landed =
            waits && before.stored != mark.stored && matches!(mark.stored, Own::Copies { .. });
        let between =
            straight && (issued || landed) && mark.flights.is_some() && mark.stored != Own::Other;
        if !(barrier || between) {
            continue;
        }
        let c = &mark.c;
        let (Some(bp), Some(bpc), Some(wp), Some(wpc)) =
            (c.bp.as_int(), c.bpc.as_int(), c.wp.as_int(), c.wpc.as_int())
        else {
            continue;
        };
        if walked[i + 1..].iter().any(|stmt| names_any(quote::quote!(#stmt), &other)) {
            continue;
        }
        let text = format!(
            "final({th})@ == (State {{ bphase: ({bp}int) as nat, bpc: ({bpc}int) as nat, wphase: ({wp}int) as nat, wpc: ({wpc}int) as nat, ..old({th})@ }})",
            th = TH
        );
        let state = parse_expr(&text, plain[i].span(), errors);
        let no_store = format!("final({}).stores() == Map::<(nat, int), u32>::empty()", TH);
        let no_flight = format!("final({}).flights() == Map::<(nat, int), Flight>::empty()", TH);
        let mut thread: Vec<String> = Vec::new();
        match (&mark.stored, barrier) {
            // (a load after the cut of a cell that is none of these returns what the cell
            // held at the entry of the phase: the thread has no store of its own to it)
            (Own::Copies { cells, facts }, false) => {
                thread.push(at_exit(&format!(
                    "forall|d__: (nat, int)| #![trigger {th}.stores().contains_key(d__)] {th}.stores().contains_key(d__) ==> ({})",
                    cells.join(" || "),
                    th = TH
                )));
                thread.extend(facts.iter().map(|f| at_exit(f)));
            }
            _ => thread.push(no_store),
        }
        match (&mark.flights, barrier) {
            (Some(facts), false) if !facts.is_empty() => {
                thread.extend(facts.iter().map(|f| at_exit(f)))
            }
            _ => thread.push(no_flight),
        }
        let thread = thread.iter().map(|f| parse_expr(f, plain[i].span(), errors)).collect();
        let what = if barrier {
            "a block barrier"
        } else if issued {
            "where the copies of a loop are issued"
        } else {
            "the wait that ends the copies of a loop"
        };
        cuts.push(Cut { at: i + 1, barrier, what, state, thread, repeat: repeat.clone() });
    }
    cuts
}

/// The clauses of the launch contract that compare two sums of literals, of scalar
/// parameters and of their multiples by a literal: `1 <= n`, `2 * m < n + 1`.
fn contract_facts(kernel: &Kernel, scope: &HashMap<String, Slot>) -> Vec<Sym> {
    fn value(e: &Expr, scope: &HashMap<String, Slot>) -> Option<Sym> {
        match e {
            Expr::Paren(p) => value(&p.expr, scope),
            Expr::Lit(l) => match &l.lit {
                Lit::Int(i) => i.base10_parse::<i128>().ok().map(int),
                _ => None,
            },
            Expr::Path(_) => match scope.get(&local_name(e)?) {
                Some(Slot::Val(Some(v))) if v.ty != Ty::Bool && v.ty != Ty::F32 => {
                    Some(v.sym.clone())
                }
                _ => None,
            },
            Expr::Binary(b) => {
                let (x, y) = (value(&b.left, scope)?, value(&b.right, scope)?);
                match b.op {
                    BinOp::Add(_) => Some(add(x, y)),
                    BinOp::Mul(_) if x.as_int().is_some() || y.as_int().is_some() => {
                        Some(mul(x, y))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }
    let mut out = Vec::new();
    for r in &kernel.requires {
        let mut e: &Expr = r;
        while let Expr::Paren(p) = e {
            e = &p.expr;
        }
        let Expr::Binary(b) = e else { continue };
        let op = match b.op {
            BinOp::Lt(_) => CmpOp::Lt,
            BinOp::Le(_) => CmpOp::Le,
            BinOp::Gt(_) => CmpOp::Gt,
            BinOp::Ge(_) => CmpOp::Ge,
            BinOp::Eq(_) => CmpOp::Eq,
            _ => continue,
        };
        if let (Some(x), Some(y)) = (value(&b.left, scope), value(&b.right, scope)) {
            out.push(Sym::Cmp(op, Box::new(x), Box::new(y)));
        }
    }
    out
}

pub fn infer(kernel: &Kernel) -> Result<Inferred, Vec<Error>> {
    let mut scope: HashMap<String, Slot> = HashMap::new();
    for p in &kernel.params {
        let slot = match &p.kind {
            ParamKind::Buf => Slot::Buf,
            ParamKind::Scalar(Some(Ty::Bool)) => {
                Slot::Val(Some(Val { sym: Sym::Flag(p.name.to_string()), ty: Ty::Bool }))
            }
            ParamKind::Scalar(Some(Ty::F32)) => Slot::Float(Some(Val {
                sym: Sym::F(F::Param(p.name.to_string()), Vec::new()),
                ty: Ty::F32,
            })),
            ParamKind::Scalar(Some(ty)) => {
                Slot::Val(Some(Val { sym: Sym::Param(p.name.to_string()), ty: *ty }))
            }
            ParamKind::Scalar(None) => Slot::Val(None),
        };
        scope.insert(p.name.to_string(), slot);
    }
    for s in &kernel.shared {
        scope.insert(s.name.to_string(), Slot::Buf);
    }
    let mut body = kernel.body.clone();
    body.stmts = early_exits(std::mem::take(&mut body.stmts));
    let plain = body.stmts.clone();
    let mut stored = Stored::default();
    stored.visit_block(&body);
    let stored = Rc::new(stored.0);
    let (contract, contents, contract_errors) = contract_of(kernel, &stored);
    let contents = Rc::new(contents);
    let copies = CopyOps::of_block(&body).any();
    let facts: Rc<Vec<Sym>> = Rc::new(contract_facts(kernel, &scope));
    let walker = |scopes: Option<Rc<Vec<(String, Option<Scope>)>>>,
                  used: Option<Rc<BTreeSet<Sym>>>| Walker {
        kernel,
        proto: Protocol::default(),
        env: vec![scope.clone()],
        path: Vec::new(),
        maybe: Vec::new(),
        active: Vec::new(),
        c: Counters::zero(),
        block_sched: Vec::new(),
        warp_sched: Vec::new(),
        errors: Vec::new(),
        in_while: 0,
        fresh: 0,
        stored: stored.clone(),
        contents: contents.clone(),
        used,
        printed: Rc::new(RefCell::new(BTreeSet::new())),
        scoped_seq: 0,
        scoped_log: Vec::new(),
        scopes,
        value_mode: false,
        stored_now: HashSet::new(),
        landed_now: HashSet::new(),
        value_log: Vec::new(),
        value_refusal: None,
        plan: None,
        coverage: Vec::new(),
        phase_bufs: Vec::new(),
        own: Own::Nothing,
        copies,
        flights: Vec::new(),
        copy_sites: Vec::new(),
        copied: Vec::new(),
        staged_seen: 0,
        at_load: Vec::new(),
        depth: 0,
        marks: Vec::new(),
        top: 0,
        cut_at: Rc::new(Vec::new()),
        known: None,
        ends: HashMap::new(),
        cond_depth: 0,
        flat_loops: 0,
        loop_flights: None,
        in_round: 0,
        barrier_alone: None,
        types: HashMap::new(),
        capture: true,
        kept_out: Vec::new(),
        kept_depth: 0,
        accs: Vec::new(),
        accs_out: Vec::new(),
        round_log: Vec::new(),
        round_values: None,
        round_keeps: Vec::new(),
        round_seq: 0,
        learned: Vec::new(),
        facts: facts.clone(),
        lower_seq: 0,
        lower_log: Vec::new(),
        lowerings: None,
        carrying: None,
        looping: None,
        carried_out: None,
        shfl_seq: 0,
    };
    // Walk 1, on a copy: of the loads from cells the kernel may store to, which does a
    // barrier or a collective depend on, and for which interval is each of those named?
    let mut probe = walker(None, None);
    probe.block(&mut body.clone());
    probe.proto.block = std::mem::take(&mut probe.block_sched);
    probe.proto.warp = std::mem::take(&mut probe.warp_sched);
    let scopes = Rc::new(scopes_of(&probe));
    // Walk 2, on a copy: which loaded values does the result mention?
    let mut first = walker(Some(scopes.clone()), None);
    first.block(&mut body.clone());
    first.finish_copies();
    first.proto.block = std::mem::take(&mut first.block_sched);
    first.proto.warp = std::mem::take(&mut first.warp_sched);
    let mut used = first.printed.borrow().clone();
    loads_of(&first.proto, &mut used);
    // where the body will be cut, for the walk for values (`Walker::origin`)
    let params: BTreeSet<String> = kernel
        .params
        .iter()
        .map(|p| p.name.to_string())
        .chain(kernel.shared.iter().map(|s| s.name.to_string()))
        .collect();
    let cut_at: Rc<Vec<usize>> = Rc::new(
        cuts_of(&plain, &plain, &first.marks, &params, &mut Vec::new())
            .iter()
            .filter(|c| c.barrier)
            .map(|c| c.at)
            .collect(),
    );
    // The walk for values, on a copy: what does every store store, with every load named?
    let mut capture = true;
    let lowerings;
    let round_values;
    let all_sites: Rc<Known>;
    let plan = {
        let values = |capture: bool, known: Option<Rc<Known>>| {
            let mut v = walker(Some(scopes.clone()), None);
            v.value_mode = true;
            v.capture = capture;
            v.cut_at = cut_at.clone();
            v.known = known;
            v.block(&mut body.clone());
            v.finish_copies();
            v
        };
        // Does the place of an access, or whether it happens, depend on such a value?
        let reaches = |v: &Walker, what: &dyn Fn(&Sym) -> bool| {
            v.proto.sites.iter().any(|s| {
                s.index.as_ref().is_some_and(what)
                    || s.guards.iter().any(what)
                    || what(&s.bp)
                    || what(&s.wp)
                    || s.until.as_ref().is_some_and(what)
            }) || v
                .proto
                .binders
                .iter()
                .any(|b| b.lo.as_ref().is_some_and(what) || b.hi.as_ref().is_some_and(what))
        };
        let mut v = values(true, None);
        // A value that an invariant gives a local is one the protocol does not know. Where
        // an access is, or whether it happens, depends on it: the walk again, without.
        let kept = |s: &Sym| s.mentions(&|x| matches!(x, Sym::Spec(..)));
        if reaches(&v, &kept) {
            capture = false;
            v = values(false, None);
        }
        // A copy that is in flight where an iteration of a loop with barriers ends is
        // what a load of the next iteration finds, and the walk meets that load first:
        // the walk again, with every access and every copy of the body known.
        let crossing = |c: &Copied| v.proto.sites.get(c.sites[0]).is_some_and(|s| s.crosses);
        if v.copied.iter().any(crossing) {
            let known = Rc::new(Known {
                sites: v.proto.sites.clone(),
                copied: v.copied.clone(),
                binders: v.proto.binders.clone(),
            });
            v = values(capture, Some(known));
        }
        all_sites = Rc::new(Known {
            sites: v.proto.sites.clone(),
            copied: Vec::new(),
            binders: v.proto.binders.clone(),
        });
        lowerings = Rc::new(std::mem::take(&mut v.lower_log));
        round_values = Rc::new(std::mem::take(&mut v.round_log));
        let log: Vec<(usize, Option<(Sym, Ty)>)> = std::mem::take(&mut v.value_log)
            .into_iter()
            .map(|(site, value)| (site, value.map(|x| (x.sym, x.ty))))
            .collect();
        let refused = v.value_refusal.take();
        values::plan(
            kernel,
            &first.proto,
            &first.c.bp,
            &v.proto,
            &log,
            v.errors.is_empty(),
            refused,
        )
    };
    if let Ok(p) = &plan {
        used.extend(p.loads.iter().cloned());
    }
    // Walk 3: the same, with the proof at each load of one of those values.
    let mut w = walker(Some(scopes), Some(Rc::new(used)));
    w.capture = capture;
    w.lowerings = Some(lowerings);
    w.plan = plan.as_ref().ok().cloned().map(Rc::new);
    w.round_values = w.plan.as_ref().map(|_| round_values);
    // (for the line of a copy that the body issues after the load that reads it)
    w.known = Some(all_sites);
    w.block(&mut body);
    w.finish_copies();
    w.proto.async_copies = copies;
    if copies {
        // The model asks that the thread ends with no copy in flight. Where the walk has
        // one in flight under a condition, this is the step from "no cell has one" to it.
        let span = kernel.name.span();
        let none = parse_expr(
            &format!(
                "(forall|d__: (nat, int)| #![trigger {th}.flights().contains_key(d__)] !{th}.flights().contains_key(d__)) ==> {th}.flights() =~= Map::<(nat, int), Flight>::empty()",
                th = TH
            ),
            span,
            &mut w.errors,
        );
        if let Some(Stmt::Expr(_, semi @ None)) = body.stmts.last_mut() {
            *semi = Some(Default::default());
        }
        body.stmts.push(parse_quote_spanned! {span=> proof { assert(#none); } });
    }
    if w.plan.is_some() {
        // the promise of the last phase
        let span = kernel.name.span();
        let phase = w.c.bp.clone();
        let keeps = w.keeps_promise(&phase, span);
        if let Some(Stmt::Expr(_, semi @ None)) = body.stmts.last_mut() {
            *semi = Some(Default::default());
        }
        body.stmts.push(parse_quote_spanned! {span=> #keeps });
    }
    let _ = w.kernel;
    w.errors.extend(contract_errors);
    if !w.errors.is_empty() {
        return Err(w.errors);
    }
    w.proto.block = std::mem::take(&mut w.block_sched);
    w.proto.warp = std::mem::take(&mut w.warp_sched);
    let last_bp = w.c.bp.clone();
    let mut errors = Vec::new();
    let cuts = cuts_of(&plain, &body.stmts, &w.marks, &params, &mut errors);
    if !errors.is_empty() {
        return Err(errors);
    }
    Ok(Inferred { protocol: w.proto, body, cuts, values: plan, last_bp, contract })
}
