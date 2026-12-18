//! What a kernel computes (RFC 0007): from the stores of the body to the promise of
//! every block phase (`Protocol::next` of the model) and to what `launch` tells the host.
//!
//! The inference walks the body once more, with every load named by the memory it reads: a
//! load from a buffer nobody stores to is `Sym::Load`, as in the protocol, and a load from
//! any other buffer is `Sym::At`, the cell in the block's view of memory at the entry of the
//! block phase. The value of a store is then an expression over the launch, the thread and
//! those names. From the stores this module decides whether the kernel is one whose values
//! it can follow (`plan`; if it is not, the reason is a `NotFollowed`, of one of a few
//! kinds), and if so works out, for every store to a buffer argument, the cell on the device
//! after the launch in terms of the device before: it follows every `Sym::At` back to the
//! store of an earlier phase that it reads, and substitutes that store's value for the
//! thread that made it.
//!
//! A loop with barriers has a block phase per iteration: the phase of a store in it depends
//! on the loop variable, and so does the name of what it loads. The promise of such a phase
//! is stated like any other. What the rounds add up to is not derived: it is an induction,
//! which the author states in an `ensures` and proves. For that proof this module says, for
//! every buffer, how a cell gets its value in a block phase (`Transition`): which store
//! stores to it, in which iteration and from which thread.
//!
//! Nothing here is trusted. What it finds is emitted as specification functions, lemmas and
//! proofs (`crate::emit`), and Verus checks them against the model.

use crate::infer::{Ev, Maybe, Mode, Protocol, Sched};
use crate::kernel::{Kernel, ParamKind};
use crate::mma::Mma;
use crate::sym::{self, CmpOp, F, Sym, Ty, cmp, int, simp};
use std::collections::BTreeSet;
use std::fmt;

/// One store of the body.
#[derive(Clone, Debug)]
pub struct Store {
    /// Its write site in the protocol.
    pub site: usize,
    pub buf: String,
    /// The block phase of the store: a constant, or in a loop with barriers a value that
    /// depends on the variable of the loop. An asynchronous copy is the thread's store in the
    /// block phase of the wait that ends it.
    pub bp: Sym,
    /// The first block phase in which the cell is the storing thread's: `bp`, and for an
    /// asynchronous copy the block phase of its issue.
    pub from: Sym,
    pub index: Sym,
    pub guards: Vec<Sym>,
    /// The variables of the counted loops around the store (indices into the protocol's
    /// binders): none, the one variable of a plain `for` loop without barriers, or the
    /// variable of a loop with barriers.
    pub binders: Vec<usize>,
    /// The one of `binders` that is the variable of a loop with barriers: the block phase of
    /// the store depends on it.
    pub round: Option<usize>,
    /// What the storing thread stores, every load named by the memory it reads.
    pub value: Sym,
    /// The buffer is an argument of the kernel (a global buffer), not a shared array.
    pub param: bool,
    /// An asynchronous copy.
    pub copy: bool,
    /// A copy that is in flight where a loop with barriers begins or ends an iteration
    /// (`Site::crosses`): what it carries is then said wherever it is in flight.
    pub crossing: bool,
}

/// One step of the proof that a cell holds a value after the launch.
#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    /// Thread `thread` stored to cell `index` of `buf` in block phase `bp`, at write site
    /// `site` (in the iteration `vars` of the loops around it), and is the only thread of
    /// the block that may have: the cell holds the value of that store when the phase ends.
    Stored { site: usize, buf: String, bp: Sym, thread: Sym, index: Sym, vars: Vec<Sym> },
    /// No thread of the block stores to `buf` in block phase `bp`: the cell is unchanged.
    Kept { buf: String, bp: i128, index: Sym },
    /// Threads of the block store to `buf` in block phase `bp`, and none of them to cell
    /// `index`, by what the kernel's contract says of the buffers that name the cells (two
    /// pages that two tables name, and a clause that they differ): the cell is unchanged.
    /// The lemma proves it of the contract; of a kernel whose contract does not say so, the
    /// lemma fails with a message of its own.
    Untouched { buf: String, bp: i128, index: Sym },
}

/// A store to a buffer argument: what the device holds in its cell after the launch.
#[derive(Clone, Debug)]
pub struct Output {
    /// Index into `Plan::stores`.
    pub store: usize,
    /// When the clause applies, for the storing thread `Sym::Tid`: the conditions of the
    /// store, and that the cells it loaded from were stored to by a thread of the block.
    /// Over the device before the launch, as `index`, `guards` and `value` are: a cell of a
    /// buffer nobody stores to that the kernel names by the launch (`Sym::Load`) is that cell
    /// of the device (`Sym::Mem`).
    pub stored: Vec<Sym>,
    /// The index of the cell.
    pub index: Sym,
    /// The conditions of the store.
    pub guards: Vec<Sym>,
    /// The value.
    pub value: Sym,
    pub steps: Vec<Step>,
    /// The expressions of loop invariants in the value (`Sym::Spec`), each as the kernel
    /// has it, for the thread that holds it, and as the host has it. They differ in how
    /// they name a cell before the launch; where that is inside a closure, the lemma says
    /// that the two closures are the same function.
    pub same: Vec<(Sym, Sym)>,
    /// The floats, over the device before the launch, that a store of the kernel stored as
    /// their bits and a load read back as a float (RFC 0011): for each the lemma calls
    /// the model's lemma that a float is the float of its bits.
    pub floats: Vec<Sym>,
}

/// In a `Transition`: the block phase that the block enters (`Sym::Var(PHASE)`) and the
/// index of the cell (`Sym::Var(CELL)`). They are not loop variables of the protocol.
pub const PHASE: usize = usize::MAX - 1;
pub const CELL: usize = usize::MAX;

/// One store to a buffer, as the proof of an `ensures` needs it: cell `Sym::Var(CELL)` holds
/// the value of this store when the block enters block phase `Sym::Var(PHASE)` if thread
/// `thread` executes the store, in iteration `round` of its loop with barriers, in the block
/// phase before, at that cell.
#[derive(Clone, Debug)]
pub struct Case {
    /// Index into `Plan::stores`.
    pub store: usize,
    pub thread: Sym,
    pub round: Option<Sym>,
    /// The iterations of the loops without barriers around the store, by variable
    /// (`origins`; a `Transition` has no store in such a loop).
    pub flat: Vec<(usize, Sym)>,
}

/// How the cells of one buffer get their values, block phase by block phase: the stores to
/// it, each solved for the thread and the iteration that store to a given cell in a given
/// phase. `Err`: a store for which they are not found, with the reason.
#[derive(Clone, Debug)]
pub struct Transition {
    pub buf: String,
    pub param: bool,
    pub cases: Result<Vec<Case>, String>,
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub stores: Vec<Store>,
    /// The loads from buffers nobody stores to that a stored value mentions: the body shows
    /// at each of them that it is that value.
    pub loads: BTreeSet<Sym>,
    /// The number of block barriers: the last block phase.
    pub last: Sym,
    /// The stores to buffer arguments for which the cell after the launch is derived.
    pub outputs: Vec<Output>,
    /// The other stores to buffer arguments (indices into `stores`), with the reason: the
    /// launch says of their cells what an `ensures` of the kernel says, and nothing else.
    pub underived: Vec<(usize, NotFollowed)>,
    /// For the proof of an `ensures`: one per buffer the kernel stores to.
    pub transitions: Vec<Transition>,
    /// The multiply-accumulates of the tensor cores (RFC 0012), with what the kernel
    /// says every lane supplies to each (`Mma::words`), from the walk for values.
    pub mmas: Vec<Mma>,
    /// The loads of a cell of a copy of 16 bytes that depends on the thread (RFC 0015), from
    /// the walk for values.
    pub staged: Vec<crate::mma::Staged>,
    /// The locals that a loop carries from one iteration to the next, with what each holds
    /// at the head of an iteration (RFC 0015, stage 3), from the walk for values.
    pub carried: Option<crate::mma::Carried>,
}

/// The kinds of reason why the values of a kernel are not followed. The code of a kind is
/// stable: a sentence may be reworded and a reason added, a code keeps its spelling and what
/// it stands for. It is for the tools that count or select kernels by the reason
/// (`gpu-kernel followed` prints it).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// Not a property of the kernel: the walk for values did not get through the body, or
    /// did not see what the protocol has.
    Internal,
    /// The block barriers are not a constant number of barriers outside every branch and
    /// loop, or a store is in a phase that is not a constant.
    BarrierCount,
    /// The kernel has a warp barrier.
    WarpBarrier,
    /// Where or whether an access happens depends on a value loaded from a buffer the kernel
    /// stores to; for a store, on any loaded value.
    MemoryDependentAccess,
    /// Where or whether a store happens is a value the inference does not know, for another
    /// reason than memory.
    UnknownAccess,
    /// A store in a loop, other than in one plain `for` loop whose iterations store to
    /// different cells.
    StoreInLoop,
    /// The value of a store is not known, or mentions something that is not followed.
    StoreValue,
    /// Two stores to one buffer argument, or to one shared array in one block phase. (Not
    /// the stores of a thread in one block phase, outside every loop, at indices that differ
    /// by a constant: those are stores to different cells, each with its own promise.)
    SeveralStores,
    /// A stored value mentions a load, and the one store of an earlier block phase that
    /// the cell has its value from is not found.
    LoadOrigin,
    /// A store in a block phase that does not lie inside one iteration of a loop with
    /// barriers, or outside the loop: it begins before the loop, or an iteration leaves it
    /// to the next.
    PhaseAcrossLoop,
}

impl Kind {
    /// The name of the kind in what tools print and read.
    pub fn code(self) -> &'static str {
        match self {
            Kind::Internal => "internal",
            Kind::BarrierCount => "barrier-count",
            Kind::WarpBarrier => "warp-barrier",
            Kind::MemoryDependentAccess => "memory-dependent-access",
            Kind::UnknownAccess => "unknown-access",
            Kind::StoreInLoop => "store-in-loop",
            Kind::StoreValue => "store-value",
            Kind::SeveralStores => "several-stores",
            Kind::LoadOrigin => "load-origin",
            Kind::PhaseAcrossLoop => "phase-across-loop",
        }
    }
}

/// Why the values of a kernel are not followed: a reason, of one kind. It displays as the
/// sentence that the documentation of the kernel's `launch` has for it ("the kernel has
/// REASON").
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NotFollowed {
    pub kind: Kind,
    sentence: String,
}

impl NotFollowed {
    pub(crate) fn new(kind: Kind, sentence: impl Into<String>) -> NotFollowed {
        NotFollowed { kind, sentence: sentence.into() }
    }

    /// The code of its kind.
    pub fn code(&self) -> &'static str {
        self.kind.code()
    }
}

impl fmt::Display for NotFollowed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.sentence)
    }
}

fn has_warp_sync(items: &[Sched]) -> bool {
    items.iter().any(|it| match it {
        Sched::Ev(ev) => *ev == Ev::WarpSync,
        Sched::If { then, els, .. } => has_warp_sync(then) || has_warp_sync(els),
        Sched::Loop { body, .. } => has_warp_sync(body),
    })
}

/// Does the value depend on memory in another way than through cells of buffers that the
/// kernel never stores to (`Sym::Load`, also one at an index that is such a load)? Such a cell
/// has one value for the whole launch, the one the device held before it.
fn beyond_the_launch(s: &Sym) -> bool {
    s.mentions(&|x| {
        matches!(
            x,
            Sym::BlockLoad(..) | Sym::WarpLoad(..) | Sym::At(..) | Sym::Mem(..) | Sym::Spec(..)
        )
    })
}

/// The value `v` of thread `Sym::Tid`, for the thread `thread`.
pub(crate) fn at_thread(v: &Sym, thread: &Sym) -> Sym {
    v.replace(&|x| match x {
        Sym::Tid => Some(thread.clone()),
        Sym::Warp => Some(simp(Sym::Div(Box::new(thread.clone()), Box::new(int(32))))),
        _ => None,
    })
}

struct Resolver<'a> {
    stores: &'a [Store],
    /// The bounds of every loop variable of the protocol.
    bounds: &'a [(Option<Sym>, Option<Sym>)],
    is_param: &'a dyn Fn(&str) -> bool,
    steps: Vec<Step>,
    conds: Vec<Sym>,
    same: Vec<(Sym, Sym)>,
    floats: Vec<Sym>,
}

impl Resolver<'_> {
    fn step(&mut self, s: Step) {
        if !self.steps.contains(&s) {
            self.steps.push(s);
        }
    }

    fn cond(&mut self, c: Sym) {
        if c != Sym::Bool(true) && !self.conds.contains(&c) {
            self.conds.push(c);
        }
    }

    /// `v`, a value of thread `thread`, over the device before the launch.
    fn value(&mut self, v: &Sym, thread: &Sym) -> Result<Sym, NotFollowed> {
        let v = at_thread(v, thread);
        self.host(&v)
    }

    fn host(&mut self, v: &Sym) -> Result<Sym, NotFollowed> {
        let r =
            |s: &Sym, me: &mut Self| -> Result<Box<Sym>, NotFollowed> { Ok(Box::new(me.host(s)?)) };
        let out = match v {
            Sym::Load(buf, i) => Sym::Mem(buf.clone(), r(i, self)?),
            Sym::At(buf, i, bp) => {
                // The phases of the load and of the stores to the buffer are constants, or
                // the cell is not followed back: through a loop with barriers that is an
                // induction.
                let rounds = || {
                    NotFollowed::new(
                        Kind::LoadOrigin,
                        format!(
                            "a load from `{}`, which the kernel stores to, in or after a loop with barriers (what a cell holds across the rounds is for an `ensures` to say)",
                            buf
                        ),
                    )
                };
                let Some(p) = bp.as_int() else { return Err(rounds()) };
                let i = (**i).clone();
                let mut to_buf: Vec<(&Store, i128, i128)> = Vec::new();
                for s in self.stores.iter().filter(|s| s.buf == *buf) {
                    match (s.from.as_int(), s.bp.as_int()) {
                        (Some(from), Some(at)) => to_buf.push((s, from, at)),
                        _ => return Err(rounds()),
                    }
                }
                // what the cell of a copy in flight holds is not followed
                if to_buf.iter().any(|(_, from, at)| *from < p && p <= *at) {
                    return Err(NotFollowed::new(
                        Kind::LoadOrigin,
                        format!(
                            "a load from `{}` in a block phase at whose entry a copy to it is in flight",
                            buf
                        ),
                    ));
                }
                let source = to_buf
                    .iter()
                    .filter(|(_, _, at)| *at < p)
                    .max_by_key(|(_, _, at)| *at)
                    .map(|(s, _, at)| (*s, *at));
                match source {
                    None => {
                        if !(self.is_param)(buf) {
                            return Err(NotFollowed::new(
                                Kind::LoadOrigin,
                                format!(
                                    "a load from the shared array `{}` that no store of an earlier block phase precedes",
                                    buf
                                ),
                            ));
                        }
                        for q in 0..p {
                            self.step(Step::Kept { buf: buf.clone(), bp: q, index: i.clone() });
                        }
                        // (the index may be loaded through a table that nobody stores to:
                        // the host names that cell by the device, as it names this one)
                        Sym::Mem(buf.clone(), Box::new(self.host(&i)?))
                    }
                    Some((_, at)) => {
                        // The stores of that block phase (several of a thread are stores to
                        // different cells: the four cells of a copy of 16 bytes are such).
                        // The one whose index names a thread for this cell, and for a store
                        // in a loop an iteration of the loop.
                        let there: Vec<&Store> = to_buf
                            .iter()
                            .filter(|(_, _, a)| *a == at)
                            .map(|(s, _, _)| *s)
                            .collect();
                        let mut named: Vec<(&Store, Sym, Vec<(usize, Sym)>)> = Vec::new();
                        for s in &there {
                            if s.binders.is_empty() {
                                if let Some(w) = sym::thread_of(&s.index, &i) {
                                    named.push((*s, w, Vec::new()));
                                }
                            } else if s.round.is_none() {
                                let Some((w, rs)) =
                                    sym::thread_and_iterations_of(&s.index, &s.binders, &i)
                                else {
                                    continue;
                                };
                                // iterations of the loops, as far as the bounds say
                                let rs: Vec<Sym> = rs.into_iter().map(int).collect();
                                let mut inside = true;
                                for (b, r) in s.binders.iter().zip(&rs) {
                                    let (lo, hi) = self.bounds[*b].clone();
                                    let conds = [
                                        lo.map(|lo| simp(cmp(CmpOp::Le, lo, r.clone()))),
                                        hi.map(|hi| simp(cmp(CmpOp::Lt, r.clone(), hi))),
                                    ];
                                    inside &=
                                        conds.iter().flatten().all(|c| *c != Sym::Bool(false));
                                }
                                if inside {
                                    named.push((
                                        *s,
                                        w,
                                        s.binders.iter().copied().zip(rs).collect(),
                                    ));
                                }
                            }
                        }
                        // A cell that a buffer nobody stores to names (a page that a table
                        // names): whether a thread of the block stored to it depends on what
                        // that buffer holds. One answer is chosen, by how the stores of the
                        // phase name their cells. As this load does, for some thread: that
                        // thread's store, below. Through such a buffer too, and otherwise:
                        // the cell is taken for one that no thread of the block stored to
                        // there, and holds what it held when the block entered the phase.
                        // The lemma proves that of the kernel's contract
                        // (`Step::Untouched`); a kernel whose contract does not say it is
                        // rejected there.
                        let table = |x: &Sym| x.mentions(&|y| matches!(y, Sym::Load(..)));
                        let as_a_store = matches!(named.as_slice(), [(_, w, _)] if !table(w));
                        if table(&i) && !as_a_store && there.iter().any(|s| table(&s.index)) {
                            if !(self.is_param)(buf) || there.iter().any(|s| s.copy) {
                                return Err(NotFollowed::new(
                                    Kind::LoadOrigin,
                                    format!(
                                        "a load from `{}` at an index loaded from another buffer, where the stores to `{}` of the block phase before name their cells by other loads (of a shared array, or after a copy: what a cell holds that no thread of the block stored to is not followed)",
                                        buf, buf
                                    ),
                                ));
                            }
                            self.step(Step::Untouched {
                                buf: buf.clone(),
                                bp: at,
                                index: i.clone(),
                            });
                            for q in (at + 1)..p {
                                self.step(Step::Kept { buf: buf.clone(), bp: q, index: i.clone() });
                            }
                            return self.host(&Sym::At(
                                buf.clone(),
                                Box::new(i),
                                Box::new(int(at)),
                            ));
                        }
                        let in_loop = there.iter().any(|s| !s.binders.is_empty());
                        let (s, w, iterations) = match named.as_slice() {
                            [one] => one.clone(),
                            _ if there.len() > 1 => {
                                return Err(NotFollowed::new(
                                    Kind::LoadOrigin,
                                    format!(
                                        "a load from `{}` after several stores of a thread to it in one block phase (which of them stored to the cell is not found: the index of the load is not the index of one of them for some thread, with the others a constant away)",
                                        buf
                                    ),
                                ));
                            }
                            _ if in_loop => {
                                return Err(NotFollowed::new(
                                    Kind::LoadOrigin,
                                    format!(
                                        "a load from `{}` after a store to it in a loop (which iteration of which thread stored to the cell is not found: the index of the store is not `m * thread_idx() + a * v + e` for the loop variable `v` and constants `a < m`, with the load written as `m * w + c` for a constant `c`)",
                                        buf
                                    ),
                                ));
                            }
                            _ => {
                                return Err(NotFollowed::new(
                                    Kind::LoadOrigin,
                                    format!(
                                        "a load from `{}`: the thread that stored to the cell is not found (the index of the store is not `e + thread_idx()`, nor `m * thread_idx() + e` with the load written as `m * w + e`)",
                                        buf
                                    ),
                                ));
                            }
                        };
                        // what the store has for that thread and that iteration
                        let there_at = |x: &Sym| {
                            let x = x.replace(&|y| match y {
                                Sym::Var(v) => {
                                    iterations.iter().find(|(b, _)| b == v).map(|(_, r)| r.clone())
                                }
                                _ => None,
                            });
                            at_thread(&x, &w)
                        };
                        // (the thread may be named by a cell of a buffer nobody stores to)
                        let on_host = self.host(&w)?;
                        self.cond(cmp(CmpOp::Le, int(0), on_host.clone()));
                        self.cond(cmp(CmpOp::Lt, on_host, Sym::Bdim));
                        for (b, r) in &iterations {
                            let (lo, hi) = self.bounds[*b].clone();
                            if let Some(lo) = lo {
                                let lo = self.host(&there_at(&lo))?;
                                self.cond(cmp(CmpOp::Le, lo, r.clone()));
                            }
                            if let Some(hi) = hi {
                                let hi = self.host(&there_at(&hi))?;
                                self.cond(cmp(CmpOp::Lt, r.clone(), hi));
                            }
                        }
                        for g in &s.guards {
                            let g = self.host(&there_at(g))?;
                            self.cond(g);
                        }
                        self.step(Step::Stored {
                            site: s.site,
                            buf: buf.clone(),
                            bp: int(at),
                            thread: w.clone(),
                            index: i.clone(),
                            vars: iterations.iter().map(|(_, r)| r.clone()).collect(),
                        });
                        for q in (at + 1)..p {
                            self.step(Step::Kept { buf: buf.clone(), bp: q, index: i.clone() });
                        }
                        return self.host(&there_at(&s.value));
                    }
                }
            }
            Sym::Spec(template, args) => {
                // What the invariant of a loop says a local holds. A cell before the launch
                // is the device's; a cell at the entry of a block phase is not followed
                // back from here. Not so the cells of a buffer argument when the block
                // starts, as the result of a multiply-accumulate has them (a function of
                // the cell, `mma::Sig::prefix`): they are the device's before the launch.
                let mut template = template.clone();
                for s in self.stores.iter().filter(|s| (self.is_param)(&s.buf)) {
                    let (in_kernel, on_host) = crate::mma::entry_closures(&s.buf);
                    template = template.replace(&in_kernel, &on_host);
                }
                let template = &template;
                if sym::template_has(template, sym::AT) {
                    return Err(NotFollowed::new(
                        Kind::LoadOrigin,
                        "a local that a loop invariant names by `entry(..)[..]` (what a cell holds when the block enters a block phase is for an `ensures` to say)",
                    ));
                }
                let mut on_host = Vec::new();
                for a in args {
                    on_host.push(self.host(a)?);
                }
                let out =
                    Sym::Spec(sym::template_rename(template, sym::STABLE, sym::BEFORE), on_host);
                if !self.same.iter().any(|(k, _)| k == v) {
                    self.same.push((v.clone(), out.clone()));
                }
                out
            }
            Sym::F(kind, args) => {
                let mut on_host = Vec::new();
                for a in args {
                    on_host.push(self.host(a)?);
                }
                // the cell held the bits of a float: reading them as a float gives it back
                if let (F::OfBits, [Sym::Bits(f)]) = (kind, on_host.as_slice()) {
                    if !self.floats.contains(f) {
                        self.floats.push((**f).clone());
                    }
                }
                Sym::F(kind.clone(), on_host)
            }
            Sym::Bits(a) => Sym::Bits(r(a, self)?),
            Sym::Bf16(a) => Sym::Bf16(r(a, self)?),
            Sym::Pack16(a, b) => Sym::Pack16(r(a, self)?, r(b, self)?),
            Sym::Add(a, b) => Sym::Add(r(a, self)?, r(b, self)?),
            Sym::Sub(a, b) => Sym::Sub(r(a, self)?, r(b, self)?),
            Sym::Mul(a, b) => Sym::Mul(r(a, self)?, r(b, self)?),
            Sym::Div(a, b) => Sym::Div(r(a, self)?, r(b, self)?),
            Sym::Mod(a, b) => Sym::Mod(r(a, self)?, r(b, self)?),
            Sym::Wrap(op, ty, a, b) => Sym::Wrap(*op, *ty, r(a, self)?, r(b, self)?),
            Sym::Cmp(op, a, b) => Sym::Cmp(*op, r(a, self)?, r(b, self)?),
            Sym::Flt(a, b) => Sym::Flt(r(a, self)?, r(b, self)?),
            Sym::And(a, b) => Sym::And(r(a, self)?, r(b, self)?),
            Sym::Or(a, b) => Sym::Or(r(a, self)?, r(b, self)?),
            Sym::Not(a) => Sym::Not(r(a, self)?),
            Sym::Ite(c, a, b) => Sym::Ite(r(c, self)?, r(a, self)?, r(b, self)?),
            other => other.clone(),
        };
        Ok(simp(out))
    }
}

/// Can the values of this kernel be followed? If so, the plan; if not, why not (it is said
/// in the documentation of the kernel's `launch`, which then says of the buffers the kernel
/// stores to nothing, and of every other buffer that it holds what it held).
///
/// `proto`: the protocol. `last_bp`: the block phase at the end of the body. `shadow`: the
/// protocol of the walk for values, in which a load from a buffer the kernel stores to has
/// a name; `log`: what that walk found for the value of every store, by write site;
/// `clean`: it reported no error; `refused`: what that walk met that is not followed.
pub fn plan(
    kernel: &Kernel,
    proto: &Protocol,
    last_bp: &Sym,
    shadow: &Protocol,
    log: &[(usize, Option<(Sym, Ty)>)],
    clean: bool,
    refused: Option<NotFollowed>,
) -> Result<Plan, NotFollowed> {
    if !clean {
        return Err(NotFollowed::new(
            Kind::Internal,
            "the inference could not follow the body with loaded values named",
        ));
    }
    if let Some(why) = refused {
        return Err(why);
    }
    let last = last_bp.clone();
    // The barriers are outside every branch, and in loops that are in no other loop. Then
    // the block phase of a store is a constant or `c * v + d` for the variable `v` of its
    // loop, and (with what the walk checked: no store in a phase that reaches across the
    // head or the end of an iteration) two stores are in one block phase exactly if their
    // phases are the same expression.
    let mut rounds_loop = false;
    for item in &proto.block {
        match item {
            Sched::Ev(_) => {}
            Sched::Loop { body, .. } if body.iter().all(|s| matches!(s, Sched::Ev(_))) => {
                rounds_loop = true;
            }
            Sched::Loop { .. } => {
                return Err(NotFollowed::new(
                    Kind::BarrierCount,
                    "a branch or a loop with barriers inside a loop with barriers",
                ));
            }
            Sched::If { .. } => {
                return Err(NotFollowed::new(
                    Kind::BarrierCount,
                    "a barrier or a declared-uniform condition inside a branch",
                ));
            }
        }
    }
    if has_warp_sync(&proto.warp) {
        return Err(NotFollowed::new(
            Kind::WarpBarrier,
            "a warp barrier (what a cell holds across one is not derived yet)",
        ));
    }
    if shadow.sites.len() != proto.sites.len() {
        return Err(NotFollowed::new(
            Kind::Internal,
            "internal: the walk for values saw other accesses",
        ));
    }
    for (a, b) in proto.sites.iter().zip(&shadow.sites) {
        if a.mode != b.mode || a.buf != b.buf {
            return Err(NotFollowed::new(
                Kind::Internal,
                "internal: the walk for values saw other accesses",
            ));
        }
        if a.index != b.index
            || a.guards != b.guards
            || a.binders != b.binders
            || a.bp != b.bp
            || a.wp != b.wp
            || a.until != b.until
        {
            return Err(NotFollowed::new(
                Kind::MemoryDependentAccess,
                format!(
                    "an access to `{}` whose place or condition depends on a value loaded from a buffer the kernel stores to",
                    a.buf
                ),
            ));
        }
    }
    // A multiply-accumulate is where the protocol has it in the schedule of its warp, or
    // what the kernel says of its words would be about another place.
    if shadow.mmas.len() != proto.mmas.len() {
        return Err(NotFollowed::new(
            Kind::Internal,
            "internal: the walk for values saw other accesses",
        ));
    }
    for (a, b) in proto.mmas.iter().zip(&shadow.mmas) {
        if a.pos != b.pos || a.guards != b.guards {
            return Err(NotFollowed::new(
                Kind::MemoryDependentAccess,
                "a multiply-accumulate whose place in the schedule of its warp depends on a value loaded from a buffer the kernel stores to",
            ));
        }
    }
    let is_param = |b: &str| kernel.params.iter().any(|p| p.kind == ParamKind::Buf && p.name == b);
    let mut stores: Vec<Store> = Vec::new();
    for s in proto.sites.iter().filter(|s| s.mode == Mode::Write) {
        // The loops around the store: one with barriers (the block phase of the store
        // depends on its variable), or one plain `for` loop without barriers, of which two
        // iterations store to two cells.
        let in_phase = |b: &usize| s.bp.mentions(&|x| matches!(x, Sym::Var(v) if v == b));
        let rounds: Vec<usize> = s.binders.iter().copied().filter(|b| in_phase(b)).collect();
        let flat: Vec<usize> = s.binders.iter().copied().filter(|b| !in_phase(b)).collect();
        let round = match rounds.as_slice() {
            [] => None,
            [r] if flat.is_empty() => {
                let binder = &proto.binders[*r];
                let steps = matches!(sym::var_coeff(&s.bp, *r), Some(c) if c > 0);
                if binder.lo.is_none() || binder.hi.is_none() || !steps {
                    return Err(NotFollowed::new(
                        Kind::StoreInLoop,
                        format!(
                            "a store to `{}` inside a loop with barriers whose bounds the inference does not know",
                            s.buf
                        ),
                    ));
                }
                Some(*r)
            }
            // (the copies of a loop without barriers in an iteration of a loop with
            // barriers: the fetch of a tile, RFC 0015)
            [r] if s.until.is_some() && s.bp.as_int().is_none() => {
                let binder = &proto.binders[*r];
                let steps = matches!(sym::var_coeff(&s.bp, *r), Some(c) if c > 0);
                if binder.lo.is_none() || binder.hi.is_none() || !steps {
                    return Err(NotFollowed::new(
                        Kind::StoreInLoop,
                        format!(
                            "a store to `{}` inside a loop with barriers whose bounds the inference does not know",
                            s.buf
                        ),
                    ));
                }
                Some(*r)
            }
            [_] => {
                return Err(NotFollowed::new(
                    Kind::StoreInLoop,
                    format!(
                        "a store to `{}` inside a loop that is inside a loop with barriers",
                        s.buf
                    ),
                ));
            }
            _ => {
                return Err(NotFollowed::new(
                    Kind::StoreInLoop,
                    format!("a store to `{}` inside nested loops", s.buf),
                ));
            }
        };
        // (a plain store in two nested loops: what the thread has stored where the walk is,
        // which the invariants of the loops have to say, is worked out for one loop; of a
        // copy they say what is in flight, for any number of loops)
        if flat.len() > 1 && s.until.is_none() {
            return Err(NotFollowed::new(
                Kind::StoreInLoop,
                format!("a store to `{}` inside nested loops", s.buf),
            ));
        }
        for b in &flat {
            let binder = &proto.binders[*b];
            if !binder.plain || binder.lo.is_none() || binder.hi.is_none() {
                return Err(NotFollowed::new(
                    Kind::StoreInLoop,
                    format!(
                        "a store to `{}` inside a loop that is not `for v in lo..hi` with known bounds",
                        s.buf
                    ),
                ));
            }
            let coeff = s.index.as_ref().and_then(|ix| sym::var_coeff(ix, *b));
            if coeff.is_none() {
                return Err(NotFollowed::new(
                    Kind::StoreInLoop,
                    format!(
                        "a store to `{}` inside a loop, at an index that is not `c * v + e` for the loop variable `v` and a constant `c`",
                        s.buf
                    ),
                ));
            }
        }
        // the launch says what the cell holds if the store's guards hold: the store has to
        // happen then
        match s.maybe {
            None => {}
            Some(Maybe::Loop) => {
                return Err(NotFollowed::new(
                    Kind::StoreInLoop,
                    format!(
                        "a store to `{}` inside a loop that is not `for v in lo..hi` with known bounds",
                        s.buf
                    ),
                ));
            }
            Some(Maybe::Condition) => {
                return Err(NotFollowed::new(
                    Kind::UnknownAccess,
                    format!(
                        "a store to `{}` under a condition the inference does not know (it depends on a variable assigned in a loop, or on an operation it does not follow)",
                        s.buf
                    ),
                ));
            }
        }
        let Some(index) = s.index.clone() else {
            return Err(NotFollowed::new(
                Kind::UnknownAccess,
                format!("a store to `{}` at an index the inference does not know", s.buf),
            ));
        };
        let phases = match &s.until {
            None => match s.wp.as_int() {
                Some(0) => Ok((s.bp.clone(), s.bp.clone())),
                _ => Err(format!("a store to `{}` in a warp phase that is not the first", s.buf)),
            },
            // An asynchronous copy: from the phase of its issue to the phase of its wait.
            // Both constants; or, with a loop with barriers between the two or around them,
            // the phase of the wait as the iteration that issued the copy counts it
            // (RFC 0015).
            Some(until) => match (s.bp.as_int(), until.as_int(), &s.lands) {
                (Some(_), Some(_), _) => Ok((s.bp.clone(), until.clone())),
                (_, _, Some(lands)) => Ok((s.bp.clone(), lands.clone())),
                _ => Err(format!(
                    "an asynchronous copy to `{}` in or before a loop with barriers that no `cp_async_wait` ends on every path",
                    s.buf
                )),
            },
        };
        let (from, bp) = match phases {
            Ok(p) => p,
            Err(why) => return Err(NotFollowed::new(Kind::BarrierCount, why)),
        };
        if s.guards
            .iter()
            .any(|g| g.mentions(&|x| matches!(x, Sym::Var(v) if !s.binders.contains(v))))
        {
            return Err(NotFollowed::new(
                Kind::StoreInLoop,
                format!("a store to `{}` under a condition on the variable of another loop", s.buf),
            ));
        }
        // A value loaded from a buffer nobody stores to is the same for the whole launch, and
        // the host knows it: the cell of the device before the launch (RFC 0013). The
        // other loaded values that the place of an access can mention are those of a buffer
        // the kernel stores to that a barrier or a collective depends on (above): what the
        // host knows of such a cell is not worked out here.
        if beyond_the_launch(&index) || s.guards.iter().any(beyond_the_launch) {
            return Err(NotFollowed::new(
                Kind::MemoryDependentAccess,
                format!(
                    "a store to `{}` whose index or condition depends on a loaded value that a barrier or a collective depends on",
                    s.buf
                ),
            ));
        }
        let value = match log.iter().find(|(id, _)| *id == s.id) {
            Some((_, Some((v, ty)))) if *ty != Ty::Bool => v.clone(),
            _ if s.until.is_some() => {
                return Err(NotFollowed::new(
                    Kind::StoreValue,
                    format!(
                        "a copy to `{}` whose value the inference does not follow (its source is a buffer the kernel stores to, it takes its source under a condition the inference does not know, or no `cp_async_wait` ends the copy on every path)",
                        s.buf
                    ),
                ));
            }
            _ => {
                return Err(NotFollowed::new(
                    Kind::StoreValue,
                    format!(
                        "a store to `{}` of a value the inference does not know (computed in a loop, loaded after the thread's own store, or by an operation it does not follow)",
                        s.buf
                    ),
                ));
            }
        };
        let mut bad: Option<String> = None;
        value.walk(&mut |x| match x {
            Sym::Var(v) if !s.binders.contains(v) => {
                bad = Some("the variable of another loop".into())
            }
            Sym::BlockLoad(..) | Sym::WarpLoad(..) => {
                bad = Some("a loaded value that a barrier or a collective depends on".into())
            }
            // (an index loaded through a table that nobody stores to is a cell of the device
            // before the launch, as the load itself is)
            Sym::Load(_, i) if beyond_the_launch(i) => {
                bad = Some("a load at an index loaded from a buffer the kernel stores to".into())
            }
            // (so is a cell of a buffer the kernel stores to, at such an index, before the
            // block's first store to the buffer: `Resolver::host`)
            Sym::At(_, i, _) if beyond_the_launch(i) => {
                bad = Some(
                    "a load, from a buffer the kernel stores to or from a shared array, at an index loaded from such a buffer"
                        .into(),
                )
            }
            _ => {}
        });
        if let Some(what) = bad {
            return Err(NotFollowed::new(
                Kind::StoreValue,
                format!("a store to `{}` whose value mentions {}", s.buf, what),
            ));
        }
        let (copy, crossing) = (s.until.is_some(), s.crosses);
        let lower = |b: usize| proto.binders[b].lo.as_ref().and_then(|lo| lo.as_int());
        let upper = |b: usize| proto.binders[b].hi.clone();
        // The copies that two iterations issue here are completed in two block phases.
        if let Some(r) = round {
            let alternatives = leaves(&bp);
            let twice = alternatives.iter().enumerate().any(|(i, p)| {
                alternatives[i + 1..]
                    .iter()
                    .any(|q| may_coincide(p, Some(r), q, Some(r), &lower, &upper))
            });
            if twice {
                return Err(NotFollowed::new(
                    Kind::SeveralStores,
                    format!(
                        "copies to `{}` that two iterations of a loop with barriers issue and that may be completed in one block phase",
                        s.buf
                    ),
                ));
            }
        }
        // one store to a buffer in a block phase
        let same_phase = |o: &Store| -> bool {
            if o.buf != s.buf {
                return false;
            }
            match (o.from.as_int(), o.bp.as_int(), from.as_int(), bp.as_int()) {
                (Some(o_from), Some(o_bp), Some(from), Some(bp)) => o_from <= bp && from <= o_bp,
                // A copy that is in flight from one iteration into the next, or into or out
                // of the loop, is a store in the block phase of its wait: which phases
                // that can be is worked out. (While it is in flight nothing is promised of
                // its cell, and the model lets the thread touch no cell of a copy in
                // flight.)
                _ if o.crossing || crossing => leaves(&o.bp).iter().any(|p| {
                    leaves(&bp).iter().any(|q| may_coincide(p, o.round, q, round, &lower, &upper))
                }),
                // in a loop with barriers: the same phase is the same expression (above); a
                // copy, in flight over several phases, is not compared with such a phase
                _ => o.from != o.bp || from != bp || o.bp == bp,
            }
        };
        // Several stores of a thread in one block phase are followed if their indices
        // differ by a constant and they are outside every loop, or in the same loops without
        // barriers with an index that no number of iterations moves by that constant (it is
        // not a multiple of what the steps of the index have in common): they are stores to
        // different cells, also of two iterations, and the promise of the phase is one for
        // each (RFC 0012; the four cells of a copy of 16 bytes, RFC 0014). Two copies are
        // such stores if they are in flight over the same block phases.
        let apart = |o: &Store| -> bool {
            let Some(d) = sym::const_diff(&o.index, &index).filter(|d| *d != 0) else {
                return false;
            };
            if o.from != from || o.bp != bp {
                return false;
            }
            // (in a loop with barriers: the cells of copies, which one iteration issues and
            // one wait completes; two iterations are two block phases, above)
            if o.binders != s.binders
                || ((o.round.is_some() || round.is_some()) && !(o.copy && copy))
            {
                return false;
            }
            let mut common = 0i128;
            let mut flat = false;
            for b in s.binders.iter().filter(|b| Some(**b) != round) {
                let Some(c) = sym::var_coeff(&index, *b) else { return false };
                common = gcd(common, c);
                flat = true;
            }
            !flat || d % common != 0
        };
        if stores.iter().any(|o| same_phase(o) && !apart(o)) {
            return Err(NotFollowed::new(
                Kind::SeveralStores,
                format!(
                    "two stores to `{}`{}",
                    s.buf,
                    if is_param(&s.buf) { "" } else { " in one block phase" }
                ),
            ));
        }
        stores.push(Store {
            site: s.id,
            buf: s.buf.clone(),
            bp,
            from,
            index,
            guards: s.guards.clone(),
            binders: s.binders.clone(),
            round,
            value,
            param: is_param(&s.buf),
            copy,
            crossing,
        });
    }
    let mut loads = BTreeSet::new();
    for s in &stores {
        s.value.walk(&mut |x| {
            if let Sym::Load(..) = x {
                loads.insert(x.clone());
            }
        });
    }
    // what a lane supplies to a multiply-accumulate: the body shows it of its own words
    let mmas = shadow.mmas.clone();
    for w in mmas.iter().flat_map(|m| m.words.iter().flatten()) {
        w.walk(&mut |x| {
            if let Sym::Load(..) = x {
                loads.insert(x.clone());
            }
        });
    }
    // (of an accumulator also what its register holds before the loop, and the bounds;
    // of a register that the loop carries, what the locals carried with it are made of)
    for a in mmas.iter().filter_map(|m| m.acc.as_ref()) {
        for w in a.init.iter().chain([&a.lo, &a.end]).chain(a.also.iter()) {
            w.walk(&mut |x| {
                if let Sym::Load(..) = x {
                    loads.insert(x.clone());
                }
            });
        }
    }
    // (of an instruction that a loop states for every iteration: the bounds)
    for l in mmas.iter().filter_map(|m| m.in_loop.as_ref()) {
        for w in [&l.lo, &l.end] {
            w.walk(&mut |x| {
                if let Sym::Load(..) = x {
                    loads.insert(x.clone());
                }
            });
        }
    }
    // What the device holds after the launch in the cell of a store to a buffer argument.
    // A kernel without a loop with barriers is followed only if that is derived for every
    // such store. With such a loop the kernel is followed for the promises of its phases,
    // and what is not derived is left to an `ensures`.
    let bounds: Vec<(Option<Sym>, Option<Sym>)> =
        proto.binders.iter().map(|b| (b.lo.clone(), b.hi.clone())).collect();
    let derive = |k: usize, s: &Store| -> Result<Output, NotFollowed> {
        // (the other stores to the buffer in the same block phase are to other cells: above)
        if stores.iter().any(|o| o.buf == s.buf && (o.bp != s.bp || o.from != s.from)) {
            return Err(NotFollowed::new(
                Kind::SeveralStores,
                format!("two stores to `{}`", s.buf),
            ));
        }
        // The phases of the store and of the end are constants, or the store is in the
        // last phase and in no loop: then no phase follows in which the cell could change.
        let konst = match (s.bp.as_int(), last.as_int()) {
            (Some(bp), Some(last)) => Some((bp, last)),
            _ => None,
        };
        let at_end = s.binders.is_empty() && s.from == s.bp && s.bp == last;
        if konst.is_none() && !at_end {
            return Err(NotFollowed::new(
                Kind::BarrierCount,
                format!(
                    "a store to `{}` in or after a loop with barriers (the number of block barriers is not a constant)",
                    s.buf
                ),
            ));
        }
        let mut r = Resolver {
            stores: &stores,
            bounds: &bounds,
            is_param: &is_param,
            steps: Vec::new(),
            conds: Vec::new(),
            same: Vec::new(),
            floats: Vec::new(),
        };
        // the iteration is one of the loop's, and the store's conditions hold
        for b in &s.binders {
            let binder = &proto.binders[*b];
            if let (Some(lo), Some(hi)) = (&binder.lo, &binder.hi) {
                let (lo, hi) = (r.host(lo)?, r.host(hi)?);
                r.cond(cmp(CmpOp::Le, lo, Sym::Var(*b)));
                r.cond(cmp(CmpOp::Lt, Sym::Var(*b), hi));
            }
        }
        let mut guards = Vec::new();
        for g in &s.guards {
            let g = r.host(g)?;
            r.cond(g.clone());
            guards.push(g);
        }
        let index = r.host(&s.index)?;
        r.step(Step::Stored {
            site: s.site,
            buf: s.buf.clone(),
            bp: s.bp.clone(),
            thread: Sym::Tid,
            index: s.index.clone(),
            vars: s.binders.iter().map(|b| Sym::Var(*b)).collect(),
        });
        if let Some((bp, last)) = konst {
            for q in (bp + 1)..=last {
                r.step(Step::Kept { buf: s.buf.clone(), bp: q, index: s.index.clone() });
            }
        }
        let value = r.value(&s.value, &Sym::Tid)?;
        Ok(Output {
            store: k,
            stored: r.conds,
            index,
            guards,
            value,
            steps: r.steps,
            same: r.same,
            floats: r.floats,
        })
    };
    let mut outputs = Vec::new();
    let mut underived = Vec::new();
    for (k, s) in stores.iter().enumerate() {
        if !s.param {
            continue;
        }
        match derive(k, s) {
            Ok(o) => outputs.push(o),
            Err(why) if rounds_loop => underived.push((k, why)),
            Err(why) => return Err(why),
        }
    }
    let mut transitions: Vec<Transition> = Vec::new();
    for s in &stores {
        if !transitions.iter().any(|t| t.buf == s.buf) {
            transitions.push(transition(&s.buf, s.param, &stores, proto));
        }
    }
    let staged = shadow.staged.clone();
    let carried = shadow.carried.clone();
    for w in carried.iter().flat_map(|c| c.mentions.iter()) {
        w.walk(&mut |x| {
            if let Sym::Load(..) = x {
                loads.insert(x.clone());
            }
        });
    }
    Ok(Plan { stores, loads, last, outputs, underived, transitions, mmas, staged, carried })
}

/// The block phases that a phase by cases may be.
fn leaves(p: &Sym) -> Vec<Sym> {
    match p {
        Sym::Ite(_, a, b) => {
            let mut out = leaves(a);
            out.extend(leaves(b));
            out
        }
        other => vec![other.clone()],
    }
}

/// May block phase `p`, of some iteration of the loop with variable `rp` if it has one, be
/// block phase `q`, of some iteration of the loop with variable `rq`? `false` only where
/// that is excluded: by the steps of the two phases, or because the iteration that would do
/// is before the first of its loop or after the last. `lower`: the first iteration of a
/// loop, if it is a constant; `upper`: the bound of the loop.
fn may_coincide(
    p: &Sym,
    rp: Option<usize>,
    q: &Sym,
    rq: Option<usize>,
    lower: &dyn Fn(usize) -> Option<i128>,
    upper: &dyn Fn(usize) -> Option<Sym>,
) -> bool {
    // a phase as `c * v + rest`
    let split = |x: &Sym, r: Option<usize>| -> (Option<(usize, i128)>, Sym) {
        match r.and_then(|b| sym::var_coeff(x, b).map(|c| (b, c))) {
            Some((b, c)) => (Some((b, c)), x.subst(b, &int(0))),
            None => (None, x.clone()),
        }
    };
    let ((vp, p0), (vq, q0)) = (split(p, rp), split(q, rq));
    let free = |x: &Sym| x.vars().is_empty();
    if !free(&p0) || !free(&q0) {
        return true;
    }
    match (vp, vq) {
        (None, None) => {
            // two phases outside the loops: sums of terms that are not negative
            let apart = |a: &Sym, b: &Sym| {
                sym::nonneg(&simp(sym::sub(sym::sub(a.clone(), b.clone()), int(1))), &|_| None)
            };
            !(apart(&p0, &q0) || apart(&q0, &p0))
        }
        (Some((_, c)), Some((_, d))) => match sym::const_diff(&p0, &q0) {
            Some(k) => k % gcd(c, d) == 0,
            None => true,
        },
        (Some((b, c)), None) | (None, Some((b, c))) => {
            // the iteration `v` with `c * v + rest == other`
            let (rest, other) = if vp.is_some() { (&p0, &q0) } else { (&q0, &p0) };
            let gap = sym::sub(other.clone(), rest.clone());
            if let Some(k) = simp(gap.clone()).as_int() {
                return k % c == 0 && lower(b).is_none_or(|lo| k / c >= lo);
            }
            // as a distance from the bound of the loop
            let Some(hi) = upper(b) else { return true };
            match simp(sym::sub(gap, sym::mul(int(c), hi))).as_int() {
                Some(k) => k % c == 0 && k / c < 0,
                None => true,
            }
        }
    }
}

impl Case {
    /// `x`, a value of the store's thread in the iteration `round`, for the thread and
    /// the iteration of this case.
    pub fn of(&self, x: &Sym, round: Option<usize>) -> Sym {
        let x = x.replace(&|y| match (y, round, &self.round) {
            (Sym::Var(v), Some(b), Some(r)) if *v == b => Some(r.clone()),
            (Sym::Var(v), _, _) => self.flat.iter().find(|(f, _)| f == v).map(|(_, r)| r.clone()),
            _ => None,
        });
        simp(at_thread(&x, &self.thread))
    }

    /// The iteration of the loop with variable `b` around the store.
    pub fn iteration(&self, b: usize, round: Option<usize>) -> Option<&Sym> {
        if Some(b) == round {
            return self.round.as_ref();
        }
        self.flat.iter().find(|(f, _)| *f == b).map(|(_, r)| r)
    }
}

fn gcd(a: i128, b: i128) -> i128 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// For a load of cell `index` of `buf` in block phase `bp`, both as the body has them where
/// the load is: the stores to `buf` that may be the store of block phase `bp - 1` to that
/// cell, each with the thread and the iterations that store there (over the loop variables
/// and the thread of the load). A copy is the store of the block phase of its wait
/// (`Store::bp`), whichever of its waits that is. The second result: every store to the
/// buffer is among them or excluded by its block phase, and none is a copy in flight over
/// several block phases; then a cell that none of them stores to has no writer in that
/// phase.
pub fn origins(plan: &Plan, buf: &str, index: &Sym, bp: &Sym) -> (Vec<Case>, bool) {
    let before = simp(sym::sub(bp.clone(), int(1)));
    let mut cases: Vec<Case> = Vec::new();
    let mut complete = true;
    for (k, s) in plan.stores.iter().enumerate().filter(|(_, s)| s.buf == buf) {
        complete &= s.from == s.bp;
        let flat: Vec<usize> = s.binders.iter().copied().filter(|b| Some(*b) != s.round).collect();
        for leaf in leaves(&s.bp) {
            // the iteration of the loop with barriers: its phase is `c * v + d`
            let round = match s.round {
                None => match sym::const_diff(&leaf, &before) {
                    Some(0) | None => None,
                    Some(_) => continue,
                },
                Some(b) => {
                    let Some(c) = sym::var_coeff(&leaf, b) else {
                        complete = false;
                        continue;
                    };
                    let rest = sym::sub(before.clone(), leaf.subst(b, &int(0)));
                    match sym::exact_div(&rest, c) {
                        Some(r) => Some(r),
                        None => continue,
                    }
                }
            };
            if cases.iter().any(|c| c.store == k && c.round == round) {
                continue;
            }
            let there = |x: &Sym| match (s.round, &round) {
                (Some(b), Some(r)) => x.subst(b, r),
                _ => x.clone(),
            };
            let at = there(&s.index);
            let named = if flat.is_empty() {
                let guards: Vec<Sym> = s.guards.iter().map(&there).collect();
                sym::thread_of(&at, index)
                    .or_else(|| pinned_thread(&guards))
                    .map(|t| (t, Vec::new()))
            } else {
                sym::thread_and_iterations_of(&at, &flat, index)
                    .map(|(t, rs)| (t, flat.iter().copied().zip(rs.into_iter().map(int)).collect()))
            };
            match named {
                Some((thread, flat)) => cases.push(Case { store: k, thread, round, flat }),
                None => {
                    // (one of the cells of a copy of 16 bytes, where which of them the load
                    // reads depends on the thread that loads: a case all the same, and
                    // the case says whether it is this cell)
                    if let Some((thread, its)) = of_a_copy(plan, k, &there, &flat, index) {
                        let flat = flat.iter().copied().zip(its.into_iter().map(int)).collect();
                        cases.push(Case { store: k, thread, round, flat });
                    }
                    complete = false;
                }
            }
        }
    }
    (cases, complete)
}

/// Store `k` as one of the cells of an asynchronous copy of several cells (of 16 bytes:
/// four): the thread and the iterations whose copy has `index` among its cells, where which
/// of the cells that is depends on the thread that asks, as the word of a lane of a warp
/// does on the lane (`sym::thread_iterations_and_cell_of`). The cells of a copy are the
/// stores next to each other in the plan, alike in everything but their index, at indices
/// next to each other. Every one of them gets the same thread; whether the cell of the load
/// is this one is then a condition of its case (the index of the store, for that thread,
/// is the cell). `there`: the index of a store in the iteration of the loop with barriers
/// that the phase names.
fn of_a_copy(
    plan: &Plan,
    k: usize,
    there: &dyn Fn(&Sym) -> Sym,
    flat: &[usize],
    index: &Sym,
) -> Option<(Sym, Vec<i128>)> {
    let s = &plan.stores[k];
    if !s.copy {
        return None;
    }
    let cell_of = |j: usize| {
        let o = &plan.stores[j];
        let alike = o.copy
            && o.buf == s.buf
            && o.bp == s.bp
            && o.from == s.from
            && o.binders == s.binders
            && o.guards == s.guards;
        alike && sym::const_diff(&o.index, &s.index) == Some(j as i128 - k as i128)
    };
    let (mut first, mut last) = (k, k);
    while first > 0 && cell_of(first - 1) {
        first -= 1;
    }
    while last + 1 < plan.stores.len() && cell_of(last + 1) {
        last += 1;
    }
    let cells = (last - first + 1) as i128;
    if cells < 2 {
        return None;
    }
    let (thread, iterations, which) =
        sym::thread_iterations_and_cell_of(&there(&plan.stores[first].index), flat, cells, index)?;
    // (a cell that is the same for every thread: its store is solved for by itself)
    which.as_int().is_none().then_some((thread, iterations))
}

/// The thread that a condition of the store names: `thread_idx() == e`.
fn pinned_thread(guards: &[Sym]) -> Option<Sym> {
    let fixed = |e: &Sym| !e.mentions(&|x| matches!(x, Sym::Tid | Sym::Warp | Sym::WarpLoad(..)));
    for g in guards {
        if let Sym::Cmp(CmpOp::Eq, a, b) = g {
            match (&**a, &**b) {
                (Sym::Tid, e) | (e, Sym::Tid) if fixed(e) => return Some(e.clone()),
                _ => {}
            }
        }
    }
    None
}

/// The stores to `buf`, each solved for who stores to cell `Sym::Var(CELL)` in the block
/// phase before `Sym::Var(PHASE)`.
fn transition(buf: &str, param: bool, stores: &[Store], proto: &Protocol) -> Transition {
    let (phase, cell) = (Sym::Var(PHASE), Sym::Var(CELL));
    let mut cases = Vec::new();
    for (k, s) in stores.iter().enumerate().filter(|(_, s)| s.buf == buf) {
        let line = proto.sites[s.site].span.start().line;
        if s.from != s.bp {
            let why = format!(
                "the asynchronous copy to `{}` at line {} (what its cell holds while the copy is in flight is not said)",
                buf, line
            );
            return Transition { buf: buf.to_string(), param, cases: Err(why) };
        }
        if s.copy && (s.round.is_some() || s.crossing) {
            let why = format!(
                "the asynchronous copy to `{}` at line {} (in or across a loop with barriers: what the rounds leave in its cell is said where a load reads it, not as one statement about every block phase)",
                buf, line
            );
            return Transition { buf: buf.to_string(), param, cases: Err(why) };
        }
        if s.binders.iter().any(|b| Some(*b) != s.round) {
            let why = format!(
                "the store to `{}` at line {} (in a loop without barriers: which iteration stores to a given cell is not found)",
                buf, line
            );
            return Transition { buf: buf.to_string(), param, cases: Err(why) };
        }
        // the iteration: the phase of the store is `c * v + d`
        let round = s.round.map(|b| {
            let c = sym::var_coeff(&s.bp, b).unwrap_or(1);
            let d = simp(s.bp.replace(&|x| match x {
                Sym::Var(v) if *v == b => Some(int(0)),
                _ => None,
            }));
            let rest = sym::sub(sym::sub(phase.clone(), int(1)), d);
            (b, if c == 1 { rest } else { simp(Sym::Div(Box::new(rest), Box::new(int(c)))) })
        });
        let at_round = |x: &Sym| match &round {
            Some((b, r)) => simp(x.replace(&|y| match y {
                Sym::Var(v) if v == b => Some(r.clone()),
                _ => None,
            })),
            None => x.clone(),
        };
        let index = at_round(&s.index);
        let guards: Vec<Sym> = s.guards.iter().map(&at_round).collect();
        let Some(thread) = sym::thread_of(&index, &cell).or_else(|| pinned_thread(&guards)) else {
            let why = format!(
                "the store to `{}` at line {} (which thread stores to a given cell is not found: its index is not `e + thread_idx()`, and no condition of it is `thread_idx() == e`)",
                buf, line
            );
            return Transition { buf: buf.to_string(), param, cases: Err(why) };
        };
        cases.push(Case { store: k, thread, round: round.map(|(_, r)| r), flat: Vec::new() });
    }
    Transition { buf: buf.to_string(), param, cases: Ok(cases) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::analysed;

    /// Why the values of the kernel in `src` are not followed: the code and the sentence.
    fn why(src: &str) -> (&'static str, String) {
        let w = analysed(src).inferred.values.err().expect("the values are not followed");
        (w.code(), w.to_string())
    }

    #[test]
    fn the_codes_are_stable() {
        // tools read them (`gpu-kernel followed`): a code is not respelled, and no two
        // kinds share one
        let codes = [
            (Kind::Internal, "internal"),
            (Kind::BarrierCount, "barrier-count"),
            (Kind::WarpBarrier, "warp-barrier"),
            (Kind::MemoryDependentAccess, "memory-dependent-access"),
            (Kind::UnknownAccess, "unknown-access"),
            (Kind::StoreInLoop, "store-in-loop"),
            (Kind::StoreValue, "store-value"),
            (Kind::SeveralStores, "several-stores"),
            (Kind::LoadOrigin, "load-origin"),
            (Kind::PhaseAcrossLoop, "phase-across-loop"),
        ];
        for (kind, code) in codes {
            assert_eq!(kind.code(), code);
        }
        let distinct: BTreeSet<&str> = codes.iter().map(|c| c.1).collect();
        assert_eq!(distinct.len(), codes.len());
    }

    #[test]
    fn two_block_phases_are_one_only_where_an_iteration_makes_them_so() {
        use sym::{add, mul};
        let n = || Sym::Param("n".into());
        let lower = |_: usize| Some(0i128);
        let upper = |_: usize| Some(Sym::Param("n".into()));
        let both = |p: &Sym, rp: Option<usize>, q: &Sym, rq: Option<usize>| {
            let a = may_coincide(p, rp, q, rq, &lower, &upper);
            assert_eq!(a, may_coincide(q, rq, p, rp, &lower, &upper), "{:?} {:?}", p, q);
            a
        };
        let odd = add(mul(int(2), Sym::Var(0)), int(1));
        let even = add(mul(int(2), Sym::Var(1)), int(2));
        // phases of two loops, or of two iterations of one: by their steps
        assert!(!both(&odd, Some(0), &even, Some(1)));
        assert!(both(&odd, Some(0), &add(mul(int(2), Sym::Var(1)), int(3)), Some(1)));
        // a phase of an iteration against a phase before the loop: the iteration that
        // would do is before the first
        let in_loop = add(mul(int(2), Sym::Var(0)), int(2));
        assert!(!both(&in_loop, Some(0), &int(0), None));
        assert!(!both(&in_loop, Some(0), &int(3), None));
        assert!(both(&in_loop, Some(0), &int(2), None));
        // against a phase after the loop: the iteration that would do is the bound of the
        // loop or beyond it
        assert!(!both(&in_loop, Some(0), &add(mul(int(2), n()), int(2)), None));
        assert!(!both(&in_loop, Some(0), &add(mul(int(2), n()), int(1)), None));
        assert!(both(&in_loop, Some(0), &mul(int(2), n()), None));
        // two phases outside every loop: one where neither is shown to be the later
        assert!(!both(&int(0), None, &add(mul(int(2), n()), int(1)), None));
        assert!(both(&int(0), None, &mul(int(2), n()), None));
        // a phase by cases is each of its cases
        let cases =
            Sym::Ite(Box::new(Sym::Bool(true)), Box::new(odd.clone()), Box::new(even.clone()));
        assert_eq!(leaves(&cases), vec![odd, even]);
    }

    #[test]
    fn a_reason_has_the_code_of_its_kind_and_displays_as_its_sentence() {
        let w = NotFollowed::new(Kind::WarpBarrier, "a warp barrier");
        assert_eq!(w.kind, Kind::WarpBarrier);
        assert_eq!(w.code(), "warp-barrier");
        assert_eq!(w.to_string(), "a warp barrier");
        assert_eq!(format!("the kernel has {}.", w), "the kernel has a warp barrier.");
    }

    #[test]
    fn every_reason_a_kernel_reaches_has_its_code_and_its_sentence() {
        // The sentences are part of every expansion (the documentation of `launch`): they
        // are the ones of before the reasons had kinds, to the letter.
        let cases = [
            (
                "barrier-count",
                "a barrier or a declared-uniform condition inside a branch",
                "kernel fn k(y: &Buf) {
                    if block_idx() == 0 { sync_threads(); }
                    y[thread_idx()] = 1;
                }",
            ),
            (
                "barrier-count",
                "a branch or a loop with barriers inside a loop with barriers",
                "kernel fn k(n: u32, y: &Buf) {
                    for r in 0..n { for q in 0..2 { sync_threads(); } }
                    y[thread_idx()] = 1;
                }",
            ),
            (
                "phase-across-loop",
                "a store to `s` in a block phase that goes on across the head or the end of an iteration of the loop with barriers at line 3",
                "kernel fn k(n: u32, y: &Buf) {
                    let s = shared_buf(64);
                    for r in 0..n { sync_threads(); s[thread_idx()] = r; }
                    y[thread_idx()] = 1;
                }",
            ),
            (
                "store-in-loop",
                "a store to `s` inside a loop that is inside a loop with barriers",
                "kernel fn k(n: u32, y: &Buf) {
                    let s = shared_buf(64);
                    for r in 0..n {
                        for j in 0..4 { s[4 * thread_idx() + j] = j; }
                        sync_threads();
                    }
                }",
            ),
            (
                "warp-barrier",
                "a warp barrier (what a cell holds across one is not derived yet)",
                "kernel fn k(y: &Buf) { y[thread_idx()] = 1; sync_warp(); }",
            ),
            (
                "memory-dependent-access",
                "an access to `out` whose place or condition depends on a value loaded from a buffer the kernel stores to",
                "kernel fn k(a: &Buf, out: &Buf) {
                    out[a[thread_idx()]] = 1;
                    if thread_idx() == 0 { a[0] = 2; }
                }",
            ),
            (
                // (a value loaded from a buffer nobody stores to is followed there,
                // RFC 0013; this one is loaded from a buffer the kernel stores to)
                "memory-dependent-access",
                "a store to `y` whose index or condition depends on a loaded value that a barrier or a collective depends on",
                "kernel fn k(g: &Buf, y: &Buf) {
                    let r = g[0];
                    let mut v = thread_idx();
                    if r == 0 { v = shfl_xor(v, 1); }
                    if r < 4 { y[thread_idx()] = 1; }
                    if thread_idx() == 0 { g[1] = v; }
                }",
            ),
            (
                // the result of a collective is a value the inference does not know
                "unknown-access",
                "a store to `y` at an index the inference does not know",
                "kernel fn k(y: &Buf) { let k = reduce_sum(1); y[k + thread_idx()] = 1; }",
            ),
            (
                // a variable assigned in a loop is a value the inference does not know
                "unknown-access",
                "a store to `y` under a condition the inference does not know (it depends on a variable assigned in a loop, or on an operation it does not follow)",
                "kernel fn k(n: u32, y: &Buf) {
                    let mut c: u32 = 0;
                    for i in 0..n { c = i; }
                    if c > 2 { y[thread_idx()] = 1; }
                }",
            ),
            (
                // so is what another lane has
                "unknown-access",
                "a store to `y` under a condition the inference does not know (it depends on a variable assigned in a loop, or on an operation it does not follow)",
                "kernel fn k(y: &Buf) {
                    let v = shfl_xor(thread_idx(), 1);
                    if v > 2 { y[thread_idx()] = 1; }
                }",
            ),
            (
                // the right operand of `&&` runs only if the left one holds
                "unknown-access",
                "a store to `y` under a condition the inference does not know (it depends on a variable assigned in a loop, or on an operation it does not follow)",
                "kernel fn k(y: &Buf) {
                    let v = shfl_xor(thread_idx(), 1);
                    let b = v > 2 && { y[thread_idx()] = 1; true };
                }",
            ),
            (
                "store-in-loop",
                "a store to `a` inside a loop that is not `for v in lo..hi` with known bounds",
                "kernel fn k(n: u32, a: &Buf) {
                    for i in (thread_idx()..n).step_by(block_dim()) { a[i] = i; }
                }",
            ),
            (
                // a `while` loop may not run: the store is not one that happens
                "store-in-loop",
                "a store to `y` inside a loop that is not `for v in lo..hi` with known bounds",
                "kernel fn k(n: u32, y: &Buf) {
                    let mut i: u32 = 0;
                    while i < n { y[thread_idx()] = 7; i = i + 1; }
                }",
            ),
            (
                // nor may a counted loop whose bound is not known
                "store-in-loop",
                "a store to `y` inside a loop that is not `for v in lo..hi` with known bounds",
                "kernel fn k(y: &Buf) {
                    let m = shfl_xor(thread_idx(), 1);
                    for i in 0..m { y[thread_idx()] = 7; }
                }",
            ),
            (
                "store-in-loop",
                "a store to `y` inside a loop, at an index that is not `c * v + e` for the loop variable `v` and a constant `c`",
                "kernel fn k(n: u32, y: &Buf) { for j in 0..n { y[thread_idx() + j * n] = j; } }",
            ),
            (
                "store-in-loop",
                "a store to `y` inside nested loops",
                "kernel fn k(n: u32, y: &Buf) {
                    for i in 0..n { for j in 0..4 { y[4 * i + j] = 1; } }
                }",
            ),
            (
                // loaded after the thread's own store to the buffer, in the same phase
                "store-value",
                "a store to `z` of a value the inference does not know (computed in a loop, loaded after the thread's own store, or by an operation it does not follow)",
                "kernel fn k(y: &Buf, z: &Buf) {
                    y[thread_idx()] = 1;
                    z[thread_idx()] = y[thread_idx()];
                }",
            ),
            (
                // the cell does not depend on `i`: the loop of `i` is not one of the store's
                "store-value",
                "a store to `y` whose value mentions the variable of another loop",
                "kernel fn k(n: u32, y: &Buf) {
                    for i in 0..n { for j in 0..4 { y[4 * thread_idx() + j] = i; } }
                }",
            ),
            (
                "store-value",
                "a store to `y` whose value mentions a loaded value that a barrier or a collective depends on",
                "kernel fn k(g: &Buf, y: &Buf) {
                    let r = g[0];
                    y[thread_idx()] = r;
                    let mut v = thread_idx();
                    if r == 0 { v = shfl_xor(v, 1); }
                    if thread_idx() == 0 { g[1] = v; }
                }",
            ),
            (
                // (`x[idx[thread_idx()]]`, of two buffers nobody stores to, is followed:
                // RFC 0013; so is a cell of a buffer argument that the kernel stores to, at
                // such an index: the tests about a cell that a table names)
                // a shared array has no cell that the device held before
                "load-origin",
                "a load from `s` at an index loaded from another buffer, where the stores to `s` of the block phase before name their cells by other loads (of a shared array, or after a copy: what a cell holds that no thread of the block stored to is not followed)",
                "kernel fn k(from: &Buf, to: &Buf, y: &Buf) {
                    let s = shared_buf(64);
                    s[to[block_idx()] + thread_idx()] = 1;
                    sync_threads();
                    y[thread_idx()] = s[from[block_idx()] + thread_idx()];
                }",
            ),
            (
                "several-stores",
                "two stores to `y`",
                "kernel fn k(y: &Buf) { y[thread_idx()] = 1; y[thread_idx()] = 2; }",
            ),
            (
                // the indices are not a constant apart: the two may be one cell
                "several-stores",
                "two stores to `y`",
                "kernel fn k(y: &Buf) { y[2 * thread_idx()] = 1; y[3 * thread_idx()] = 2; }",
            ),
            (
                // a constant apart, but one of them is every iteration of a loop
                "several-stores",
                "two stores to `y`",
                "kernel fn k(y: &Buf) {
                    for j in 0..2 { y[4 * thread_idx() + j] = j; }
                    y[4 * thread_idx() + 2] = 9;
                }",
            ),
            (
                "several-stores",
                "two stores to `s` in one block phase",
                "kernel fn k(y: &Buf) {
                    let s = shared_buf(64);
                    s[thread_idx()] = 1;
                    s[thread_idx()] = 2;
                }",
            ),
            (
                "load-origin",
                "a load from the shared array `s` that no store of an earlier block phase precedes",
                "kernel fn k(y: &Buf) {
                    let s = shared_buf(64);
                    y[thread_idx()] = s[thread_idx()];
                    sync_threads();
                    s[thread_idx()] = 1;
                }",
            ),
            (
                "load-origin",
                "a load from `s` after a store to it in a loop (which iteration of which thread stored to the cell is not found: the index of the store is not `m * thread_idx() + a * v + e` for the loop variable `v` and constants `a < m`, with the load written as `m * w + c` for a constant `c`)",
                "kernel fn k(y: &Buf) {
                    let s = shared_buf(64);
                    for j in 0..4 { s[4 * thread_idx() + j] = j; }
                    sync_threads();
                    y[thread_idx()] = s[thread_idx()];
                }",
            ),
            (
                "load-origin",
                "a load from `s` after several stores of a thread to it in one block phase (which of them stored to the cell is not found: the index of the load is not the index of one of them for some thread, with the others a constant away)",
                "kernel fn k(y: &Buf) {
                    let s = shared_buf(64);
                    s[thread_idx()] = 1;
                    s[thread_idx() + 32] = 2;
                    sync_threads();
                    y[thread_idx()] = s[thread_idx()];
                }",
            ),
            (
                "load-origin",
                "a load from `s`: the thread that stored to the cell is not found (the index of the store is not `e + thread_idx()`, nor `m * thread_idx() + e` with the load written as `m * w + e`)",
                "kernel fn k(y: &Buf) {
                    let s = shared_buf(64);
                    s[2 * thread_idx()] = 1;
                    sync_threads();
                    y[thread_idx()] = s[thread_idx()];
                }",
            ),
        ];
        for (code, sentence, src) in cases {
            assert_eq!(why(src), (code, sentence.to_string()), "{}", src);
        }
        // every kind but `internal` (the next test)
        let reached: BTreeSet<&str> = cases.iter().map(|c| c.0).collect();
        assert_eq!(reached.len(), 9, "{:?}", reached);
    }

    #[test]
    fn stores_of_a_thread_to_cells_a_constant_apart_are_followed() {
        // RFC 0012: outside every loop, in one block phase, the indices a nonzero
        // constant apart. Each store has its clause of the postcondition.
        let a = analysed(
            "kernel fn k(x: &Buf, y: &Buf) {
                let v = x[thread_idx()];
                y[2 * thread_idx()] = v;
                y[2 * thread_idx() + 1] = v.wrapping_add(1);
            }",
        );
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        assert_eq!(plan.stores.len(), 2);
        assert_eq!(plan.outputs.iter().map(|o| o.store).collect::<Vec<_>>(), [0, 1]);
        // also under conditions, and in whichever order the two are written
        let a = analysed(
            "kernel fn k(n: u32, y: &Buf) {
                if thread_idx() < n { y[thread_idx() + 8] = 1; }
                y[thread_idx()] = 2;
            }",
        );
        assert!(a.inferred.values.is_ok());
        // a shared array: the two stores are of one block phase, and nothing loads from it
        let a = analysed(
            "kernel fn k(y: &Buf) {
                let s = shared_buf(64);
                s[thread_idx()] = 1;
                s[thread_idx() + 32] = 2;
                sync_threads();
                y[thread_idx()] = 3;
            }",
        );
        assert!(a.inferred.values.is_ok());
    }

    #[test]
    fn a_cell_that_a_table_names_is_the_device_s_before_the_first_store() {
        // A page of a cache that a table names, loaded where the block has not stored to
        // the cache: the cell of the device before the launch, at the index that the host
        // has for it (the table's cell on the device).
        let a = analysed(
            "kernel fn k(from: &Buf, to: &Buf, c: &Buf) {
                c[16 * to[block_idx()] + thread_idx()] = c[16 * from[block_idx()] + thread_idx()];
            }",
        );
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        let table = |t: &str| Sym::Mem(t.into(), Box::new(Sym::Bidx));
        let cell = |t: &str| {
            simp(Sym::Add(
                Box::new(Sym::Mul(Box::new(int(16)), Box::new(table(t)))),
                Box::new(Sym::Tid),
            ))
        };
        assert_eq!(plan.outputs.len(), 1);
        assert_eq!(plan.outputs[0].index, cell("to"));
        assert_eq!(plan.outputs[0].value, Sym::Mem("c".into(), Box::new(cell("from"))));
        // also in a later block phase, as long as no store to the cache comes before
        let a = analysed(
            "kernel fn k(from: &Buf, to: &Buf, c: &Buf) {
                sync_threads();
                c[16 * to[block_idx()] + thread_idx()] = c[16 * from[block_idx()] + thread_idx()];
            }",
        );
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        assert_eq!(plan.outputs[0].value, Sym::Mem("c".into(), Box::new(cell("from"))));
    }

    #[test]
    fn a_cell_that_a_table_names_after_a_store_of_the_block_has_one_answer() {
        // The block stores into the page that `to` names, and after a barrier a thread
        // loads its cell of the page that `from` names and its cell of the page that `to`
        // names. The second is named as the store names its cells: the thread's own store.
        // The first is named through another buffer: taken for a cell that no thread of
        // the block stored to (which the lemma has to prove of the contract), it is the
        // device's before the launch.
        let a = analysed(
            "kernel fn k(from: &Buf, to: &Buf, x: &Buf, c: &Buf, y: &Buf) {
                c[16 * to[block_idx()] + thread_idx()] = x[thread_idx()];
                sync_threads();
                let a = c[16 * from[block_idx()] + thread_idx()];
                let b = c[16 * to[block_idx()] + thread_idx()];
                y[thread_idx()] = a.wrapping_add(b);
            }",
        );
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        let o = plan.outputs.iter().find(|o| plan.stores[o.store].buf == "y").expect("of `y`");
        let table = |t: &str| Sym::Mem(t.into(), Box::new(Sym::Bidx));
        let page = |t: &str| {
            Sym::Mem(
                "c".into(),
                Box::new(simp(Sym::Add(
                    Box::new(Sym::Mul(Box::new(int(16)), Box::new(table(t)))),
                    Box::new(Sym::Tid),
                ))),
            )
        };
        assert!(o.value.mentions(&|x| *x == page("from")), "{:?}", o.value);
        assert!(o.value.mentions(&|x| *x == Sym::Mem("x".into(), Box::new(Sym::Tid))));
        assert!(!o.value.mentions(&|x| *x == page("to")));
        assert!(
            o.steps.iter().any(|s| matches!(s, Step::Untouched { buf, bp: 0, .. } if buf == "c"))
        );
        assert!(o.steps.iter().any(
            |s| matches!(s, Step::Stored { buf, thread, .. } if buf == "c" && *thread == Sym::Tid)
        ));
        // Stores that name their cells without such a buffer: a cell that a table names is
        // the store of the thread that the table names, if it is a thread of the block.
        let a = analysed(
            "kernel fn k(idx: &Buf, x: &Buf, y: &Buf) {
                let s = shared_buf(64);
                s[thread_idx()] = x[thread_idx()];
                sync_threads();
                y[thread_idx()] = s[idx[thread_idx()]];
            }",
        );
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        let o = &plan.outputs[0];
        let thread = Sym::Mem("idx".into(), Box::new(Sym::Tid));
        assert_eq!(o.value, Sym::Mem("x".into(), Box::new(thread.clone())));
        assert!(o.stored.contains(&cmp(CmpOp::Lt, thread.clone(), Sym::Bdim)), "{:?}", o.stored);
        assert!(!o.steps.iter().any(|s| matches!(s, Step::Untouched { .. })));
    }

    #[test]
    fn a_load_after_several_stores_of_a_thread_finds_its_store() {
        // RFC 0014: the four cells of a copy of 16 bytes are four stores of a thread in one
        // block phase. A load written as `4 * w + c` is of store `c` of thread `w`.
        let a = analysed(
            "kernel fn k(x: &Buf, y: &Buf) {
                let s = shared_buf(64);
                cp_async16(&s[4 * thread_idx()], &x[4 * thread_idx()]);
                cp_async_commit();
                cp_async_wait(0);
                sync_threads();
                y[thread_idx()] = s[4 * ((thread_idx() + 1) % block_dim()) + 1];
            }",
        );
        let plan = a.inferred.values.as_ref().expect("the values are followed");
        assert_eq!(plan.stores.iter().filter(|s| s.buf == "s").count(), 4);
        assert_eq!(plan.outputs.len(), 1);
        // plain stores likewise, and whichever of the two the load is of
        for load in ["s[2 * thread_idx()]", "s[2 * (thread_idx() / 2) + 1]"] {
            let a = analysed(&format!(
                "kernel fn k(y: &Buf) {{
                    let s = shared_buf(64);
                    s[2 * thread_idx()] = 1;
                    s[2 * thread_idx() + 1] = 2;
                    sync_threads();
                    y[thread_idx()] = {};
                }}",
                load
            ));
            assert!(a.inferred.values.is_ok(), "{}", load);
        }
        // not found: a load that is not written as a multiple of the stride plus a constant
        let a = analysed(
            "kernel fn k(y: &Buf) {
                let s = shared_buf(64);
                s[2 * thread_idx()] = 1;
                s[2 * thread_idx() + 1] = 2;
                sync_threads();
                y[thread_idx()] = s[thread_idx()];
            }",
        );
        assert_eq!(a.inferred.values.as_ref().err().map(|e| e.code()), Some("load-origin"));
    }

    #[test]
    fn the_reasons_without_a_known_kernel_have_their_codes_too() {
        // No kernel is known to have one of these reasons: an earlier reason applies first,
        // or the walks do not hand such a protocol to `plan`. Here `plan` is handed one:
        // the protocol of a followed kernel, changed in one place.
        let a = analysed("kernel fn k(y: &Buf) { y[thread_idx()] = 1; }");
        let (kernel, proto, last) = (&a.kernel, &a.inferred.protocol, &a.inferred.last_bp);
        let log = [(proto.sites[0].id, Some((int(1), Ty::U32)))];
        assert!(plan(kernel, proto, last, proto, &log, true, None).is_ok());
        let why = |proto: &Protocol, shadow: &Protocol, clean: bool| {
            let w =
                plan(kernel, proto, last, shadow, &log, clean, None).err().expect("not followed");
            (w.code(), w.to_string())
        };
        let is = |code: &'static str, sentence: &str| (code, sentence.to_string());

        // the walk for values reported an error
        assert_eq!(
            why(proto, proto, false),
            is("internal", "the inference could not follow the body with loaded values named")
        );
        // the walk for values saw another number of accesses, or another access
        let other_accesses = is("internal", "internal: the walk for values saw other accesses");
        assert_eq!(why(proto, &Protocol::default(), true), other_accesses);
        let mut shadow = proto.clone();
        shadow.sites[0].mode = Mode::Read;
        assert_eq!(why(proto, &shadow, true), other_accesses);
        // a store in a warp phase other than the first
        let mut p = proto.clone();
        p.sites[0].wp = int(1);
        assert_eq!(
            why(&p, &p, true),
            is("barrier-count", "a store to `y` in a warp phase that is not the first")
        );
        // a store under a condition on the variable of a loop that is not around it
        let mut p = proto.clone();
        p.sites[0].guards.push(cmp(CmpOp::Lt, int(0), Sym::Var(0)));
        assert_eq!(
            why(&p, &p, true),
            is("store-in-loop", "a store to `y` under a condition on the variable of another loop")
        );
        // a load at an index loaded from a buffer the kernel stores to (a kernel with one
        // has an access whose place depends on memory: an earlier reason)
        let cell = |i: Sym| Sym::At("y".into(), Box::new(i), Box::new(int(0)));
        let twice = [(proto.sites[0].id, Some((cell(cell(Sym::Tid)), Ty::U32)))];
        let w = plan(kernel, proto, last, proto, &twice, true, None).unwrap_err();
        assert_eq!(
            (w.code(), w.to_string()),
            is(
                "store-value",
                "a store to `y` whose value mentions a load, from a buffer the kernel stores to or from a shared array, at an index loaded from such a buffer"
            )
        );
        // what the walk for values refused comes first
        let refused = NotFollowed::new(Kind::PhaseAcrossLoop, "a phase across a loop");
        let w = plan(kernel, proto, last, proto, &log, true, Some(refused.clone())).unwrap_err();
        assert_eq!(w, refused);
        // a load in a block phase that is not a constant, when a value is followed back
        let mut r = Resolver {
            stores: &[],
            bounds: &[],
            is_param: &|_| true,
            steps: Vec::new(),
            conds: Vec::new(),
            same: Vec::new(),
            floats: Vec::new(),
        };
        let w = r.host(&Sym::At("y".into(), Box::new(int(0)), Box::new(Sym::Bdim))).unwrap_err();
        assert_eq!(
            (w.code(), w.to_string()),
            is(
                "load-origin",
                "a load from `y`, which the kernel stores to, in or after a loop with barriers (what a cell holds across the rounds is for an `ensures` to say)"
            )
        );
    }
}
