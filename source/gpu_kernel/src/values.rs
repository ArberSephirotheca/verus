//! What a kernel computes (gpu/rfcs/0007): from the stores of the body to the promise of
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
//! Nothing here is trusted. What it finds is emitted as specification functions, lemmas and
//! proofs (`crate::emit`), and Verus checks them against the model.

use crate::infer::{Ev, Maybe, Mode, Protocol, Sched};
use crate::kernel::{Kernel, ParamKind};
use crate::sym::{self, CmpOp, Sym, Ty, cmp, int, simp};
use std::collections::BTreeSet;
use std::fmt;

/// One store of the body.
#[derive(Clone, Debug)]
pub struct Store {
    /// Its write site in the protocol.
    pub site: usize,
    pub buf: String,
    /// The block phase of the store. An asynchronous copy is the thread's store in the block
    /// phase of the wait that ends it.
    pub bp: i128,
    /// The first block phase in which the cell is the storing thread's: `bp`, and for an
    /// asynchronous copy the block phase of its issue.
    pub from: i128,
    pub index: Sym,
    pub guards: Vec<Sym>,
    /// The variables of the counted loops around the store (indices into the protocol's
    /// binders): none, or the one variable of a plain `for` loop.
    pub binders: Vec<usize>,
    /// What the storing thread stores, every load named by the memory it reads.
    pub value: Sym,
    /// The buffer is an argument of the kernel (a global buffer), not a shared array.
    pub param: bool,
}

/// One step of the proof that a cell holds a value after the launch.
#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    /// Thread `thread` stored to cell `index` of `buf` in block phase `bp`, at write site
    /// `site` (in the iteration `vars` of the loops around it), and is the only thread of
    /// the block that may have: the cell holds the value of that store when the phase ends.
    Stored { site: usize, buf: String, bp: i128, thread: Sym, index: Sym, vars: Vec<Sym> },
    /// No thread of the block stores to `buf` in block phase `bp`: the cell is unchanged.
    Kept { buf: String, bp: i128, index: Sym },
}

/// A store to a buffer argument: what the device holds in its cell after the launch.
#[derive(Clone, Debug)]
pub struct Output {
    /// Index into `Plan::stores`.
    pub store: usize,
    /// When the clause applies, for the storing thread `Sym::Tid`: the conditions of the
    /// store, and that the cells it loaded from were stored to by a thread of the block.
    pub stored: Vec<Sym>,
    /// The value, over the device before the launch (`Sym::Mem`).
    pub value: Sym,
    pub steps: Vec<Step>,
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub stores: Vec<Store>,
    /// The loads from buffers nobody stores to that a stored value mentions: the body shows
    /// at each of them that it is that value.
    pub loads: BTreeSet<Sym>,
    /// The number of block barriers: the last block phase.
    pub last: i128,
    pub outputs: Vec<Output>,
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
    /// Two stores to one buffer argument, or to one shared array in one block phase.
    SeveralStores,
    /// A stored value mentions a load, and the one store of an earlier block phase that
    /// the cell has its value from is not found.
    LoadOrigin,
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
    fn new(kind: Kind, sentence: impl Into<String>) -> NotFollowed {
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

/// Does the value depend on memory?
fn loaded(s: &Sym) -> bool {
    s.mentions(&|x| {
        matches!(
            x,
            Sym::Load(..) | Sym::BlockLoad(..) | Sym::WarpLoad(..) | Sym::At(..) | Sym::Mem(..)
        )
    })
}

/// The value `v` of thread `Sym::Tid`, for the thread `thread`.
fn at_thread(v: &Sym, thread: &Sym) -> Sym {
    v.replace(&|x| match x {
        Sym::Tid => Some(thread.clone()),
        Sym::Warp => Some(simp(Sym::Div(Box::new(thread.clone()), Box::new(int(32))))),
        _ => None,
    })
}

struct Resolver<'a> {
    stores: &'a [Store],
    is_param: &'a dyn Fn(&str) -> bool,
    steps: Vec<Step>,
    conds: Vec<Sym>,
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
                let Some(p) = bp.as_int() else {
                    return Err(NotFollowed::new(
                        Kind::Internal,
                        "internal: a block phase that is not a constant",
                    ));
                };
                let i = (**i).clone();
                let stores = self.stores;
                // what the cell of a copy in flight holds is not followed
                if stores.iter().any(|s| s.buf == *buf && s.from < p && p <= s.bp) {
                    return Err(NotFollowed::new(
                        Kind::LoadOrigin,
                        format!(
                            "a load from `{}` in a block phase at whose entry a copy to it is in flight",
                            buf
                        ),
                    ));
                }
                let source =
                    stores.iter().filter(|s| s.buf == *buf && s.bp < p).max_by_key(|s| s.bp);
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
                        Sym::Mem(buf.clone(), Box::new(i))
                    }
                    Some(s) => {
                        if !s.binders.is_empty() {
                            return Err(NotFollowed::new(
                                Kind::LoadOrigin,
                                format!(
                                    "a load from `{}` after a store to it in a loop (which iteration of which thread stored to the cell is not worked out yet)",
                                    buf
                                ),
                            ));
                        }
                        let Some(w) = sym::thread_of(&s.index, &i) else {
                            return Err(NotFollowed::new(
                                Kind::LoadOrigin,
                                format!(
                                    "a load from `{}`: the thread that stored to the cell is not found (the index of the store is not `e + thread_idx()`)",
                                    buf
                                ),
                            ));
                        };
                        self.cond(cmp(CmpOp::Le, int(0), w.clone()));
                        self.cond(cmp(CmpOp::Lt, w.clone(), Sym::Bdim));
                        for g in &s.guards {
                            self.cond(at_thread(g, &w));
                        }
                        self.step(Step::Stored {
                            site: s.site,
                            buf: buf.clone(),
                            bp: s.bp,
                            thread: w.clone(),
                            index: i.clone(),
                            vars: Vec::new(),
                        });
                        for q in (s.bp + 1)..p {
                            self.step(Step::Kept { buf: buf.clone(), bp: q, index: i.clone() });
                        }
                        return self.value(&s.value, &w);
                    }
                }
            }
            Sym::Add(a, b) => Sym::Add(r(a, self)?, r(b, self)?),
            Sym::Sub(a, b) => Sym::Sub(r(a, self)?, r(b, self)?),
            Sym::Mul(a, b) => Sym::Mul(r(a, self)?, r(b, self)?),
            Sym::Div(a, b) => Sym::Div(r(a, self)?, r(b, self)?),
            Sym::Mod(a, b) => Sym::Mod(r(a, self)?, r(b, self)?),
            Sym::Wrap(op, ty, a, b) => Sym::Wrap(*op, *ty, r(a, self)?, r(b, self)?),
            Sym::Cmp(op, a, b) => Sym::Cmp(*op, r(a, self)?, r(b, self)?),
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
/// `clean`: it reported no error.
pub fn plan(
    kernel: &Kernel,
    proto: &Protocol,
    last_bp: &Sym,
    shadow: &Protocol,
    log: &[(usize, Option<(Sym, Ty)>)],
    clean: bool,
) -> Result<Plan, NotFollowed> {
    if !clean {
        return Err(NotFollowed::new(
            Kind::Internal,
            "the inference could not follow the body with loaded values named",
        ));
    }
    let Some(last) = last_bp.as_int() else {
        return Err(NotFollowed::new(
            Kind::BarrierCount,
            "the number of block barriers is not a constant",
        ));
    };
    if !proto.block.iter().all(|s| matches!(s, Sched::Ev(_))) {
        return Err(NotFollowed::new(
            Kind::BarrierCount,
            "a barrier or a declared-uniform condition inside a branch or a loop",
        ));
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
    let is_param = |b: &str| kernel.params.iter().any(|p| p.kind == ParamKind::Buf && p.name == b);
    let mut stores: Vec<Store> = Vec::new();
    for s in proto.sites.iter().filter(|s| s.mode == Mode::Write) {
        // a store in a loop: one plain `for` loop, and two iterations store to two cells
        match s.binders.as_slice() {
            [] => {}
            [b] => {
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
            _ => {
                return Err(NotFollowed::new(
                    Kind::StoreInLoop,
                    format!("a store to `{}` inside nested loops", s.buf),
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
            None => match (s.bp.as_int(), s.wp.as_int()) {
                (Some(bp), Some(0)) => Some((bp, bp)),
                _ => None,
            },
            // an asynchronous copy: from the phase of its issue to the phase of its wait
            Some(until) => s.bp.as_int().zip(until.as_int()),
        };
        let Some((from, bp)) = phases else {
            return Err(NotFollowed::new(
                Kind::BarrierCount,
                format!("a store to `{}` in a phase that is not a constant", s.buf),
            ));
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
        if loaded(&index) || s.guards.iter().any(loaded) {
            return Err(NotFollowed::new(
                Kind::MemoryDependentAccess,
                format!(
                    "a store to `{}` whose index or condition depends on a loaded value",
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
                        "a copy to `{}` whose value the inference does not follow (its source is a buffer the kernel stores to, or no `cp_async_wait` ends the copy on every path)",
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
            Sym::Load(_, i) if loaded(i) => bad = Some("a load at a loaded index".into()),
            Sym::At(_, i, bp) if loaded(i) || bp.as_int().is_none() => {
                bad = Some("a load at a loaded index".into())
            }
            _ => {}
        });
        if let Some(what) = bad {
            return Err(NotFollowed::new(
                Kind::StoreValue,
                format!("a store to `{}` whose value mentions {}", s.buf, what),
            ));
        }
        // one store to a buffer in a block phase; one store in all to a buffer argument
        if stores
            .iter()
            .any(|o| o.buf == s.buf && ((o.from <= bp && from <= o.bp) || is_param(&s.buf)))
        {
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
            value,
            param: is_param(&s.buf),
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
    let mut outputs = Vec::new();
    for (k, s) in stores.iter().enumerate() {
        if !s.param {
            continue;
        }
        let mut r =
            Resolver { stores: &stores, is_param: &is_param, steps: Vec::new(), conds: Vec::new() };
        // the iteration is one of the loop's, and the store's conditions hold
        for b in &s.binders {
            let binder = &proto.binders[*b];
            if let (Some(lo), Some(hi)) = (&binder.lo, &binder.hi) {
                r.cond(cmp(CmpOp::Le, lo.clone(), Sym::Var(*b)));
                r.cond(cmp(CmpOp::Lt, Sym::Var(*b), hi.clone()));
            }
        }
        for g in &s.guards {
            r.cond(g.clone());
        }
        r.step(Step::Stored {
            site: s.site,
            buf: s.buf.clone(),
            bp: s.bp,
            thread: Sym::Tid,
            index: s.index.clone(),
            vars: s.binders.iter().map(|b| Sym::Var(*b)).collect(),
        });
        for q in (s.bp + 1)..=last {
            r.step(Step::Kept { buf: s.buf.clone(), bp: q, index: s.index.clone() });
        }
        let value = r.value(&s.value, &Sym::Tid)?;
        outputs.push(Output { store: k, stored: r.conds, value, steps: r.steps });
    }
    Ok(Plan { stores, loads, last, outputs })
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
        ];
        for (kind, code) in codes {
            assert_eq!(kind.code(), code);
        }
        let distinct: BTreeSet<&str> = codes.iter().map(|c| c.1).collect();
        assert_eq!(distinct.len(), codes.len());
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
                "the number of block barriers is not a constant",
                "kernel fn k(n: u32, y: &Buf) {
                    for r in 0..n { sync_threads(); }
                    y[thread_idx()] = 1;
                }",
            ),
            (
                "barrier-count",
                "a barrier or a declared-uniform condition inside a branch or a loop",
                "kernel fn k(y: &Buf) {
                    for r in 0..2 { sync_threads(); }
                    y[thread_idx()] = 1;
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
                "memory-dependent-access",
                "a store to `out` whose index or condition depends on a loaded value",
                "kernel fn k(a: &Buf, out: &Buf) {
                    let base = a[thread_idx() / 32];
                    if base < 1000 { out[base + thread_idx()] = 1; }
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
                "store-value",
                "a store to `y` whose value mentions a load at a loaded index",
                "kernel fn k(x: &Buf, idx: &Buf, y: &Buf) { y[thread_idx()] = x[idx[thread_idx()]]; }",
            ),
            (
                "several-stores",
                "two stores to `y`",
                "kernel fn k(y: &Buf) { y[thread_idx()] = 1; y[thread_idx()] = 2; }",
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
                "a load from `s` after a store to it in a loop (which iteration of which thread stored to the cell is not worked out yet)",
                "kernel fn k(y: &Buf) {
                    let s = shared_buf(64);
                    for j in 0..4 { s[4 * thread_idx() + j] = j; }
                    sync_threads();
                    y[thread_idx()] = s[thread_idx()];
                }",
            ),
            (
                "load-origin",
                "a load from `s`: the thread that stored to the cell is not found (the index of the store is not `e + thread_idx()`)",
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
        assert_eq!(reached.len(), 8, "{:?}", reached);
    }

    #[test]
    fn the_reasons_without_a_known_kernel_have_their_codes_too() {
        // No kernel is known to have one of these reasons: an earlier reason applies first,
        // or the walks do not hand such a protocol to `plan`. Here `plan` is handed one:
        // the protocol of a followed kernel, changed in one place.
        let a = analysed("kernel fn k(y: &Buf) { y[thread_idx()] = 1; }");
        let (kernel, proto, last) = (&a.kernel, &a.inferred.protocol, &a.inferred.last_bp);
        let log = [(proto.sites[0].id, Some((int(1), Ty::U32)))];
        assert!(plan(kernel, proto, last, proto, &log, true).is_ok());
        let why = |proto: &Protocol, shadow: &Protocol, clean: bool| {
            let w = plan(kernel, proto, last, shadow, &log, clean).err().expect("not followed");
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
            is("barrier-count", "a store to `y` in a phase that is not a constant")
        );
        // a store under a condition on the variable of a loop that is not around it
        let mut p = proto.clone();
        p.sites[0].guards.push(cmp(CmpOp::Lt, int(0), Sym::Var(0)));
        assert_eq!(
            why(&p, &p, true),
            is("store-in-loop", "a store to `y` under a condition on the variable of another loop")
        );
        // a load in a block phase that is not a constant, when a value is followed back
        let mut r =
            Resolver { stores: &[], is_param: &|_| true, steps: Vec::new(), conds: Vec::new() };
        let w = r.host(&Sym::At("y".into(), Box::new(int(0)), Box::new(Sym::Bdim))).unwrap_err();
        assert_eq!(
            (w.code(), w.to_string()),
            is("internal", "internal: a block phase that is not a constant")
        );
    }
}
