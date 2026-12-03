//! What a kernel computes (gpu/rfcs/0007): from the stores of the body to the promise of
//! every block phase (`Protocol::next` of the model) and to what `launch` tells the host.
//!
//! The inference walks the body once more, with every load named by the memory it reads: a
//! load from a buffer nobody stores to is `Sym::Load`, as in the protocol, and a load from
//! any other buffer is `Sym::At`, the cell in the block's view of memory at the entry of the
//! block phase. The value of a store is then an expression over the launch, the thread and
//! those names. From the stores this module decides whether the kernel is one whose values
//! it can follow (`plan`), and if so works out, for every store to a buffer argument, the
//! cell on the device after the launch in terms of the device before: it follows every
//! `Sym::At` back to the store of an earlier phase that it reads, and substitutes that
//! store's value for the thread that made it.
//!
//! Nothing here is trusted. What it finds is emitted as specification functions, lemmas and
//! proofs (`crate::emit`), and Verus checks them against the model.

use crate::infer::{Ev, Mode, Protocol, Sched};
use crate::kernel::{Kernel, ParamKind};
use crate::sym::{self, CmpOp, Sym, Ty, cmp, int, simp};
use std::collections::BTreeSet;

/// One store of the body.
#[derive(Clone, Debug)]
pub struct Store {
    /// Its write site in the protocol.
    pub site: usize,
    pub buf: String,
    /// The block phase of the store.
    pub bp: i128,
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
    fn value(&mut self, v: &Sym, thread: &Sym) -> Result<Sym, String> {
        let v = at_thread(v, thread);
        self.host(&v)
    }

    fn host(&mut self, v: &Sym) -> Result<Sym, String> {
        let r = |s: &Sym, me: &mut Self| -> Result<Box<Sym>, String> { Ok(Box::new(me.host(s)?)) };
        let out = match v {
            Sym::Load(buf, i) => Sym::Mem(buf.clone(), r(i, self)?),
            Sym::At(buf, i, bp) => {
                let Some(p) = bp.as_int() else {
                    return Err("internal: a block phase that is not a constant".into());
                };
                let i = (**i).clone();
                let stores = self.stores;
                let source =
                    stores.iter().filter(|s| s.buf == *buf && s.bp < p).max_by_key(|s| s.bp);
                match source {
                    None => {
                        if !(self.is_param)(buf) {
                            return Err(format!(
                                "a load from the shared array `{}` that no store of an earlier block phase precedes",
                                buf
                            ));
                        }
                        for q in 0..p {
                            self.step(Step::Kept { buf: buf.clone(), bp: q, index: i.clone() });
                        }
                        Sym::Mem(buf.clone(), Box::new(i))
                    }
                    Some(s) => {
                        if !s.binders.is_empty() {
                            return Err(format!(
                                "a load from `{}` after a store to it in a loop (which iteration of which thread stored to the cell is not worked out yet)",
                                buf
                            ));
                        }
                        let Some(w) = sym::thread_of(&s.index, &i) else {
                            return Err(format!(
                                "a load from `{}`: the thread that stored to the cell is not found (the index of the store is not `e + thread_idx()`)",
                                buf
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
/// in the documentation of the kernel's `launch`, which then has no postcondition).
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
) -> Result<Plan, String> {
    if !clean {
        return Err("the inference could not follow the body with loaded values named".into());
    }
    let Some(last) = last_bp.as_int() else {
        return Err("the number of block barriers is not a constant".into());
    };
    if !proto.block.iter().all(|s| matches!(s, Sched::Ev(_))) {
        return Err("a barrier or a declared-uniform condition inside a branch or a loop".into());
    }
    if has_warp_sync(&proto.warp) {
        return Err("a warp barrier (what a cell holds across one is not derived yet)".into());
    }
    if shadow.sites.len() != proto.sites.len() {
        return Err("internal: the walk for values saw other accesses".into());
    }
    for (a, b) in proto.sites.iter().zip(&shadow.sites) {
        if a.mode != b.mode || a.buf != b.buf {
            return Err("internal: the walk for values saw other accesses".into());
        }
        if a.index != b.index
            || a.guards != b.guards
            || a.binders != b.binders
            || a.bp != b.bp
            || a.wp != b.wp
        {
            return Err(format!(
                "an access to `{}` whose place or condition depends on a value loaded from a buffer the kernel stores to",
                a.buf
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
                    return Err(format!(
                        "a store to `{}` inside a loop that is not `for v in lo..hi` with known bounds",
                        s.buf
                    ));
                }
                let coeff = s.index.as_ref().and_then(|ix| sym::var_coeff(ix, *b));
                if coeff.is_none() {
                    return Err(format!(
                        "a store to `{}` inside a loop, at an index that is not `c * v + e` for the loop variable `v` and a constant `c`",
                        s.buf
                    ));
                }
            }
            _ => return Err(format!("a store to `{}` inside nested loops", s.buf)),
        }
        let Some(index) = s.index.clone() else {
            return Err(format!("a store to `{}` at an index the inference does not know", s.buf));
        };
        let (Some(bp), Some(0)) = (s.bp.as_int(), s.wp.as_int()) else {
            return Err(format!("a store to `{}` in a phase that is not a constant", s.buf));
        };
        if s.guards
            .iter()
            .any(|g| g.mentions(&|x| matches!(x, Sym::Var(v) if !s.binders.contains(v))))
        {
            return Err(format!(
                "a store to `{}` under a condition on the variable of another loop",
                s.buf
            ));
        }
        if loaded(&index) || s.guards.iter().any(loaded) {
            return Err(format!(
                "a store to `{}` whose index or condition depends on a loaded value",
                s.buf
            ));
        }
        let value = match log.iter().find(|(id, _)| *id == s.id) {
            Some((_, Some((v, ty)))) if *ty != Ty::Bool => v.clone(),
            _ => {
                return Err(format!(
                    "a store to `{}` of a value the inference does not know (computed in a loop, loaded after the thread's own store, or by an operation it does not follow)",
                    s.buf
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
            return Err(format!("a store to `{}` whose value mentions {}", s.buf, what));
        }
        // one store to a buffer in a block phase; one store in all to a buffer argument
        if stores.iter().any(|o| o.buf == s.buf && (o.bp == bp || is_param(&s.buf))) {
            return Err(format!(
                "two stores to `{}`{}",
                s.buf,
                if is_param(&s.buf) { "" } else { " in one block phase" }
            ));
        }
        stores.push(Store {
            site: s.id,
            buf: s.buf.clone(),
            bp,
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
