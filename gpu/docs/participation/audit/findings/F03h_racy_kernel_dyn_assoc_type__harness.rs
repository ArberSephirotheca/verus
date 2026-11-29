// Finding F03 on the real library (footprint-pass/gpu.rs), under the full harness
// (--no-cheating --no-external-by-default, untrusted kernel module).
//
// The racy kernel of gap/g1_dup_site_syncwarp.rs / redteam-audit/a04_lint_dyn_dispatch.rs:
// lane 0 writes scratch[0] in warp phase 0, lanes 16..31 read it in warp phase 1, and the two
// halves of the warp execute DIFFERENT __syncwarp instances (StageA::run / StageB::run), so the
// write is not ordered before the reads.
//
// The callee is selected through `dyn`, but the `dyn` type is hidden behind an associated type:
// the type arguments of the call `relay::<F>(..)` are [F], and the receiver of `x.run(th)` in
// `relay` has type `<X as Fam>::S`.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub trait Stage {
    #[verifier::warp(convergent)]
    fn run(&self, th: &mut Thread<DupSite>)
        requires
            old(th)@.warp_ev(WarpEv::Sync),
        ensures
            final(th)@ == (State { wphase: old(th)@.wphase + 1, ..old(th)@.warp_step() }),
        opens_invariants none
    ;
}

pub struct StageA {}

pub struct StageB {}

impl Stage for StageA {
    fn run(&self, th: &mut Thread<DupSite>) {
        th.sync_warp();  // site A: lanes 0..15
    }
}

impl Stage for StageB {
    fn run(&self, th: &mut Thread<DupSite>) {
        th.sync_warp();  // site B: lanes 16..31
    }
}

pub trait Fam {
    type S: Stage + ?Sized;
}

pub struct F {}

impl Fam for F {
    type S = dyn Stage;
}

#[verifier::warp(convergent)]
pub fn relay<X: Fam>(x: &X::S, th: &mut Thread<DupSite>)
    requires
        old(th)@.warp_ev(WarpEv::Sync),
    ensures
        final(th)@ == (State { wphase: old(th)@.wphase + 1, ..old(th)@.warp_step() }),
    opens_invariants none
{
    x.run(th);
}

pub struct DupSite {
    pub scratch: Buf,
    pub out: Buf,
}

impl Protocol for DupSite {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 32
        &&& self.scratch.id() != self.out.id()
        &&& 1 <= self.scratch.len()
        &&& 32 <= self.out.len()
    }

    open spec fn wr(&self, l: Launch, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| wp == 0 && buf == self.scratch.id() && i == 0 && tid == 0
        ||| buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        wp == 1 && buf == self.scratch.id() && i == 0
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, bp1: nat, wp1: nat, t2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for DupSite {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let a = StageA {  };
        let b = StageB {  };
        let s: &dyn Stage = if tid < 16 { &a } else { &b };
        if tid == 0 {
            self.scratch.write(0, 1, th);
        }
        relay::<F>(s, th);  // one call site, two callees, no `dyn` among the type arguments
        if tid >= 16 {
            let v = self.scratch.read(0, th);
            self.out.write(tid, v, th);
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let scratch = dev.alloc(1);
    let out = dev.alloc(32);
    let k = DupSite { scratch, out };
    launch(&mut dev, &k, 32);
}

} // verus!
