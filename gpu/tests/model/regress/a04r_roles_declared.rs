// A04r  A04 after the author adapts to the participation pass: `Stage::run` is declared
//       `#[verifier::warp(convergent)]` in the trait, so both implementations may call the
//       primitive. The pass then rejects the call through `dyn`: the lane chooses the callee.
// (the text below is A04 with that attribute; its own header follows)
// A04  AUDIT PROBE: data-dependent callee selection (dyn dispatch) as hidden control flow.
//      Rule D3 accepts a call of an invisible callee that receives `&mut Thread` when the call
//      itself is at a BLOCK-uniform point. It does not ask whether the CALLEE is the same in
//      every lane. Here the trait object is chosen by the lane, so lanes 0..15 execute the
//      __syncwarp inside `StageA::run` and lanes 16..31 the one inside `StageB::run`.
// PORT of redteam-audit/a04_lint_dyn_dispatch.rs to the repaired library. Changed: the header (the kernel file is a
// module of the checker's crate root, `use crate::gpu::*`), the launch call (`launch(&mut dev, &k, bdim)`), and the
// `//~ ERROR` markers; `Stage::run` is declared `opens_invariants none` (device code), without
// which Verus itself now rejects the call. The kernel is otherwise the red team's.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub trait Stage<K: Protocol> {
    #[verifier::warp(convergent)]
    fn run(&self, th: &mut Thread<K>)
        requires
            old(th)@.warp_ev(WarpEv::Sync),
        ensures
            final(th)@ == (State { wphase: old(th)@.wphase + 1, ..old(th)@.warp_step() }),
        opens_invariants none
    ;
}

pub struct StageA {}

pub struct StageB {}

impl<K: Protocol> Stage<K> for StageA {
    fn run(&self, th: &mut Thread<K>) {
        th.sync_warp();  // site A
    }
}

impl<K: Protocol> Stage<K> for StageB {
    fn run(&self, th: &mut Thread<K>) {
        th.sync_warp();  // site B
    }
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

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| wp == 0 && buf == self.scratch.id() && i == 0 && tid == 0
        ||| buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        wp == 1 && buf == self.scratch.id() && i == 0
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for DupSite {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let a = StageA {  };
        let b = StageB {  };
        let s: &dyn Stage<DupSite> = if tid < 16 { &a } else { &b };
        if tid == 0 {
            self.scratch.write(0, 1, th);
        }
        s.run(th);  // one call site, two callees //~ ERROR[pass]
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
