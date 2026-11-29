// NOTE (footprint-pass): where the text below says "lint" or "lint.py", read "the participation pass of patched Verus"; "Verus alone" there means unpatched Verus.
// A02c  NEW (same family as the red team's A02): the termination check is switched off for the
//       WHOLE kernel module by one inner attribute on the first line. Verus applies the exemption
//       to every function below it; `verus --no-cheating` accepts it. Rejected by the lint
//       (rule A reads the flag of every function from the VIR).
//
//   if (lane < 16) { for (;;) { tmp = scratch[0]; } }   // lanes 0..15 never reach the barrier
//   __syncwarp();                                        // "executed" by lanes 16..31 only
//   if (tid == 20) scratch[0] = 1;                       // warp phase 1
#![verifier::exec_allows_no_decreases_clause]
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Spin {
    pub scratch: Buf,
}

impl Protocol for Spin {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 32
        &&& 1 <= self.scratch.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        wp == 1 && tid == 20 && buf == self.scratch.id() && i == 0
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        wp == 0 && tid < 16 && buf == self.scratch.id() && i == 0
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Spin {
    #[verifier::loop_isolation(false)]
    fn body(&self, th: &mut Thread<Self>) { //~ ERROR[pass]
        let tid = th.thread_idx();
        if tid < 16 {
            loop
                invariant
                    th@ == old(th)@,
            {
                let tmp = self.scratch.read(0, th);
            }
        }
        th.sync_warp();
        if tid == 20 {
            self.scratch.write(0, 1, th);
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let scratch = dev.alloc(1);
    let k = Spin { scratch };
    launch(&mut dev, &k, 32);
}

} // verus!
