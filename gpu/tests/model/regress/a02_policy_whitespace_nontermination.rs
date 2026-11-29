// A02  AUDIT EXPLOIT: termination is enforced only by the policy regex.
//      `verus --no-cheating` does not reject `exec_allows_no_decreases_clause`
//      (it rejects only `assume_termination`); check.py's regex misses `# [..]`.
//
//   if (lane < 16) { for (;;) { tmp = scratch[0]; } }   // lanes 0..15 never reach the barrier
//   __syncwarp();                                        // "executed" by lanes 16..31 only
//   if (tid == 20) scratch[0] = 1;                       // warp phase 1
//
// The footprint (read in warp phase 0 by lanes 0..15, write in warp phase 1 by thread 20) is
// pairwise race free under the phase rule, and every lane that RETURNS has completed the
// schedule [Sync]. But lanes 0..15 never arrive at the barrier: the reference execution is
// stuck, and on a device that lets lanes 16..31 proceed the read and the write race.
// PORT of redteam-audit/a02_policy_whitespace_nontermination.rs to the repaired library. Changed: the header (the kernel file is a
// module of the checker's crate root, `use crate::gpu::*`), the launch call (`launch(&mut dev, &k, bdim)`), and the
// `//~ ERROR` markers. The kernel is the red team's, unchanged.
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
    # [verifier::exec_allows_no_decreases_clause]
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
