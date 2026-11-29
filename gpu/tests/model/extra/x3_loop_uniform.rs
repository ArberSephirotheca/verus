// X3  examples/barrier_div/loop-uniform.cu  -> verifies
//
//   __global__ void k(int K) { for (int i = 0; i < K; i++) { __syncthreads(); } }
//
// "Barrier inside a loop with a uniform bound": K is a kernel parameter.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct LoopUniform {
    pub k: u32,
}

impl Protocol for LoopUniform {
    open spec fn pre(&self, l: Launch) -> bool {
        true
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        Seq::new(
            (2 * self.k + 1) as nat,
            |j: int|
                if j == 2 * self.k {
                    BlockEv::Guard(false)
                } else if j % 2 == 0 {
                    BlockEv::Guard(true)
                } else {
                    BlockEv::Sync
                },
        )
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl GridProtocol for LoopUniform {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for LoopUniform {
    #[verifier::loop_isolation(false)]
    fn body(&self, th: &mut Thread<Self>) {
        let mut i: u32 = 0;
        while th.uniform_block(i < self.k)
            invariant
                i <= self.k,
                th@ == (State { bphase: i as nat, bpc: 2 * i as nat, ..old(th)@ }),
            decreases self.k - i,
        {
            th.sync_threads();
            i += 1;
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let k = LoopUniform { k: 7 };
    launch_grid(&mut dev, &k, 2, 1024);
}

} // verus!
