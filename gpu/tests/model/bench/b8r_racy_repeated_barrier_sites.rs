// B8r  racy-subgroup-repeated-barrier-sites.cu  (--subgroup-size=32 --block-dim=32)
//      -> rejected (Condition 1)
//
//   struct RepeatedBarrierParams { int iterations; };
//   __global__ void repeated_barrier_sites(RepeatedBarrierParams params, int *output) {
//     __shared__ int row_state[1];
//     if (threadIdx.x == 0) { row_state[0] = 0; }
//     __syncthreads();
//     int value = 0;
//     for (int iteration = 0; iteration < params.iterations; ++iteration) {
//       int previous = row_state[0];
//       value = warp_reduce_sum(previous + threadIdx.x);
//       if (threadIdx.x == 0) { row_state[0] = value; }
//       __syncthreads();
//     }
//     output[threadIdx.x] = value;
//   }
//
// HONEST footprint. In every block phase >= 1 all threads read row_state[0] and thread 0
// writes it, with only a reduction in between: race_free fails.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct RepeatedBarrierSites {
    pub iterations: u32,  // params.iterations
    pub output: Buf,
    pub row_state: Buf,  // __shared__ int row_state[1]
}

impl Protocol for RepeatedBarrierSites {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 32
        &&& self.output.id() != self.row_state.id()
        &&& l.bdim <= self.output.len()
        &&& 1 <= self.row_state.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| buf == self.row_state.id() && i == 0 && tid == 0
        ||| buf == self.output.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        bp >= 1 && buf == self.row_state.id() && i == 0
    }

    // sync, then [guard(true), sync] * iterations, then guard(false)
    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        Seq::new(
            (2 * self.iterations + 2) as nat,
            |k: int|
                if k == 2 * self.iterations + 1 {
                    BlockEv::Guard(false)
                } else if k % 2 == 1 {
                    BlockEv::Guard(true)
                } else {
                    BlockEv::Sync
                },
        )
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        Seq::new(self.iterations as nat, |k: int| WarpEv::Reduce)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) { //~ ERROR[race-free]
    }
}

impl Kernel for RepeatedBarrierSites {
    #[verifier::loop_isolation(false)]
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        if tid == 0 {
            self.row_state.write(0, 0, th);
        }
        th.sync_threads();
        let mut value: u32 = 0;
        let mut iteration: u32 = 0;
        while th.uniform_block(iteration < self.iterations)
            invariant
                iteration <= self.iterations,
                th@ == (State {
                    bphase: 1 + iteration as nat,
                    bpc: 1 + 2 * iteration as nat,
                    wpc: iteration as nat,
                    ..old(th)@
                }),
            decreases self.iterations - iteration,
        {
            let previous = self.row_state.read(0, th);
            value = th.reduce_sum(previous.wrapping_add(tid));
            if tid == 0 {
                self.row_state.write(0, value, th);
            }
            th.sync_threads();
            iteration += 1;
        }
        self.output.write(tid, value, th);
    }
}

} // verus!
