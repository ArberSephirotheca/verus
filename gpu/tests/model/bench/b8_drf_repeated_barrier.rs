// B8  drf-subgroup-repeated-barrier.cu  (--subgroup-size=32 --block-dim=32)  -> verifies
//
//   __device__ int warp_reduce_sum(int value);
//   __global__ void repeated_barrier(int *output) {
//     __shared__ int values[32];
//     int value = threadIdx.x;
//     for (int iteration = 0; iteration < 2; ++iteration) {
//       values[threadIdx.x] = value;
//       __syncthreads();
//       value = warp_reduce_sum(values[threadIdx.x]);
//       __syncthreads();
//     }
//     output[threadIdx.x] = value;
//   }
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct RepeatedBarrier {
    pub output: Buf,
    pub values: Buf,  // __shared__ int values[32]
}

impl Protocol for RepeatedBarrier {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim <= 32
        &&& self.values.len() == 32
        &&& l.bdim <= self.output.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        (buf == self.values.id() || buf == self.output.id()) && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.values.id() && i == tid
    }

    // the loop guard is block-uniform (the loop contains block barriers)
    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![
            BlockEv::Guard(true),
            BlockEv::Sync,
            BlockEv::Sync,
            BlockEv::Guard(true),
            BlockEv::Sync,
            BlockEv::Sync,
            BlockEv::Guard(false),
        ]
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::Reduce, WarpEv::Reduce]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for RepeatedBarrier {
    #[verifier::loop_isolation(false)]
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let mut value = tid;
        let mut iteration: u32 = 0;
        while th.uniform_block(iteration < 2)
            invariant
                iteration <= 2,
                th@ == (State {
                    bphase: 2 * iteration as nat,
                    bpc: 3 * iteration as nat,
                    wpc: iteration as nat,
                    ..old(th)@
                }),
            decreases 2 - iteration,
        {
            self.values.write(tid, value, th);
            th.sync_threads();
            value = th.reduce_sum(self.values.read(tid, th));
            th.sync_threads();
            iteration += 1;
        }
        self.output.write(tid, value, th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let output = dev.alloc(32);
    let values = dev.alloc_shared(32);
    let k = RepeatedBarrier { output, values };
    launch(&mut dev, &k, 32);
}

} // verus!
