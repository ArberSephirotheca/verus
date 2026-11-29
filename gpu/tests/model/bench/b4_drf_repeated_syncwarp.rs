// B4  drf-subgroup-repeated-syncwarp.cu  (--subgroup-size=32 --block-dim=32)  -> verifies
//
//   __device__ int warp_reduce_sum(int value);
//   __global__ void repeated_syncwarp(int *output) {
//     int value = threadIdx.x;
//     for (int iteration = 0; iteration < 2; ++iteration) {
//       value = warp_reduce_sum(value);
//       __syncwarp();
//     }
//     output[threadIdx.x] = value;
//   }
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct RepeatedSyncwarp {
    pub output: Buf,
}

impl Protocol for RepeatedSyncwarp {
    open spec fn pre(&self, l: Launch) -> bool {
        l.bdim <= self.output.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.output.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    // the loop guard is evaluated three times; each iteration reduces, then syncs the warp
    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![
            WarpEv::Guard(true),
            WarpEv::Reduce,
            WarpEv::Sync,
            WarpEv::Guard(true),
            WarpEv::Reduce,
            WarpEv::Sync,
            WarpEv::Guard(false),
        ]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for RepeatedSyncwarp {
    #[verifier::loop_isolation(false)]
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let mut value = tid;
        let mut iteration: u32 = 0;
        while th.uniform_warp(iteration < 2)
            invariant
                iteration <= 2,
                th@ == (State { wphase: iteration as nat, wpc: 3 * iteration as nat, ..old(th)@ }),
            decreases 2 - iteration,
        {
            value = th.reduce_sum(value);
            th.sync_warp();
            iteration += 1;
        }
        self.output.write(tid, value, th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let output = dev.alloc(32);
    let k = RepeatedSyncwarp { output };
    launch(&mut dev, &k, 32);
}

} // verus!
