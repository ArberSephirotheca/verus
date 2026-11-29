// B6  drf-subgroup-shuffle-syncwarp.cu  (--subgroup-size=32 --block-dim=32)  -> verifies
//
//   __global__ void syncwarp_orders_memory_after_shuffle(int *output) {
//     __shared__ int scratch[1];
//     if (threadIdx.x == 0) { scratch[0] = 1; }
//     int value = __shfl_sync(0xffffffffu, (int)threadIdx.x, 0);
//     __syncwarp();
//     output[threadIdx.x] = scratch[0] + value;
//   }
//
// The write is in warp phase 0, the read in warp phase 1. A warp barrier orders only threads
// of one warp, so the contract needs the launch fact "one warp per block".
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct ShuffleSyncwarp {
    pub output: Buf,
    pub scratch: Buf,  // __shared__ int scratch[1]
}

impl Protocol for ShuffleSyncwarp {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 32
        &&& self.output.id() != self.scratch.id()
        &&& l.bdim <= self.output.len()
        &&& 1 <= self.scratch.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| wp == 0 && buf == self.scratch.id() && i == 0 && tid == 0
        ||| buf == self.output.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        wp == 1 && buf == self.scratch.id() && i == 0
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::Shfl, WarpEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for ShuffleSyncwarp {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        if tid == 0 {
            self.scratch.write(0, 1, th);
        }
        let value = th.shfl(tid, 0);
        th.sync_warp();
        let s = self.scratch.read(0, th);
        self.output.write(tid, s.wrapping_add(value), th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let output = dev.alloc(32);
    let scratch = dev.alloc_shared(1);
    let k = ShuffleSyncwarp { output, scratch };
    launch(&mut dev, &k, 32);
}

} // verus!
