// B5  racy-subgroup-shuffle.cu  (--subgroup-size=32 --block-dim=32)  -> rejected (Condition 1)
//
//   __global__ void shuffle_does_not_order_memory(int *output) {
//     __shared__ int scratch[1];
//     if (threadIdx.x == 0) { scratch[0] = 1; }
//     int value = __shfl_sync(0xffffffffu, (int)threadIdx.x, 0);
//     output[threadIdx.x] = scratch[0] + value;
//   }
//
// HONEST footprint: thread 0 may write scratch[0], every thread may read it. The shuffle
// advances no phase, so both accesses are in phase (0,0): race_free fails.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct ShuffleKernel {
    pub output: Buf,
    pub scratch: Buf,  // __shared__ int scratch[1]
}

impl Protocol for ShuffleKernel {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 32
        &&& self.output.id() != self.scratch.id()
        &&& l.bdim <= self.output.len()
        &&& 1 <= self.scratch.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| buf == self.scratch.id() && i == 0 && tid == 0
        ||| buf == self.output.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.scratch.id() && i == 0
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::Shfl]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) { //~ ERROR[race-free]
    }
}

impl Kernel for ShuffleKernel {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        if tid == 0 {
            self.scratch.write(0, 1, th);
        }
        let value = th.shfl(tid, 0);
        let s = self.scratch.read(0, th);
        self.output.write(tid, s.wrapping_add(value), th);
    }
}

} // verus!
