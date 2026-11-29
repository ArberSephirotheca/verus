// B9  WarpDRF paper Figure 1 (the llama.cpp mm_ids_helper pattern)  -> rejected (Condition 1)
//
//   // executed by one warp per block
//   if (cond)             // warp divergent branch
//     shared[i] = ...;    // write
//   shfl_sync(...);
//   ... = shared[j];      // read
//
// Concrete instance in the spirit of mm_ids_helper (ID compaction): the selected lanes (here
// the even ones) each store their id at their compacted rank, shared[tid/2]; after a
// shuffle every lane tid < 16 reads compacted entry shared[tid] and copies it out.
//
//   if (threadIdx.x % 2 == 0) shared[threadIdx.x / 2] = threadIdx.x;
//   int head = __shfl_sync(0xffffffff, threadIdx.x, 0);
//   if (threadIdx.x < 16) ids[threadIdx.x] = shared[threadIdx.x] + head;
//
// HONEST footprint. Lane 2 writes shared[1] and lane 1 reads shared[1] in the same phase:
// the shuffle orders nothing, so race_free fails. Participation is fine (the shuffle is at
// top level and the warp schedule is followed).
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct MmIds {
    pub shared: Buf,  // __shared__ int shared[32]
    pub ids: Buf,
}

impl Protocol for MmIds {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 32  // one warp per block
        &&& self.shared.id() != self.ids.id()
        &&& 32 <= self.shared.len()
        &&& 32 <= self.ids.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| buf == self.shared.id() && tid % 2 == 0 && i == tid / 2
        ||| buf == self.ids.id() && tid < 16 && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.shared.id() && tid < 16 && i == tid
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::Shfl]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) { //~ ERROR[race-free]
    }
}

impl Kernel for MmIds {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        if tid % 2 == 0 {
            self.shared.write(tid / 2, tid, th);
        }
        let head = th.shfl(tid, 0);
        if tid < 16 {
            let e = self.shared.read(tid, th);
            self.ids.write(tid, e.wrapping_add(head), th);
        }
    }
}

} // verus!
