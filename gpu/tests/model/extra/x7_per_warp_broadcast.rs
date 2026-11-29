// X7  a warp barrier in a block of SEVERAL warps  -> verifies
//
//   __global__ void per_warp_broadcast(int *out) {      // e.g. blockDim.x = 128: 4 warps
//     __shared__ int row[32];                           // one cell per warp
//     int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
//     if (lane == 0) row[warp] = 7 * warp;              // lane 0 publishes
//     __syncwarp();
//     out[threadIdx.x] = row[warp];                     // every lane of the warp reads
//   }
//
// (The flash-attention kernels publish KQ_rowsum[j] / KQ_max[j] from lane 0 this way.)
// Exercises both arms of the checker's rule in one pairwise proof: two threads of the same
// warp are ordered by the warp barrier (different warp phases); two threads of different
// warps are concurrent whatever their warp phases, and never touch the same cell.
// No launch fact about the number of warps is needed.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct PerWarpBroadcast {
    pub row: Buf,  // __shared__ int row[32]
    pub out: Buf,
}

impl Protocol for PerWarpBroadcast {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& self.row.id() != self.out.id()
        &&& 32 <= self.row.len()
        &&& l.bdim <= self.out.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| wp == 0 && buf == self.row.id() && tid % 32 == 0 && i == tid / 32
        ||| buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        wp == 1 && buf == self.row.id() && i == tid / 32
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for PerWarpBroadcast {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let warp = tid / 32;
        let lane = tid % 32;
        if lane == 0 {
            self.row.write(warp, 7 * warp, th);
        }
        th.sync_warp();
        let v = self.row.read(warp, th);
        self.out.write(tid, v, th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let row = dev.alloc_shared(32);
    let out = dev.alloc(128);
    let k = PerWarpBroadcast { row, out };
    launch(&mut dev, &k, 128);
}

} // verus!
