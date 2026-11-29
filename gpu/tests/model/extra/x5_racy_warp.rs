// X5  examples/drf/racy-warp.cu ("Incorrect use of __syncwarp()")  -> rejected (Condition 1)
//
//   __global__ void saxpy_racy(int n, float a, float *shmem, float *y) {
//     unsigned tid = threadIdx.x;
//     shmem[tid] += shmem[tid+16]; __syncwarp();
//     shmem[tid] += shmem[tid+8];  __syncwarp();
//     shmem[tid] += shmem[tid+4];  __syncwarp();
//     shmem[tid] += shmem[tid+2];  __syncwarp();
//     shmem[tid] += shmem[tid+1];  __syncwarp();
//   }
//
// Also in faial-subgroup's `unsupported` list. HONEST footprint: in warp phase k thread t
// writes shmem[t] and reads shmem[t + (16 >> k)], which thread t + (16 >> k) writes in the
// same phase. race_free fails.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct RacyWarp {
    pub shmem: Buf,
}

pub open spec fn offset(k: int) -> int {
    if k == 0 {
        16
    } else if k == 1 {
        8
    } else if k == 2 {
        4
    } else if k == 3 {
        2
    } else {
        1
    }
}

impl Protocol for RacyWarp {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim <= 32
        &&& l.bdim + 16 <= self.shmem.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        wp <= 4 && buf == self.shmem.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        wp <= 4 && buf == self.shmem.id() && i == tid + offset(wp as int)
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        Seq::new(5, |k: int| WarpEv::Sync)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) { //~ ERROR[race-free]
    }
}

impl Kernel for RacyWarp {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let mut v = self.shmem.read(tid, th).wrapping_add(self.shmem.read(tid + 16, th));
        self.shmem.write(tid, v, th);
        th.sync_warp();
        v = self.shmem.read(tid, th).wrapping_add(self.shmem.read(tid + 8, th));
        self.shmem.write(tid, v, th);
        th.sync_warp();
        v = self.shmem.read(tid, th).wrapping_add(self.shmem.read(tid + 4, th));
        self.shmem.write(tid, v, th);
        th.sync_warp();
        v = self.shmem.read(tid, th).wrapping_add(self.shmem.read(tid + 2, th));
        self.shmem.write(tid, v, th);
        th.sync_warp();
        v = self.shmem.read(tid, th).wrapping_add(self.shmem.read(tid + 1, th));
        self.shmem.write(tid, v, th);
        th.sync_warp();
    }
}

} // verus!
