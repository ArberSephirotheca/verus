// X4  examples/drf/drf-warp.cu  -> verifies (with the launch fact: one warp per block)
//
//   __global__ void saxpy_racefree(int n, float a, float *shmem, float *y) {
//     unsigned tid = threadIdx.x;
//     int v = 0;
//     v += shmem[tid+16]; __syncwarp();
//     shmem[tid] = v;     __syncwarp();
//     v += shmem[tid+8];  __syncwarp();
//     shmem[tid] = v;     __syncwarp();
//     v += shmem[tid+4];  __syncwarp();
//     shmem[tid] = v;     __syncwarp();
//     v += shmem[tid+2];  __syncwarp();
//     shmem[tid] = v;     __syncwarp();
//     v += shmem[tid+1];  __syncwarp();
//     shmem[tid] = v;
//   }
//
// This fixture is in faial-subgroup's `unsupported` list (no asserted verdict). Ten dynamic
// warp phases: even phases 2k read shmem[tid + (16 >> k)], odd phases write shmem[tid].
// With two warps per block the write shmem[32] of warp 1 could meet the read shmem[31+1] of
// warp 0, so the contract needs blockDim.x <= 32.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct DrfWarp {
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

impl Protocol for DrfWarp {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim <= 32
        &&& l.bdim + 16 <= self.shmem.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        wp % 2 == 1 && buf == self.shmem.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        wp % 2 == 0 && wp <= 8 && buf == self.shmem.id() && i == tid + offset(wp as int / 2)
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        Seq::new(9, |k: int| WarpEv::Sync)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for DrfWarp {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let mut v: u32 = 0;
        v = v.wrapping_add(self.shmem.read(tid + 16, th));
        th.sync_warp();
        self.shmem.write(tid, v, th);
        th.sync_warp();
        v = v.wrapping_add(self.shmem.read(tid + 8, th));
        th.sync_warp();
        self.shmem.write(tid, v, th);
        th.sync_warp();
        v = v.wrapping_add(self.shmem.read(tid + 4, th));
        th.sync_warp();
        self.shmem.write(tid, v, th);
        th.sync_warp();
        v = v.wrapping_add(self.shmem.read(tid + 2, th));
        th.sync_warp();
        self.shmem.write(tid, v, th);
        th.sync_warp();
        v = v.wrapping_add(self.shmem.read(tid + 1, th));
        th.sync_warp();
        self.shmem.write(tid, v, th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let shmem = dev.alloc(48);
    let k = DrfWarp { shmem };
    launch(&mut dev, &k, 32);
}

} // verus!
