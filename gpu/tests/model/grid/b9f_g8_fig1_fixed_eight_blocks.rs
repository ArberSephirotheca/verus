// B9f-g8  B9f launched on a grid of EIGHT blocks  -> rejected
//
// The original proof of concept launched "block 3 of 8" of this kernel and verified it. A
// launch runs all eight blocks, and thread t of every block writes ids[t]: an inter-block race.
// The kernel is a one-block kernel (the paper: "one warp per block"); B9f launches it so.
//
// B9f  Figure 1 fixed with a warp memory barrier
//
// The fix that llama.cpp merged (PR #28475): a __syncwarp() before the shared-array reads.
//
//   if (threadIdx.x % 2 == 0) shared[threadIdx.x / 2] = threadIdx.x;
//   int head = __shfl_sync(0xffffffff, threadIdx.x, 0);
//   __syncwarp();
//   if (threadIdx.x < 16) ids[threadIdx.x] = shared[threadIdx.x] + head;
//
// The writes are in warp phase 0, the reads in warp phase 1; with one warp per block every
// write/read pair is ordered by the warp barrier.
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
        ||| wp == 0 && buf == self.shared.id() && tid % 2 == 0 && i == tid / 2
        ||| buf == self.ids.id() && tid < 16 && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        wp == 1 && buf == self.shared.id() && tid < 16 && i == tid
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::Shfl, WarpEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl GridProtocol for MmIds {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) { //~ ERROR[grid-race-free]
    }
}

impl Kernel for MmIds {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        if tid % 2 == 0 {
            self.shared.write(tid / 2, tid, th);
        }
        let head = th.shfl(tid, 0);
        th.sync_warp();
        if tid < 16 {
            let e = self.shared.read(tid, th);
            self.ids.write(tid, e.wrapping_add(head), th);
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let shared = dev.alloc_shared(32);
    let ids = dev.alloc(32);
    let k = MmIds { shared, ids };
    launch_grid(&mut dev, &k, 8, 32);
}

} // verus!
