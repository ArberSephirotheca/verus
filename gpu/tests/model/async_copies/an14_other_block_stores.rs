// AN14  a thread of another block stores to the source of a copy  -> rejected [grid-race-free]
//
//   __global__ void k(unsigned *x) {                // launched on two blocks
//     __shared__ unsigned s[64];
//     cp_async(&s[threadIdx.x], &x[threadIdx.x]);   // every block copies the same cells of x
//     cp_async_commit();
//     cp_async_wait<0>();
//     __syncthreads();
//     if (blockIdx.x == 0) x[threadIdx.x] = 0;      // while block 1 may still be copying
//   }
//
// Inside one block the barrier and the wait order the copy before the store. Nothing orders
// two blocks. The copy is in the read footprint of its thread, so the existing condition
// between blocks finds the conflict.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct K {
    pub x: Buf,
    pub s: Buf,  // __shared__ unsigned s[64]
}

impl Protocol for K {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim <= 64
        &&& self.s.len() == 64 && self.s.shared()
        &&& l.bdim <= self.x.len() && !self.x.shared()
    }

    open spec fn async_copies(&self) -> bool {
        true
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| bp == 0 && buf == self.s.id() && i == tid
        ||| bp == 1 && wp == 0 && l.bidx == 0 && buf == self.x.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        bp == 0 && buf == self.x.id() && i == tid
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![BlockEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl GridProtocol for K {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) { //~ ERROR[grid-race-free]
    }
}

impl Kernel for K {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let v = self.s.cp_async(tid, &self.x, tid, th);
        th.cp_async_commit();
        th.cp_async_wait(0);
        assert(th.flights() =~= Map::<(nat, int), Flight>::empty());
        th.sync_threads();
        if th.block_idx() == 0 {
            self.x.write(tid, 0, th);
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(64);
    let s = dev.alloc_shared(64);
    let k = K { x, s };
    launch_grid(&mut dev, &k, 2, 64);
}

} // verus!
