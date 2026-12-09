// AN4c  another thread stores to the SOURCE of a copy, one barrier after the copy was issued
//       and before it is waited for  -> rejected [race-free]
//
//   cp_async(&s[threadIdx.x], &x[threadIdx.x]);
//   cp_async_commit();
//   __syncthreads();
//   if (threadIdx.x == 1) x[0] = 9;       // does the copy of thread 0 carry the old x[0] or 9?
//   cp_async_wait<0>();
//
// The copy is in flight in phases 0 and 1, so the footprints declare its source as read in
// both, as the barrier demands (AN4a). In phase 1 that read conflicts with the store.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct K {
    pub x: Buf,
    pub s: Buf,  // __shared__ unsigned s[64]
}

impl Protocol for K {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.gdim == 1
        &&& l.bdim <= 64
        &&& self.s.len() == 64 && self.s.shared()
        &&& l.bdim <= self.x.len() && !self.x.shared()
        &&& 1 <= self.x.len()
    }

    open spec fn async_copies(&self) -> bool {
        true
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| (bp == 0 || bp == 1) && buf == self.s.id() && i == tid
        ||| bp == 1 && wp == 0 && tid == 1 && buf == self.x.id() && i == 0
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        (bp == 0 || bp == 1) && buf == self.x.id() && i == tid
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![BlockEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) { //~ ERROR[race-free]
    }
}

impl Kernel for K {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let v = self.s.cp_async(tid, &self.x, tid, th);
        th.cp_async_commit();
        th.sync_threads();
        if tid == 1 {
            self.x.write(0, 9, th);
        }
        th.cp_async_wait(0);
        assert(th.flights() =~= Map::<(nat, int), Flight>::empty());
    }
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(64);
    let s = dev.alloc_shared(64);
    let k = K { x, s };
    launch(&mut dev, &k, 64);
}

} // verus!
