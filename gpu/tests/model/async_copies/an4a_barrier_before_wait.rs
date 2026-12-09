// AN4a  a barrier while the copy is in flight, and the next block phase does not declare it
//       -> rejected [async-footprint] at the barrier
//
//   cp_async(&s[threadIdx.x], &x[threadIdx.x]);
//   cp_async_commit();
//   __syncthreads();                      // a barrier does not complete a copy
//   if (threadIdx.x != 0) out[threadIdx.x] = s[0];
//   cp_async_wait<0>();
//
// The footprints say that `s[tid]` is written in phase 0 only, so they are race free: the
// loads of `s[0]` are in phase 1. But the copy of thread 0 is still in flight in phase 1.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct K {
    pub x: Buf,
    pub y: Buf,
    pub out: Buf,
    pub s: Buf,   // __shared__ unsigned s[64]
    pub s2: Buf,  // __shared__ unsigned s2[64]
}

impl Protocol for K {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.gdim == 1
        &&& l.bdim <= 64
        &&& self.s.len() == 64 && self.s.shared()
        &&& self.s2.len() == 64 && self.s2.shared()
        &&& self.s.id() != self.s2.id()
        &&& l.bdim <= self.x.len() && !self.x.shared()
        &&& l.bdim <= self.y.len() && !self.y.shared()
        &&& l.bdim <= self.out.len() && !self.out.shared()
        &&& self.x.id() != self.out.id()
        &&& self.y.id() != self.out.id()
        &&& self.x.id() != self.y.id()
    }

    open spec fn async_copies(&self) -> bool {
        true
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| bp == 0 && buf == self.s.id() && i == tid
        ||| bp == 1 && wp == 0 && buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| bp == 0 && buf == self.x.id() && i == tid
        ||| bp == 1 && wp == 0 && tid != 0 && buf == self.s.id() && i == 0
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![BlockEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for K {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let v = self.s.cp_async(tid, &self.x, tid, th);
        th.cp_async_commit();
        th.sync_threads(); //~ ERROR[async-footprint]
        if tid != 0 {
            let r = self.s.read(0, th);
            self.out.write(tid, r, th);
        }
        th.cp_async_wait(0);
        assert(th.flights() =~= Map::<(nat, int), Flight>::empty());
    }
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(64);
    let y = dev.alloc(64);
    let out = dev.alloc(64);
    let s = dev.alloc_shared(64);
    let s2 = dev.alloc_shared(64);
    let k = K { x, y, out, s, s2 };
    launch(&mut dev, &k, 64);
}

} // verus!
