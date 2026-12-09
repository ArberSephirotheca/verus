// AN9  AP2 with the second barrier forgotten: the tile fetched ahead is loaded one phase
//      early  -> rejected [async-footprint] at the barrier
//
//   cp_async(&s[threadIdx.x], &x[threadIdx.x]);   cp_async_commit();   // group A
//   cp_async(&s2[threadIdx.x], &y[threadIdx.x]);  cp_async_commit();   // group B
//   cp_async_wait<1>();                   // A is complete; B may still be in flight
//   __syncthreads();
//   if (threadIdx.x != 0) out[threadIdx.x] = s[0] + s2[0];
//   cp_async_wait<0>();
//
// The author takes group B for complete at the barrier and declares `s2[tid]` written in
// phase 0 only. Those footprints are race free; the barrier is where the copy of group B is
// found in flight in a phase that does not declare it. Declaring it gives AN4b's race.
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
        ||| bp == 0 && buf == self.s2.id() && i == tid
        ||| bp == 1 && wp == 0 && buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| bp == 0 && buf == self.x.id() && i == tid
        ||| bp == 0 && buf == self.y.id() && i == tid
        ||| bp == 1 && wp == 0 && tid != 0 && buf == self.s.id() && i == 0
        ||| bp == 1 && wp == 0 && tid != 0 && buf == self.s2.id() && i == 0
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
        let va = self.s.cp_async(tid, &self.x, tid, th);
        th.cp_async_commit();
        let vb = self.s2.cp_async(tid, &self.y, tid, th);
        th.cp_async_commit();
        th.cp_async_wait(1);
        th.sync_threads(); //~ ERROR[async-footprint]
        if tid != 0 {
            let a = self.s.read(0, th);
            let b = self.s2.read(0, th);
            self.out.write(tid, a.wrapping_add(b), th);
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
