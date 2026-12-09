// AN8  `cp_async_wait<1>` leaves the most recent group in flight  -> rejected [async-in-flight]
//
//   cp_async(&s[threadIdx.x], &x[threadIdx.x]);   cp_async_commit();   // group A
//   cp_async(&s2[threadIdx.x], &y[threadIdx.x]);  cp_async_commit();   // group B
//   cp_async_wait<1>();                   // A is complete
//   unsigned a = s[threadIdx.x];          // accepted
//   unsigned b = s2[threadIdx.x];         // B may still be in flight
//   cp_async_wait<0>();
//   out[threadIdx.x] = a + b;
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
        ||| bp == 0 && wp == 0 && buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| bp == 0 && buf == self.x.id() && i == tid
        ||| bp == 0 && buf == self.y.id() && i == tid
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
        let a = self.s.read(tid, th);
        let b = self.s2.read(tid, th); //~ ERROR[async-in-flight]
        th.cp_async_wait(0);
        assert(th.flights() =~= Map::<(nat, int), Flight>::empty());
        self.out.write(tid, a.wrapping_add(b), th);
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
