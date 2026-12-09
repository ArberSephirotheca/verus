// AN10  a kernel that does not say that it issues asynchronous copies  -> rejected [async-declared]
//
// `Protocol::async_copies` is `false` unless the kernel says otherwise. A kernel for which
// it is `false` has no obligation of this rule, and cannot issue a copy.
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

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        bp == 0 && buf == self.s.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        bp == 0 && buf == self.x.id() && i == tid
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for K {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let v = self.s.cp_async(tid, &self.x, tid, th); //~ ERROR[async-declared]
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
