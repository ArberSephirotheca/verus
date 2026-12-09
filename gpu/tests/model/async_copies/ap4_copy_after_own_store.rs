// AP4  a copy issued after the thread's own store to the source carries the stored value.
//
//   __global__ void k(unsigned *x, unsigned *out) {       // one block
//     __shared__ unsigned s[64];
//     x[threadIdx.x] = 5;
//     cp_async(&s[threadIdx.x], &x[threadIdx.x]);         // ordered after the store above
//     cp_async_commit();
//     cp_async_wait<0>();
//     out[threadIdx.x] = s[threadIdx.x];                  // 5
//   }
//
// PTX: an asynchronous operation is ordered after the prior instructions of its thread.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct K {
    pub x: Buf,
    pub out: Buf,
    pub s: Buf,
}

impl Protocol for K {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.gdim == 1
        &&& l.bdim <= 64
        &&& self.s.len() == 64 && self.s.shared()
        &&& l.bdim <= self.x.len() && !self.x.shared()
        &&& l.bdim <= self.out.len() && !self.out.shared()
        &&& self.x.id() != self.out.id()
    }

    open spec fn async_copies(&self) -> bool {
        true
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| bp == 0 && buf == self.s.id() && i == tid
        ||| bp == 0 && buf == self.x.id() && i == tid
        ||| bp == 0 && wp == 0 && buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        bp == 0 && buf == self.out.id() ==> v == 5
    }

    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        Some(0)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for K {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        self.x.write(tid, 5, th);
        let v = self.s.cp_async(tid, &self.x, tid, th);
        assert(v@ == 5);
        th.cp_async_commit();
        th.cp_async_wait(0);
        assert(th.flights() =~= Map::<(nat, int), Flight>::empty());
        let r = self.s.read(tid, th);
        assert(r == 5);
        self.out.write(tid, r, th);
    }
}

pub proof fn post(k: K, l: Launch, i: int)
    requires
        l.wf(),
        k.pre(l),
        0 <= i < l.bdim,
        step(k, l, 0, 0, k.out.id(), i),
    ensures
        l.run.at(k.out.id(), i, 0, 1) == 5,
{
    assert(k.wr(l, 0, 0, 0, i as nat, k.out.id(), i));
    assert(sole_writer(k, l, 0, 0, i as nat, k.out.id(), i));
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(4);
    let out = dev.alloc(4);
    let s = dev.alloc_shared(64);
    let k = K { x, out, s };
    let run = launch_v(&mut dev, &k, 4);
    proof {
        let l = Launch { gdim: 1, bidx: 0, bdim: 4, cdim: 1, run: run@ };
        post(k, l, 2);
    }
    let a = dev.download(&k.out, 2);
    assert(a == 5);
}

} // verus!
