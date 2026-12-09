// AP3  the thread that issued a copy loads from its destination after the wait, with no
// barrier: the wait makes the copy the thread's own.
//
//   __global__ void copy_then_use(const unsigned *x, unsigned *out) {
//     __shared__ unsigned s[64];
//     cp_async(&s[threadIdx.x], &x[threadIdx.x]);
//     cp_async_commit();
//     cp_async_wait<0>();
//     out[threadIdx.x] = s[threadIdx.x] + 1;
//   }
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct K {
    pub x: Buf,
    pub out: Buf,
    pub s: Buf,
}

impl K {
    pub open spec fn x0(&self, l: Launch, i: int) -> u32 {
        l.run.at(self.x.id(), i, 0, 0)
    }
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
        ||| cp == 0 && bp == 0 && buf == self.s.id() && i == tid
        ||| cp == 0 && bp == 0 && wp == 0 && buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && bp == 0 && buf == self.x.id() && i == tid
    }

    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        bp == 0 && buf == self.out.id() ==> v == self.x0(l, i).wrapping_add(1)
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
        let v = self.s.cp_async(tid, &self.x, tid, th);
        th.cp_async_commit();
        th.cp_async_wait(0);
        assert(th.flights() =~= Map::<(nat, int), Flight>::empty());
        let r = self.s.read(tid, th);
        assert(r == self.x0(th@.launch, tid as int));
        self.out.write(tid, r.wrapping_add(1), th);
    }
}

pub proof fn post(k: K, l: Launch, i: int)
    requires
        l.wf(),
        k.pre(l),
        0 <= i < l.bdim,
        step(k, l, 0, 0, k.out.id(), i),
    ensures
        l.run.at(k.out.id(), i, 0, 1) == k.x0(l, i).wrapping_add(1),
{
    assert(k.wr(l, 0, 0, 0, i as nat, k.out.id(), i));
    assert(sole_writer(k, l, 0, 0, i as nat, k.out.id(), i));
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(4);
    let out = dev.alloc(4);
    let s = dev.alloc_shared(64);
    dev.upload(&x, 2, 41);
    let k = K { x, out, s };
    let run = launch_v(&mut dev, &k, 4);
    proof {
        let l = Launch { gdim: 1, bidx: 0, bdim: 4, cdim: 1, run: run@ };
        post(k, l, 2);
    }
    let a = dev.download(&k.out, 2);
    assert(a == 42);
}

} // verus!
