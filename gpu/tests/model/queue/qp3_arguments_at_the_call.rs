// QP3  a kernel object, written by hand, that refers to a variable of the host. The host changes
//      the variable after the launch, when the kernel may not have begun.
//      -> verifies: the launch takes its arguments at the call, and the kernel stores 3. This is
//      a demand on a backend and not a fact about a device: the argument buffer of the launch
//      has to hold the value, not the address of the variable (gpu/ASSUMPTIONS.md, a backend).
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Say<'a> {
    pub out: Buf,
    pub r: &'a u32,
}

impl<'a> Protocol for Say<'a> {
    open spec fn pre(&self, l: Launch) -> bool {
        l.gdim == 1 && l.bdim <= self.out.len() && !self.out.shared()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && bp == 0 && wp == 0 && buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        bp == 0 && buf == self.out.id() ==> v == *self.r
    }

    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        Some(0)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl<'a> Kernel for Say<'a> {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let v = *self.r;
        self.out.write(tid, v, th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let out = dev.alloc(4);
    let mut x: u32 = 3;
    let k = Say { out, r: &x };
    let run = launch_v(&mut dev, &k, 4);
    proof {
        let l = Launch { gdim: 1, bidx: 0, bdim: 4, cdim: 1, run: run@ };
        assert(step(k, l, 0, 0, k.out.id(), 0));
        assert(k.wr(l, 0, 0, 0, 0, k.out.id(), 0));
        assert(sole_writer(k, l, 0, 0, 0, k.out.id(), 0));
    }
    let Say { out, r: _ } = k;
    x = 5;  // the launch may not have begun
    let v = dev.download(&out, 0);
    assert(v == 3);
}

} // verus!
