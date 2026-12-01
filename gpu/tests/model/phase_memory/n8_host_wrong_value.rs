// N8  rejected. The host claims another value than the one the launch leaves (out[3] is x[0],
// which is 10).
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

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp == 0 && bp == 0 && wp == 0 && buf == self.s.id() && i == tid
        ||| cp == 0 && bp == 1 && wp == 0 && buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp == 0 && bp == 0 && wp == 0 && buf == self.x.id() && i == tid
        ||| cp == 0 && bp == 1 && wp == 0 && buf == self.s.id() && i == (tid + 1) % l.bdim
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![BlockEv::Sync]
    }

    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        &&& bp == 0 && buf == self.s.id() ==> v == self.x0(l, i)
        &&& bp == 1 && buf == self.out.id() ==> v == self.x0(l, (i + 1) % (l.bdim as int))
    }

    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        Some(1)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for K {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let n = th.block_dim();
        let v = self.x.read(tid, th);
        self.s.write(tid, v, th);
        th.sync_threads();

        let j = (tid + 1) % n;
        proof {
            let l = th@.launch;
            assert(self.wr(l, 0, 0, 0, j as nat, self.s.id(), j as int));
            assert(sole_writer(*self, l, 0, 0, j as nat, self.s.id(), j as int));
        }
        th.left_phase(Ghost(0), Ghost(self.s.id()), Ghost(j as int));
        let w = self.s.read(j, th);
        self.out.write(tid, w, th);

    }
}

pub proof fn post(k: K, l: Launch, i: int)
    requires
        l.wf(),
        k.pre(l),
        0 <= i < l.bdim,
        step(k, l, 0, 1, k.out.id(), i),
    ensures
        l.run.at(k.out.id(), i, 0, 2) == k.x0(l, (i + 1) % (l.bdim as int)),
{
    assert(k.wr(l, 0, 1, 0, i as nat, k.out.id(), i));
    assert(sole_writer(k, l, 0, 1, i as nat, k.out.id(), i));
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(4);
    let out = dev.alloc(4);
    let s = dev.alloc_shared(64);
    dev.upload(&x, 0, 10);
    dev.upload(&x, 1, 11);
    let k = K { x, out, s };
    let run = launch_v(&mut dev, &k, 4);
    proof {
        let l = Launch { gdim: 1, bidx: 0, bdim: 4, cdim: 1, run: run@ };
        post(k, l, 3);
    }
    let b = dev.download(&k.out, 3);
    assert(b == 11); //~ ERROR[msg:assertion failed]
}

} // verus!
