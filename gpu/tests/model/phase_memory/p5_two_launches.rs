// P5  two launches, the second on what the first left.
//
//   rotate<<<1, 4>>>(x, y);
//   rotate<<<1, 4>>>(y, z);
//
// The host knows z in terms of the x it uploaded: the memory the first run ended with is the
// memory the device holds, and the second run starts from it.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Rotate {
    pub x: Buf,
    pub out: Buf,
    pub s: Buf,  // __shared__ unsigned s[64]
}

impl Rotate {
    /// What `x[i]` held when the launch started.
    pub open spec fn x0(&self, l: Launch, i: int) -> u32 {
        l.run.at(self.x.id(), i, 0, 0)
    }
}

impl Protocol for Rotate {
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

    // the kernel's promise, cell by cell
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

impl Kernel for Rotate {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let n = th.block_dim();
        // phase 0: nobody has stored to x[tid], so the load is the value at the start
        let v = self.x.read(tid, th);
        assert(v == self.x0(th@.launch, tid as int));
        self.s.write(tid, v, th);
        th.sync_threads();

        // phase 1: s[j] was stored by thread j alone, which promised its value
        let j = (tid + 1) % n;
        proof {
            let l = th@.launch;
            assert(self.wr(l, 0, 0, 0, j as nat, self.s.id(), j as int));
            assert(sole_writer(*self, l, 0, 0, j as nat, self.s.id(), j as int));
        }
        th.left_phase(Ghost(0), Ghost(self.s.id()), Ghost(j as int));
        let w = self.s.read(j, th);
        assert(w == self.x0(th@.launch, j as int));
        self.out.write(tid, w, th);
    }
}

/// What the launch leaves in `out`, from the facts `launch_v` gives about the run.
pub proof fn rotate_post(k: Rotate, l: Launch, i: int)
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
    let y = dev.alloc(4);
    let z = dev.alloc(4);
    let s = dev.alloc_shared(64);
    dev.upload(&x, 0, 10);
    dev.upload(&x, 1, 11);
    dev.upload(&x, 2, 12);
    dev.upload(&x, 3, 13);
    let k1 = Rotate { x, out: y, s };
    let run1 = launch_v(&mut dev, &k1, 4);
    let ghost g1 = k1;
    let Rotate { x: _, out: y, s } = k1;
    let k2 = Rotate { x: y, out: z, s };
    let run2 = launch_v(&mut dev, &k2, 4);
    proof {
        let l1 = Launch { gdim: 1, bidx: 0, bdim: 4, cdim: 1, run: run1@ };
        let l2 = Launch { gdim: 1, bidx: 0, bdim: 4, cdim: 1, run: run2@ };
        // the first run: y[i] == x[i + 1]
        rotate_post(g1, l1, 0);
        rotate_post(g1, l1, 1);
        assert(l1.run.at(g1.out.id(), 0, 0, 2) == 11);
        assert(l1.run.at(g1.out.id(), 1, 0, 2) == 12);
        // the second run starts from what the first left: z[i] == y[i + 1]
        rotate_post(k2, l2, 0);
        rotate_post(k2, l2, 3);
    }
    let a = dev.download(&k2.out, 0);
    let b = dev.download(&k2.out, 3);
    assert(a == 12);  // z[0] == y[1] == x[2]
    assert(b == 11);  // z[3] == y[0] == x[1]
}

} // verus!
