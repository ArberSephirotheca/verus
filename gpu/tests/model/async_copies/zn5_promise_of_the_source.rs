// ZN5  the kernel promises that every cell of `s` holds the cell of `x`, also beyond `x`
//      -> rejected [values]
//
// The kernel of ZP1 with a promise that does not know of the zero fill. A thread beyond the
// source leaves zero in its cell, and the promise is not kept at the barrier.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Rotate {
    pub n: u32,
    pub x: Buf,
    pub out: Buf,
    pub s: Buf,  // __shared__ unsigned s[64]
}

impl Rotate {
    /// What `x[i]` held when the launch started.
    pub open spec fn x0(&self, l: Launch, i: int) -> u32 {
        l.run.at(self.x.id(), i, 0, 0)
    }

    /// The cell of `x` that thread `tid` names in its copy: its own, or cell 0 beyond `x`.
    pub open spec fn named(&self, tid: int) -> int {
        if tid < self.n {
            tid
        } else {
            0
        }
    }

    /// What cell `i` of `s` holds after the copies: the cell of `x`, or zero beyond it.
    pub open spec fn staged(&self, l: Launch, i: int) -> u32 {
        self.x0(l, i)
    }
}

impl Protocol for Rotate {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.gdim == 1
        &&& l.bdim <= 64
        &&& self.s.len() == 64 && self.s.shared()
        &&& 1 <= self.n <= self.x.len() && !self.x.shared()
        &&& l.bdim <= self.out.len() && !self.out.shared()
        &&& self.x.id() != self.out.id()
    }

    open spec fn async_copies(&self) -> bool {
        true
    }

    // every thread has a copy to its cell of `s`, in every warp phase of the block phase
    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp == 0 && bp == 0 && buf == self.s.id() && i == tid
        ||| cp == 0 && bp == 1 && wp == 0 && buf == self.out.id() && i == tid
    }

    // and the cell of `x` that its copy names
    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp == 0 && bp == 0 && buf == self.x.id() && i == self.named(tid as int)
        ||| cp == 0 && bp == 1 && wp == 0 && buf == self.s.id() && i == (tid + 1) % l.bdim
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![BlockEv::Sync]
    }

    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        &&& bp == 0 && buf == self.s.id() ==> v == self.staged(l, i)
        &&& bp == 1 && buf == self.out.id() ==> v == self.staged(l, (i + 1) % (l.bdim as int))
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
        // phase 0: the copy carries what x[tid] held at the start, or zero
        let take = tid < self.n;
        let j = if take {
            tid
        } else {
            0
        };
        let v = self.s.cp_async_zfill(tid, &self.x, j, take, th);
        th.cp_async_commit();
        th.cp_async_wait(0);
        assert(th.flights() =~= Map::<(nat, int), Flight>::empty());
        th.sync_threads(); //~ ERROR[values]

        // phase 1: s[p] was stored by the copy of thread p alone, which promised its value
        let p = (tid + 1) % n;
        proof {
            let l = th@.launch;
            assert(self.wr(l, 0, 0, 0, p as nat, self.s.id(), p as int));
            assert(sole_writer(*self, l, 0, 0, p as nat, self.s.id(), p as int));
        }
        th.left_phase(Ghost(0), Ghost(self.s.id()), Ghost(p as int));
        let w = self.s.read(p, th);
        assert(w == self.staged(th@.launch, p as int));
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
        l.run.at(k.out.id(), i, 0, 2) == k.staged(l, (i + 1) % (l.bdim as int)),
{
    assert(k.wr(l, 0, 1, 0, i as nat, k.out.id(), i));
    assert(sole_writer(k, l, 0, 1, i as nat, k.out.id(), i));
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(2);
    let out = dev.alloc(4);
    let s = dev.alloc_shared(64);
    dev.upload(&x, 0, 10);
    dev.upload(&x, 1, 11);
    dev.upload(&out, 1, 99);
    let k = Rotate { n: 2, x, out, s };
    let run = launch_v(&mut dev, &k, 4);
    proof {
        let l = Launch { gdim: 1, bidx: 0, bdim: 4, cdim: 1, run: run@ };
        rotate_post(k, l, 0);
        rotate_post(k, l, 1);
        rotate_post(k, l, 3);
    }
    let a = dev.download(&k.out, 0);
    let c = dev.download(&k.out, 3);
    assert(a == 11);  // out[0] == x[1]
    assert(c == 10);  // out[3] == x[0]
}

} // verus!
