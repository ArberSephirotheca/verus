// P4  the value a thread LEAVES: a store that is overwritten, and a store that is skipped.
//
//   __global__ void mark(const unsigned *x, unsigned *out) {        // one block of n threads
//     __shared__ unsigned s[64];
//     s[threadIdx.x] = 0;                       // overwritten by the next line
//     s[threadIdx.x] = x[threadIdx.x];
//     __syncthreads();
//     if (s[threadIdx.x] != 0) out[threadIdx.x] = 1;   // or out[threadIdx.x] stays as it was
//   }
//
// The promise for s[t] holds for the last store, not for the first. The footprint lets every
// thread store to out[t]; a thread that does not store keeps the promise with the value the
// cell had, and the host then knows that this cell is unchanged.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Mark {
    pub x: Buf,
    pub out: Buf,
    pub s: Buf,
}

impl Mark {
    pub open spec fn x0(&self, l: Launch, i: int) -> u32 {
        l.run.at(self.x.id(), i, 0, 0)
    }
}

impl Protocol for Mark {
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
        ||| cp == 0 && bp == 1 && wp == 0 && buf == self.s.id() && i == tid
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![BlockEv::Sync]
    }

    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        &&& bp == 0 && buf == self.s.id() ==> v == self.x0(l, i)
        &&& bp == 1 && buf == self.out.id() ==> v == (if self.x0(l, i) != 0 {
            1u32
        } else {
            l.run.at(self.out.id(), i, 0, 1)
        })
    }

    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        Some(1)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Mark {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let v = self.x.read(tid, th);
        self.s.write(tid, 0, th);
        self.s.write(tid, v, th);
        th.sync_threads();

        proof {
            let l = th@.launch;
            assert(self.wr(l, 0, 0, 0, tid as nat, self.s.id(), tid as int));
            assert(sole_writer(*self, l, 0, 0, tid as nat, self.s.id(), tid as int));
        }
        th.left_phase(Ghost(0), Ghost(self.s.id()), Ghost(tid as int));
        let w = self.s.read(tid, th);
        if w != 0 {
            self.out.write(tid, 1, th);
        }
    }
}

/// out[i] after the launch: 1 where x[i] was not 0, and what it was before otherwise.
pub proof fn mark_post(k: Mark, l: Launch, i: int)
    requires
        l.wf(),
        k.pre(l),
        0 <= i < l.bdim,
        step(k, l, 0, 0, k.out.id(), i),
        step(k, l, 0, 1, k.out.id(), i),
    ensures
        l.run.at(k.out.id(), i, 0, 2) == (if k.x0(l, i) != 0 {
            1u32
        } else {
            l.run.at(k.out.id(), i, 0, 0)
        }),
{
    // phase 0: nobody may write out[i]
    assert(no_writer(k, l, 0, 0, k.out.id(), i));
    // phase 1: thread i alone may write out[i]
    assert(k.wr(l, 0, 1, 0, i as nat, k.out.id(), i));
    assert(sole_writer(k, l, 0, 1, i as nat, k.out.id(), i));
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(2);
    let out = dev.alloc(2);
    let s = dev.alloc_shared(64);
    dev.upload(&x, 0, 0);
    dev.upload(&x, 1, 5);
    dev.upload(&out, 0, 7);
    dev.upload(&out, 1, 7);
    let k = Mark { x, out, s };
    let run = launch_v(&mut dev, &k, 2);
    proof {
        let l = Launch { gdim: 1, bidx: 0, bdim: 2, cdim: 1, run: run@ };
        mark_post(k, l, 0);
        mark_post(k, l, 1);
    }
    let a = dev.download(&k.out, 0);
    let b = dev.download(&k.out, 1);
    assert(a == 7);  // x[0] == 0: out[0] is as the host left it
    assert(b == 1);  // x[1] != 0
}

} // verus!
