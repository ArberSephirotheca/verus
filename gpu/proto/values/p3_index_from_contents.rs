// P3  a store whose index is loaded from memory: the kernel REQUIRES something of the contents.
//
//   __global__ void scatter(const unsigned *idx, unsigned *out) {   // one block
//     out[idx[threadIdx.x]] = threadIdx.x;
//   }
//
// It is race free only if the entries of idx differ, and in bounds only if they are below the
// length of out. Both are facts about what the buffer holds when the launch starts, written
// in `pre` with `l.run.at(idx, i, 0, 0)`. `launch_v` asks for `pre` only of runs that start
// from the device's contents, so the host can discharge it from what it uploaded. (Against
// the model as it is, such a precondition can never be discharged: the launch rule asks it of
// every run. gpu/tests/model/regress/completeness/a10_incomplete_memory_precondition.rs.)
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Scatter {
    pub idx: Buf,
    pub out: Buf,
}

impl Scatter {
    /// idx[t] when the launch starts.
    pub open spec fn idx0(&self, l: Launch, t: int) -> u32 {
        l.run.at(self.idx.id(), t, 0, 0)
    }
}

impl Protocol for Scatter {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.gdim == 1
        &&& l.bdim <= self.idx.len() && !self.idx.shared()
        &&& !self.out.shared()
        &&& self.idx.id() != self.out.id()
        &&& forall|t: int| 0 <= t < l.bdim ==> #[trigger] self.idx0(l, t) < self.out.len()
        &&& forall|t1: int, t2: int|
            0 <= t1 < l.bdim && 0 <= t2 < l.bdim && t1 != t2 ==> #[trigger] self.idx0(l, t1) != #[trigger] self.idx0(l, t2)
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && bp == 0 && wp == 0 && buf == self.out.id() && i == self.idx0(l, tid as int)
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && bp == 0 && wp == 0 && buf == self.idx.id() && i == tid
    }

    // out[idx[t]] ends as t
    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        bp == 0 && buf == self.out.id() ==> forall|t: int| 0 <= t < l.bdim && #[trigger] self.idx0(l, t) == i ==> v == t
    }

    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        Some(0)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if buf == self.out.id() {
            assert(self.idx0(l, t1 as int) != self.idx0(l, t2 as int));
        }
    }
}

impl Kernel for Scatter {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let j = self.idx.read(tid, th);
        assert(j == self.idx0(th@.launch, tid as int));
        self.out.write(j, tid, th);
    }
}

/// What the launch leaves in out[idx[t]].
pub proof fn scatter_post(k: Scatter, l: Launch, t: int)
    requires
        l.wf(),
        k.pre(l),
        0 <= t < l.bdim,
        step(k, l, 0, 0, k.out.id(), k.idx0(l, t) as int),
    ensures
        l.run.at(k.out.id(), k.idx0(l, t) as int, 0, 1) == t,
{
    let i = k.idx0(l, t) as int;
    assert(k.wr(l, 0, 0, 0, t as nat, k.out.id(), i));
    assert forall|t2: nat, q2: nat| t2 < l.bdim && t2 != t implies !#[trigger] k.wr(l, 0, 0, q2, t2, k.out.id(), i) by {
        assert(k.idx0(l, t2 as int) != k.idx0(l, t));
    }
    assert(sole_writer(k, l, 0, 0, t as nat, k.out.id(), i));
}

pub fn host() {
    let mut dev = Device::new();
    let idx = dev.alloc(4);
    let out = dev.alloc(4);
    dev.upload(&idx, 0, 2);
    dev.upload(&idx, 1, 0);
    dev.upload(&idx, 2, 3);
    dev.upload(&idx, 3, 1);
    let k = Scatter { idx, out };
    let run = launch_v(&mut dev, &k, 4);
    proof {
        let l = Launch { gdim: 1, bidx: 0, bdim: 4, cdim: 1, run: run@ };
        assert(k.idx0(l, 0) == 2 && k.idx0(l, 3) == 1);
        scatter_post(k, l, 0);
        scatter_post(k, l, 3);
    }
    let a = dev.download(&k.out, 2);
    let b = dev.download(&k.out, 1);
    assert(a == 0);  // idx[0] == 2, so out[2] == 0
    assert(b == 3);  // idx[3] == 1, so out[1] == 3
}

} // verus!
