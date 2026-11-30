// N5  rejected. Two lanes of one warp store to s[0] in the same block phase, lane 0 before a
// warp barrier and lane 1 after it. That is race free. Both keep the kernel's promise (the
// cell ends as 1 or 2). After the block barrier a thread wants to rely on the promise: the
// proposal gives it nothing, because the cell has no sole writer. (In fact it holds 2. The
// rule is silent here, not wrong: values across warp barriers need the same construction one
// level down.)
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct K {
    pub s: Buf,
}

impl Protocol for K {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.gdim == 1
        &&& l.bdim == 32
        &&& self.s.len() == 4 && self.s.shared()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp == 0 && bp == 0 && wp == 0 && tid == 0 && buf == self.s.id() && i == 0
        ||| cp == 0 && bp == 0 && wp == 1 && tid == 1 && buf == self.s.id() && i == 0
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && bp == 1 && buf == self.s.id() && i == 0
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![BlockEv::Sync]
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::Sync]
    }

    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        bp == 0 && buf == self.s.id() && i == 0 ==> v == 1 || v == 2
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for K {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        if tid == 0 {
            self.s.write(0, 1, th);
        }
        th.sync_warp();
        if tid == 1 {
            self.s.write(0, 2, th);
        }
        th.sync_threads();
        proof {
            th.left_phase(0, self.s.id(), 0);
        }
        let r = self.s.read(0, th);
        assert(r == 1 || r == 2); //~ ERROR[msg:assertion failed]
    }
}

} // verus!
