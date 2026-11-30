// N10 rejected. Lane 0 stores to s[0]; after a warp barrier lane 1 loads it, in the same block
// phase. That is race free, and the load does not return what the cell held when the block
// entered the phase: another lane of the warp stored to it in an earlier warp phase
// (`State::undisturbed` is false for it).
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
        cp == 0 && bp == 0 && wp == 0 && tid == 0 && buf == self.s.id() && i == 0
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && bp == 0 && wp == 1 && tid == 1 && buf == self.s.id() && i == 0
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::Sync]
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
            let r = self.s.read(0, th);
            assert(r == th@.launch.run.at(self.s.id(), 0, 0, 0)); //~ ERROR[msg:assertion failed]
        }
    }
}

} // verus!
