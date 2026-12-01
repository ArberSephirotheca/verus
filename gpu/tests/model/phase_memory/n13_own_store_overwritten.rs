// N13 rejected. Lane 0 stores 1 to s[0]; after a warp barrier lane 1 stores 2 to it; after a
// second warp barrier lane 0 loads it. That is race free (the three accesses are in three
// warp phases of one warp), and the load returns 2, not lane 0's own last store: the load
// rule gives a value only for a cell that no other lane of the warp may store to in another
// warp phase (`State::undisturbed`), whether or not the thread has stored to it itself.
//
//   if (tid == 0) s[0] = 1;
//   __syncwarp();
//   if (tid == 1) s[0] = 2;
//   __syncwarp();
//   if (tid == 0) out[0] = s[0];
//
// A wrong fact here would not stay in s[0]: out[0] has one writer, so the host would be told
// that it holds 1.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct K {
    pub s: Buf,
    pub out: Buf,
}

impl Protocol for K {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.gdim == 1
        &&& l.bdim == 32
        &&& self.s.len() == 4 && self.s.shared()
        &&& self.out.len() == 4 && !self.out.shared()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp == 0 && bp == 0 && wp == 0 && tid == 0 && buf == self.s.id() && i == 0
        ||| cp == 0 && bp == 0 && wp == 1 && tid == 1 && buf == self.s.id() && i == 0
        ||| cp == 0 && bp == 0 && wp == 2 && tid == 0 && buf == self.out.id() && i == 0
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && bp == 0 && wp == 2 && tid == 0 && buf == self.s.id() && i == 0
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::Sync, WarpEv::Sync]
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
        th.sync_warp();
        if tid == 0 {
            let r = self.s.read(0, th);
            assert(r == 1); //~ ERROR[msg:assertion failed]
            self.out.write(0, r, th);
        }
    }
}

} // verus!
