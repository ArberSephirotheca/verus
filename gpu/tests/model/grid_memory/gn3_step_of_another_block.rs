// GN3 rejected. A thread gets the steps of its own block. For the neighbouring block, named
// by a `Launch` value with another block index, nothing is known: neither its promises nor
// its view of memory.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Rotate {
    pub x: Buf,
    pub out: Buf,
    pub s: Buf,  // __shared__ unsigned s[64]
}

/// The index of the block's first cell.
pub open spec fn base(l: Launch) -> int {
    (l.bidx * l.bdim) as int
}

impl Rotate {
    /// What `x[i]` held when the launch started.
    pub open spec fn x0(&self, l: Launch, i: int) -> u32 {
        l.run.at(self.x.id(), i, 0, 0)
    }
}

impl Protocol for Rotate {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim <= 64
        &&& self.s.len() == 64 && self.s.shared()
        &&& l.gdim * l.bdim <= self.x.len() && !self.x.shared()
        &&& l.gdim * l.bdim <= self.out.len() && !self.out.shared()
        &&& l.gdim * l.bdim <= 0xffff_ffff
        &&& self.x.id() != self.out.id()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp == 0 && bp == 0 && wp == 0 && buf == self.s.id() && i == tid
        ||| cp == 0 && bp == 1 && wp == 0 && buf == self.out.id() && i == base(l) + tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp == 0 && bp == 0 && wp == 0 && buf == self.x.id() && i == base(l) + tid
        ||| cp == 0 && bp == 1 && wp == 0 && buf == self.s.id() && i == (tid + 1) % l.bdim
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![BlockEv::Sync]
    }

    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        &&& bp == 0 && buf == self.s.id() ==> v == self.x0(l, base(l) + i)
        &&& bp == 1 && buf == self.out.id() ==> v == self.x0(l, base(l) + (i - base(l) + 1) % (l.bdim as int))
    }

    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        Some(1)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl GridProtocol for Rotate {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        lemma_block_offset(l1.bidx, t1, l2.bidx, t2, l1.bdim);
    }
}

impl Kernel for Rotate {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let n = th.block_dim();
        proof {
            // the block's cells lie below the end of the grid's
            assert(th@.launch.bidx * th@.launch.bdim + th@.launch.bdim <= th@.launch.gdim * th@.launch.bdim)
                by (nonlinear_arith)
                requires
                    th@.launch.bidx < th@.launch.gdim,
            ;
        }
        let b0 = th.block_idx() * n;
        let v = self.x.read(b0 + tid, th);
        self.s.write(tid, v, th);
        th.sync_threads();

        let j = (tid + 1) % n;
        proof {
            let l = th@.launch;
            assert(self.wr(l, 0, 0, 0, j as nat, self.s.id(), j as int));
            assert(sole_writer(*self, l, 0, 0, j as nat, self.s.id(), j as int));
        }
        th.left_phase(Ghost(0), Ghost(self.s.id()), Ghost(j as int));
        proof {
            let other = Launch { bidx: (th@.launch.bidx + 1) as nat, ..th@.launch };
            assert(step(*self, other, 0, 0, self.s.id(), j as int)); //~ ERROR[msg:assertion failed]
        }
        let w = self.s.read(j, th);
        self.out.write(b0 + tid, w, th);
    }
}

} // verus!
