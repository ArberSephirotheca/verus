// B3r-lie  racy-cav21.cu with the footprint of the DRF kernel  -> rejected (conformance)
//
// Same body as B3r (second barrier removed), but the contract keeps the footprint of
// drf-cav21: "even phases touch y[tid]/x[tid], odd phases read y[tid+j] and write x[tid]".
// The pairwise obligation holds for that footprint; the body no longer follows it, because
// without the second barrier the head of iteration r runs in phase r, not 2r.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Cav21 {
    pub n: u32,
    pub a: u32,
    pub x: Buf,
    pub y: Buf,
}

impl Protocol for Cav21 {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& self.x.id() != self.y.id()
        &&& l.bdim <= self.x.len()
        &&& l.bdim + self.n <= self.y.len()
        &&& l.bdim + self.n <= 0xffff_ffff
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        if bp % 2 == 0 {
            buf == self.y.id() && i == tid
        } else {
            buf == self.x.id() && i == tid
        }
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        if bp % 2 == 0 {
            buf == self.x.id() && i == tid
        } else {
            buf == self.y.id() && tid <= i < tid + self.n
        }
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        Seq::new(
            (2 * self.n + 1) as nat,
            |k: int|
                if k == 2 * self.n {
                    BlockEv::Guard(false)
                } else if k % 2 == 0 {
                    BlockEv::Guard(true)
                } else {
                    BlockEv::Sync
                },
        )
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Cav21 {
    #[verifier::loop_isolation(false)]
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let n = self.n;
        let mut r: u32 = 0;
        while th.uniform_block(r < n)
            invariant
                r <= n,
                th@ == (State { bphase: r as nat, bpc: 2 * r as nat, ..old(th)@ }),
            decreases n - r,
        {
            let mut i: u32 = 0;
            let ghost at_i = th@;
            while i < n
                invariant
                    i <= n,
                    th@ == at_i,
                decreases n - i,
            {
                let v = self.a.wrapping_mul(self.x.read(tid, th));
                self.y.write(tid, v, th); //~ ERROR[conformance]
                i += 1;
            }
            th.sync_threads();
            let mut j: u32 = 0;
            let ghost at_j = th@;
            while j < n
                invariant
                    j <= n,
                    th@ == at_j,
                decreases n - j,
            {
                let v = self.y.read(tid + j, th); //~ ERROR[conformance]
                self.x.write(tid, v, th); //~ ERROR[conformance]
                j += 1;
            }
            r += 1;
        }
    }
}

} // verus!
