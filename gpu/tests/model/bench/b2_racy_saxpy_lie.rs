// B2-lie  racy-saxpy.cu with a LYING footprint -> rejected (conformance)
//
// Same body as B2, but the contract claims the thread only reads its own cells (the
// footprint of drf-saxpy). The pairwise obligation then holds, and the lie is caught where
// the body reads y[i + 1]: that read is outside the declared footprint.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Saxpy {
    pub a: u32,
    pub x: Buf,
    pub y: Buf,
}

impl Protocol for Saxpy {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bidx * l.bdim + l.bdim + 1 <= 0xffff_ffff
        &&& l.bidx * l.bdim + l.bdim <= self.x.len()
        &&& l.bidx * l.bdim + l.bdim + 1 <= self.y.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.y.id() && i == l.bidx * l.bdim + tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        (buf == self.x.id() || buf == self.y.id()) && i == l.bidx * l.bdim + tid
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Saxpy {
    fn body(&self, th: &mut Thread<Self>) {
        let i = th.block_idx() * th.block_dim() + th.thread_idx();
        let v = self.a.wrapping_mul(self.x.read(i, th)).wrapping_add(self.y.read(i + 1, th)); //~ ERROR[conformance]
        self.y.write(i, v, th);
    }
}

} // verus!
