// B5-lie  racy-subgroup-shuffle.cu, contract pretends the shuffle is a barrier
//         -> rejected (conformance)
//
// Same body as B5. The contract claims the write of scratch[0] happens in warp phase 0 and
// the reads in warp phase 1, as if __shfl_sync separated them. With one warp per block that
// footprint is race free, so the pairwise obligation holds. But the shuffle advances NO
// phase: the thread is still in warp phase 0 when it reads scratch[0], and the read is
// outside the footprint. This is the "a shuffle must not order memory" rule.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct ShuffleKernel {
    pub output: Buf,
    pub scratch: Buf,  // __shared__ int scratch[1]
}

impl Protocol for ShuffleKernel {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 32
        &&& self.output.id() != self.scratch.id()
        &&& l.bdim <= self.output.len()
        &&& 1 <= self.scratch.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| wp == 0 && buf == self.scratch.id() && i == 0 && tid == 0
        ||| buf == self.output.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        wp == 1 && buf == self.scratch.id() && i == 0
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::Shfl]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for ShuffleKernel {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        if tid == 0 {
            self.scratch.write(0, 1, th);
        }
        let value = th.shfl(tid, 0);
        let s = self.scratch.read(0, th); //~ ERROR[conformance]
        self.output.write(tid, s.wrapping_add(value), th);
    }
}

} // verus!
