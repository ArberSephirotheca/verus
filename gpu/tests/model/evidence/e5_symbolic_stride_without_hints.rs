// EVIDENCE 5: X9 (extra/x9_row_ownership_symbolic_stride.rs) with the nonlinear hints
// removed. Four obligations fail: race_free, the bounds check and two overflow checks.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Rows {
    pub stride: u32,
    pub m: Buf,
}

/// Row a ends before row b begins.
proof fn lemma_row_order(a: nat, b: nat, s: nat)
    requires
        a < b,
    ensures
        a * s + s <= b * s,
{
    assert(a * s + s <= b * s) by (nonlinear_arith)
        requires
            a + 1 <= b,
    ;
}

impl Protocol for Rows {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim * self.stride <= self.m.len()
        &&& l.bdim * self.stride <= 0xffff_ffff
    }

    // thread tid owns row tid: cells tid*stride .. tid*stride + stride
    open spec fn wr(&self, l: Launch, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.m.id() && tid * self.stride <= i < tid * self.stride + self.stride
    }

    open spec fn rd(&self, l: Launch, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    proof fn race_free(&self, l: Launch, t1: nat, bp1: nat, wp1: nat, t2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Rows {
    #[verifier::loop_isolation(false)]
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let mut j: u32 = 0;
        while j < self.stride
            invariant
                j <= self.stride,
            decreases self.stride - j,
        {
            self.m.write(tid * self.stride + j, j, th);
            j += 1;
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let m = dev.alloc(64 * 72);
    let k = Rows { stride: 72, m };
    launch(&mut dev, &k, 64);
}

} // verus!
