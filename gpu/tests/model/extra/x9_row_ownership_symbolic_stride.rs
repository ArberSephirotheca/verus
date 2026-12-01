// X9  flattened 2-D indexing with a SYMBOLIC stride  -> verifies (with nonlinear hints)
//
//   __global__ void fill_rows(int stride, int *m) {       // m is blockDim.x rows of `stride`
//     for (int j = 0; j < stride; ++j) m[threadIdx.x * stride + j] = j;
//   }
//
// The shape `row * STRIDE + col` of the flash-attention and solve-tri kernels, with the
// stride left symbolic (faial's test_symbolic_k_goal_requires_executable_upper_guard).
// With the empty proofs Verus rejects FOUR obligations: race_free (rows are disjoint), the
// bounds check, and two overflow checks. All four need the same nonlinear fact,
// a < b ==> a*s + s <= b*s, which the default (linear) solver does not know.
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
    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.m.id() && tid * self.stride <= i < tid * self.stride + self.stride
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if t1 < t2 {
            lemma_row_order(t1, t2, self.stride as nat);
        } else {
            lemma_row_order(t2, t1, self.stride as nat);
        }
    }
}

impl Kernel for Rows {
    #[verifier::loop_isolation(false)]
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        proof {
            // row tid lies inside the matrix: no overflow, in bounds
            lemma_row_order(tid as nat, th@.launch.bdim, self.stride as nat);
        }
        let mut j: u32 = 0;
        while j < self.stride
            invariant
                j <= self.stride,
                th@ == old(th)@,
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
