// T7n  the result of a tensor-core multiply-accumulate used as an index  -> rejected, for bounds
//
//   mma_bf16(c, a[t].x, a[t].y, a[t].z, a[t].w, b[t].x, b[t].y);
//   out[(unsigned)c[0] % 4 + 4 * t] = 1;     // fine: the remainder is below 4 whatever c[0] is
//   out[__float_as_uint(c[1])] = 1;          // not fine: nothing is known about c[1]
//
// The library does not say which number the result of the mma is (since RFC 0008 it is the
// value of an uninterpreted function of the warp's operands), so a kernel may store it, or
// use it where any value will do, but cannot use it where a proof needs a number. Here the first write is accepted (the index is in the thread's own four
// cells for every value of c[0]) and the second is refused.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct ResultAsIndex {
    pub a: Buf,  // 4 words (8 BF16 values) per thread
    pub b: Buf,  // 2 words (4 BF16 values) per thread
    pub out: Buf,  // 4 float32 per thread, as bits
}

impl Protocol for ResultAsIndex {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim % 32 == 0
        &&& self.a.id() != self.out.id()
        &&& self.b.id() != self.out.id()
        &&& 4 * l.bdim <= self.a.len()
        &&& 2 * l.bdim <= self.b.len()
        &&& 4 * l.bdim <= self.out.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.out.id() && 4 * tid <= i < 4 * tid + 4
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| buf == self.a.id() && 4 * tid <= i < 4 * tid + 4
        ||| buf == self.b.id() && 2 * tid <= i < 2 * tid + 2
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::Mma]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for ResultAsIndex {
    fn body(&self, th: &mut Thread<Self>) {
        let t = th.thread_idx();
        let a = [
            self.a.read(4 * t, th),
            self.a.read(4 * t + 1, th),
            self.a.read(4 * t + 2, th),
            self.a.read(4 * t + 3, th),
        ];
        let b = [self.b.read(2 * t, th), self.b.read(2 * t + 1, th)];
        let c = th.mma_bf16([0.0f32, 0.0f32, 0.0f32, 0.0f32], a, b);
        self.out.write(float_as_uint(c[0]) % 4 + 4 * t, 1, th);
        self.out.write(float_as_uint(c[1]), 1, th); //~ ERROR[bounds] //~ ERROR?[conformance]
    }
}

} // verus!
