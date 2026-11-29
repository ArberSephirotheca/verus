// T8n  two mma instructions, each executed by half of the warp  -> rejected, for participation
//
//   float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
//   if (threadIdx.x % 2 == 0) mma_bf16(c, a[t].x, a[t].y, a[t].z, a[t].w, b[t].x, b[t].y);
//   else                      mma_bf16(c, a[t].x, a[t].y, a[t].z, a[t].w, b[t].x, b[t].y);
//
// Every lane executes exactly one mma, so every lane follows the warp schedule `[Mma]`, and
// all the preconditions of the library hold in every lane: a per-thread proof cannot tell
// this kernel from T1. But the even lanes wait at one mma instruction and the odd lanes at
// another, and PTX requires that "all threads in the warp must execute the same mma
// instruction". Only the participation pass sees it: both calls are under a condition that
// is not known to be warp-uniform. (Control, not part of this suite: with the role
// `#[verifier::warp(primitive)]` removed from `mma_bf16`, Verus verifies this file.)
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct TwoSites {
    pub a: Buf,  // 4 words (8 BF16 values) per thread
    pub b: Buf,  // 2 words (4 BF16 values) per thread
    pub out: Buf,  // 4 float32 per thread, as bits
}

impl Protocol for TwoSites {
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

impl Kernel for TwoSites {
    fn body(&self, th: &mut Thread<Self>) {
        let t = th.thread_idx();
        let a = [
            self.a.read(4 * t, th),
            self.a.read(4 * t + 1, th),
            self.a.read(4 * t + 2, th),
            self.a.read(4 * t + 3, th),
        ];
        let b = [self.b.read(2 * t, th), self.b.read(2 * t + 1, th)];
        let mut c = [0.0f32, 0.0f32, 0.0f32, 0.0f32];
        if t % 2 == 0 {
            c = th.mma_bf16(c, a, b); //~ ERROR[pass]
        } else {
            c = th.mma_bf16(c, a, b); //~ ERROR[pass]
        }
        self.out.write(4 * t, float_as_uint(c[0]), th);
        self.out.write(4 * t + 1, float_as_uint(c[1]), th);
        self.out.write(4 * t + 2, float_as_uint(c[2]), th);
        self.out.write(4 * t + 3, float_as_uint(c[3]), th);
    }
}

} // verus!
