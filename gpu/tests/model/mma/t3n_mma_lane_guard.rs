// T3n  a tensor-core multiply-accumulate that only the even lanes execute
//      -> rejected, for participation
//
//   float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
//   if (threadIdx.x % 2 == 0) mma_bf16(c, a[t].x, a[t].y, a[t].z, a[t].w, b[t].x, b[t].y);
//
// PTX: "In conditionally executed code, a mma instruction should only be used if it is known
// that all threads in the warp evaluate the condition identically, otherwise behavior is
// undefined." The branch encloses a warp primitive, so its condition is declared with
// `uniform_warp`; no warp schedule agrees with `t % 2 == 0` in every lane, and the guard is
// rejected. (T3n-raw is the same kernel with the declaration left out.)
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct LaneGuard {
    pub a: Buf,  // 4 words (8 BF16 values) per thread
    pub b: Buf,  // 2 words (4 BF16 values) per thread
    pub out: Buf,  // 4 float32 per thread, as bits
}

impl Protocol for LaneGuard {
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
        seq![WarpEv::Guard(true), WarpEv::Mma]  // what the even lanes do
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for LaneGuard {
    fn body(&self, th: &mut Thread<Self>) { //~ ERROR?[participation]
        let t = th.thread_idx();
        let a = [
            self.a.read(4 * t, th),
            self.a.read(4 * t + 1, th),
            self.a.read(4 * t + 2, th),
            self.a.read(4 * t + 3, th),
        ];
        let b = [self.b.read(2 * t, th), self.b.read(2 * t + 1, th)];
        let mut c = [0.0f32, 0.0f32, 0.0f32, 0.0f32];
        if th.uniform_warp(t % 2 == 0) { //~ ERROR[participation]
            c = th.mma_bf16(c, a, b);
        }
        self.out.write(4 * t, float_as_uint(c[0]), th);
        self.out.write(4 * t + 1, float_as_uint(c[1]), th);
        self.out.write(4 * t + 2, float_as_uint(c[2]), th);
        self.out.write(4 * t + 3, float_as_uint(c[3]), th);
    }
}

} // verus!
