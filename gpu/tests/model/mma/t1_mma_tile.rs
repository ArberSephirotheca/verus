// T1  one tensor-core multiply-accumulate per warp  -> verifies (SAFETY ONLY: nothing is
//     proved about the values)
//
//   // blockDim.x a multiple of 32
//   __global__ void mma_tile(const uint4 *a, const uint2 *b, float4 *out) {
//     unsigned t = threadIdx.x;
//     float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
//     mma_bf16(c, a[t].x, a[t].y, a[t].z, a[t].w, b[t].x, b[t].y);
//     out[t] = make_float4(c[0], c[1], c[2], c[3]);
//   }
//
// where mma_bf16 is the wrapper that inference kernels put around
//   mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {c0..c3}, {a0..a3}, {b0, b1}, {c0..c3};
//
// What Verus checks: every lane of a COMPLETE warp executes the mma (it is the one event of
// the warp schedule, outside any branch), the reads and writes stay in bounds and inside the
// footprint, and the footprints of two threads do not conflict. The launch fact
// `bdim % 32 == 0` is what makes every warp complete.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct MmaTile {
    pub a: Buf,  // 4 words (8 BF16 values) per thread
    pub b: Buf,  // 2 words (4 BF16 values) per thread
    pub out: Buf,  // 4 float32 per thread, as bits
}

impl Protocol for MmaTile {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim % 32 == 0  // complete warps only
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

impl Kernel for MmaTile {
    fn body(&self, th: &mut Thread<Self>) {
        let t = th.thread_idx();
        let a = [
            self.a.read(4 * t, th),
            self.a.read(4 * t + 1, th),
            self.a.read(4 * t + 2, th),
            self.a.read(4 * t + 3, th),
        ];
        let b = [self.b.read(2 * t, th), self.b.read(2 * t + 1, th)];
        let c = [0.0f32, 0.0f32, 0.0f32, 0.0f32];
        let d = th.mma_bf16(c, a, b);
        self.out.write(4 * t, float_as_uint(d[0]), th);
        self.out.write(4 * t + 1, float_as_uint(d[1]), th);
        self.out.write(4 * t + 2, float_as_uint(d[2]), th);
        self.out.write(4 * t + 3, float_as_uint(d[3]), th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let a = dev.alloc(256);
    let b = dev.alloc(128);
    let out = dev.alloc(256);
    let k = MmaTile { a, b, out };
    launch(&mut dev, &k, 64);
}

} // verus!
