// T5n  the kernel of T1 without the launch fact "blockDim.x is a multiple of 32"
//      -> rejected: mma.sync needs a complete warp
//
//   __global__ void mma_tile(const uint4 *a, const uint2 *b, float4 *out) { ... }   // as T1
//   mma_tile<<<1, 48>>>(a, b, out);          // the second warp has 16 threads
//
// The kernel body is that of T1. Its contract no longer says that the block size is a
// multiple of 32, so the last warp of a block may be partial: lanes that do not exist supply
// no fragments of the matrices, and PTX requires "all threads in the warp" to execute the
// instruction. The call is refused where the kernel makes it, whatever the host launches.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct PartialWarp {
    pub a: Buf,  // 4 words (8 BF16 values) per thread
    pub b: Buf,  // 2 words (4 BF16 values) per thread
    pub out: Buf,  // 4 float32 per thread, as bits
}

impl Protocol for PartialWarp {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim <= 1024  // any block size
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

impl Kernel for PartialWarp {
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
        let c = th.mma_bf16(c, a, b); //~ ERROR[complete-warp]
        self.out.write(4 * t, float_as_uint(c[0]), th);
        self.out.write(4 * t + 1, float_as_uint(c[1]), th);
        self.out.write(4 * t + 2, float_as_uint(c[2]), th);
        self.out.write(4 * t + 3, float_as_uint(c[3]), th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let a = dev.alloc(192);
    let b = dev.alloc(96);
    let out = dev.alloc(192);
    let k = PartialWarp { a, b, out };
    launch(&mut dev, &k, 48);
}

} // verus!
