// T2  tensor-core steps dealt out to the warps of a block, then summed across the warps
//     -> verifies (SAFETY ONLY: nothing is proved about the values)
//
// The shape of the `mma_rows` + `mma_sum` pair of a mixture-of-experts layer's
// kernels, cut down to one tile:
//
//   #define W 4                                           // blockDim.x == 32 * W
//   __global__ void mma_rows(const uint4 *w, const uint2 *x, int steps, float *out) {
//     __shared__ float parts[W][32][4];
//     int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
//     float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
//     for (int step = warp; step < steps; step += W) {    // the warps take turns at the steps
//       uint4 a = w[step * 32 + lane];
//       uint2 b = x[step * 32 + lane];
//       mma_bf16(acc, a.x, a.y, a.z, a.w, b.x, b.y);      // mma.sync.aligned.m16n8k16...
//     }
//     for (int i = 0; i < 4; i++) parts[warp][lane][i] = acc[i];
//     __syncthreads();
//     float sum = 0.0f;                                   // warp w adds up output w of its lanes
//     for (int v = 0; v < W; v++) sum += parts[v][lane][warp];
//     out[4 * lane + warp] = sum;
//   }
//
// The loop that contains the mma has bounds that depend on the WARP: warp 0 may run one more
// iteration than warp 3. That is fine for a warp primitive (every lane of a warp agrees on
// `step < steps`) and would not be for a block primitive: T6n puts the `__syncthreads()`
// inside this loop and is rejected. The guard is declared with `uniform_warp`, and the warp
// schedule has the warp as a parameter: warp w executes iters(w) iterations.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct MmaRows {
    pub steps: u32,
    pub w: Buf,  // weights: 4 words per (step, lane)
    pub x: Buf,  // inputs: 2 words per (step, lane)
    pub parts: Buf,  // __shared__ float parts[4][32][4]
    pub out: Buf,
}

impl MmaRows {
    /// Number of iterations of warp `warp`: the steps warp, warp + 4, ... below `steps`.
    pub open spec fn iters(&self, warp: nat) -> nat {
        if warp < self.steps {
            ((self.steps - 1 - warp) / 4 + 1) as nat
        } else {
            0
        }
    }
}

impl Protocol for MmaRows {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 128  // four complete warps
        &&& self.steps <= 1000
        &&& self.w.id() != self.parts.id()
        &&& self.w.id() != self.out.id()
        &&& self.x.id() != self.parts.id()
        &&& self.x.id() != self.out.id()
        &&& self.parts.id() != self.out.id()
        &&& 128 * self.steps <= self.w.len()
        &&& 64 * self.steps <= self.x.len()
        &&& 512 <= self.parts.len()
        &&& 128 <= self.out.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| bp == 0 && buf == self.parts.id() && 4 * tid <= i < 4 * tid + 4
        ||| bp == 1 && buf == self.out.id() && i == 4 * (tid % 32) + tid / 32
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| buf == self.w.id()
        ||| buf == self.x.id()
        ||| bp == 1 && buf == self.parts.id()
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![BlockEv::Sync]
    }

    // guard(true), mma, guard(true), mma, ..., guard(false): iters(warp) iterations
    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        Seq::new(
            2 * self.iters(warp) + 1,
            |k: int|
                if k % 2 == 1 {
                    WarpEv::Mma
                } else {
                    WarpEv::Guard(warp + 4 * (k / 2) < self.steps)
                },
        )
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for MmaRows {
    #[verifier::loop_isolation(false)]
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let warp = tid / 32;
        let lane = tid % 32;
        let ghost w = th@.warp();
        let mut acc = [0.0f32, 0.0f32, 0.0f32, 0.0f32];
        let mut step = warp;
        let ghost mut it: nat = 0;
        while th.uniform_warp(step < self.steps)
            invariant
                step == warp + 4 * it,
                it <= self.iters(w),
                th@ == (State { wpc: 2 * it, ..old(th)@ }),
            decreases self.iters(w) - it,
        {
            let at = 4 * (step * 32 + lane);
            let a = [
                self.w.read(at, th),
                self.w.read(at + 1, th),
                self.w.read(at + 2, th),
                self.w.read(at + 3, th),
            ];
            let bt = 2 * (step * 32 + lane);
            let b = [self.x.read(bt, th), self.x.read(bt + 1, th)];
            acc = th.mma_bf16(acc, a, b);
            step += 4;
            proof {
                it = it + 1;
            }
        }
        self.parts.write(4 * tid, float_as_uint(acc[0]), th);
        self.parts.write(4 * tid + 1, float_as_uint(acc[1]), th);
        self.parts.write(4 * tid + 2, float_as_uint(acc[2]), th);
        self.parts.write(4 * tid + 3, float_as_uint(acc[3]), th);
        th.sync_threads();
        let mut sum = 0.0f32;
        let mut v: u32 = 0;
        while v < 4
            invariant
                v <= 4,
                th@ == (State { bphase: 1, bpc: 1, wpc: 2 * it + 1, ..old(th)@ }),
            decreases 4 - v,
        {
            sum = sum + uint_as_float(self.parts.read(4 * (32 * v + lane) + warp, th));
            v += 1;
        }
        self.out.write(4 * lane + warp, float_as_uint(sum), th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let w = dev.alloc(1280);
    let x = dev.alloc(640);
    let parts = dev.alloc_shared(512);
    let out = dev.alloc(128);
    let k = MmaRows { steps: 10, w, x, parts, out };
    launch(&mut dev, &k, 128);
}

} // verus!
