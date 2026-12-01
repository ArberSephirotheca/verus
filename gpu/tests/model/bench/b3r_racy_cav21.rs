// B3r  racy-cav21.cu (the second barrier removed)  -> rejected (Condition 1)
//
//   __global__ void saxpy(int N, float a, float *x, float *y) {
//     for (int r = 0; r < N; r++) {
//       for (int i = 0; i < N; i++) { y[threadIdx.x] = a*x[threadIdx.x]; }
//       __syncthreads();
//       for (int j = 0; j < N; j++) { x[threadIdx.x] = y[threadIdx.x + j]; }
//     }
//   }
//
// HONEST footprint. With one barrier per iteration the dynamic block phase p >= 1 contains
// the tail of iteration p-1 (reads y[tid+j], writes x[tid]) AND the head of iteration p
// (writes y[tid], reads x[tid]). The read y[t2+j] meets the write y[t1]: race_free fails.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Cav21 {
    pub n: u32,
    pub a: u32,
    pub x: Buf,
    pub y: Buf,
}

impl Protocol for Cav21 {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& self.x.id() != self.y.id()
        &&& l.bdim <= self.x.len()
        &&& l.bdim + self.n <= self.y.len()
        &&& l.bdim + self.n <= 0xffff_ffff
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| buf == self.y.id() && i == tid
        ||| bp >= 1 && buf == self.x.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| buf == self.x.id() && i == tid
        ||| bp >= 1 && buf == self.y.id() && tid <= i < tid + self.n
    }

    // [guard(true), sync] * N, then guard(false)
    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        Seq::new(
            (2 * self.n + 1) as nat,
            |k: int|
                if k == 2 * self.n {
                    BlockEv::Guard(false)
                } else if k % 2 == 0 {
                    BlockEv::Guard(true)
                } else {
                    BlockEv::Sync
                },
        )
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) { //~ ERROR[race-free]
    }
}

impl Kernel for Cav21 {
    #[verifier::loop_isolation(false)]
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let n = self.n;
        let mut r: u32 = 0;
        while th.uniform_block(r < n)
            invariant
                r <= n,
                th@ == (State { bphase: r as nat, bpc: 2 * r as nat, ..old(th)@ }),
            decreases n - r,
        {
            let mut i: u32 = 0;
            let ghost at_i = th@;
            while i < n
                invariant
                    i <= n,
                    th@ == at_i,
                decreases n - i,
            {
                let v = self.a.wrapping_mul(self.x.read(tid, th));
                self.y.write(tid, v, th);
                i += 1;
            }
            th.sync_threads();
            let mut j: u32 = 0;
            let ghost at_j = th@;
            while j < n
                invariant
                    j <= n,
                    th@ == at_j,
                decreases n - j,
            {
                let v = self.y.read(tid + j, th);
                self.x.write(tid, v, th);
                j += 1;
            }
            r += 1;
        }
    }
}

} // verus!
