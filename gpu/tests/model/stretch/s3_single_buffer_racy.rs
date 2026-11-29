// S3 (racy)  the same loop with ONE buffer  -> rejected (Condition 1)
//
//   __global__ void relax(int rounds, int *a) {
//     int v = threadIdx.x;
//     for (int r = 0; r < rounds; ++r) {
//       a[threadIdx.x] = v;                                   // head of iteration r
//       __syncthreads();
//       v += a[(threadIdx.x + 1) % blockDim.x];               // tail of iteration r
//     }
//   }
//
// Inside one iteration the write and the read are separated by the barrier. But the tail of
// iteration r and the head of iteration r+1 run in the same dynamic phase: thread t reads
// a[t+1] while thread t+1 overwrites it. HONEST footprint: race_free fails.
// (A checker that tags the write site "phase 0" and the read site "phase 1" misses this.)
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Relax {
    pub rounds: u32,
    pub a: Buf,
}

impl Protocol for Relax {
    open spec fn pre(&self, l: Launch) -> bool {
        l.bdim <= self.a.len()
    }

    // phase p < rounds: the head of iteration p writes a[tid]
    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        bp < self.rounds && buf == self.a.id() && i == tid
    }

    // phase p >= 1: the tail of iteration p-1 reads a[(tid+1) % blockDim]
    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        bp >= 1 && buf == self.a.id() && i == (tid + 1) as int % (l.bdim as int)
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        Seq::new(
            (2 * self.rounds + 1) as nat,
            |k: int|
                if k == 2 * self.rounds {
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

impl Kernel for Relax {
    #[verifier::loop_isolation(false)]
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let nb = (tid + 1) % th.block_dim();
        let mut v = tid;
        let mut r: u32 = 0;
        while th.uniform_block(r < self.rounds)
            invariant
                r <= self.rounds,
                th@ == (State { bphase: r as nat, bpc: 2 * r as nat, ..old(th)@ }),
            decreases self.rounds - r,
        {
            self.a.write(tid, v, th);
            th.sync_threads();
            let w = self.a.read(nb, th);
            v = v.wrapping_add(w);
            r += 1;
        }
    }
}

} // verus!
