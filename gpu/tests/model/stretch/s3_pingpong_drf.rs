// S3 (DRF)  a block barrier inside a loop; the tail of iteration k and the head of iteration
//           k+1 share a dynamic phase  -> verifies
//
//   __global__ void pingpong(int rounds, int *x, int *y) {        // buf[0] = x, buf[1] = y
//     int v = threadIdx.x;
//     for (int r = 0; r < rounds; ++r) {
//       buf[r % 2][threadIdx.x] = v;                              // head of iteration r
//       __syncthreads();
//       v += buf[r % 2][(threadIdx.x + 1) % blockDim.x];          // tail of iteration r
//     }
//   }
//
// There is ONE barrier per iteration, so dynamic block phase p >= 1 consists of the tail of
// iteration p-1 (reads the neighbour's cell of buf[(p-1) % 2]) and the head of iteration p
// (writes the own cell of buf[p % 2]). They do not conflict because the buffers alternate.
// A static-site phase tag ("before the barrier" / "after the barrier") cannot express this:
// which buffer a site touches depends on the dynamic iteration.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct PingPong {
    pub rounds: u32,
    pub x: Buf,
    pub y: Buf,
}

impl Protocol for PingPong {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& self.x.id() != self.y.id()
        &&& l.bdim <= self.x.len()
        &&& l.bdim <= self.y.len()
    }

    // phase p: the head of iteration p writes buf[p % 2][tid]
    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        i == tid && buf == (if bp % 2 == 0 { self.x.id() } else { self.y.id() })
    }

    // phase p >= 1: the tail of iteration p-1 reads buf[(p-1) % 2][(tid+1) % blockDim]
    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        bp >= 1 && i == (tid + 1) as int % (l.bdim as int) && buf == (if bp % 2 == 1 { self.x.id() } else { self.y.id() })
    }

    // [guard(true), sync] * rounds, then guard(false)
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

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for PingPong {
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
            if r % 2 == 0 {
                self.x.write(tid, v, th);
            } else {
                self.y.write(tid, v, th);
            }
            th.sync_threads();
            let w = if r % 2 == 0 {
                self.x.read(nb, th)
            } else {
                self.y.read(nb, th)
            };
            v = v.wrapping_add(w);
            r += 1;
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(128);
    let y = dev.alloc(128);
    let k = PingPong { rounds: 10, x, y };
    launch(&mut dev, &k, 128);
}

} // verus!
