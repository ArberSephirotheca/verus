// TEMPLATE: copy this file, rename the struct, and edit the five marked parts.
//
//   __global__ void template(int rounds, int *a, int *out) {
//     int v = threadIdx.x;
//     for (int r = 0; r < rounds; ++r) {
//       a[threadIdx.x] = v;                          // block phase 2r   : write own cell
//       __syncthreads();
//       v = a[(threadIdx.x + 1) % blockDim.x];       // block phase 2r+1 : read neighbour
//       v = warp_reduce_sum(v);                      //   (a collective: no phase change)
//       __syncthreads();
//     }
//     out[threadIdx.x] = v;
//   }
//
// A kernel file is a MODULE of the crate root that the checker generates (harness.py); it
// starts with `use crate::gpu::*;` and is never given to Verus directly.
// Check it with:   python3 ../check.py T verifies kernel_template.rs
// (Verus alone, e.g. for --expand-errors:   python3 ../harness.py kernel_template.rs --expand-errors)
use crate::gpu::*;
use vstd::prelude::*;

verus! {

// (1) KERNEL PARAMETERS: one field per kernel argument. Scalars are u32, arrays are Buf.
//     They are the same in every thread, so contracts and schedules may mention them.
pub struct Template {
    pub rounds: u32,
    pub a: Buf,
    pub out: Buf,
}

impl Protocol for Template {
    // (2) LAUNCH CONTRACT: facts about blockDim (l.bdim), blockIdx (l.bidx), gridDim
    //     (l.gdim) and the arguments that the proofs below need. The host must establish it
    //     for every block of the launch. This kernel is launched on ONE block (`launch`); a
    //     kernel for a grid of blocks also needs `impl GridProtocol` (bench/b1_drf_saxpy.rs).
    open spec fn pre(&self, l: Launch) -> bool {
        &&& self.a.id() != self.out.id()
        &&& l.bdim <= self.a.len()
        &&& l.bdim <= self.out.len()
    }

    // (3) FOOTPRINTS: may thread `tid` write / read cell `i` of the buffer with identity
    //     `buf` while its cluster phase is `cp` (number of cluster barriers it has executed;
    //     always 0 in a kernel without them, like this one), its block phase is `bp` (number
    //     of __syncthreads) and its warp phase is `wp` (number of __syncwarp)?
    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| bp % 2 == 0 && buf == self.a.id() && i == tid
        ||| buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        bp % 2 == 1 && buf == self.a.id() && i == (tid + 1) as int % (l.bdim as int)
    }

    // (4) SCHEDULES: the sequence of synchronisation events every thread performs.
    //     Block schedule (same for the whole block): declared block-uniform guards and
    //     __syncthreads. Here: [Guard(true), Sync, Sync] * rounds, then Guard(false).
    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        Seq::new(
            (3 * self.rounds + 1) as nat,
            |k: int|
                if k == 3 * self.rounds {
                    BlockEv::Guard(false)
                } else if k % 3 == 0 {
                    BlockEv::Guard(true)
                } else {
                    BlockEv::Sync
                },
        )
    }

    //     Warp schedule (same for all lanes of warp `warp`): declared warp-uniform guards,
    //     __syncwarp and collectives. Here: one reduction per round.
    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        Seq::new(self.rounds as nat, |k: int| WarpEv::Reduce)
    }

    // The two-thread obligation (two threads of one block). Usually the empty body suffices.
    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Template {
    // (5) THE BODY. `th` is the thread handle: th.thread_idx(), th.block_dim(), ...;
    //     memory: buf.read(i, th), buf.write(i, v, th); events: th.sync_threads(),
    //     th.sync_warp(), th.shfl(v, lane), th.shfl_xor(v, mask), th.reduce_sum(v).
    //     A branch or loop that CONTAINS an event must have its condition declared:
    //     `while th.uniform_block(c)` if it contains __syncthreads, else `th.uniform_warp(c)`.
    //     The body is DEVICE code: it may call only this library's thread and buffer
    //     operations, wrapping arithmetic and the like, and helpers that you declare
    //     `opens_invariants none` (extra/x8_helper_function.rs); `th` may be passed only to
    //     such helpers, as a plain `&mut Thread<K>` / `&Thread<K>`.
    #[verifier::loop_isolation(false)]
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let nb = (tid + 1) % th.block_dim();
        let mut v = tid;
        let mut r: u32 = 0;
        while th.uniform_block(r < self.rounds)
            invariant
                r <= self.rounds,
                // where the thread is: phases and schedule positions as functions of r
                th@ == (State { bphase: 2 * r as nat, bpc: 3 * r as nat, wpc: r as nat, ..old(th)@ }),
            decreases self.rounds - r,
        {
            self.a.write(tid, v, th);
            th.sync_threads();
            v = self.a.read(nb, th);
            v = th.reduce_sum(v);
            th.sync_threads();
            r += 1;
        }
        self.out.write(tid, v, th);
    }
}

// A host function that launches the kernel with concrete numbers shows that the launch
// contract is satisfiable. `launch(&mut dev, &k, bdim)` is `k<<<1, bdim>>>`: one block. The
// buffers must come from `dev` (`alloc`; `alloc_shared` for a `__shared__` array).
pub fn host() {
    let mut dev = Device::new();
    let a = dev.alloc(256);
    let out = dev.alloc(256);
    let k = Template { rounds: 4, a, out };
    launch(&mut dev, &k, 256);
}

} // verus!
