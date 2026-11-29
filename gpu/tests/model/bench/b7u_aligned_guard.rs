// B7u  a warp primitive under a guard that is warp-uniform only SEMANTICALLY  -> verifies
//
//   int i0 = blockDim.x*blockIdx.x + threadIdx.x;
//   if (i0 < n) { <warp primitive> }
//
// with the launch facts blockDim.x % 32 == 0 and n % 32 == 0
// (drf/test/test_subgroup_uniformity.ml:147-164, 217-235; the llama.cpp "aligned early exit").
// The guard mentions threadIdx.x, yet all 32 lanes of a warp agree on it. The warp schedule
// states the guard through the first lane of the warp: blockDim.x*blockIdx.x + 32*warp < n.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct AlignedGuard {
    pub n: u32,
    pub out: Buf,
}

impl Protocol for AlignedGuard {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim % 32 == 0
        &&& self.n % 32 == 0
        &&& l.bdim * l.bidx + l.bdim <= 0xffff_ffff
        &&& self.n <= self.out.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.out.id() && i == l.bdim * l.bidx + tid && i < self.n
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        if l.bdim * l.bidx + 32 * warp < self.n {
            seq![WarpEv::Guard(true), WarpEv::Reduce]
        } else {
            seq![WarpEv::Guard(false)]
        }
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl GridProtocol for AlignedGuard {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        lemma_block_offset(l1.bidx, t1, l2.bidx, t2, l1.bdim);
    }
}

impl Kernel for AlignedGuard {
    fn body(&self, th: &mut Thread<Self>) {
        let i0 = th.block_dim() * th.block_idx() + th.thread_idx();
        proof {
            // blockDim.x*blockIdx.x is a multiple of 32
            let l = th@.launch;
            let q = l.bdim / 32;
            assert(l.bdim * l.bidx == 32 * (q * l.bidx)) by (nonlinear_arith)
                requires
                    l.bdim == 32 * q,
            ;
        }
        if th.uniform_warp(i0 < self.n) {
            let s = th.reduce_sum(i0);
            self.out.write(i0, s, th);
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let out = dev.alloc(1024);
    let k = AlignedGuard { n: 320, out };
    // four blocks of 256 threads; block 1 covers i0 in 256..512, so its warps 0 and 1 pass the
    // guard (i0 < 320) and its warps 2..7 fail it.
    launch_grid(&mut dev, &k, 4, 256);
}

} // verus!
