// S2  strided ownership with SYMBOLIC blockDim  -> verifies
//
//   __global__ void k(int n, int *a) {
//     for (int i = threadIdx.x; i < n; i += blockDim.x) a[i] = i;
//   }
//
// (The mm_ids_helper read loop `for (itc = threadIdx.x; itc < it_compact; itc += warp_size)`
// and the flash-attention column loops have this shape.) The contract does not fix blockDim.
use crate::gpu::*;
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

verus! {

pub struct Strided {
    pub n: u32,
    pub a: Buf,
}

impl Protocol for Strided {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& self.n <= self.a.len()
        &&& self.n + l.bdim <= 0xffff_ffff
    }

    // thread tid owns the cells congruent to tid modulo blockDim
    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.a.id() && 0 <= i < self.n && i % (l.bdim as int) == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Strided {
    #[verifier::loop_isolation(false)]
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let bd = th.block_dim();
        let mut i = tid;
        proof {
            lemma_small_mod(tid as nat, bd as nat);
        }
        while i < self.n
            invariant
                (i as int) % (bd as int) == tid,
                th@ == old(th)@,
            decreases self.n + bd - i,
        {
            self.a.write(i, i, th);
            proof {
                lemma_mod_add_multiples_vanish(i as int, bd as int);
            }
            i += bd;
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let a = dev.alloc(5000);
    let k = Strided { n: 5000, a };
    launch(&mut dev, &k, 192);
}

} // verus!
