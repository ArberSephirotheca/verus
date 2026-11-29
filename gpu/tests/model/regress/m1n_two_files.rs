// NOTE (footprint-pass): where the text below says "lint" or "lint.py", read "the participation pass of patched Verus"; "Verus alone" there means unpatched Verus.
// M1n  M1 with a lane-dependent barrier in the SECOND source file  -> rejected (lint, in that file)
//
// The second file (m1n_two_files_helper.rs) is a child module of the kernel module, so it is
// below the same `#[verus::untrusted]` / `#[forbid(unsafe_code)]` lock, Verus verifies it, and
// the lint sees it (the VIR covers the crate, not a file).
//
//   __device__ void phase(int *a) { a[threadIdx.x] = threadIdx.x; __syncthreads(); }
//   __global__ void k(int *a, int *out) { phase(a); out[threadIdx.x] = a[(threadIdx.x + 1) % blockDim.x]; }
mod m1n_two_files_helper;

use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct TwoFiles {
    pub a: Buf,
    pub out: Buf,
}

impl Protocol for TwoFiles {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& self.a.id() != self.out.id()
        &&& l.bdim <= self.a.len()
        &&& l.bdim <= self.out.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| bp == 0 && buf == self.a.id() && i == tid
        ||| bp == 1 && buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        bp == 1 && buf == self.a.id() && i == (tid + 1) as int % (l.bdim as int)
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![BlockEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for TwoFiles {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        m1n_two_files_helper::phase(self, th);
        let nb = (tid + 1) % th.block_dim();
        let v = self.a.read(nb, th);
        self.out.write(tid, v, th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let a = dev.alloc(64);
    let out = dev.alloc(64);
    let k = TwoFiles { a, out };
    launch(&mut dev, &k, 64);
}

} // verus!
