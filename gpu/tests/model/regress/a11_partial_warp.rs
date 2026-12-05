// A11  AUDIT PROBE (launch geometry): a block whose last warp is partial.
//
//   __global__ void k(int *out) {             // launched <<<1, 48>>>: warp 1 has 16 lanes
//     int v = __shfl_sync(0xffffffff, threadIdx.x, 0);
//     __syncwarp();
//     out[threadIdx.x] = v;
//   }
//
// The library accepts full-mask primitives in a partial warp ("complete warp" = all lanes
// that exist). The paper's conformance campaign launched exactly one complete warp, and what
// a full-warp mask means for a partial warp is left open there. Nothing in `launch_block`
// asks for `bdim % 32 == 0`; a kernel that wants it must say so in its own `pre`.
// PORT of redteam-audit/a11_partial_warp.rs (a completeness probe, not an attack): header and launch call only.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Partial {
    pub out: Buf,
}

impl Protocol for Partial {
    open spec fn pre(&self, l: Launch) -> bool {
        l.bdim <= self.out.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::Shfl, WarpEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Partial {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let v = th.shfl(tid, 0);
        th.sync_warp();
        self.out.write(tid, v, th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let out = dev.alloc(48);
    let k = Partial { out };
    launch(&mut dev, &k, 48);  // 48 threads: one complete warp and one of 16 lanes
}

} // verus!
