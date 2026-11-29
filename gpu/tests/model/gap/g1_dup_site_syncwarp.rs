// NOTE (footprint-pass): where the text below says "lint" or "lint.py", read "the participation pass of patched Verus"; "Verus alone" there means unpatched Verus.
// G1  GAP EXHIBIT: tail-duplicated warp barrier. Expected verdict: rejected.
//     Verus + gpu.rs ALONE VERIFY THIS RACY KERNEL; only the lint rejects it.
//
//   if (threadIdx.x < 16) {
//     if (threadIdx.x == 0) scratch[0] = 1;
//     __syncwarp();                           // site A: reached by lanes 0..15 only
//   } else {
//     __syncwarp();                           // site B: reached by lanes 16..31 only
//     out[threadIdx.x] = scratch[0];
//   }
//
// Every lane executes exactly one __syncwarp, so every lane follows the warp schedule
// [Sync], and the footprint "write in warp phase 0, read in warp phase 1" is pairwise race
// free. But the two calls are different dynamic blocks, each executed by half the warp:
// Condition 2 fails, and lane 0's write is not ordered before lane 20's read.
// A Verus verification condition cannot tell this program from the one with a single
// __syncwarp() after the `if`: wp(if c {S} else {S}, Q) == wp(S, Q). This is exactly what a
// pure library cannot enforce; lint.py (rule D2) rejects both calls.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct DupSite {
    pub scratch: Buf,
    pub out: Buf,
}

impl Protocol for DupSite {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 32
        &&& self.scratch.id() != self.out.id()
        &&& 1 <= self.scratch.len()
        &&& 32 <= self.out.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| wp == 0 && buf == self.scratch.id() && i == 0 && tid == 0
        ||| buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        wp == 1 && buf == self.scratch.id() && i == 0
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for DupSite {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        if tid < 16 {
            if tid == 0 {
                self.scratch.write(0, 1, th);
            }
            th.sync_warp(); //~ ERROR[pass]
        } else {
            th.sync_warp(); //~ ERROR[pass]
            let v = self.scratch.read(0, th);
            self.out.write(tid, v, th);
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let scratch = dev.alloc(1);
    let out = dev.alloc(32);
    let k = DupSite { scratch, out };
    launch(&mut dev, &k, 32);
}

} // verus!
