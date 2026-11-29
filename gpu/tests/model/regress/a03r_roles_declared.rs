// NOTE (footprint-pass): where the text below says "lint" or "lint.py", read "the participation pass of patched Verus"; "Verus alone" there means unpatched Verus.
// A03r  A03 after the author adapts to the participation pass: `Stepper::step` and `relay`
//       are now declared `#[verifier::warp(convergent)]`, so the primitive is in a function
//       with a role. The pass then rejects the two calls of `relay`, which sit under the
//       lane-dependent `if tid < 16`. Declaring roles does not buy the kernel anything.
// (the text below is A03 with those two attributes; its own header follows)
// A03  AUDIT EXPLOIT: the participation lint loses the synchronisation capability when it is
//      passed through a TYPE PARAMETER. Rule D3 treats a call of a callee "without a visible
//      body" as an event only if an argument TYPE mentions `&mut gpu::Thread<_>`. In
//      `relay<T: Stepper>(x: &mut T)` the argument type is `&mut T`, so `relay` is recorded
//      as performing no events, and a call `relay(th)` is accepted under ANY control.
//
//   if (threadIdx.x < 16) {
//     if (threadIdx.x == 0) scratch[0] = 1;
//     __syncwarp();                           // site A: reached by lanes 0..15 only
//   } else {
//     __syncwarp();                           // site B: reached by lanes 16..31 only
//     out[threadIdx.x] = scratch[0];
//   }
//
// This is the builder's own gap exhibit G1 (gap/g1_dup_site_syncwarp.rs, expected: rejected)
// with `th.sync_warp()` replaced by `relay(th)`. Condition 2 fails (two dynamic blocks, each
// executed by half the warp) and lane 0's write races with the reads of lanes 16..31.
// PORT of redteam-audit/a03_lint_generic_capability.rs to the repaired library. Changed: the header (the kernel file is a
// module of the checker's crate root, `use crate::gpu::*`), the launch call (`launch(&mut dev, &k, bdim)`), and the
// `//~ ERROR` markers; `step` and `relay` are declared `opens_invariants none` (device code),
// without which Verus itself now rejects the two calls. The kernel is otherwise the red team's.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub trait Stepper: Sized {
    spec fn ready(self) -> bool;

    spec fn after(self, before: Self) -> bool;

    #[verifier::warp(convergent)]
    fn step(&mut self)
        requires
            old(self).ready(),
        ensures
            final(self).after(*old(self)),
        opens_invariants none
    ;
}

impl<K: Protocol> Stepper for Thread<K> {
    open spec fn ready(self) -> bool {
        self@.warp_ev(WarpEv::Sync)
    }

    open spec fn after(self, before: Self) -> bool {
        self@ == (State { wphase: before@.wphase + 1, ..before@.warp_step() })
    }

    fn step(&mut self) {
        self.sync_warp();
    }
}

#[verifier::warp(convergent)]
pub fn relay<T: Stepper>(x: &mut T)
    requires
        old(x).ready(),
    ensures
        final(x).after(*old(x)),
    opens_invariants none
{
    x.step();
}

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
            relay(th);  // __syncwarp, site A: lanes 0..15 //~ ERROR[pass]
        } else {
            relay(th);  // __syncwarp, site B: lanes 16..31 //~ ERROR[pass]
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
