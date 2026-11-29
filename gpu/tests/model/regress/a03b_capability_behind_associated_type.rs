// NOTE (footprint-pass): where the text below says "lint" or "lint.py", read "the participation pass of patched Verus"; "Verus alone" there means unpatched Verus.
// A03b  NEW (same family as the red team's A03): the gap exhibit G1 with the event capability
//       hidden behind an ASSOCIATED TYPE. `relay_assoc::<Tag>(th)` instantiates its type
//       parameter with `Tag`, not with `Thread`, so the rule the red team proposed for A03
//       ("a call carries the capability when an instantiated type argument mentions Thread")
//       does not see it; inside `relay_assoc` the argument has type `&mut <C as Carrier>::Cap`.
//       Verus alone verifies this racy kernel, and so did the original checker.
//       Rejected by the lint (rule T2: no associated type may mention gpu::Thread).
//
//   if (threadIdx.x < 16) {
//     if (threadIdx.x == 0) scratch[0] = 1;
//     __syncwarp();                           // site A: reached by lanes 0..15 only
//   } else {
//     __syncwarp();                           // site B: reached by lanes 16..31 only
//     out[threadIdx.x] = scratch[0];
//   }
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

pub trait Carrier {
    type Cap;

    spec fn ready(c: &Self::Cap) -> bool;

    spec fn after(c: &Self::Cap, before: &Self::Cap) -> bool;

    fn go(c: &mut Self::Cap)
        requires
            Self::ready(old(c)),
        ensures
            Self::after(final(c), old(c)),
        opens_invariants none
    ;
}

pub struct Tag {}

impl Carrier for Tag {
    type Cap = Thread<DupSite>;

    open spec fn ready(c: &Thread<DupSite>) -> bool {
        c@.warp_ev(WarpEv::Sync)
    }

    open spec fn after(c: &Thread<DupSite>, before: &Thread<DupSite>) -> bool {
        c@ == (State { wphase: before@.wphase + 1, ..before@.warp_step() })
    }

    fn go(c: &mut Thread<DupSite>) {
        c.sync_warp(); //~ ERROR[pass]
    }
}

pub fn relay_assoc<C: Carrier>(c: &mut C::Cap)
    requires
        C::ready(old(c)),
    ensures
        C::after(final(c), old(c)),
    opens_invariants none
{
    C::go(c);
}

impl Kernel for DupSite {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        if tid < 16 {
            if tid == 0 {
                self.scratch.write(0, 1, th);
            }
            relay_assoc::<Tag>(th);
        } else {
            relay_assoc::<Tag>(th);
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
