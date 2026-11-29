use crate::gpu::*;
use vstd::prelude::*;

verus! {

// On the real library, under the full harness: an unchecked impl that performs warp events,
// reached through an INHERITED DEFAULT METHOD. Racy kernel of gap/g1 (lane 0 writes scratch[0]
// in warp phase 0, lanes 16..31 read it in warp phase 1, the two halves of the warp use two
// different __syncwarp sites).
pub trait Inner {
    // no role: the checked code below never calls a primitive itself
    fn act(&self, th: &mut Thread<K1>)
        requires
            old(th)@.warp_ev(WarpEv::Sync),
        ensures
            final(th)@ == (State { wphase: old(th)@.wphase + 1, ..old(th)@.warp_step() }),
        opens_invariants none
    ;
}

pub struct Bad {}

// not checked by Verus: two __syncwarp sites, each executed by half of the warp
#[verifier::external]
impl Inner for Bad {
    fn act(&self, th: &mut Thread<K1>) {
        if th.thread_idx() < 16 {
            th.sync_warp();
        } else {
            th.sync_warp();
        }
    }
}

pub trait Outer {
    // default method: a generic call of `Inner::act`
    fn go<T: Inner>(&self, t: &T, th: &mut Thread<K1>)
        requires
            old(th)@.warp_ev(WarpEv::Sync),
        ensures
            final(th)@ == (State { wphase: old(th)@.wphase + 1, ..old(th)@.warp_step() }),
        opens_invariants none
    {
        t.act(th);
    }
}

pub struct S {}

impl Outer for S {
    // control: the same body written in the impl instead of being inherited
    fn go<T: Inner>(&self, t: &T, th: &mut Thread<K1>) {
        t.act(th);
    }
}

pub struct K1 {
    pub scratch: Buf,
    pub out: Buf,
}

impl Protocol for K1 {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 32
        &&& self.scratch.id() != self.out.id()
        &&& 1 <= self.scratch.len()
        &&& 32 <= self.out.len()
    }

    open spec fn wr(&self, l: Launch, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| wp == 0 && buf == self.scratch.id() && i == 0 && tid == 0
        ||| buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        wp == 1 && buf == self.scratch.id() && i == 0
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, bp1: nat, wp1: nat, t2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for K1 {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let s = S {};
        let bad = Bad {};
        if tid == 0 {
            self.scratch.write(0, 1, th);
        }
        s.go(&bad, th);  // statically resolved to the default method inherited by S
        if tid >= 16 {
            let v = self.scratch.read(0, th);
            self.out.write(tid, v, th);
        }
    }
}

pub fn host1() {
    let mut dev = Device::new();
    let scratch = dev.alloc(1);
    let out = dev.alloc(32);
    let k = K1 { scratch, out };
    launch(&mut dev, &k, 32);
}

} // verus!
