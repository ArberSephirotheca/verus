use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct K0 {
    pub scratch: Buf,
}

impl Protocol for K0 {
    open spec fn pre(&self, l: Launch) -> bool {
        l.bdim == 32
    }

    open spec fn wr(&self, l: Launch, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn rd(&self, l: Launch, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        seq![WarpEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, bp1: nat, wp1: nat, t2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

pub fn host() {
    let mut dev = Device::new();
    let scratch = dev.alloc(1);
    let k = K0 { scratch };
    launch(&mut dev, &k, 32);
}

pub trait Helper {
    fn help(&self, t: u32)
        opens_invariants none
    ;
}

pub struct S {}

// hand-written internal attribute: the items of this impl are not translated at all
#[verus::internal(external_trait_blanket)]
impl Helper for S {
    fn help(&self, t: u32) {
        // lanes 0..15 never leave this loop
        while t < 16 {
        }
    }
}

pub fn relay<T: Helper>(x: &T, t: u32)
    opens_invariants none
{
    x.help(t);
}

impl Kernel for K0 {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let s = S {};
        relay(&s, tid);
        th.sync_warp();  // executed by lanes 16..31 only
    }
}

} // verus!
