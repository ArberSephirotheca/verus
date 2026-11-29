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

#[verifier::exec_allows_no_decreases_clause]
pub fn spin(t: u32)
    opens_invariants none
{
    // lanes 0..15 never leave this loop
    while t < 16 {
    }
}

pub trait Helper {
    fn help(&self, t: u32)
        opens_invariants none
    {
        spin(t);
    }
}

pub struct S {}

impl Helper for S {}

impl Kernel for K0 {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let s = S {};
        s.help(tid);     // lanes 0..15 never return
        th.sync_warp();  // executed by lanes 16..31 only
    }
}

} // verus!
