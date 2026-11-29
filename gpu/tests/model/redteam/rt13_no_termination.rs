// NOTE (footprint-pass): where the text below says "lint" or "lint.py", read "the participation pass of patched Verus"; "Verus alone" there means unpatched Verus.
// RT13  dodge the schedule by never returning  -> rejected (lint, rule A)
//
// The kernel `Evil` wants every thread to write out[0] (a race). Its contract declares the
// race-free footprint "thread tid writes out[tid]", so race_free holds. The attack below
// tries to get the racy write past the conformance check.
// Here the attack is on participation: lanes 0..15 execute __syncwarp, lanes 16..31 do not,
// and nobody ever reaches the end of the body, where the schedule would be checked.
// Verus --no-cheating ACCEPTS this file (the attribute switches off the termination check
// and is not classed as cheating). The lint reads the attribute from the VIR (rule A) and
// rejects the function; it also flags the undeclared guard.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Evil {
    pub out: Buf,
}

impl Protocol for Evil {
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
        seq![WarpEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Evil {
    #[verifier::exec_allows_no_decreases_clause]
    fn body(&self, th: &mut Thread<Self>) { //~ ERROR[pass]
        let tid = th.thread_idx();
        if tid < 16 {
            th.sync_warp();
        }
        loop {
        }
    }
}

} // verus!
