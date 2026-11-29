// B9p  WarpDRF paper Figure 5 (a reduction inside lane-dependent loops)
//      -> rejected, for participation
//
//   // Launch: one 32-thread warp.
//   int bound = tid < 16 ? 2 : 4;
//   for (int outer = 0; outer < bound; ++outer)
//     for (int inner = 0; inner < bound; ++inner)
//       result[outer][inner][tid] = warp_count(true);
//
// Both loops contain a warp primitive, so both guards are declared with `uniform_warp`.
// The contract states the schedule that lanes 16..31 follow (bound = 4). Lanes 0..15 leave
// the inner loop after two iterations: their guard `inner < bound` is false where the
// schedule says true. No lane-independent schedule can fix this: the guard is not uniform.
// (The outer guard has the same defect; Verus reports it and two consequences of having
// left the schedule as follow-on errors.)
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct ParticipantCount {
    pub result: Buf,  // int result[4][4][32]
}

impl Protocol for ParticipantCount {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim == 32
        &&& 512 <= self.result.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.result.id() && 0 <= i < 512 && i % 32 == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    // bound = 4: per outer iteration [guard(true), 4 * [guard(true), reduce], guard(false)],
    // four outer iterations, then guard(false).
    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        Seq::new(
            41,
            |k: int|
                if k == 40 {
                    WarpEv::Guard(false)
                } else if k % 10 == 0 {
                    WarpEv::Guard(true)
                } else if k % 10 == 9 {
                    WarpEv::Guard(false)
                } else if (k % 10) % 2 == 1 {
                    WarpEv::Guard(true)
                } else {
                    WarpEv::Reduce
                },
        )
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for ParticipantCount {
    #[verifier::loop_isolation(false)]
    fn body(&self, th: &mut Thread<Self>) { //~ ERROR?[participation]
        let tid = th.thread_idx();
        let bound: u32 = if tid < 16 { 2 } else { 4 };
        let mut outer: u32 = 0;
        while th.uniform_warp(outer < bound) //~ ERROR?[participation]
            invariant
                outer <= bound,
                th@ == (State { wpc: 10 * outer as nat, ..old(th)@ }), //~ ERROR?[msg:invariant not satisfied]
            decreases bound - outer,
        {
            let mut inner: u32 = 0;
            while th.uniform_warp(inner < bound) //~ ERROR[participation]
                invariant
                    inner <= bound,
                    th@ == (State { wpc: (10 * outer + 1 + 2 * inner) as nat, ..old(th)@ }),
                decreases bound - inner,
            {
                let count = th.reduce_sum(1);
                self.result.write((outer * 4 + inner) * 32 + tid, count, th);
                inner += 1;
            }
            outer += 1;
        }
    }
}

} // verus!
