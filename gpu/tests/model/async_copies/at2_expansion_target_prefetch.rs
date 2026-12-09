// AT2  a target for the kernel syntax, written by hand: what the expansion is to write for a
// loop over tiles that fetches one tile ahead with asynchronous copies (AP5 of this
// directory, on a grid of blocks and in the form the expansion writes).
//
// The author writes the kernel and nothing else:
//
//   kernel fn tiles(n: u32, x: &Buf, out: &Buf)
//       requires
//           block_dim() == 64,
//           1 <= n,
//           n <= 1000,
//           n * 64 <= x.len(),
//           grid_dim() * 64 <= out.len(),
//           grid_dim() * 64 <= u32::MAX,
//   {
//       let s0 = shared_buf(64);
//       let s1 = shared_buf(64);
//       let mut acc = 0u32;
//       cp_async(&s0[thread_idx()], &x[thread_idx()]);                          // tile 0
//       cp_async_commit();
//       for t in 0..n {
//           if t + 1 < n {                                                      // tile t + 1, ahead
//               if (t + 1) % 2 == 0 {
//                   cp_async(&s0[thread_idx()], &x[(t + 1) * 64 + thread_idx()]);
//               } else {
//                   cp_async(&s1[thread_idx()], &x[(t + 1) * 64 + thread_idx()]);
//               }
//           }
//           cp_async_commit();
//           cp_async_wait(1);                                                   // tile t is complete
//           sync_threads();
//           if t % 2 == 0 {
//               acc = acc.wrapping_add(s0[(thread_idx() + 1) % 64]);
//           } else {
//               acc = acc.wrapping_add(s1[(thread_idx() + 1) % 64]);
//           }
//           sync_threads();                                                     // before the half is reused
//       }
//       out[block_idx() * 64 + thread_idx()] = acc;
//   }
//
// What the expansion finds by walking the body, and writes below:
//   the copies in flight at every point: before the loop the copy of tile 0, of group 0; at
//       the head of iteration t > 0 the copy that iteration t - 1 issued, of group 0; inside
//       the iteration, the groups after each commit and what the wait ends;
//   wr_N, rd_N of a copy: its two cells, from the block phase of the issue to the block
//       phase of the wait that ends it (the copy of iteration t: 2t to 2t + 2), in every
//       warp phase;
//   race_N_M with a copy: the two accesses conflict if the phase of the one is in the
//       interval of the other (two copies: if the intervals meet);
//   the loop invariant: which copies are in flight at the head, as a function of `t`;
//   in the body: after each of the three operations, the copies in flight; before a
//       barrier, where each of them is declared.
// The kernel is checked for safety: nothing is said of what a copy carries.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

#[allow(non_camel_case_types)]
pub struct tiles<'a> {
    pub n: u32,
    pub x: &'a Buf,
    pub out: &'a Buf,
    pub s0: &'a Buf,
    pub s1: &'a Buf,
}

/// A copy in flight, but for the value it carries.
pub open spec fn flight_is(f: Flight, src: nat, at: int, group: Option<nat>) -> bool {
    f.src == src && f.at == at && f.group == group
}

impl<'a> tiles<'a> {
    pub open spec fn contract(launch: Launch, n: u32, x: &Buf, out: &Buf) -> bool {
        &&& launch.bdim == 64
        &&& 1 <= n
        &&& n <= 1000
        &&& n * 64 <= x.len()
        &&& launch.gdim * 64 <= out.len()
        &&& launch.gdim * 64 <= 0xffff_ffff
    }

    // ---- the copy before the loop: `s0[tid]` from `x[tid]`, phase 0 to phase 0
    pub open spec fn wr_0(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_0_at(l, tid) && cp == 0 && 0int <= bp && bp <= 0int && buf == self.s0.id() && i == (tid as int)
    }

    pub open spec fn wr_0_at(&self, l: Launch, tid: nat) -> bool {
        true
    }

    pub open spec fn rd_1(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_1_at(l, tid) && cp == 0 && 0int <= bp && bp <= 0int && buf == self.x.id() && i == (tid as int)
    }

    pub open spec fn rd_1_at(&self, l: Launch, tid: nat) -> bool {
        true
    }

    // ---- the copy of iteration t to `s0`: phase 2t to phase 2t + 2
    pub open spec fn wr_2(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        exists|t: int|
            #![trigger self.wr_2_at(l, tid, t)]
            self.wr_2_at(l, tid, t) && cp == 0 && (2int * t) <= bp && bp <= ((2int * t) + 2int) && buf == self.s0.id() && i == (
            tid as int)
    }

    pub open spec fn wr_2_at(&self, l: Launch, tid: nat, t: int) -> bool {
        0int <= t && t < (self.n as int) && (t + 1int) < (self.n as int) && (t + 1int) % 2int == 0int
    }

    pub open spec fn rd_3(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        exists|t: int|
            #![trigger self.rd_3_at(l, tid, t)]
            self.rd_3_at(l, tid, t) && cp == 0 && (2int * t) <= bp && bp <= ((2int * t) + 2int) && buf == self.x.id() && i == ((t
                + 1int) * 64int + (tid as int))
    }

    pub open spec fn rd_3_at(&self, l: Launch, tid: nat, t: int) -> bool {
        0int <= t && t < (self.n as int) && (t + 1int) < (self.n as int) && (t + 1int) % 2int == 0int
    }

    // ---- the copy of iteration t to `s1`
    pub open spec fn wr_4(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        exists|t: int|
            #![trigger self.wr_4_at(l, tid, t)]
            self.wr_4_at(l, tid, t) && cp == 0 && (2int * t) <= bp && bp <= ((2int * t) + 2int) && buf == self.s1.id() && i == (
            tid as int)
    }

    pub open spec fn wr_4_at(&self, l: Launch, tid: nat, t: int) -> bool {
        0int <= t && t < (self.n as int) && (t + 1int) < (self.n as int) && !((t + 1int) % 2int == 0int)
    }

    pub open spec fn rd_5(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        exists|t: int|
            #![trigger self.rd_5_at(l, tid, t)]
            self.rd_5_at(l, tid, t) && cp == 0 && (2int * t) <= bp && bp <= ((2int * t) + 2int) && buf == self.x.id() && i == ((t
                + 1int) * 64int + (tid as int))
    }

    pub open spec fn rd_5_at(&self, l: Launch, tid: nat, t: int) -> bool {
        0int <= t && t < (self.n as int) && (t + 1int) < (self.n as int) && !((t + 1int) % 2int == 0int)
    }

    // ---- the loads of tile t, phase 2t + 1
    pub open spec fn rd_6(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        exists|t: int|
            #![trigger self.rd_6_at(l, tid, t)]
            self.rd_6_at(l, tid, t) && cp == 0 && bp == ((2int * t) + 1int) && wp == 0int && buf == self.s0.id() && i == (((tid as int)
                + 1int) % 64int)
    }

    pub open spec fn rd_6_at(&self, l: Launch, tid: nat, t: int) -> bool {
        0int <= t && t < (self.n as int) && t % 2int == 0int
    }

    pub open spec fn rd_7(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        exists|t: int|
            #![trigger self.rd_7_at(l, tid, t)]
            self.rd_7_at(l, tid, t) && cp == 0 && bp == ((2int * t) + 1int) && wp == 0int && buf == self.s1.id() && i == (((tid as int)
                + 1int) % 64int)
    }

    pub open spec fn rd_7_at(&self, l: Launch, tid: nat, t: int) -> bool {
        0int <= t && t < (self.n as int) && !(t % 2int == 0int)
    }

    // ---- the store after the loop, phase 2n
    pub open spec fn wr_8(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_8_at(l, tid) && cp == 0 && bp == (2int * (self.n as int)) && wp == 0int && buf == self.out.id() && i == ((l.bidx as int)
            * 64int + (tid as int))
    }

    pub open spec fn wr_8_at(&self, l: Launch, tid: nat) -> bool {
        true
    }

    // ---- the race proofs. A pair with a copy: the phase of the other access is in the
    // copy's interval (two copies: the intervals meet); no warp phases.
    pub proof fn race_0_0(&self, l: Launch, t1: nat, t2: nat)
        requires
            l.wf(),
            self.pre(l),
            t1 < l.bdim,
            t2 < l.bdim,
            t1 != t2,
            self.wr_0_at(l, t1),
            self.wr_0_at(l, t2),
            (t1 as int) == (t2 as int),
            0int <= 0int && 0int <= 0int,
        ensures
            false,
    {
    }

    pub proof fn race_0_2(&self, l: Launch, t1: nat, t2: nat, q_t: int)
        requires
            l.wf(),
            self.pre(l),
            t1 < l.bdim,
            t2 < l.bdim,
            t1 != t2,
            self.wr_0_at(l, t1),
            self.wr_2_at(l, t2, q_t),
            (t1 as int) == (t2 as int),
            0int <= ((2int * q_t) + 2int) && (2int * q_t) <= 0int,
        ensures
            false,
    {
    }

    pub proof fn race_0_6(&self, l: Launch, t1: nat, t2: nat, q_t: int)
        requires
            l.wf(),
            self.pre(l),
            t1 < l.bdim,
            t2 < l.bdim,
            t1 != t2,
            self.wr_0_at(l, t1),
            self.rd_6_at(l, t2, q_t),
            (t1 as int) == (((t2 as int) + 1int) % 64int),
            0int <= ((2int * q_t) + 1int) && ((2int * q_t) + 1int) <= 0int,
        ensures
            false,
    {
    }

    pub proof fn race_2_2(&self, l: Launch, t1: nat, t2: nat, p_t: int, q_t: int)
        requires
            l.wf(),
            self.pre(l),
            t1 < l.bdim,
            t2 < l.bdim,
            t1 != t2,
            self.wr_2_at(l, t1, p_t),
            self.wr_2_at(l, t2, q_t),
            (t1 as int) == (t2 as int),
            (2int * p_t) <= ((2int * q_t) + 2int) && (2int * q_t) <= ((2int * p_t) + 2int),
        ensures
            false,
    {
    }

    pub proof fn race_2_6(&self, l: Launch, t1: nat, t2: nat, p_t: int, q_t: int)
        requires
            l.wf(),
            self.pre(l),
            t1 < l.bdim,
            t2 < l.bdim,
            t1 != t2,
            self.wr_2_at(l, t1, p_t),
            self.rd_6_at(l, t2, q_t),
            (t1 as int) == (((t2 as int) + 1int) % 64int),
            (2int * p_t) <= ((2int * q_t) + 1int) && ((2int * q_t) + 1int) <= ((2int * p_t) + 2int),
        ensures
            false,
    {
        #[verifier::custom_err("data race: the copy at line 24 is in flight to a cell of `s0` that the load at line 33 can touch from another thread")]
        assert(false);
    }

    pub proof fn race_4_4(&self, l: Launch, t1: nat, t2: nat, p_t: int, q_t: int)
        requires
            l.wf(),
            self.pre(l),
            t1 < l.bdim,
            t2 < l.bdim,
            t1 != t2,
            self.wr_4_at(l, t1, p_t),
            self.wr_4_at(l, t2, q_t),
            (t1 as int) == (t2 as int),
            (2int * p_t) <= ((2int * q_t) + 2int) && (2int * q_t) <= ((2int * p_t) + 2int),
        ensures
            false,
    {
    }

    pub proof fn race_4_7(&self, l: Launch, t1: nat, t2: nat, p_t: int, q_t: int)
        requires
            l.wf(),
            self.pre(l),
            t1 < l.bdim,
            t2 < l.bdim,
            t1 != t2,
            self.wr_4_at(l, t1, p_t),
            self.rd_7_at(l, t2, q_t),
            (t1 as int) == (((t2 as int) + 1int) % 64int),
            (2int * p_t) <= ((2int * q_t) + 1int) && ((2int * q_t) + 1int) <= ((2int * p_t) + 2int),
        ensures
            false,
    {
        #[verifier::custom_err("data race: the copy at line 26 is in flight to a cell of `s1` that the load at line 35 can touch from another thread")]
        assert(false);
    }

    pub proof fn race_8_8(&self, l: Launch, t1: nat, t2: nat)
        requires
            l.wf(),
            self.pre(l),
            t1 < l.bdim,
            t2 < l.bdim,
            t1 != t2,
            self.wr_8_at(l, t1),
            self.wr_8_at(l, t2),
            ((l.bidx as int) * 64int + (t1 as int)) == ((l.bidx as int) * 64int + (t2 as int)),
        ensures
            false,
    {
    }

    pub proof fn grid_8_8(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires
            l1.wf(),
            l1.other_block(l2),
            self.pre(l1),
            self.pre(l2),
            t1 < l1.bdim,
            t2 < l2.bdim,
            self.wr_8_at(l1, t1),
            self.wr_8_at(l2, t2),
            ((l1.bidx as int) * 64int + (t1 as int)) == ((l2.bidx as int) * 64int + (t2 as int)),
        ensures
            false,
    {
    }

    /// The event at position `k` of the block schedule.
    pub open spec fn bsched_at(&self, l: Launch, k: int) -> BlockEv {
        if k == (self.n as int) * 3int {
            BlockEv::Guard(false)
        } else if k % 3int == 0int {
            BlockEv::Guard(true)
        } else {
            BlockEv::Sync
        }
    }

    // ---- the copies in flight at the head of iteration `t` (and, with `t == n`, after the
    // loop): the cells they write
    pub open spec fn head_flights(&self, tid: nat, t: int, d: (nat, int)) -> bool {
        ||| t == 0int && d == (self.s0.id(), tid as int)
        ||| 0int < t && t < (self.n as int) && t % 2int == 0int && d == (self.s0.id(), tid as int)
        ||| 0int < t && t < (self.n as int) && !(t % 2int == 0int) && d == (self.s1.id(), tid as int)
    }

    pub fn launch(dev: &mut Device, grid_dim: u32, block_dim: u32, n: u32, x: &'a Buf, out: &'a Buf)
        requires
            0 < grid_dim,
            0 < block_dim <= 1024,
            old(dev).allocated().contains(x.id()),
            old(dev).allocated().contains(out.id()),
            !x.shared(),
            !out.shared(),
            x.id() != out.id(),
            forall|l: Launch|
                l.gdim == grid_dim && l.bidx < grid_dim && l.bdim == block_dim && l.cdim == 1 ==> #[trigger] Self::contract(
                    l,
                    n,
                    x,
                    out,
                ),
        ensures
            forall|id: nat| old(dev).allocated().contains(id) ==> #[trigger] final(dev).allocated().contains(id),
    {
        let s0 = dev.alloc_shared(64);
        let s1 = dev.alloc_shared(64);
        let k = tiles { n, x, out, s0: &s0, s1: &s1 };
        let run__ = launch_grid_v(dev, &k, grid_dim, block_dim);
    }
}

impl<'a> Protocol for tiles<'a> {
    open spec fn pre(&self, l: Launch) -> bool {
        Self::contract(l, self.n, self.x, self.out) && self.x.id() != self.out.id() && self.x.id() != self.s0.id()
            && self.x.id() != self.s1.id() && self.out.id() != self.s0.id() && self.out.id() != self.s1.id() && self.s0.id()
            != self.s1.id() && self.s0.len() == 64 && self.s0.shared() && self.s1.len() == 64 && self.s1.shared()
            && !self.x.shared() && !self.out.shared()
    }

    // copy
    open spec fn async_copies(&self) -> bool {
        true
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.wr_0(l, cp, bp, wp, tid, buf, i) || self.wr_2(l, cp, bp, wp, tid, buf, i) || self.wr_4(l, cp, bp, wp, tid, buf, i)
            || self.wr_8(l, cp, bp, wp, tid, buf, i)
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.rd_1(l, cp, bp, wp, tid, buf, i) || self.rd_3(l, cp, bp, wp, tid, buf, i) || self.rd_5(l, cp, bp, wp, tid, buf, i)
            || self.rd_6(l, cp, bp, wp, tid, buf, i) || self.rd_7(l, cp, bp, wp, tid, buf, i)
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        Seq::new((((3int * (self.n as int)) + 1int)) as nat, |k: int| self.bsched_at(l, k))
    }

    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        Some(((2int * (self.n as int))) as nat)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_0(l, cp1, bp1, wp1, t1, buf, i) && self.wr_0(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_0_0(l, t1, t2);
        }
        if self.wr_0(l, cp1, bp1, wp1, t1, buf, i) && self.wr_2(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall|q_t: int|
                #![trigger self.wr_2_at(l, t2, q_t)]
                self.wr_0_at(l, t1) && self.wr_2_at(l, t2, q_t) && (t1 as int) == (t2 as int) && 0int <= ((2int * q_t) + 2int) && (2int
                    * q_t) <= 0int implies false by {
                self.race_0_2(l, t1, t2, q_t);
            }
        }
        if self.wr_2(l, cp1, bp1, wp1, t1, buf, i) && self.wr_0(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall|q_t: int|
                #![trigger self.wr_2_at(l, t1, q_t)]
                self.wr_0_at(l, t2) && self.wr_2_at(l, t1, q_t) && (t2 as int) == (t1 as int) && 0int <= ((2int * q_t) + 2int) && (2int
                    * q_t) <= 0int implies false by {
                self.race_0_2(l, t2, t1, q_t);
            }
        }
        if self.wr_0(l, cp1, bp1, wp1, t1, buf, i) && self.rd_6(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall|q_t: int|
                #![trigger self.rd_6_at(l, t2, q_t)]
                self.wr_0_at(l, t1) && self.rd_6_at(l, t2, q_t) && (t1 as int) == (((t2 as int) + 1int) % 64int) && 0int <= ((2int * q_t)
                    + 1int) && ((2int * q_t) + 1int) <= 0int implies false by {
                self.race_0_6(l, t1, t2, q_t);
            }
        }
        if self.wr_2(l, cp1, bp1, wp1, t1, buf, i) && self.wr_2(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall|p_t: int, q_t: int|
                #![trigger self.wr_2_at(l, t1, p_t), self.wr_2_at(l, t2, q_t)]
                self.wr_2_at(l, t1, p_t) && self.wr_2_at(l, t2, q_t) && (t1 as int) == (t2 as int) && (2int * p_t) <= ((2int * q_t)
                    + 2int) && (2int * q_t) <= ((2int * p_t) + 2int) implies false by {
                self.race_2_2(l, t1, t2, p_t, q_t);
            }
        }
        if self.wr_2(l, cp1, bp1, wp1, t1, buf, i) && self.rd_6(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall|p_t: int, q_t: int|
                #![trigger self.wr_2_at(l, t1, p_t), self.rd_6_at(l, t2, q_t)]
                self.wr_2_at(l, t1, p_t) && self.rd_6_at(l, t2, q_t) && (t1 as int) == (((t2 as int) + 1int) % 64int) && (2int * p_t) <= (
                (2int * q_t) + 1int) && ((2int * q_t) + 1int) <= ((2int * p_t) + 2int) implies false by {
                self.race_2_6(l, t1, t2, p_t, q_t);
            }
        }
        if self.wr_4(l, cp1, bp1, wp1, t1, buf, i) && self.wr_4(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall|p_t: int, q_t: int|
                #![trigger self.wr_4_at(l, t1, p_t), self.wr_4_at(l, t2, q_t)]
                self.wr_4_at(l, t1, p_t) && self.wr_4_at(l, t2, q_t) && (t1 as int) == (t2 as int) && (2int * p_t) <= ((2int * q_t)
                    + 2int) && (2int * q_t) <= ((2int * p_t) + 2int) implies false by {
                self.race_4_4(l, t1, t2, p_t, q_t);
            }
        }
        if self.wr_4(l, cp1, bp1, wp1, t1, buf, i) && self.rd_7(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall|p_t: int, q_t: int|
                #![trigger self.wr_4_at(l, t1, p_t), self.rd_7_at(l, t2, q_t)]
                self.wr_4_at(l, t1, p_t) && self.rd_7_at(l, t2, q_t) && (t1 as int) == (((t2 as int) + 1int) % 64int) && (2int * p_t) <= (
                (2int * q_t) + 1int) && ((2int * q_t) + 1int) <= ((2int * p_t) + 2int) implies false by {
                self.race_4_7(l, t1, t2, p_t, q_t);
            }
        }
        if self.wr_8(l, cp1, bp1, wp1, t1, buf, i) && self.wr_8(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_8_8(l, t1, t2);
        }
    }
}

impl<'a> GridProtocol for tiles<'a> {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_8(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_8(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_8_8(l1, t1, l2, t2);
        }
    }
}

impl<'a> Kernel for tiles<'a> {
    #[verifier::loop_isolation(false)]
    #[allow(unused_variables, unused_mut, unused_parens, unused_braces, unused_assignments, non_snake_case)]
    fn body(&self, th__: &mut Thread<Self>) {
        let n = self.n;
        let x = self.x;
        let out = self.out;
        let s0 = self.s0;
        let s1 = self.s1;
        let mut acc = 0u32;
        // copy 0: the issue
        {
            let dst__0 = th__.thread_idx();
            let src__1 = th__.thread_idx();
            proof {
                assert(self.wr_0_at(th__@.launch, th__@.tid));
                assert(self.rd_1_at(th__@.launch, th__@.tid));
            }
            let c__0 = s0.cp_async(dst__0, x, src__1, th__);
        }
        th__.cp_async_commit();
        proof {
            // in flight: copy 0, of group 0
            assert forall|d: (nat, int)| #[trigger] th__.flights().contains_key(d) <==> self.head_flights(th__@.tid, 0int, d) by {}
            assert(flight_is(th__.flights()[(s0.id(), th__@.tid as int)], x.id(), th__@.tid as int, Some(0nat)));
        }
        {
            let t__lo = 0;
            let t__hi = n;
            let mut t = t__lo;
            while th__.uniform_block(t < t__hi)
                invariant
                    t__lo <= t && t <= t__hi,
                    th__@ == (State {
                        bphase: ((2int * (t as int))) as nat,
                        bpc: ((3int * (t as int))) as nat,
                        wphase: (0int) as nat,
                        wpc: (0int) as nat,
                        ..old(th__)@
                    }),
                    // copy: the copies in flight at the head
                    forall|d: (nat, int)| #[trigger] th__.flights().contains_key(d) <==> self.head_flights(th__@.tid, t as int, d),
                    t as int == 0int ==> flight_is(th__.flights()[(s0.id(), th__@.tid as int)], x.id(), th__@.tid as int, Some(0nat)),
                    0int < (t as int) && (t as int) < (n as int) && (t as int) % 2int == 0int ==> flight_is(
                        th__.flights()[(s0.id(), th__@.tid as int)],
                        x.id(),
                        (t as int) * 64int + (th__@.tid as int),
                        Some(0nat),
                    ),
                    0int < (t as int) && (t as int) < (n as int) && !((t as int) % 2int == 0int) ==> flight_is(
                        th__.flights()[(s1.id(), th__@.tid as int)],
                        x.id(),
                        (t as int) * 64int + (th__@.tid as int),
                        Some(0nat),
                    ),
                decreases t__hi - t,
            {
                let ghost head__ = th__.flights();
                if t + 1 < n {
                    if (t + 1) % 2 == 0 {
                        let dst__2 = th__.thread_idx();
                        let src__3 = (t + 1) * 64 + th__.thread_idx();
                        proof {
                            assert(self.wr_2_at(th__@.launch, th__@.tid, t as int));
                            assert(self.rd_3_at(th__@.launch, th__@.tid, t as int));
                        }
                        let c__2 = s0.cp_async(dst__2, x, src__3, th__);
                    } else {
                        let dst__4 = th__.thread_idx();
                        let src__5 = (t + 1) * 64 + th__.thread_idx();
                        proof {
                            assert(self.wr_4_at(th__@.launch, th__@.tid, t as int));
                            assert(self.rd_5_at(th__@.launch, th__@.tid, t as int));
                        }
                        let c__4 = s1.cp_async(dst__4, x, src__5, th__);
                    }
                }
                th__.cp_async_commit();
                th__.cp_async_wait(1);
                proof {
                    // in flight: what this iteration issued, of group 0
                    assert forall|d: (nat, int)| #[trigger] th__.flights().contains_key(d) <==> self.head_flights(
                        th__@.tid,
                        (t as int) + 1int,
                        d,
                    ) by {}
                    // where it is declared: in the next two block phases
                    if (t as int) + 1int < (n as int) && ((t as int) + 1int) % 2int == 0int {
                        assert(self.wr_2_at(th__@.launch, th__@.tid, t as int));
                        assert(self.rd_3_at(th__@.launch, th__@.tid, t as int));
                    }
                    if (t as int) + 1int < (n as int) && !(((t as int) + 1int) % 2int == 0int) {
                        assert(self.wr_4_at(th__@.launch, th__@.tid, t as int));
                        assert(self.rd_5_at(th__@.launch, th__@.tid, t as int));
                    }
                }
                th__.sync_threads();
                if t % 2 == 0 {
                    let val__6 = ({
                        let idx__6 = (th__.thread_idx() + 1) % 64;
                        proof {
                            assert(self.rd_6_at(th__@.launch, th__@.tid, t as int));
                        }
                        s0.read(idx__6, th__)
                    });
                    acc = acc.wrapping_add(val__6);
                } else {
                    let val__7 = ({
                        let idx__7 = (th__.thread_idx() + 1) % 64;
                        proof {
                            assert(self.rd_7_at(th__@.launch, th__@.tid, t as int));
                        }
                        s1.read(idx__7, th__)
                    });
                    acc = acc.wrapping_add(val__7);
                }
                th__.sync_threads();
                t = t + 1;
            }
        }
        proof {
            // no copy is in flight
            assert(th__.flights() =~= Map::<(nat, int), Flight>::empty());
        }
        {
            let idx__8 = th__.block_idx() * 64 + th__.thread_idx();
            proof {
                assert(self.wr_8_at(th__@.launch, th__@.tid));
            }
            out.write(idx__8, acc, th__);
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(640);
    let out = dev.alloc(128);
    tiles::launch(&mut dev, 2, 64, 10, &x, &out);
}

} // verus!
