// TL1  a target for the kernel syntax, written by hand (RFC 0015): what the expansion is to
// write for a loop over tiles that fetches one tile ahead with asynchronous copies, so that
// what the loop leaves is derived. `AT2` of `async_copies` is such a loop, checked for
// safety; here every copy has a value, and the host learns a number.
//
// The author writes the kernel with the invariant that the loop needs when plain stores
// stage the tile, and nothing about the copies:
//
//   // the sum of cell `c` of the first `t` tiles of `x`
//   pub open spec fn partial(x: spec_fn(int) -> u32, c: nat, t: nat) -> u32
//
//   kernel fn tiles(n: u32, x: &Buf, out: &Buf)
//       requires
//           grid_dim() == 1,
//           block_dim() == 64,
//           1 <= n,
//           n <= 1000,
//           n * 64 <= x.len(),
//           64 <= out.len(),
//   {
//       let s = shared_buf(64);
//       let mut acc: u32 = 0;
//       cp_async(&s[thread_idx()], &x[thread_idx()]);  // tile 0
//       cp_async_commit();
//       for t in 0..n
//           invariant
//               acc == partial(|i: int| old(x)[i], (thread_idx() + 1) % 64, t as nat),
//       {
//           cp_async_wait(0);  // tile t is complete
//           sync_threads();
//           acc = acc.wrapping_add(s[(thread_idx() + 1) % 64]);
//           sync_threads();  // before the tile is fetched again
//           let more = t + 1 < n;
//           cp_async_zfill(&s[thread_idx()], &x[if more { (t + 1) * 64 + thread_idx() } else { 0 }], more);  // tile t + 1
//           cp_async_commit();
//       }
//       cp_async_wait(0);
//       sync_threads();
//       out[thread_idx()] = acc;
//   }
//
// What the expansion writes for this kernel today is below as it writes it: the footprints,
// the schedule, the lemmas about races, the copies in flight at every point. Added by hand:
//   val_0, val_3: what a copy carries, as a function of the thread and of the iteration
//       that issue it: a cell of `x` at the launch, which no thread stores to (quiet__x);
//   mine: a copy is the store of the block phase in which its wait completes it (the copy
//       of iteration t: phase 2t + 2, and 2n for the last), and nothing is promised for the
//       phases in which it is in flight;
//   alone_K, held_K: the thread is the only one that may write its cell in that phase, and
//       when the phase is over the cell holds what the copy carried;
//   in the body, after a copy and after a commit: what the copy in flight carries;
//   in the loop invariant: the copy in flight at the head of an iteration carries val_0 in
//       the first iteration and val_3 of the iteration before in every other; and the
//       invariant of the author;
//   after a wait: the copies it ended are the stores of the thread;
//   before a barrier: the promise of the phase is kept, as for plain stores;
//   at the load after the barrier: the thread whose copy staged the cell, from the index
//       of the load, and the copy: the one issued before the loop in the first iteration,
//       the one of the iteration before in every other;
//   val_5, out_cell, out_holds and the postcondition of `launch`: what the host learns.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub open spec fn wadd(a: u32, b: u32) -> u32 {
    a.wrapping_add(b)
}
pub open spec fn partial(x: spec_fn(int) -> u32, c: nat, t: nat) -> u32
    decreases t, {
    if t == 0 {
        0
    } else {
        wadd(partial(x, c, (t - 1) as nat), x((t - 1) * 64 + c))
    }
}
#[allow(non_camel_case_types)]
pub struct tiles < 'a > {
    pub n: u32, pub x: &'a Buf, pub out: &'a Buf, pub s: &'a Buf,
}
impl < 'a > tiles < 'a > {
    #[doc = r" The launch contract: what the kernel assumes of its arguments and of the launch."]
    pub open spec fn contract(launch: Launch, n: u32, x: &Buf, out: &Buf) -> bool {
        true && Self::contract_0(launch, n, x, out) && Self::contract_1(launch, n, x, out) && Self::contract_2(launch, n, x, out) && Self::contract_3(launch, n, x, out) && Self::contract_4(launch, n, x, out) && Self::contract_5(launch, n, x, out)
    }
    #[doc = " The clause `grid_dim() == 1` of the launch contract."]
    pub open spec fn contract_0(launch: Launch, n: u32, x: &Buf, out: &Buf) -> bool {
        (launch.gdim) == 1
    }
    #[doc = " The clause `block_dim() == 64` of the launch contract."]
    pub open spec fn contract_1(launch: Launch, n: u32, x: &Buf, out: &Buf) -> bool {
        (launch.bdim) == 64
    }
    #[doc = " The clause `1 <= n` of the launch contract."]
    pub open spec fn contract_2(launch: Launch, n: u32, x: &Buf, out: &Buf) -> bool {
        1 <= n
    }
    #[doc = " The clause `n <= 1000` of the launch contract."]
    pub open spec fn contract_3(launch: Launch, n: u32, x: &Buf, out: &Buf) -> bool {
        n <= 1000
    }
    #[doc = " The clause `n * 64 <= x.len()` of the launch contract."]
    pub open spec fn contract_4(launch: Launch, n: u32, x: &Buf, out: &Buf) -> bool {
        n * 64 <= x.len()
    }
    #[doc = " The clause `64 <= out.len()` of the launch contract."]
    pub open spec fn contract_5(launch: Launch, n: u32, x: &Buf, out: &Buf) -> bool {
        64 <= out.len()
    }
    #[doc = " Asynchronous copy, while it is in flight, to a cell of `s` before the loop"]
    pub open spec fn wr_0(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_0_at(l, tid) && cp == 0 && 0int <= bp && bp <= (if (0int < (self.n as int)) {
                0int
            } else {
                (2int * (self.n as int))
            }) && buf == self.s.id() && i == (tid as int)
    }
    pub open spec fn wr_0_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Asynchronous copy, while it is in flight, from a cell of `x` before the loop"]
    pub open spec fn rd_1(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_1_at(l, tid) && cp == 0 && 0int <= bp && bp <= (if (0int < (self.n as int)) {
                0int
            } else {
                (2int * (self.n as int))
            }) && buf == self.x.id() && i == (tid as int)
    }
    pub open spec fn rd_1_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Load from a cell of `s` in the loop"]
    pub open spec fn rd_2(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        exists | t: int | #![trigger self.rd_2_at(l, tid, t)]
        self.rd_2_at(l, tid, t) && cp == 0 && bp == ((2int * (t as int)) + 1int) && wp == 0int && buf == self.s.id() && i == (((tid as int) + 1int) % 64int)
    }
    pub open spec fn rd_2_at(&self, l: Launch, tid: nat, t: int) -> bool {
        0int <= t && t < (self.n as int)
    }
    #[doc = " Asynchronous copy, while it is in flight, to a cell of `s` in the loop"]
    pub open spec fn wr_3(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        exists | t: int | #![trigger self.wr_3_at(l, tid, t)]
        self.wr_3_at(l, tid, t) && cp == 0 && ((2int * (t as int)) + 2int) <= bp && bp <= (if (((t as int) + 1int) < (self.n as int)) {
                ((2int * (t as int)) + 2int)
            } else {
                (2int * (self.n as int))
            }) && buf == self.s.id() && i == (tid as int)
    }
    pub open spec fn wr_3_at(&self, l: Launch, tid: nat, t: int) -> bool {
        0int <= t && t < (self.n as int)
    }
    #[doc = " Asynchronous copy, while it is in flight, from a cell of `x` in the loop"]
    pub open spec fn rd_4(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        exists | t: int | #![trigger self.rd_4_at(l, tid, t)]
        self.rd_4_at(l, tid, t) && cp == 0 && ((2int * (t as int)) + 2int) <= bp && bp <= (if (((t as int) + 1int) < (self.n as int)) {
                ((2int * (t as int)) + 2int)
            } else {
                (2int * (self.n as int))
            }) && buf == self.x.id() && i == (if (((t as int) + 1int) < (self.n as int)) {
                (((tid as int) + (64int * (t as int))) + 64int)
            } else {
                0int
            })
    }
    pub open spec fn rd_4_at(&self, l: Launch, tid: nat, t: int) -> bool {
        0int <= t && t < (self.n as int)
    }
    #[doc = " Store to a cell of `out` after the loop"]
    pub open spec fn wr_5(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_5_at(l, tid) && cp == 0 && bp == ((2int * (self.n as int)) + 1int) && wp == 0int && buf == self.out.id() && i == (tid as int)
    }
    pub open spec fn wr_5_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    pub proof fn race_0_0(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_0_at(l, t1), self.wr_0_at(l, t2), (t1 as int) == (t2 as int), 0int <= (if (0int < (self.n as int)) {
            0int
        } else {
            (2int * (self.n as int))
        }) && 0int <= (if (0int < (self.n as int)) {
            0int
        } else {
            (2int * (self.n as int))
        }),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 32 and the copy at line 32 can be in flight on the same cell of `s` from two threads at the same time")]
        assert (false);
    }
    pub proof fn race_0_2(&self, l: Launch, t1: nat, t2: nat, q_t: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_0_at(l, t1), self.rd_2_at(l, t2, q_t), (t1 as int) == (((t2 as int) + 1int) % 64int), 0int <= ((2int * (q_t as int)) + 1int) && ((2int * (q_t as int)) + 1int) <= (if (0int < (self.n as int)) {
            0int
        } else {
            (2int * (self.n as int))
        }),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 32 is in flight to a cell of `s` that the load at line 40 can touch from another thread")]
        assert (false);
    }
    pub proof fn race_0_3(&self, l: Launch, t1: nat, t2: nat, q_t: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_0_at(l, t1), self.wr_3_at(l, t2, q_t), (t1 as int) == (t2 as int), 0int <= (if (((q_t as int) + 1int) < (self.n as int)) {
            ((2int * (q_t as int)) + 2int)
        } else {
            (2int * (self.n as int))
        }) && ((2int * (q_t as int)) + 2int) <= (if (0int < (self.n as int)) {
            0int
        } else {
            (2int * (self.n as int))
        }),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 32 and the copy at line 43 can be in flight on the same cell of `s` from two threads at the same time")]
        assert (false);
    }
    pub proof fn race_3_2(&self, l: Launch, t1: nat, t2: nat, p_t: int, q_t: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_3_at(l, t1, p_t), self.rd_2_at(l, t2, q_t), (t1 as int) == (((t2 as int) + 1int) % 64int), ((2int * (p_t as int)) + 2int) <= ((2int * (q_t as int)) + 1int) && ((2int * (q_t as int)) + 1int) <= (if (((p_t as int) + 1int) < (self.n as int)) {
            ((2int * (p_t as int)) + 2int)
        } else {
            (2int * (self.n as int))
        }),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 43 is in flight to a cell of `s` that the load at line 40 can touch from another thread")]
        assert (false);
    }
    pub proof fn race_3_3(&self, l: Launch, t1: nat, t2: nat, p_t: int, q_t: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_3_at(l, t1, p_t), self.wr_3_at(l, t2, q_t), (t1 as int) == (t2 as int), ((2int * (p_t as int)) + 2int) <= (if (((q_t as int) + 1int) < (self.n as int)) {
            ((2int * (q_t as int)) + 2int)
        } else {
            (2int * (self.n as int))
        }) && ((2int * (q_t as int)) + 2int) <= (if (((p_t as int) + 1int) < (self.n as int)) {
            ((2int * (p_t as int)) + 2int)
        } else {
            (2int * (self.n as int))
        }),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 43 and the copy at line 43 can be in flight on the same cell of `s` from two threads at the same time")]
        assert (false);
    }
    pub proof fn race_5_5(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_5_at(l, t1), self.wr_5_at(l, t2), (t1 as int) == (t2 as int), ((2int * (self.n as int)) + 1int) == ((2int * (self.n as int)) + 1int), (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 48 and the store at line 48 can touch the same cell of `out` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_5_5(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_5_at(l1, t1), self.wr_5_at(l2, t2), (t1 as int) == (t2 as int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 48 and the store at line 48 can touch the same cell of `out` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    #[doc = r" The event at position `k` of the block schedule."]
    pub open spec fn bsched_at(&self, l: Launch, k: int) -> BlockEv {
        if k < ((3int * (self.n as int)) + 1int) {
            if k == (self.n as int) * 3int {
                BlockEv::Guard(false)
            } else if k % 3int == 0int {
                BlockEv::Guard(true)
            } else {
                let t: int = 0int + k / 3int;
                if (k % 3int - 1int) < 1int {
                    BlockEv::Sync
                } else if (k % 3int - 1int) < 2int {
                    BlockEv::Sync
                } else {
                    BlockEv::Sync
                }
            }
        } else if k < ((3int * (self.n as int)) + 2int) {
            BlockEv::Sync
        } else {
            BlockEv::Sync
        }
    }

    #[doc = " No thread stores to `x`: the kernel has no store to it."]
    pub proof fn quiet__x(&self)
        ensures forall | l: Launch, cp: nat, bp: nat, wp: nat, t: nat, i: int | #![trigger self.wr(l, cp, bp, wp, t, self.x.id(), i)]
    !self.pre(l) || !self.wr(l, cp, bp, wp, t, self.x.id(), i), {}
    #[doc = " What the copy to `s` before the loop carries, as a function of the thread that issues it: its cell of the first tile."]
    pub open spec fn val_0(&self, l: Launch, tid: nat) -> u32 {
        l.run.grid().stable(self.x.id(), (tid as int))
    }
    #[doc = " What the copy to `s` in the loop carries, as a function of the thread and of the iteration that issue it: its cell of the tile after this one, or zero."]
    pub open spec fn val_3(&self, l: Launch, tid: nat, t: int) -> u32 {
        ((if ((t + 1int) < (self.n as int)) { (l.run.grid().stable(self.x.id(), (((tid as int) + (64int * t)) + 64int)) as int) } else { 0int })) as u32
    }
    #[doc = " What the store to `out` after the loop stores, as a function of the storing thread."]
    pub open spec fn val_5(&self, l: Launch, tid: nat) -> u32 {
        (((partial(| i: int | (l.run.grid().stable(self.x.id(), (i) as int)), (((tid as int) as nat) + 1) % 64, ((self.n as int) as u32) as nat)) as int)) as u32
    }
    #[doc = r" What the stores of thread `tid` in block phase `bp` promise for cell (buf, i). A copy"]
    #[doc = r" is the store of the block phase in which its wait completes it: of the phases before,"]
    #[doc = r" in which it is in flight, nothing is promised."]
    pub open spec fn mine(&self, l: Launch, tid: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        (self.wr_0_at(l, tid) && bp == (if (0int < (self.n as int)) { 0int } else { (2int * (self.n as int)) }) && buf == self.s.id() && i == (tid as int) ==> v == self.val_0(l, tid))
        && (forall | t: int | #![trigger self.wr_3_at(l, tid, t)]
            self.wr_3_at(l, tid, t) && bp == (if ((t + 1int) < (self.n as int)) { ((2int * t) + 2int) } else { (2int * (self.n as int)) }) && buf == self.s.id() && i == (tid as int) ==> v == self.val_3(l, tid, t))
        && (self.wr_5(l, 0, bp, 0, tid, buf, i) ==> v == self.val_5(l, tid))
    }
    pub proof fn alone_0(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_0(l, 0, bp, 0, tid, self.s.id(), i),
        ensures sole_writer(*self, l, 0, bp, tid, self.s.id(), i), {
        assert (self.wr(l, 0, bp, 0, tid, self.s.id(), i));
        assert forall | t2: nat, q2: nat | t2 < l.bdim && t2 != tid implies !#[trigger] self.wr(l, 0, bp, q2, t2, self.s.id(), i) by {
            if self.wr(l, 0, bp, q2, t2, self.s.id(), i) {
                self.race_free(l, tid, 0, bp, q2, t2, 0, bp, q2, self.s.id(), i);
            }
        }
    }
    #[doc = r" When the block phase of its wait is over, the cell holds what the copy carried."]
    pub proof fn held_0(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_0(l, 0, bp, 0, tid, self.s.id(), i), self.wr_0_at(l, tid) && bp == (if (0int < (self.n as int)) { 0int } else { (2int * (self.n as int)) }) && i == (tid as int), step(*self, l, 0, bp, self.s.id(), i),
        ensures l.run.at(self.s.id(), i, 0, (bp + 1) as nat) == self.val_0(l, tid), {
        self.alone_0(l, tid, bp, i);
        assert (self.wr(l, 0, bp, 0, tid, self.s.id(), i));
        assert (self.mine(l, tid, bp, self.s.id(), i, l.run.at(self.s.id(), i, 0, (bp + 1) as nat)));
    }
    pub proof fn alone_3(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_3(l, 0, bp, 0, tid, self.s.id(), i),
        ensures sole_writer(*self, l, 0, bp, tid, self.s.id(), i), {
        assert (self.wr(l, 0, bp, 0, tid, self.s.id(), i));
        assert forall | t2: nat, q2: nat | t2 < l.bdim && t2 != tid implies !#[trigger] self.wr(l, 0, bp, q2, t2, self.s.id(), i) by {
            if self.wr(l, 0, bp, q2, t2, self.s.id(), i) {
                self.race_free(l, tid, 0, bp, q2, t2, 0, bp, q2, self.s.id(), i);
            }
        }
    }
    #[doc = r" When the block phase of its wait is over, the cell holds what the copy carried."]
    pub proof fn held_3(&self, l: Launch, tid: nat, bp: nat, i: int, t: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_3(l, 0, bp, 0, tid, self.s.id(), i), self.wr_3_at(l, tid, t) && bp == (if ((t + 1int) < (self.n as int)) { ((2int * t) + 2int) } else { (2int * (self.n as int)) }) && i == (tid as int), step(*self, l, 0, bp, self.s.id(), i),
        ensures l.run.at(self.s.id(), i, 0, (bp + 1) as nat) == self.val_3(l, tid, t), {
        self.alone_3(l, tid, bp, i);
        assert (self.wr(l, 0, bp, 0, tid, self.s.id(), i));
        assert (self.mine(l, tid, bp, self.s.id(), i, l.run.at(self.s.id(), i, 0, (bp + 1) as nat)));
    }
    pub proof fn alone_5(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_5(l, 0, bp, 0, tid, self.out.id(), i),
        ensures sole_writer(*self, l, 0, bp, tid, self.out.id(), i), {
        assert (self.wr(l, 0, bp, 0, tid, self.out.id(), i));
        assert forall | t2: nat, q2: nat | t2 < l.bdim && t2 != tid implies !#[trigger] self.wr(l, 0, bp, q2, t2, self.out.id(), i) by {
            if self.wr(l, 0, bp, q2, t2, self.out.id(), i) {
                self.race_free(l, tid, 0, bp, 0, t2, 0, bp, q2, self.out.id(), i);
            }
        }
    }
    #[doc = " A name for the cell of `out` that thread `t__` of block `b__` stores to: `assert` it to ask the postcondition of `launch` about that cell."]
    pub open spec fn out_cell(b__: nat, t__: nat) -> bool {
        true
    }
    #[doc(hidden)]
    pub open spec fn out_other__(b__: nat, t__: nat) -> bool {
        true
    }
    #[doc = r" The cell on the device after the launch, for thread `t__` of block `l__`."]
    pub proof fn out_holds(&self, l__: Launch, mem0__: Device, after__: Device, t__: nat)
        requires l__.wf(), self.pre(l__), t__ < l__.bdim, block_ran(*self, l__, mem0__, after__), mem0__.allocated().contains(self.x.id()), mem0__.allocated().contains(self.out.id()), after__.allocated().contains(self.x.id()), after__.allocated().contains(self.out.id()),
        ensures after__.mem(self.out.id(), (t__ as int)) == (((partial(| i: int | (mem0__.mem(self.x.id(), (i) as int)), (((t__ as int) as nat) + 1) % 64, ((self.n as int) as u32) as nat)) as int)) as u32, {
        assert (self.wr_5(l__, 0, ((((2int * (self.n as int)) + 1int)) as nat), 0, t__, self.out.id(), (t__ as int)));
        assert (self.wr(l__, 0, ((((2int * (self.n as int)) + 1int)) as nat), 0, t__, self.out.id(), (t__ as int)));
        self.alone_5(l__, t__, ((((2int * (self.n as int)) + 1int)) as nat), (t__ as int));
        assert (step(*self, l__, 0, ((((2int * (self.n as int)) + 1int)) as nat), self.out.id(), (t__ as int)));
        lemma_owner_alone(*self, l__, 0, ((((2int * (self.n as int)) + 1int)) as nat), 0, t__, self.out.id(), (t__ as int));
        assert ((| i: int | (l__.run.grid().stable(self.x.id(), (i) as int))) =~= (| i: int | (mem0__.mem(self.x.id(), (i) as int))));
    }
    #[doc = r" A copy in flight, but for the value it carries: the cell it reads and its group."]
    pub open spec fn flight_is__(f: Flight, src: nat, at: int, group: Option < nat >) -> bool {
        f.src == src && f.at == at && f.group == group
    }
    #[doc = " `tiles<<<grid_dim, block_dim>>>(..)`: launch the kernel on a grid of `grid_dim` blocks of `block_dim` threads. Its postcondition says, for every store of the kernel to a buffer argument, what the device holds in the cell that thread `t__` of block `b__` stores to, in terms of the device before the launch (`assert(K::BUF_cell(b, t))` asks it about one cell), and that every other cell of the buffer arguments holds what it held."]
    #[allow(unused_variables)]
    pub fn launch(dev: &mut Device, grid_dim: u32, block_dim: u32, n: u32, x: &'a Buf, out: &'a Buf)
        requires #![verifier::custom_err("launch of `tiles`: the grid needs at least one block")]
    0 < grid_dim, #![verifier::custom_err("launch of `tiles`: a block has between 1 and 1024 threads")]
    0 < block_dim <= 1024, #![verifier::custom_err("launch of `tiles`: the buffer `x` does not belong to this device")]
    old(dev).allocated().contains(x.id()), #![verifier::custom_err("launch of `tiles`: the buffer `out` does not belong to this device")]
    old(dev).allocated().contains(out.id()), #![verifier::custom_err("launch of `tiles`: `x` must be a global buffer (`Device::alloc`), not a shared array")]
    !x.shared(), #![verifier::custom_err("launch of `tiles`: `out` must be a global buffer (`Device::alloc`), not a shared array")]
    !out.shared(), #![verifier::custom_err("launch of `tiles`: `x` and `out` must be distinct buffers")]
    x.id() != out.id(), #![verifier::custom_err("launch of `tiles`: the kernel requires `grid_dim() == 1`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_0(l__, n, x, out)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_0(l__, n, x, out), #![verifier::custom_err("launch of `tiles`: the kernel requires `block_dim() == 64`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_1(l__, n, x, out)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_1(l__, n, x, out), #![verifier::custom_err("launch of `tiles`: the kernel requires `1 <= n`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_2(l__, n, x, out)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_2(l__, n, x, out), #![verifier::custom_err("launch of `tiles`: the kernel requires `n <= 1000`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_3(l__, n, x, out)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_3(l__, n, x, out), #![verifier::custom_err("launch of `tiles`: the kernel requires `n * 64 <= x.len()`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_4(l__, n, x, out)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_4(l__, n, x, out), #![verifier::custom_err("launch of `tiles`: the kernel requires `64 <= out.len()`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_5(l__, n, x, out)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_5(l__, n, x, out),
        ensures forall | id: nat | #![trigger final(dev).allocated().contains(id)]
    !old(dev).allocated().contains(id) || final(dev).allocated().contains(id), forall | b__: nat, t__: nat | #![trigger Self::out_cell(b__, t__)]
    Self::out_cell(b__, t__) && b__ < grid_dim && t__ < block_dim ==> final(dev).mem(out.id(), (t__ as int)) == (((partial(| i: int | ((*old(dev)).mem(x.id(), (i) as int)), (((t__ as int) as nat) + 1) % 64, ((n as int) as u32) as nat)) as int)) as u32, forall | i__: int | #![trigger final(dev).mem(out.id(), i__)]
    (forall | b__: nat, t__: nat | #![trigger Self::out_other__(b__, t__)]
        Self::out_other__(b__, t__) && b__ < grid_dim && t__ < block_dim ==> (t__ as int) != i__) ==> final(dev).mem(out.id(), i__) == old(dev).mem(out.id(), i__), forall | i__: int | #![trigger final(dev).mem(x.id(), i__)]
    final(dev).mem(x.id(), i__) == old(dev).mem(x.id(), i__), {
        let ghost mem0__ = *dev;
        let s = dev.alloc_shared(64);
        let k__ = tiles {
            n, x, out, s: &s,
        };
        let ghost before__ = *dev;
        let run__ = launch_grid_v(dev, &k__, grid_dim, block_dim);
        proof {
            {
                assert forall | b__: nat, t__: nat | #[trigger]
                Self::out_cell(b__, t__) && b__ < grid_dim && t__ < block_dim implies dev.mem(out.id(), (t__ as int)) == (((partial(| i: int | (mem0__.mem(x.id(), (i) as int)), (((t__ as int) as nat) + 1) % 64, ((n as int) as u32) as nat)) as int)) as u32 by {
                    let l__ = block_of(run__@, grid_dim as nat, b__, block_dim as nat);
                    assert (block_ran(k__, l__, mem0__, *dev));
                    k__.out_holds(l__, mem0__, *dev, t__);
                }
            }
            {
                assert forall | i__: int | (forall | b__: nat, t__: nat | #![trigger Self::out_other__(b__, t__)]
                    Self::out_other__(b__, t__) && b__ < grid_dim && t__ < block_dim ==> (t__ as int) != i__) implies #[trigger]
                dev.mem(out.id(), i__) == mem0__.mem(out.id(), i__) by {
                    assert forall | b__: nat | b__ < grid_dim implies never_writes(k__, #[trigger]
                        block_of(run__@, grid_dim as nat, b__, block_dim as nat), out.id(), i__) by {
                        assert forall | c__: nat, p__: nat, q__: nat, t__: nat | t__ < block_dim implies !#[trigger]
                        k__.wr(block_of(run__@, grid_dim as nat, b__, block_dim as nat), c__, p__, q__, t__, out.id(), i__) by {
                            assert (Self::out_other__(b__, t__));
                        }
                    }
                }
            }
            {
                assert forall | i__: int | #[trigger]
                dev.mem(x.id(), i__) == mem0__.mem(x.id(), i__) by {
                    assert forall | b__: nat | b__ < grid_dim implies never_writes(k__, #[trigger]
                        block_of(run__@, grid_dim as nat, b__, block_dim as nat), x.id(), i__) by {}
                }
            }
        }
    }
}
impl < 'a > Protocol for tiles < 'a > {
    open spec fn pre(&self, l: Launch) -> bool {
        Self::contract(l, self.n, self.x, self.out) && self.x.id() != self.out.id() && self.x.id() != self.s.id() && self.out.id() != self.s.id() && self.s.len() == 64 && self.s.shared() && !self.x.shared() && !self.out.shared()
    }
    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.wr_0(l, cp, bp, wp, tid, buf, i) || self.wr_3(l, cp, bp, wp, tid, buf, i) || self.wr_5(l, cp, bp, wp, tid, buf, i)
    }
    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.rd_1(l, cp, bp, wp, tid, buf, i) || self.rd_2(l, cp, bp, wp, tid, buf, i) || self.rd_4(l, cp, bp, wp, tid, buf, i)
    }
    open spec fn bsched(&self, l: Launch) -> Seq < BlockEv > {
        Seq::new((((3int * (self.n as int)) + 2int)) as nat, | k: int | self.bsched_at(l, k))
    }
    #[doc = r" The promise of every block phase: a cell holds what the stores of every thread"]
    #[doc = r" that may store to it promise (`mine`)."]
    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        forall | t__: nat, q__: nat | #![trigger self.wr(l, cp, bp, q__, t__, buf, i)]
        t__ < l.bdim && self.wr(l, cp, bp, q__, t__, buf, i) ==> self.mine(l, t__, bp, buf, i, v)
    }
    #[doc = r" The number of block barriers every thread executes."]
    open spec fn last_phase(&self, l: Launch) -> Option < nat > {
        Some((((2int * (self.n as int)) + 1int)) as nat)
    }
    #[doc = r" The kernel issues asynchronous copies."]
    open spec fn async_copies(&self) -> bool {
        true
    }
    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_0(l, cp1, bp1, wp1, t1, buf, i) && self.wr_0(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_0_0(l, t1, t2);
        }
        if self.wr_0(l, cp1, bp1, wp1, t1, buf, i) && self.rd_2(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | q_t: int | #! [trigger self.rd_2_at(l, t2, q_t)] self.wr_0_at(l, t1) && self.rd_2_at(l, t2, q_t) && (t1 as int) == (((t2 as int) + 1int) % 64int) && 0int <= ((2int * (q_t as int)) + 1int) && ((2int * (q_t as int)) + 1int) <= (if (0int < (self.n as int)) {
                    0int
                } else {
                    (2int * (self.n as int))
                }) implies false by {
                self.race_0_2(l, t1, t2, q_t);
            }
        }
        if self.wr_0(l, cp1, bp1, wp1, t1, buf, i) && self.wr_3(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | q_t: int | #! [trigger self.wr_3_at(l, t2, q_t)] self.wr_0_at(l, t1) && self.wr_3_at(l, t2, q_t) && (t1 as int) == (t2 as int) && 0int <= (if (((q_t as int) + 1int) < (self.n as int)) {
                    ((2int * (q_t as int)) + 2int)
                } else {
                    (2int * (self.n as int))
                }) && ((2int * (q_t as int)) + 2int) <= (if (0int < (self.n as int)) {
                    0int
                } else {
                    (2int * (self.n as int))
                }) implies false by {
                self.race_0_3(l, t1, t2, q_t);
            }
        }
        if self.wr_3(l, cp1, bp1, wp1, t1, buf, i) && self.wr_0(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_t: int | #! [trigger self.wr_3_at(l, t1, p_t)] self.wr_3_at(l, t1, p_t) && self.wr_0_at(l, t2) && (t1 as int) == (t2 as int) && ((2int * (p_t as int)) + 2int) <= (if (0int < (self.n as int)) {
                    0int
                } else {
                    (2int * (self.n as int))
                }) && 0int <= (if (((p_t as int) + 1int) < (self.n as int)) {
                    ((2int * (p_t as int)) + 2int)
                } else {
                    (2int * (self.n as int))
                }) implies false by {
                self.race_0_3(l, t2, t1, p_t);
            }
        }
        if self.wr_3(l, cp1, bp1, wp1, t1, buf, i) && self.rd_2(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_t: int, q_t: int | #! [trigger self.wr_3_at(l, t1, p_t), self.rd_2_at(l, t2, q_t)] self.wr_3_at(l, t1, p_t) && self.rd_2_at(l, t2, q_t) && (t1 as int) == (((t2 as int) + 1int) % 64int) && ((2int * (p_t as int)) + 2int) <= ((2int * (q_t as int)) + 1int) && ((2int * (q_t as int)) + 1int) <= (if (((p_t as int) + 1int) < (self.n as int)) {
                    ((2int * (p_t as int)) + 2int)
                } else {
                    (2int * (self.n as int))
                }) implies false by {
                self.race_3_2(l, t1, t2, p_t, q_t);
            }
        }
        if self.wr_3(l, cp1, bp1, wp1, t1, buf, i) && self.wr_3(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_t: int, q_t: int | #! [trigger self.wr_3_at(l, t1, p_t), self.wr_3_at(l, t2, q_t)] self.wr_3_at(l, t1, p_t) && self.wr_3_at(l, t2, q_t) && (t1 as int) == (t2 as int) && ((2int * (p_t as int)) + 2int) <= (if (((q_t as int) + 1int) < (self.n as int)) {
                    ((2int * (q_t as int)) + 2int)
                } else {
                    (2int * (self.n as int))
                }) && ((2int * (q_t as int)) + 2int) <= (if (((p_t as int) + 1int) < (self.n as int)) {
                    ((2int * (p_t as int)) + 2int)
                } else {
                    (2int * (self.n as int))
                }) implies false by {
                self.race_3_3(l, t1, t2, p_t, q_t);
            }
        }
        if self.wr_5(l, cp1, bp1, wp1, t1, buf, i) && self.wr_5(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_5_5(l, t1, t2);
        }
    }
}
impl < 'a > GridProtocol for tiles < 'a > {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_5(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_5(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_5_5(l1, t1, l2, t2);
        }
    }
}
impl < 'a > Kernel for tiles < 'a > {
    #[verifier::loop_isolation(false)]
    #[allow(unused_variables, unused_mut, unused_parens, unused_braces, unused_assignments, non_snake_case)]
    fn body(&self, th__: &mut Thread < Self >) {
        let n = self.n;
        let x = self.x;
        let out = self.out;
        let s = self.s;
        let mut acc: u32 = 0;
        {
            let dst__0 = th__.thread_idx();
            let src__0 = th__.thread_idx();
            let c__0 = s.cp_async(dst__0, x, src__0, th__);
            proof {
                self.quiet__x();
                assert (th__@.grid_quiescent(self.x.id(), src__0 as int));
                {
                    assert forall | d__: (nat, int) | #[trigger]
                    th__.flights().contains_key(d__) <==> ((true && d__ == (self.s.id(), (th__@.tid as int)))) by {}
                }
                assert (Self::flight_is__(th__.flights()[(self.s.id(), (th__@.tid as int))], self.x.id(), (th__@.tid as int), None::< nat >));
                assert (th__.flights()[(self.s.id(), (th__@.tid as int))].value == self.val_0(th__@.launch, th__@.tid));
            }
        };
        {
            th__.cp_async_commit();
            proof {
                {
                    assert forall | d__: (nat, int) | #[trigger]
                    th__.flights().contains_key(d__) <==> ((true && d__ == (self.s.id(), (th__@.tid as int)))) by {}
                }
                assert (Self::flight_is__(th__.flights()[(self.s.id(), (th__@.tid as int))], self.x.id(), (th__@.tid as int), Some(0nat)));
                assert (th__.flights()[(self.s.id(), (th__@.tid as int))].value == self.val_0(th__@.launch, th__@.tid));
            }
        };
        {
            let t__lo = 0;
            let t__hi = n;
            let mut t = t__lo;
            while th__.uniform_block(t < t__hi)
                invariant t__lo <= t && t <= t__hi, th__@ == (State {
                    bphase: ((2int * (t as int))) as nat, bpc: ((3int * (t as int))) as nat, wphase: (0int) as nat, wpc: (0int) as nat, ..old(th__)@
                }), th__.stores() == Map::< (nat, int), u32 >::empty(),
                forall | d__: (nat, int) | #![trigger th__.flights().contains_key(d__)]
                    th__.flights().contains_key(d__) <==> d__ == (self.s.id(), (th__@.tid as int)),
                th__.flights()[(self.s.id(), (th__@.tid as int))].group == Some(0nat),
                // the copy in flight at the head of an iteration: the one issued before the
                // loop, or the one of the iteration before; with what it carries
                ((t as int) == 0int) ==> th__.flights()[(self.s.id(), (th__@.tid as int))].value == self.val_0(th__@.launch, th__@.tid),
                (0int < (t as int)) ==> th__.flights()[(self.s.id(), (th__@.tid as int))].value == self.val_3(th__@.launch, th__@.tid, (t as int) - 1int),
                acc == (partial(| i: int | (th__@.launch.run.grid().stable(self.x.id(), (i) as int)), (((th__@.tid as int) as nat) + 1) % 64, ((t as int) as u32) as nat)),
                decreases t__hi - t, {
                {
                    {
                        th__.cp_async_wait(0);
                        proof {
                            assert (th__.flights() =~= Map::< (nat, int), Flight >::empty());
                            // each copy that the wait ends is now a store of the thread, of the value it carried
                            assert forall | d__: (nat, int) | #[trigger] th__.stores().contains_key(d__) <==> d__ == (self.s.id(), (th__@.tid as int)) by {}
                        }
                    };
                    {
                        proof {
                            let l__ = th__@.launch;
                            let t__ = th__@.tid;
                            assert forall | buf__: nat, i__: int, q__: nat | #[trigger]
                            self.wr(l__, 0, (((2int * (t as int))) as nat), q__, t__, buf__, i__) implies self.next(l__, 0, (((2int * (t as int))) as nat), buf__, i__, th__.leaves(buf__, i__),) by {
                                assert forall | t2__: nat, q2__: nat | t2__ < l__.bdim && #[trigger]
                                self.wr(l__, 0, (((2int * (t as int))) as nat), q2__, t2__, buf__, i__) implies self.mine(l__, t2__, (((2int * (t as int))) as nat), buf__, i__, th__.leaves(buf__, i__),) by {
                                    if t2__ != t__ {
                                        self.race_free(l__, t__, 0, (((2int * (t as int))) as nat), q2__, t2__, 0, (((2int * (t as int))) as nat), q2__, buf__, i__);
                                    }
                                }
                            }
                        }
                        th__.sync_threads()
                    };
                    acc = acc.wrapping_add(({
                                let idx__1 = (th__.thread_idx() + 1) % 64;
                                proof {
                                    assert (self.rd_2_at(th__@.launch, th__@.tid, t as int));
                                }
                                let ld__1 = s.read(idx__1, th__);
                                th__.left_phase(Ghost(((2int * (t as int))) as nat), Ghost(self.s.id()), Ghost(idx__1 as int));
                                proof {
                                    // the thread whose copy staged the cell, and the copy: the one
                                    // issued before the loop in the first iteration, the one of the
                                    // iteration before in every other
                                    let l__ = th__@.launch;
                                    let i__: int = idx__1 as int;
                                    let w__: nat = i__ as nat;
                                    if (t as int) == 0int {
                                        assert (self.wr_0(l__, 0, 0, 0, w__, self.s.id(), i__));
                                        self.held_0(l__, w__, 0, i__);
                                    } else {
                                        assert (self.wr_3_at(l__, w__, (t as int) - 1int));
                                        assert (self.wr_3(l__, 0, ((2int * (t as int))) as nat, 0, w__, self.s.id(), i__));
                                        self.held_3(l__, w__, ((2int * (t as int))) as nat, i__, (t as int) - 1int);
                                    }
                                    assert (ld__1 == l__.run.grid().stable(self.x.id(), (64int * (t as int)) + i__));
                                }
                                ld__1
                            }));
                    {
                        proof {
                            let l__ = th__@.launch;
                            let t__ = th__@.tid;
                            assert forall | buf__: nat, i__: int, q__: nat | #[trigger]
                            self.wr(l__, 0, ((((2int * (t as int)) + 1int)) as nat), q__, t__, buf__, i__) implies self.next(l__, 0, ((((2int * (t as int)) + 1int)) as nat), buf__, i__, th__.leaves(buf__, i__),) by {
                                assert forall | t2__: nat, q2__: nat | t2__ < l__.bdim && #[trigger]
                                self.wr(l__, 0, ((((2int * (t as int)) + 1int)) as nat), q2__, t2__, buf__, i__) implies self.mine(l__, t2__, ((((2int * (t as int)) + 1int)) as nat), buf__, i__, th__.leaves(buf__, i__),) by {
                                    if t2__ != t__ {
                                        self.race_free(l__, t__, 0, ((((2int * (t as int)) + 1int)) as nat), q2__, t2__, 0, ((((2int * (t as int)) + 1int)) as nat), q2__, buf__, i__);
                                    }
                                }
                            }
                        }
                        th__.sync_threads()
                    };
                    let more = t + 1 < n;
                    {
                        let dst__2 = th__.thread_idx();
                        let src__2 = if more {
                            (t + 1) * 64 + th__.thread_idx()
                        } else {
                            0
                        };
                        let take__2 = more;
                        proof {
                            assert (self.wr_3_at(th__@.launch, th__@.tid, t as int));
                        }
                        proof {
                            assert (self.rd_4_at(th__@.launch, th__@.tid, t as int));
                        }
                        let c__2 = s.cp_async_zfill(dst__2, x, src__2, take__2, th__);
                        proof {
                            self.quiet__x();
                            assert (th__@.grid_quiescent(self.x.id(), src__2 as int));
                            {
                                assert forall | d__: (nat, int) | #[trigger]
                    th__.flights().contains_key(d__) <==> ((true && d__ == (self.s.id(), (th__@.tid as int)))) by {}
                            }
                            assert (Self::flight_is__(th__.flights()[(self.s.id(), (th__@.tid as int))], self.x.id(), (if (((t as int) + 1int) < (self.n as int)) { (((th__@.tid as int) + (64int * (t as int))) + 64int) } else { 0int }), None::< nat >));
                            assert (th__.flights()[(self.s.id(), (th__@.tid as int))].value == self.val_3(th__@.launch, th__@.tid, t as int));
                        }
                    };
                    {
                        th__.cp_async_commit();
                        proof {
                            {
                                assert forall | d__: (nat, int) | #[trigger]
                    th__.flights().contains_key(d__) <==> ((true && d__ == (self.s.id(), (th__@.tid as int)))) by {}
                            }
                            assert (Self::flight_is__(th__.flights()[(self.s.id(), (th__@.tid as int))], self.x.id(), (if (((t as int) + 1int) < (self.n as int)) { (((th__@.tid as int) + (64int * (t as int))) + 64int) } else { 0int }), Some(0nat)));
                            assert (th__.flights()[(self.s.id(), (th__@.tid as int))].value == self.val_3(th__@.launch, th__@.tid, t as int));
                        }
                    };
                }
                t = t + 1;
            };
        }
        {
            th__.cp_async_wait(0);
            proof {
                assert (th__.flights() =~= Map::< (nat, int), Flight >::empty());
                            // each copy that the wait ends is now a store of the thread, of the value it carried
                            assert forall | d__: (nat, int) | #[trigger] th__.stores().contains_key(d__) <==> d__ == (self.s.id(), (th__@.tid as int)) by {}
            }
        };
        {
            proof {
                            let l__ = th__@.launch;
                            let t__ = th__@.tid;
                            assert forall | buf__: nat, i__: int, q__: nat | #[trigger]
                            self.wr(l__, 0, (((2int * (self.n as int))) as nat), q__, t__, buf__, i__) implies self.next(l__, 0, (((2int * (self.n as int))) as nat), buf__, i__, th__.leaves(buf__, i__),) by {
                                assert forall | t2__: nat, q2__: nat | t2__ < l__.bdim && #[trigger]
                                self.wr(l__, 0, (((2int * (self.n as int))) as nat), q2__, t2__, buf__, i__) implies self.mine(l__, t2__, (((2int * (self.n as int))) as nat), buf__, i__, th__.leaves(buf__, i__),) by {
                                    if t2__ != t__ {
                                        self.race_free(l__, t__, 0, (((2int * (self.n as int))) as nat), q2__, t2__, 0, (((2int * (self.n as int))) as nat), q2__, buf__, i__);
                                    }
                                }
                            }
                        }
            th__.sync_threads()
        };
        {
            let val__3 = acc;
            let idx__3 = th__.thread_idx();
            out.write(idx__3, val__3, th__);
        };
        proof {
                            let l__ = th__@.launch;
                            let t__ = th__@.tid;
                            assert forall | buf__: nat, i__: int, q__: nat | #[trigger]
                            self.wr(l__, 0, ((((2int * (self.n as int)) + 1int)) as nat), q__, t__, buf__, i__) implies self.next(l__, 0, ((((2int * (self.n as int)) + 1int)) as nat), buf__, i__, th__.leaves(buf__, i__),) by {
                                assert forall | t2__: nat, q2__: nat | t2__ < l__.bdim && #[trigger]
                                self.wr(l__, 0, ((((2int * (self.n as int)) + 1int)) as nat), q2__, t2__, buf__, i__) implies self.mine(l__, t2__, ((((2int * (self.n as int)) + 1int)) as nat), buf__, i__, th__.leaves(buf__, i__),) by {
                                    if t2__ != t__ {
                                        self.race_free(l__, t__, 0, ((((2int * (self.n as int)) + 1int)) as nat), q__, t2__, 0, ((((2int * (self.n as int)) + 1int)) as nat), q2__, buf__, i__);
                                    }
                                }
                            }
                        }
        proof {
            assert ((forall | d__: (nat, int) | #![trigger th__.flights().contains_key(d__)]
                    !th__.flights().contains_key(d__)) ==> th__.flights() =~= Map::< (nat, int), Flight >::empty());
        }
    }
}
pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(128);
    let out = dev.alloc(64);
    dev.upload(&x, 4, 10);
    dev.upload(&x, 68, 20);
    tiles::launch(&mut dev, 1, 64, 2, &x, &out);
    assert (tiles::out_cell(0, 3));
    proof {
        reveal_with_fuel(partial, 3);
    }
    let a = dev.download(&out, 3);
    assert (a == 30);
}

} // verus!
