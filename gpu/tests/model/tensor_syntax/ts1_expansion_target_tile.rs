// TS1  a target for the kernel syntax, written by hand (gpu/rfcs/0012): one tensor-core
// multiply-accumulate of a warp, with its value. It is checked against the model as it is:
// the multiply-accumulate and its value rule are in the model already (RFC 0008).
//
//   kernel fn tile(q: &Buf, kt: &Buf, c: &Buf<f32>, s: &Buf<f32>)
//       requires
//           grid_dim() == 1,
//           block_dim() == 32,
//           q.len() == 128,   // 16 rows of 16 elements of 16 bits, two to a cell
//           kt.len() == 64,   // 8 rows of 16 elements
//           c.len() == 128,   // 16 rows of 8 floats
//           s.len() == 128,
//   {
//       let g = thread_idx() / 4;
//       let t = thread_idx() % 4;
//       let a = [q[g * 8 + t], q[(g + 8) * 8 + t], q[g * 8 + t + 4], q[(g + 8) * 8 + t + 4]];
//       let b = [kt[g * 8 + t], kt[g * 8 + t + 4]];
//       let acc = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
//       let d = mma_bf16(acc, a, b);
//       s[g * 8 + 2 * t] = d[0];
//       s[g * 8 + 2 * t + 1] = d[1];
//       s[(g + 8) * 8 + 2 * t] = d[2];
//       s[(g + 8) * 8 + 2 * t + 1] = d[3];
//   }
//
// Every lane loads its registers of A (a 16 x 16 tile of `q`), of B (16 x 8, the rows of `kt`
// as columns) and of C, in the layout PTX gives the fragments, and stores its four elements of
// the result. What a lane receives depends on what the other 31 lanes supply. The host learns
// (the last lines of this file):
//
//   s[9 * 8 + 3] as a float == mma_bf16_elem(9, 3, row 9 of q, row 3 of kt, c[9 * 8 + 3])
//
// for the buffers as they were before the launch, each row as its sixteen 16-bit elements.
//
// The declarations of the accesses, the race proofs, the contract and the frame of `launch`
// are what the generator prints today for the same kernel with one load to a `let` and a
// shuffle where the multiply-accumulate is. By hand, and what the generator is to write:
//   wsched_at        the event is `WarpEv::Mma`;
//   quiet__q, quiet__kt   today's text for `c`, for the two other buffers no thread stores to;
//   mma_0_word       what thread `tid` supplies in each of its ten registers: the value the
//                    inference has for the register, as a function of the thread, with the
//                    buffers nobody stores to as functions of the cell;
//   mma_0_a, _b, _c, _d   the element of a matrix, read from the lane and the register that
//                    hold it (the arithmetic of the model's `mma_a`, `mma_b`, `mma_c`), and
//                    the device's function of a row of A, a column of B and an element of C;
//   mma_0_kept       the proof that the model's `mma_d` is `mma_0_d` once every lane kept
//                    `mma_inv`;
//   mma_inv          (in `Protocol`) every lane supplies `mma_0_word` of its thread index;
//   val_10 .. val_13, alone_.., mine, s_cell, s_holds, next
//                    today's text for a kernel with one store, for four stores of one thread
//                    to four cells of one buffer; the values are the bits of `mma_0_d` at the
//                    row and the column of the lane's elements;
//   launch           the postcondition for the four cells, as floats, and for every other
//                    cell of `s`;
//   the body         the registers are arrays; every load comes with today's proof that its
//                    cell is the launch's; before the instruction the lane shows that its
//                    ten words are what `mma_inv` says, after it it calls `mma_0_kept`;
//   the host         at the end.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

#[allow(non_camel_case_types)]
pub struct tile < 'a > {
    pub q: &'a Buf, pub kt: &'a Buf, pub c: &'a Buf, pub s: &'a Buf,
}
impl < 'a > tile < 'a > {
    #[doc = r" The launch contract: what the kernel assumes of its arguments and of the launch."]
    pub open spec fn contract(launch: Launch, q: &Buf, kt: &Buf, c: &Buf, s: &Buf) -> bool {
        true && Self::contract_0(launch, q, kt, c, s) && Self::contract_1(launch, q, kt, c, s) && Self::contract_2(launch, q, kt, c, s) && Self::contract_3(launch, q, kt, c, s) && Self::contract_4(launch, q, kt, c, s) && Self::contract_5(launch, q, kt, c, s)
    }
    #[doc = " The clause `grid_dim() == 1` of the launch contract."]
    pub open spec fn contract_0(launch: Launch, q: &Buf, kt: &Buf, c: &Buf, s: &Buf) -> bool {
        (launch.gdim) == 1
    }
    #[doc = " The clause `block_dim() == 32` of the launch contract."]
    pub open spec fn contract_1(launch: Launch, q: &Buf, kt: &Buf, c: &Buf, s: &Buf) -> bool {
        (launch.bdim) == 32
    }
    #[doc = " The clause `q.len() == 128` of the launch contract."]
    pub open spec fn contract_2(launch: Launch, q: &Buf, kt: &Buf, c: &Buf, s: &Buf) -> bool {
        q.len() == 128
    }
    #[doc = " The clause `kt.len() == 64` of the launch contract."]
    pub open spec fn contract_3(launch: Launch, q: &Buf, kt: &Buf, c: &Buf, s: &Buf) -> bool {
        kt.len() == 64
    }
    #[doc = " The clause `c.len() == 128` of the launch contract."]
    pub open spec fn contract_4(launch: Launch, q: &Buf, kt: &Buf, c: &Buf, s: &Buf) -> bool {
        c.len() == 128
    }
    #[doc = " The clause `s.len() == 128` of the launch contract."]
    pub open spec fn contract_5(launch: Launch, q: &Buf, kt: &Buf, c: &Buf, s: &Buf) -> bool {
        s.len() == 128
    }
    #[doc = " Load from a cell of `q` at line 17 of the kernel"]
    pub open spec fn rd_0(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_0_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.q.id() && i == ((8int * ((tid as int) / 4int)) + ((tid as int) % 4int))
    }
    pub open spec fn rd_0_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Load from a cell of `q` at line 17 of the kernel"]
    pub open spec fn rd_1(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_1_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.q.id() && i == (((8int * ((tid as int) / 4int)) + ((tid as int) % 4int)) + 64int)
    }
    pub open spec fn rd_1_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Load from a cell of `q` at line 17 of the kernel"]
    pub open spec fn rd_2(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_2_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.q.id() && i == (((8int * ((tid as int) / 4int)) + ((tid as int) % 4int)) + 4int)
    }
    pub open spec fn rd_2_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Load from a cell of `q` at line 17 of the kernel"]
    pub open spec fn rd_3(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_3_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.q.id() && i == (((8int * ((tid as int) / 4int)) + ((tid as int) % 4int)) + 68int)
    }
    pub open spec fn rd_3_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Load from a cell of `kt` at line 18 of the kernel"]
    pub open spec fn rd_4(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_4_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.kt.id() && i == ((8int * ((tid as int) / 4int)) + ((tid as int) % 4int))
    }
    pub open spec fn rd_4_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Load from a cell of `kt` at line 18 of the kernel"]
    pub open spec fn rd_5(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_5_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.kt.id() && i == (((8int * ((tid as int) / 4int)) + ((tid as int) % 4int)) + 4int)
    }
    pub open spec fn rd_5_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Load from a cell of `c` at line 19 of the kernel"]
    pub open spec fn rd_6(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_6_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.c.id() && i == ((8int * ((tid as int) / 4int)) + (2int * ((tid as int) % 4int)))
    }
    pub open spec fn rd_6_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Load from a cell of `c` at line 19 of the kernel"]
    pub open spec fn rd_7(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_7_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.c.id() && i == (((8int * ((tid as int) / 4int)) + (2int * ((tid as int) % 4int))) + 1int)
    }
    pub open spec fn rd_7_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Load from a cell of `c` at line 19 of the kernel"]
    pub open spec fn rd_8(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_8_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.c.id() && i == (((8int * ((tid as int) / 4int)) + (2int * ((tid as int) % 4int))) + 64int)
    }
    pub open spec fn rd_8_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Load from a cell of `c` at line 19 of the kernel"]
    pub open spec fn rd_9(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_9_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.c.id() && i == (((8int * ((tid as int) / 4int)) + (2int * ((tid as int) % 4int))) + 65int)
    }
    pub open spec fn rd_9_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Store to a cell of `s` at line 21 of the kernel"]
    pub open spec fn wr_10(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_10_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.s.id() && i == ((8int * ((tid as int) / 4int)) + (2int * ((tid as int) % 4int)))
    }
    pub open spec fn wr_10_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Store to a cell of `s` at line 22 of the kernel"]
    pub open spec fn wr_11(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_11_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.s.id() && i == (((8int * ((tid as int) / 4int)) + (2int * ((tid as int) % 4int))) + 1int)
    }
    pub open spec fn wr_11_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Store to a cell of `s` at line 23 of the kernel"]
    pub open spec fn wr_12(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_12_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.s.id() && i == (((8int * ((tid as int) / 4int)) + (2int * ((tid as int) % 4int))) + 64int)
    }
    pub open spec fn wr_12_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Store to a cell of `s` at line 24 of the kernel"]
    pub open spec fn wr_13(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_13_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.s.id() && i == (((8int * ((tid as int) / 4int)) + (2int * ((tid as int) % 4int))) + 65int)
    }
    pub open spec fn wr_13_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    pub proof fn race_10_10(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_10_at(l, t1), self.wr_10_at(l, t2), ((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) == ((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 21 and the store at line 21 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_10_10(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_10_at(l1, t1), self.wr_10_at(l2, t2), ((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) == ((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 21 and the store at line 21 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_10_11(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_10_at(l, t1), self.wr_11_at(l, t2), ((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 1int), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 21 and the store at line 22 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_10_11(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_10_at(l1, t1), self.wr_11_at(l2, t2), ((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 1int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 21 and the store at line 22 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_10_12(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_10_at(l, t1), self.wr_12_at(l, t2), ((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 64int), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 21 and the store at line 23 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_10_12(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_10_at(l1, t1), self.wr_12_at(l2, t2), ((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 64int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 21 and the store at line 23 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_10_13(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_10_at(l, t1), self.wr_13_at(l, t2), ((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 65int), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 21 and the store at line 24 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_10_13(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_10_at(l1, t1), self.wr_13_at(l2, t2), ((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 65int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 21 and the store at line 24 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_11_11(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_11_at(l, t1), self.wr_11_at(l, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 1int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 1int), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 22 and the store at line 22 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_11_11(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_11_at(l1, t1), self.wr_11_at(l2, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 1int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 1int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 22 and the store at line 22 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_11_12(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_11_at(l, t1), self.wr_12_at(l, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 1int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 64int), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 22 and the store at line 23 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_11_12(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_11_at(l1, t1), self.wr_12_at(l2, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 1int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 64int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 22 and the store at line 23 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_11_13(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_11_at(l, t1), self.wr_13_at(l, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 1int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 65int), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 22 and the store at line 24 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_11_13(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_11_at(l1, t1), self.wr_13_at(l2, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 1int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 65int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 22 and the store at line 24 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_12_12(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_12_at(l, t1), self.wr_12_at(l, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 64int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 64int), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 23 and the store at line 23 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_12_12(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_12_at(l1, t1), self.wr_12_at(l2, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 64int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 64int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 23 and the store at line 23 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_12_13(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_12_at(l, t1), self.wr_13_at(l, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 64int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 65int), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 23 and the store at line 24 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_12_13(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_12_at(l1, t1), self.wr_13_at(l2, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 64int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 65int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 23 and the store at line 24 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_13_13(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_13_at(l, t1), self.wr_13_at(l, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 65int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 65int), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 24 and the store at line 24 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_13_13(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_13_at(l1, t1), self.wr_13_at(l2, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 65int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 65int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 24 and the store at line 24 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    #[doc = " No thread stores to `q`: the kernel has no store to it."]
    pub proof fn quiet__q(&self)
        ensures forall | l: Launch, cp: nat, bp: nat, wp: nat, t: nat, i: int | #![trigger self.wr(l, cp, bp, wp, t, self.q.id(), i)]
    !self.pre(l) || !self.wr(l, cp, bp, wp, t, self.q.id(), i), {}
    #[doc = " No thread stores to `kt`: the kernel has no store to it."]
    pub proof fn quiet__kt(&self)
        ensures forall | l: Launch, cp: nat, bp: nat, wp: nat, t: nat, i: int | #![trigger self.wr(l, cp, bp, wp, t, self.kt.id(), i)]
    !self.pre(l) || !self.wr(l, cp, bp, wp, t, self.kt.id(), i), {}
    #[doc = " No thread stores to `c`: the kernel has no store to it."]
    pub proof fn quiet__c(&self)
        ensures forall | l: Launch, cp: nat, bp: nat, wp: nat, t: nat, i: int | #![trigger self.wr(l, cp, bp, wp, t, self.c.id(), i)]
    !self.pre(l) || !self.wr(l, cp, bp, wp, t, self.c.id(), i), {}
    #[doc = r" The event at position `k` of the schedule of warp `warp`."]
    pub open spec fn wsched_at(&self, l: Launch, warp: nat, k: int) -> WarpEv {
        if k < 1int {
            WarpEv::Mma
        } else {
            WarpEv::Sync
        }
    }
    #[doc = " Word `slot` of what thread `tid` supplies to the multiply-accumulate at line 20 of the kernel: registers 0 to 3 of A, 4 and 5 of B, and in 6 to 9 the bits of its four elements of C. The three buffers are functions of the cell."]
    pub open spec fn mma_0_word(q: spec_fn(int) -> u32, kt: spec_fn(int) -> u32, c: spec_fn(int) -> u32, tid: nat, slot: nat) -> u32 {
        if slot == 0 {
            q(((8int * ((tid as int) / 4int)) + ((tid as int) % 4int)))
        } else if slot == 1 {
            q((((8int * ((tid as int) / 4int)) + ((tid as int) % 4int)) + 64int))
        } else if slot == 2 {
            q((((8int * ((tid as int) / 4int)) + ((tid as int) % 4int)) + 4int))
        } else if slot == 3 {
            q((((8int * ((tid as int) / 4int)) + ((tid as int) % 4int)) + 68int))
        } else if slot == 4 {
            kt(((8int * ((tid as int) / 4int)) + ((tid as int) % 4int)))
        } else if slot == 5 {
            kt((((8int * ((tid as int) / 4int)) + ((tid as int) % 4int)) + 4int))
        } else if slot == 6 {
            c(((8int * ((tid as int) / 4int)) + (2int * ((tid as int) % 4int))))
        } else if slot == 7 {
            c((((8int * ((tid as int) / 4int)) + (2int * ((tid as int) % 4int))) + 1int))
        } else if slot == 8 {
            c((((8int * ((tid as int) / 4int)) + (2int * ((tid as int) % 4int))) + 64int))
        } else {
            c((((8int * ((tid as int) / 4int)) + (2int * ((tid as int) % 4int))) + 65int))
        }
    }
    #[doc = " Element (r, j) of what that multiply-accumulate computes in warp `warp`: the device's function of row r of A, column j of B and C[r][j], each taken from the lane and the register that hold it (PTX's layout of the fragments)."]
    pub open spec fn mma_0_d(q: spec_fn(int) -> u32, kt: spec_fn(int) -> u32, c: spec_fn(int) -> u32, warp: nat, r: int, j: int) -> f32 {
        mma_bf16_elem(r, j, Seq::new(16, | k: int | Self::mma_0_a(q, kt, c, warp, r, k)), Seq::new(16, | k: int | Self::mma_0_b(q, kt, c, warp, k, j)), Self::mma_0_c(q, kt, c, warp, r, j))
    }
    pub open spec fn mma_0_a(q: spec_fn(int) -> u32, kt: spec_fn(int) -> u32, c: spec_fn(int) -> u32, warp: nat, r: int, k: int) -> u32 {
        let lane = ((r % 8) * 4 + (k % 8) / 2) as nat;
        let i = ((if k >= 8 { 4int } else { 0 }) + (if r >= 8 { 2int } else { 0 }) + k % 2) as nat;
        half(Self::mma_0_word(q, kt, c, warp * 32 + lane, i / 2), i % 2)
    }
    pub open spec fn mma_0_b(q: spec_fn(int) -> u32, kt: spec_fn(int) -> u32, c: spec_fn(int) -> u32, warp: nat, k: int, j: int) -> u32 {
        let lane = (j * 4 + (k % 8) / 2) as nat;
        let i = ((if k >= 8 { 2int } else { 0 }) + k % 2) as nat;
        half(Self::mma_0_word(q, kt, c, warp * 32 + lane, 4 + i / 2), i % 2)
    }
    pub open spec fn mma_0_c(q: spec_fn(int) -> u32, kt: spec_fn(int) -> u32, c: spec_fn(int) -> u32, warp: nat, r: int, j: int) -> f32 {
        let lane = ((r % 8) * 4 + j / 2) as nat;
        let i = ((if r >= 8 { 2int } else { 0 }) + j % 2) as nat;
        f32_of_bits(Self::mma_0_word(q, kt, c, warp * 32 + lane, 6 + i))
    }
    #[doc = " Every lane of the warp supplied what `mma_inv` says (the model gives this to a lane after the instruction): the device then computed `mma_0_d`."]
    pub proof fn mma_0_kept(&self, l: Launch, warp: nat, r: int, j: int)
        requires 0 <= r < 16, 0 <= j < 8, forall | lane: nat, slot: nat | lane < 32 && slot < 10 ==> self.mma_inv(l, warp, 0, lane, slot, #[trigger] l.run.mma_operand(warp, 0, lane, slot)),
        ensures mma_d(l.run, warp, 0, r, j) == Self::mma_0_d(|i: int| l.run.grid().stable(self.q.id(), i), |i: int| l.run.grid().stable(self.kt.id(), i), |i: int| l.run.grid().stable(self.c.id(), i), warp, r, j), {
        assert forall | k: int | 0 <= k < 16 implies mma_a(l.run, warp, 0, r, k) == Self::mma_0_a(|i: int| l.run.grid().stable(self.q.id(), i), |i: int| l.run.grid().stable(self.kt.id(), i), |i: int| l.run.grid().stable(self.c.id(), i), warp, r, k) by {
            let lane = ((r % 8) * 4 + (k % 8) / 2) as nat;
            let i = ((if k >= 8 { 4int } else { 0 }) + (if r >= 8 { 2int } else { 0 }) + k % 2) as nat;
            assert (self.mma_inv(l, warp, 0, lane, i / 2, l.run.mma_operand(warp, 0, lane, i / 2)));
        }
        assert forall | k: int | 0 <= k < 16 implies mma_b(l.run, warp, 0, k, j) == Self::mma_0_b(|i: int| l.run.grid().stable(self.q.id(), i), |i: int| l.run.grid().stable(self.kt.id(), i), |i: int| l.run.grid().stable(self.c.id(), i), warp, k, j) by {
            let lane = (j * 4 + (k % 8) / 2) as nat;
            let i = ((if k >= 8 { 2int } else { 0 }) + k % 2) as nat;
            assert (self.mma_inv(l, warp, 0, lane, 4 + i / 2, l.run.mma_operand(warp, 0, lane, 4 + i / 2)));
        }
        assert (self.mma_inv(l, warp, 0, ((r % 8) * 4 + j / 2) as nat, (6 + (if r >= 8 { 2int } else { 0 }) + j % 2) as nat, l.run.mma_operand(warp, 0, ((r % 8) * 4 + j / 2) as nat, (6 + (if r >= 8 { 2int } else { 0 }) + j % 2) as nat)));
        assert (Seq::new(16, | k: int | mma_a(l.run, warp, 0, r, k)) =~= Seq::new(16, | k: int | Self::mma_0_a(|i: int| l.run.grid().stable(self.q.id(), i), |i: int| l.run.grid().stable(self.kt.id(), i), |i: int| l.run.grid().stable(self.c.id(), i), warp, r, k)));
        assert (Seq::new(16, | k: int | mma_b(l.run, warp, 0, k, j)) =~= Seq::new(16, | k: int | Self::mma_0_b(|i: int| l.run.grid().stable(self.q.id(), i), |i: int| l.run.grid().stable(self.kt.id(), i), |i: int| l.run.grid().stable(self.c.id(), i), warp, k, j)));
    }
    #[doc = " What the store to `s` at line 21 of the kernel stores, as a function of the storing thread: the bits of element 0 of its fragment of the result."]
    pub open spec fn val_10(&self, l: Launch, tid: nat) -> u32 {
        f32_to_bits(Self::mma_0_d(|i: int| l.run.grid().stable(self.q.id(), i), |i: int| l.run.grid().stable(self.kt.id(), i), |i: int| l.run.grid().stable(self.c.id(), i), (tid) / 32, mma_row((tid) % 32, 0), mma_col((tid) % 32, 0)))
    }
    #[doc = " What the store to `s` at line 22 of the kernel stores, as a function of the storing thread: the bits of element 1 of its fragment of the result."]
    pub open spec fn val_11(&self, l: Launch, tid: nat) -> u32 {
        f32_to_bits(Self::mma_0_d(|i: int| l.run.grid().stable(self.q.id(), i), |i: int| l.run.grid().stable(self.kt.id(), i), |i: int| l.run.grid().stable(self.c.id(), i), (tid) / 32, mma_row((tid) % 32, 1), mma_col((tid) % 32, 1)))
    }
    #[doc = " What the store to `s` at line 23 of the kernel stores, as a function of the storing thread: the bits of element 2 of its fragment of the result."]
    pub open spec fn val_12(&self, l: Launch, tid: nat) -> u32 {
        f32_to_bits(Self::mma_0_d(|i: int| l.run.grid().stable(self.q.id(), i), |i: int| l.run.grid().stable(self.kt.id(), i), |i: int| l.run.grid().stable(self.c.id(), i), (tid) / 32, mma_row((tid) % 32, 2), mma_col((tid) % 32, 2)))
    }
    #[doc = " What the store to `s` at line 24 of the kernel stores, as a function of the storing thread: the bits of element 3 of its fragment of the result."]
    pub open spec fn val_13(&self, l: Launch, tid: nat) -> u32 {
        f32_to_bits(Self::mma_0_d(|i: int| l.run.grid().stable(self.q.id(), i), |i: int| l.run.grid().stable(self.kt.id(), i), |i: int| l.run.grid().stable(self.c.id(), i), (tid) / 32, mma_row((tid) % 32, 3), mma_col((tid) % 32, 3)))
    }
    #[doc = r" The thread of that store is the only thread of its block that may store to"]
    #[doc = r" the cell in block phase `bp`: the kernel's race proof."]
    pub proof fn alone_10(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_10(l, 0, bp, 0, tid, self.s.id(), i),
        ensures sole_writer(*self, l, 0, bp, tid, self.s.id(), i), {
        assert (self.wr(l, 0, bp, 0, tid, self.s.id(), i));
        assert forall | t2: nat, q2: nat | t2 < l.bdim && t2 != tid implies! #[trigger]
        self.wr(l, 0, bp, q2, t2, self.s.id(), i) by {
            if self.wr(l, 0, bp, q2, t2, self.s.id(), i) {
                self.race_free(l, tid, 0, bp, 0, t2, 0, bp, q2, self.s.id(), i);
            }
        }
    }
    #[doc = r" The thread of that store is the only thread of its block that may store to"]
    #[doc = r" the cell in block phase `bp`: the kernel's race proof."]
    pub proof fn alone_11(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_11(l, 0, bp, 0, tid, self.s.id(), i),
        ensures sole_writer(*self, l, 0, bp, tid, self.s.id(), i), {
        assert (self.wr(l, 0, bp, 0, tid, self.s.id(), i));
        assert forall | t2: nat, q2: nat | t2 < l.bdim && t2 != tid implies! #[trigger]
        self.wr(l, 0, bp, q2, t2, self.s.id(), i) by {
            if self.wr(l, 0, bp, q2, t2, self.s.id(), i) {
                self.race_free(l, tid, 0, bp, 0, t2, 0, bp, q2, self.s.id(), i);
            }
        }
    }
    #[doc = r" The thread of that store is the only thread of its block that may store to"]
    #[doc = r" the cell in block phase `bp`: the kernel's race proof."]
    pub proof fn alone_12(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_12(l, 0, bp, 0, tid, self.s.id(), i),
        ensures sole_writer(*self, l, 0, bp, tid, self.s.id(), i), {
        assert (self.wr(l, 0, bp, 0, tid, self.s.id(), i));
        assert forall | t2: nat, q2: nat | t2 < l.bdim && t2 != tid implies! #[trigger]
        self.wr(l, 0, bp, q2, t2, self.s.id(), i) by {
            if self.wr(l, 0, bp, q2, t2, self.s.id(), i) {
                self.race_free(l, tid, 0, bp, 0, t2, 0, bp, q2, self.s.id(), i);
            }
        }
    }
    #[doc = r" The thread of that store is the only thread of its block that may store to"]
    #[doc = r" the cell in block phase `bp`: the kernel's race proof."]
    pub proof fn alone_13(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_13(l, 0, bp, 0, tid, self.s.id(), i),
        ensures sole_writer(*self, l, 0, bp, tid, self.s.id(), i), {
        assert (self.wr(l, 0, bp, 0, tid, self.s.id(), i));
        assert forall | t2: nat, q2: nat | t2 < l.bdim && t2 != tid implies! #[trigger]
        self.wr(l, 0, bp, q2, t2, self.s.id(), i) by {
            if self.wr(l, 0, bp, q2, t2, self.s.id(), i) {
                self.race_free(l, tid, 0, bp, 0, t2, 0, bp, q2, self.s.id(), i);
            }
        }
    }
    #[doc = r" What the stores of thread `tid` in block phase `bp` promise for cell (buf, i):"]
    #[doc = r" if one of them is to that cell, the cell holds the value of that store."]
    pub open spec fn mine(&self, l: Launch, tid: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        (self.wr_10(l, 0, bp, 0, tid, buf, i) ==> v == self.val_10(l, tid)) && (self.wr_11(l, 0, bp, 0, tid, buf, i) ==> v == self.val_11(l, tid)) && (self.wr_12(l, 0, bp, 0, tid, buf, i) ==> v == self.val_12(l, tid)) && (self.wr_13(l, 0, bp, 0, tid, buf, i) ==> v == self.val_13(l, tid))
    }
    #[doc = " A name for the cells of `s` that thread `t__` of block `b__` stores to (lines 21 to 24 of the kernel): `assert` it to ask the postcondition of `launch` about those cells."]
    pub open spec fn s_cell(b__: nat, t__: nat) -> bool {
        true
    }
    #[doc = r" The cells on the device after the launch, for thread `t__` of block `l__`: the"]
    #[doc = r" stores of the thread, and Condition 1 between blocks. `mem0__` is the device before."]
    pub proof fn s_holds(&self, l__: Launch, mem0__: Device, after__: Device, t__: nat)
        requires l__.wf(), self.pre(l__), t__ < l__.bdim, block_ran(*self, l__, mem0__, after__), mem0__.allocated().contains(self.q.id()), mem0__.allocated().contains(self.kt.id()), mem0__.allocated().contains(self.c.id()), mem0__.allocated().contains(self.s.id()), after__.allocated().contains(self.q.id()), after__.allocated().contains(self.kt.id()), after__.allocated().contains(self.c.id()), after__.allocated().contains(self.s.id()), true,
        ensures f32_of_bits(after__.mem(self.s.id(), ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))))) == Self::mma_0_d(|i: int| mem0__.mem(self.q.id(), i), |i: int| mem0__.mem(self.kt.id(), i), |i: int| mem0__.mem(self.c.id(), i), (t__) / 32, mma_row((t__) % 32, 0), mma_col((t__) % 32, 0)), f32_of_bits(after__.mem(self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int))) == Self::mma_0_d(|i: int| mem0__.mem(self.q.id(), i), |i: int| mem0__.mem(self.kt.id(), i), |i: int| mem0__.mem(self.c.id(), i), (t__) / 32, mma_row((t__) % 32, 1), mma_col((t__) % 32, 1)), f32_of_bits(after__.mem(self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int))) == Self::mma_0_d(|i: int| mem0__.mem(self.q.id(), i), |i: int| mem0__.mem(self.kt.id(), i), |i: int| mem0__.mem(self.c.id(), i), (t__) / 32, mma_row((t__) % 32, 2), mma_col((t__) % 32, 2)), f32_of_bits(after__.mem(self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int))) == Self::mma_0_d(|i: int| mem0__.mem(self.q.id(), i), |i: int| mem0__.mem(self.kt.id(), i), |i: int| mem0__.mem(self.c.id(), i), (t__) / 32, mma_row((t__) % 32, 3), mma_col((t__) % 32, 3)), {
        assert ((| i: int | l__.run.grid().stable(self.q.id(), i)) =~= (| i: int | mem0__.mem(self.q.id(), i)));
        assert ((| i: int | l__.run.grid().stable(self.kt.id(), i)) =~= (| i: int | mem0__.mem(self.kt.id(), i)));
        assert ((| i: int | l__.run.grid().stable(self.c.id(), i)) =~= (| i: int | mem0__.mem(self.c.id(), i)));
        assert (self.wr_10(l__, 0, 0, 0, t__, self.s.id(), ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int)))));
        assert (self.wr(l__, 0, 0, 0, t__, self.s.id(), ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int)))));
        self.alone_10(l__, t__, 0, ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))));
        assert (step(*self, l__, 0, 0, self.s.id(), ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int)))));
        lemma_owner_alone(*self, l__, 0, 0, 0, t__, self.s.id(), ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))));
        lemma_f32_of_its_bits(Self::mma_0_d(|i: int| mem0__.mem(self.q.id(), i), |i: int| mem0__.mem(self.kt.id(), i), |i: int| mem0__.mem(self.c.id(), i), (t__) / 32, mma_row((t__) % 32, 0), mma_col((t__) % 32, 0)));
        assert (self.wr_11(l__, 0, 0, 0, t__, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int)));
        assert (self.wr(l__, 0, 0, 0, t__, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int)));
        self.alone_11(l__, t__, 0, (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int));
        assert (step(*self, l__, 0, 0, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int)));
        lemma_owner_alone(*self, l__, 0, 0, 0, t__, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int));
        lemma_f32_of_its_bits(Self::mma_0_d(|i: int| mem0__.mem(self.q.id(), i), |i: int| mem0__.mem(self.kt.id(), i), |i: int| mem0__.mem(self.c.id(), i), (t__) / 32, mma_row((t__) % 32, 1), mma_col((t__) % 32, 1)));
        assert (self.wr_12(l__, 0, 0, 0, t__, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int)));
        assert (self.wr(l__, 0, 0, 0, t__, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int)));
        self.alone_12(l__, t__, 0, (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int));
        assert (step(*self, l__, 0, 0, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int)));
        lemma_owner_alone(*self, l__, 0, 0, 0, t__, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int));
        lemma_f32_of_its_bits(Self::mma_0_d(|i: int| mem0__.mem(self.q.id(), i), |i: int| mem0__.mem(self.kt.id(), i), |i: int| mem0__.mem(self.c.id(), i), (t__) / 32, mma_row((t__) % 32, 2), mma_col((t__) % 32, 2)));
        assert (self.wr_13(l__, 0, 0, 0, t__, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int)));
        assert (self.wr(l__, 0, 0, 0, t__, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int)));
        self.alone_13(l__, t__, 0, (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int));
        assert (step(*self, l__, 0, 0, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int)));
        lemma_owner_alone(*self, l__, 0, 0, 0, t__, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int));
        lemma_f32_of_its_bits(Self::mma_0_d(|i: int| mem0__.mem(self.q.id(), i), |i: int| mem0__.mem(self.kt.id(), i), |i: int| mem0__.mem(self.c.id(), i), (t__) / 32, mma_row((t__) % 32, 3), mma_col((t__) % 32, 3)));
    }
    #[doc = " `tile<<<grid_dim, block_dim>>>(..)`: launch the kernel on a grid of `grid_dim` blocks of `block_dim` threads. Its postcondition says that a buffer argument the kernel has no store to holds what it held. It says nothing about the buffers the kernel stores to: the kernel has two stores to `s`."]
    #[allow(unused_variables)]
    pub fn launch(dev: &mut Device, grid_dim: u32, block_dim: u32, q: &'a Buf, kt: &'a Buf, c: &'a Buf, s: &'a Buf)
        requires #![verifier::custom_err("launch of `tile`: the grid needs at least one block")]
    0 < grid_dim, #![verifier::custom_err("launch of `tile`: a block has between 1 and 1024 threads")]
    0 < block_dim <= 1024, #![verifier::custom_err("launch of `tile`: the buffer `q` does not belong to this device")]
    old(dev).allocated().contains(q.id()), #![verifier::custom_err("launch of `tile`: the buffer `kt` does not belong to this device")]
    old(dev).allocated().contains(kt.id()), #![verifier::custom_err("launch of `tile`: the buffer `c` does not belong to this device")]
    old(dev).allocated().contains(c.id()), #![verifier::custom_err("launch of `tile`: the buffer `s` does not belong to this device")]
    old(dev).allocated().contains(s.id()), #![verifier::custom_err("launch of `tile`: `q` must be a global buffer (`Device::alloc`), not a shared array")]
    !q.shared(), #![verifier::custom_err("launch of `tile`: `kt` must be a global buffer (`Device::alloc`), not a shared array")]
    !kt.shared(), #![verifier::custom_err("launch of `tile`: `c` must be a global buffer (`Device::alloc`), not a shared array")]
    !c.shared(), #![verifier::custom_err("launch of `tile`: `s` must be a global buffer (`Device::alloc`), not a shared array")]
    !s.shared(), #![verifier::custom_err("launch of `tile`: `q` and `kt` must be distinct buffers")]
    q.id() != kt.id(), #![verifier::custom_err("launch of `tile`: `q` and `c` must be distinct buffers")]
    q.id() != c.id(), #![verifier::custom_err("launch of `tile`: `q` and `s` must be distinct buffers")]
    q.id() != s.id(), #![verifier::custom_err("launch of `tile`: `kt` and `c` must be distinct buffers")]
    kt.id() != c.id(), #![verifier::custom_err("launch of `tile`: `kt` and `s` must be distinct buffers")]
    kt.id() != s.id(), #![verifier::custom_err("launch of `tile`: `c` and `s` must be distinct buffers")]
    c.id() != s.id(), #![verifier::custom_err("launch of `tile`: the kernel requires `grid_dim() == 1`, and this launch does not establish it for every block")]
    forall | l: Launch | #![trigger Self::contract_0(l, q, kt, c, s)]
    !(l.gdim == grid_dim && l.bidx < grid_dim && l.bdim == block_dim && l.cdim == 1)
    || Self::contract_0(l, q, kt, c, s), #![verifier::custom_err("launch of `tile`: the kernel requires `block_dim() == 32`, and this launch does not establish it for every block")]
    forall | l: Launch | #![trigger Self::contract_1(l, q, kt, c, s)]
    !(l.gdim == grid_dim && l.bidx < grid_dim && l.bdim == block_dim && l.cdim == 1)
    || Self::contract_1(l, q, kt, c, s), #![verifier::custom_err("launch of `tile`: the kernel requires `q.len() == 128`, and this launch does not establish it for every block")]
    forall | l: Launch | #![trigger Self::contract_2(l, q, kt, c, s)]
    !(l.gdim == grid_dim && l.bidx < grid_dim && l.bdim == block_dim && l.cdim == 1)
    || Self::contract_2(l, q, kt, c, s), #![verifier::custom_err("launch of `tile`: the kernel requires `kt.len() == 64`, and this launch does not establish it for every block")]
    forall | l: Launch | #![trigger Self::contract_3(l, q, kt, c, s)]
    !(l.gdim == grid_dim && l.bidx < grid_dim && l.bdim == block_dim && l.cdim == 1)
    || Self::contract_3(l, q, kt, c, s), #![verifier::custom_err("launch of `tile`: the kernel requires `c.len() == 128`, and this launch does not establish it for every block")]
    forall | l: Launch | #![trigger Self::contract_4(l, q, kt, c, s)]
    !(l.gdim == grid_dim && l.bidx < grid_dim && l.bdim == block_dim && l.cdim == 1)
    || Self::contract_4(l, q, kt, c, s), #![verifier::custom_err("launch of `tile`: the kernel requires `s.len() == 128`, and this launch does not establish it for every block")]
    forall | l: Launch | #![trigger Self::contract_5(l, q, kt, c, s)]
    !(l.gdim == grid_dim && l.bidx < grid_dim && l.bdim == block_dim && l.cdim == 1)
    || Self::contract_5(l, q, kt, c, s),
        ensures final(dev).allocated() == old(dev).allocated(), forall | b__: nat, t__: nat | #![trigger Self::s_cell(b__, t__)]
    Self::s_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) ==> f32_of_bits(final(dev).mem(s.id(), ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))))) == Self::mma_0_d(|i: int| (*old(dev)).mem(q.id(), i), |i: int| (*old(dev)).mem(kt.id(), i), |i: int| (*old(dev)).mem(c.id(), i), (t__) / 32, mma_row((t__) % 32, 0), mma_col((t__) % 32, 0)), forall | b__: nat, t__: nat | #![trigger Self::s_cell(b__, t__)]
    Self::s_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) ==> f32_of_bits(final(dev).mem(s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int))) == Self::mma_0_d(|i: int| (*old(dev)).mem(q.id(), i), |i: int| (*old(dev)).mem(kt.id(), i), |i: int| (*old(dev)).mem(c.id(), i), (t__) / 32, mma_row((t__) % 32, 1), mma_col((t__) % 32, 1)), forall | b__: nat, t__: nat | #![trigger Self::s_cell(b__, t__)]
    Self::s_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) ==> f32_of_bits(final(dev).mem(s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int))) == Self::mma_0_d(|i: int| (*old(dev)).mem(q.id(), i), |i: int| (*old(dev)).mem(kt.id(), i), |i: int| (*old(dev)).mem(c.id(), i), (t__) / 32, mma_row((t__) % 32, 2), mma_col((t__) % 32, 2)), forall | b__: nat, t__: nat | #![trigger Self::s_cell(b__, t__)]
    Self::s_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) ==> f32_of_bits(final(dev).mem(s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int))) == Self::mma_0_d(|i: int| (*old(dev)).mem(q.id(), i), |i: int| (*old(dev)).mem(kt.id(), i), |i: int| (*old(dev)).mem(c.id(), i), (t__) / 32, mma_row((t__) % 32, 3), mma_col((t__) % 32, 3)), forall | i__: int | #![trigger final(dev).mem(s.id(), i__)]
    (forall | b__: nat, t__: nat | #![trigger Self::s_cell(b__, t__)]
        Self::s_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) ==> ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) != i__ && (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int) != i__ && (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int) != i__ && (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int) != i__) ==> final(dev).mem(s.id(), i__) == old(dev).mem(s.id(), i__), forall | i__: int | #![trigger final(dev).mem(q.id(), i__)]
    final(dev).mem(q.id(), i__) == old(dev).mem(q.id(), i__), forall | i__: int | #![trigger final(dev).mem(kt.id(), i__)]
    final(dev).mem(kt.id(), i__) == old(dev).mem(kt.id(), i__), forall | i__: int | #![trigger final(dev).mem(c.id(), i__)]
    final(dev).mem(c.id(), i__) == old(dev).mem(c.id(), i__), {
        let ghost mem0__ = *dev;
        let k = tile {
            q, kt, c, s,
        };
        let ghost before__ = *dev;
        let run__ = launch_grid_v(dev, &k, grid_dim, block_dim);
        proof {
            {
                assert forall | b__: nat, t__: nat | #[trigger]
                Self::s_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) implies f32_of_bits(dev.mem(s.id(), ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))))) == Self::mma_0_d(|i: int| mem0__.mem(q.id(), i), |i: int| mem0__.mem(kt.id(), i), |i: int| mem0__.mem(c.id(), i), (t__) / 32, mma_row((t__) % 32, 0), mma_col((t__) % 32, 0)) by {
                    k.s_holds(block_of(run__@, grid_dim as nat, b__, block_dim as nat), before__, *dev, t__);
                }
            }
            {
                assert forall | b__: nat, t__: nat | #[trigger]
                Self::s_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) implies f32_of_bits(dev.mem(s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int))) == Self::mma_0_d(|i: int| mem0__.mem(q.id(), i), |i: int| mem0__.mem(kt.id(), i), |i: int| mem0__.mem(c.id(), i), (t__) / 32, mma_row((t__) % 32, 1), mma_col((t__) % 32, 1)) by {
                    k.s_holds(block_of(run__@, grid_dim as nat, b__, block_dim as nat), before__, *dev, t__);
                }
            }
            {
                assert forall | b__: nat, t__: nat | #[trigger]
                Self::s_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) implies f32_of_bits(dev.mem(s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int))) == Self::mma_0_d(|i: int| mem0__.mem(q.id(), i), |i: int| mem0__.mem(kt.id(), i), |i: int| mem0__.mem(c.id(), i), (t__) / 32, mma_row((t__) % 32, 2), mma_col((t__) % 32, 2)) by {
                    k.s_holds(block_of(run__@, grid_dim as nat, b__, block_dim as nat), before__, *dev, t__);
                }
            }
            {
                assert forall | b__: nat, t__: nat | #[trigger]
                Self::s_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) implies f32_of_bits(dev.mem(s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int))) == Self::mma_0_d(|i: int| mem0__.mem(q.id(), i), |i: int| mem0__.mem(kt.id(), i), |i: int| mem0__.mem(c.id(), i), (t__) / 32, mma_row((t__) % 32, 3), mma_col((t__) % 32, 3)) by {
                    k.s_holds(block_of(run__@, grid_dim as nat, b__, block_dim as nat), before__, *dev, t__);
                }
            }
            {
                assert forall | i__: int | (forall | b__: nat, t__: nat | #![trigger Self::s_cell(b__, t__)]
                    Self::s_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) ==> ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) != i__ && (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int) != i__ && (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int) != i__ && (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int) != i__) implies #[trigger]
                dev.mem(s.id(), i__) == mem0__.mem(s.id(), i__) by {
                    assert forall | b__: nat | b__ < grid_dim implies never_writes(k, #[trigger]
                        block_of(run__@, grid_dim as nat, b__, block_dim as nat), s.id(), i__) by {
                        assert forall | c__: nat, p__: nat, q__: nat, t__: nat | t__ < block_dim implies! #[trigger]
                        k.wr(block_of(run__@, grid_dim as nat, b__, block_dim as nat), c__, p__, q__, t__, s.id(), i__) by {
                            assert (Self::s_cell(b__, t__));
                        }
                    }
                }
            }
            {
                assert forall | i__: int | #[trigger]
                dev.mem(q.id(), i__) == mem0__.mem(q.id(), i__) by {
                    assert forall | b__: nat | b__ < grid_dim implies never_writes(k, #[trigger]
                        block_of(run__@, grid_dim as nat, b__, block_dim as nat), q.id(), i__) by {}
                }
            }
            {
                assert forall | i__: int | #[trigger]
                dev.mem(kt.id(), i__) == mem0__.mem(kt.id(), i__) by {
                    assert forall | b__: nat | b__ < grid_dim implies never_writes(k, #[trigger]
                        block_of(run__@, grid_dim as nat, b__, block_dim as nat), kt.id(), i__) by {}
                }
            }
            {
                assert forall | i__: int | #[trigger]
                dev.mem(c.id(), i__) == mem0__.mem(c.id(), i__) by {
                    assert forall | b__: nat | b__ < grid_dim implies never_writes(k, #[trigger]
                        block_of(run__@, grid_dim as nat, b__, block_dim as nat), c.id(), i__) by {}
                }
            }
        }
    }
}
impl < 'a > Protocol for tile < 'a > {
    open spec fn pre(&self, l: Launch) -> bool {
        Self::contract(l, self.q, self.kt, self.c, self.s) && self.q.id() != self.kt.id() && self.q.id() != self.c.id() && self.q.id() != self.s.id() && self.kt.id() != self.c.id() && self.kt.id() != self.s.id() && self.c.id() != self.s.id() && !self.q.shared() && !self.kt.shared() && !self.c.shared() && !self.s.shared()
    }
    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.wr_10(l, cp, bp, wp, tid, buf, i) || self.wr_11(l, cp, bp, wp, tid, buf, i) || self.wr_12(l, cp, bp, wp, tid, buf, i) || self.wr_13(l, cp, bp, wp, tid, buf, i)
    }
    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.rd_0(l, cp, bp, wp, tid, buf, i) || self.rd_1(l, cp, bp, wp, tid, buf, i) || self.rd_2(l, cp, bp, wp, tid, buf, i) || self.rd_3(l, cp, bp, wp, tid, buf, i) || self.rd_4(l, cp, bp, wp, tid, buf, i) || self.rd_5(l, cp, bp, wp, tid, buf, i) || self.rd_6(l, cp, bp, wp, tid, buf, i) || self.rd_7(l, cp, bp, wp, tid, buf, i) || self.rd_8(l, cp, bp, wp, tid, buf, i) || self.rd_9(l, cp, bp, wp, tid, buf, i)
    }
    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq < WarpEv > {
        Seq::new((1int) as nat, | k: int | self.wsched_at(l, warp, k))
    }
    #[doc = r" What every lane supplies to the multiply-accumulate: each lane proves it of its"]
    #[doc = r" own ten words and may assume it of the words of the other lanes."]
    open spec fn mma_inv(&self, l: Launch, warp: nat, pos: nat, lane: nat, slot: nat, v: u32) -> bool {
        pos == 0 ==> v == Self::mma_0_word(|i: int| l.run.grid().stable(self.q.id(), i), |i: int| l.run.grid().stable(self.kt.id(), i), |i: int| l.run.grid().stable(self.c.id(), i), warp * 32 + lane, slot)
    }
    #[doc = r" The promise of every block phase: a cell holds what the stores of every thread"]
    #[doc = r" that may store to it promise (`mine`)."]
    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        forall | t__: nat, q__: nat | #![trigger self.wr(l, cp, bp, q__, t__, buf, i)]
        t__ < l.bdim && self.wr(l, cp, bp, q__, t__, buf, i) ==> self.mine(l, t__, bp, buf, i, v)
    }
    #[doc = r" The number of block barriers every thread executes."]
    open spec fn last_phase(&self, l: Launch) -> Option < nat > {
        Some((0int) as nat)
    }
    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_10(l, cp1, bp1, wp1, t1, buf, i) && self.wr_10(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_10_10(l, t1, t2);
        }
        if self.wr_10(l, cp1, bp1, wp1, t1, buf, i) && self.wr_11(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_10_11(l, t1, t2);
        }
        if self.wr_10(l, cp1, bp1, wp1, t1, buf, i) && self.wr_12(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_10_12(l, t1, t2);
        }
        if self.wr_10(l, cp1, bp1, wp1, t1, buf, i) && self.wr_13(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_10_13(l, t1, t2);
        }
        if self.wr_11(l, cp1, bp1, wp1, t1, buf, i) && self.wr_10(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_10_11(l, t2, t1);
        }
        if self.wr_11(l, cp1, bp1, wp1, t1, buf, i) && self.wr_11(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_11_11(l, t1, t2);
        }
        if self.wr_11(l, cp1, bp1, wp1, t1, buf, i) && self.wr_12(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_11_12(l, t1, t2);
        }
        if self.wr_11(l, cp1, bp1, wp1, t1, buf, i) && self.wr_13(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_11_13(l, t1, t2);
        }
        if self.wr_12(l, cp1, bp1, wp1, t1, buf, i) && self.wr_10(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_10_12(l, t2, t1);
        }
        if self.wr_12(l, cp1, bp1, wp1, t1, buf, i) && self.wr_11(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_11_12(l, t2, t1);
        }
        if self.wr_12(l, cp1, bp1, wp1, t1, buf, i) && self.wr_12(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_12_12(l, t1, t2);
        }
        if self.wr_12(l, cp1, bp1, wp1, t1, buf, i) && self.wr_13(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_12_13(l, t1, t2);
        }
        if self.wr_13(l, cp1, bp1, wp1, t1, buf, i) && self.wr_10(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_10_13(l, t2, t1);
        }
        if self.wr_13(l, cp1, bp1, wp1, t1, buf, i) && self.wr_11(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_11_13(l, t2, t1);
        }
        if self.wr_13(l, cp1, bp1, wp1, t1, buf, i) && self.wr_12(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_12_13(l, t2, t1);
        }
        if self.wr_13(l, cp1, bp1, wp1, t1, buf, i) && self.wr_13(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_13_13(l, t1, t2);
        }
    }
}
impl < 'a > GridProtocol for tile < 'a > {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_10(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_10(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_10_10(l1, t1, l2, t2);
        }
        if self.wr_10(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_11(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_10_11(l1, t1, l2, t2);
        }
        if self.wr_10(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_12(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_10_12(l1, t1, l2, t2);
        }
        if self.wr_10(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_13(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_10_13(l1, t1, l2, t2);
        }
        if self.wr_11(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_10(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_10_11(l2, t2, l1, t1);
        }
        if self.wr_11(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_11(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_11_11(l1, t1, l2, t2);
        }
        if self.wr_11(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_12(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_11_12(l1, t1, l2, t2);
        }
        if self.wr_11(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_13(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_11_13(l1, t1, l2, t2);
        }
        if self.wr_12(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_10(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_10_12(l2, t2, l1, t1);
        }
        if self.wr_12(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_11(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_11_12(l2, t2, l1, t1);
        }
        if self.wr_12(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_12(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_12_12(l1, t1, l2, t2);
        }
        if self.wr_12(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_13(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_12_13(l1, t1, l2, t2);
        }
        if self.wr_13(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_10(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_10_13(l2, t2, l1, t1);
        }
        if self.wr_13(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_11(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_11_13(l2, t2, l1, t1);
        }
        if self.wr_13(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_12(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_12_13(l2, t2, l1, t1);
        }
        if self.wr_13(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_13(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_13_13(l1, t1, l2, t2);
        }
    }
}
impl < 'a > Kernel for tile < 'a > {
    #[verifier::loop_isolation(false)]
    #[allow(unused_variables, unused_mut, unused_parens, unused_braces, unused_assignments, non_snake_case)]
    fn body(&self, th__: &mut Thread < Self >) {
        let q = self.q;
        let kt = self.kt;
        let c = self.c;
        let s = self.s;
        {
            let g = th__.thread_idx() / 4;
            let t = th__.thread_idx() % 4;
            let a = [
                ({
                    let idx__0 = g * 8 + t;
                    let ld__0 = q.read(idx__0, th__);
                    proof {
                        self.quiet__q();
                        #[verifier::custom_err("the kernel inference uses the value loaded from `q` as one that every thread of the launch gets; that needs that no thread stores to `q`, which could not be shown")]
                        assert (th__@.grid_quiescent(self.q.id(), idx__0 as int));
                    }
                    ld__0
                }),
                ({
                    let idx__1 = (g + 8) * 8 + t;
                    let ld__1 = q.read(idx__1, th__);
                    proof {
                        self.quiet__q();
                        #[verifier::custom_err("the kernel inference uses the value loaded from `q` as one that every thread of the launch gets; that needs that no thread stores to `q`, which could not be shown")]
                        assert (th__@.grid_quiescent(self.q.id(), idx__1 as int));
                    }
                    ld__1
                }),
                ({
                    let idx__2 = g * 8 + t + 4;
                    let ld__2 = q.read(idx__2, th__);
                    proof {
                        self.quiet__q();
                        #[verifier::custom_err("the kernel inference uses the value loaded from `q` as one that every thread of the launch gets; that needs that no thread stores to `q`, which could not be shown")]
                        assert (th__@.grid_quiescent(self.q.id(), idx__2 as int));
                    }
                    ld__2
                }),
                ({
                    let idx__3 = (g + 8) * 8 + t + 4;
                    let ld__3 = q.read(idx__3, th__);
                    proof {
                        self.quiet__q();
                        #[verifier::custom_err("the kernel inference uses the value loaded from `q` as one that every thread of the launch gets; that needs that no thread stores to `q`, which could not be shown")]
                        assert (th__@.grid_quiescent(self.q.id(), idx__3 as int));
                    }
                    ld__3
                }),
            ];
            let b = [
                ({
                    let idx__4 = g * 8 + t;
                    let ld__4 = kt.read(idx__4, th__);
                    proof {
                        self.quiet__kt();
                        #[verifier::custom_err("the kernel inference uses the value loaded from `kt` as one that every thread of the launch gets; that needs that no thread stores to `kt`, which could not be shown")]
                        assert (th__@.grid_quiescent(self.kt.id(), idx__4 as int));
                    }
                    ld__4
                }),
                ({
                    let idx__5 = g * 8 + t + 4;
                    let ld__5 = kt.read(idx__5, th__);
                    proof {
                        self.quiet__kt();
                        #[verifier::custom_err("the kernel inference uses the value loaded from `kt` as one that every thread of the launch gets; that needs that no thread stores to `kt`, which could not be shown")]
                        assert (th__@.grid_quiescent(self.kt.id(), idx__5 as int));
                    }
                    ld__5
                }),
            ];
            let acc = [
                uint_as_float(
                    ({
                        let idx__6 = g * 8 + 2 * t;
                        let ld__6 = c.read(idx__6, th__);
                        proof {
                            self.quiet__c();
                            #[verifier::custom_err("the kernel inference uses the value loaded from `c` as one that every thread of the launch gets; that needs that no thread stores to `c`, which could not be shown")]
                            assert (th__@.grid_quiescent(self.c.id(), idx__6 as int));
                        }
                        ld__6
                    })
                ),
                uint_as_float(
                    ({
                        let idx__7 = g * 8 + 2 * t + 1;
                        let ld__7 = c.read(idx__7, th__);
                        proof {
                            self.quiet__c();
                            #[verifier::custom_err("the kernel inference uses the value loaded from `c` as one that every thread of the launch gets; that needs that no thread stores to `c`, which could not be shown")]
                            assert (th__@.grid_quiescent(self.c.id(), idx__7 as int));
                        }
                        ld__7
                    })
                ),
                uint_as_float(
                    ({
                        let idx__8 = (g + 8) * 8 + 2 * t;
                        let ld__8 = c.read(idx__8, th__);
                        proof {
                            self.quiet__c();
                            #[verifier::custom_err("the kernel inference uses the value loaded from `c` as one that every thread of the launch gets; that needs that no thread stores to `c`, which could not be shown")]
                            assert (th__@.grid_quiescent(self.c.id(), idx__8 as int));
                        }
                        ld__8
                    })
                ),
                uint_as_float(
                    ({
                        let idx__9 = (g + 8) * 8 + 2 * t + 1;
                        let ld__9 = c.read(idx__9, th__);
                        proof {
                            self.quiet__c();
                            #[verifier::custom_err("the kernel inference uses the value loaded from `c` as one that every thread of the launch gets; that needs that no thread stores to `c`, which could not be shown")]
                            assert (th__@.grid_quiescent(self.c.id(), idx__9 as int));
                        }
                        ld__9
                    })
                ),
            ];
            let ghost l__ = th__@.launch;
            let ghost t__ = th__@.tid;
            proof {
                assert (t__ == (t__ / 32) * 32 + t__ % 32);
                lemma_bits_of_f32(l__.run.grid().stable(self.c.id(), ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int)))));
                lemma_bits_of_f32(l__.run.grid().stable(self.c.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int)));
                lemma_bits_of_f32(l__.run.grid().stable(self.c.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int)));
                lemma_bits_of_f32(l__.run.grid().stable(self.c.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int)));
                // the ten words of this lane are what the kernel says every lane supplies
                assert forall | s__: nat | s__ < 10 implies th__@.mma_ok(th__@.lane(), s__, #[trigger] mma_word(acc, a, b, s__)) by {}
            }
            let d = th__.mma_bf16(acc, a, b);
            proof {
                // what the lane received: the device's function of what the 32 lanes supplied
                self.mma_0_kept(l__, t__ / 32, mma_row(t__ % 32, 0), mma_col(t__ % 32, 0));
                self.mma_0_kept(l__, t__ / 32, mma_row(t__ % 32, 1), mma_col(t__ % 32, 1));
                self.mma_0_kept(l__, t__ / 32, mma_row(t__ % 32, 2), mma_col(t__ % 32, 2));
                self.mma_0_kept(l__, t__ / 32, mma_row(t__ % 32, 3), mma_col(t__ % 32, 3));
            }
            {
                let val__10 = float_as_uint(d[0]);
                let idx__10 = g * 8 + 2 * t;
                s.write(idx__10, val__10, th__);
            };
            {
                let val__11 = float_as_uint(d[1]);
                let idx__11 = g * 8 + 2 * t + 1;
                s.write(idx__11, val__11, th__);
            };
            {
                let val__12 = float_as_uint(d[2]);
                let idx__12 = (g + 8) * 8 + 2 * t;
                s.write(idx__12, val__12, th__);
            };
            {
                let val__13 = float_as_uint(d[3]);
                let idx__13 = (g + 8) * 8 + 2 * t + 1;
                s.write(idx__13, val__13, th__);
            };
            proof {
                let l__ = th__@.launch;
                let t__ = th__@.tid;
                assert forall | buf__: nat, i__: int, q__: nat | #[trigger]
                self.wr(l__, 0, 0, q__, t__, buf__, i__) implies self.next(l__, 0, 0, buf__, i__, th__.leaves(buf__, i__),) by {
                    assert forall | t2__: nat, q2__: nat | t2__ < l__.bdim && #[trigger]
                    self.wr(l__, 0, 0, q2__, t2__, buf__, i__) implies self.mine(l__, t2__, 0, buf__, i__, th__.leaves(buf__, i__),) by {
                        if t2__ != t__ {
                            self.race_free(l__, t__, 0, 0, q__, t2__, 0, 0, q2__, buf__, i__);
                        }
                    }
                }
            }
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(128);
    let kt = dev.alloc(64);
    let c = dev.alloc(128);
    let s = dev.alloc(128);
    dev.upload(&c, 9 * 8 + 3, float_as_uint(3.0));
    let ghost before = dev;
    tile::launch(&mut dev, 1, 32, &q, &kt, &c, &s);
    // element (9, 3) of the result is element 3 of the fragment of lane 5
    assert(tile::s_cell(0, 5));
    let r = uint_as_float(dev.download(&s, 9 * 8 + 3));
    proof {
        let (qm, km, cm) = (|i: int| before.mem(q.id(), i), |i: int| before.mem(kt.id(), i), |i: int| before.mem(c.id(), i));
        // row 9 of `q` and row 3 of `kt`, sixteen elements each, two to a cell
        assert(Seq::new(16, |k: int| tile::mma_0_a(qm, km, cm, 0, 9, k)) =~= Seq::new(
            16,
            |k: int| half(before.mem(q.id(), 9 * 8 + k / 2), (k % 2) as nat),
        ));
        assert(Seq::new(16, |k: int| tile::mma_0_b(qm, km, cm, 0, k, 3)) =~= Seq::new(
            16,
            |k: int| half(before.mem(kt.id(), 3 * 8 + k / 2), (k % 2) as nat),
        ));
        lemma_f32_of_its_bits(3.0f32);
    }
    assert(r == mma_bf16_elem(
        9,
        3,
        Seq::new(16, |k: int| half(before.mem(q.id(), 9 * 8 + k / 2), (k % 2) as nat)),
        Seq::new(16, |k: int| half(before.mem(kt.id(), 3 * 8 + k / 2), (k % 2) as nat)),
        3.0f32,
    ));
}

} // verus!
