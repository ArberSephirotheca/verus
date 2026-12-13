// TL4  a target for the kernel syntax, written by hand (RFC 0015, stage 3): a register that
// is changed between two products. The kernel of `TL3`, and after the product of a round
// every lane takes the maximum of each of its two rows of the result (of its own two
// elements, then by two shuffles in its group of four lanes), keeps a running maximum for
// each row, and multiplies its fragment by a factor for each row, which the next product
// accumulates on. The host learns what the rounds leave in `s` as a matrix: for each
// element, one step of the device's function per tile and the factor of its row.
//
// The author writes the kernel and no invariant:
//
//   kernel fn attend(q: &Buf, k: &Buf, c: &Buf<f32>, s: &Buf<f32>, tiles: u32)
//       requires
//           grid_dim() == 1,
//           block_dim() == 32,
//           tiles >= 1,
//           tiles <= 4,
//           128 * tiles <= q.len(),
//           k.len() == 64,
//           c.len() == 128,
//           s.len() == 128,
//   {
//       let sq = shared_buf(128);
//       let g = thread_idx() / 4;
//       let t = thread_idx() % 4;
//       let b = [k[g * 8 + t], k[g * 8 + t + 4]];
//       let mut acc = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
//       let mut m0: f32 = uint_as_float(0xff80_0000);
//       let mut m1: f32 = uint_as_float(0xff80_0000);
//       for r in 0..tiles {
//           cp_async16(&sq[4 * thread_idx()], &q[128 * r + 4 * thread_idx()]);
//           cp_async_commit();
//           cp_async_wait(0);
//           sync_threads();
//           let a = [sq[g * 8 + t], sq[(g + 8) * 8 + t], sq[g * 8 + t + 4], sq[(g + 8) * 8 + t + 4]];
//           acc = mma_bf16(acc, a, b);
//           let mut n0 = acc[0].max(acc[1]);
//           let mut n1 = acc[2].max(acc[3]);
//           n0 = n0.max(shfl_xor(n0, 1));
//           n0 = n0.max(shfl_xor(n0, 2));
//           n1 = n1.max(shfl_xor(n1, 1));
//           n1 = n1.max(shfl_xor(n1, 2));
//           let p0 = m0;
//           let p1 = m1;
//           m0 = m0.max(n0);
//           m1 = m1.max(n1);
//           let f0 = (p0 - m0).exp2();
//           let f1 = (p1 - m1).exp2();
//           acc = [acc[0] * f0, acc[1] * f0, acc[2] * f1, acc[3] * f1];
//           sync_threads();
//       }
//       s[g * 8 + 2 * t] = acc[0];
//       s[g * 8 + 2 * t + 1] = acc[1];
//       s[(g + 8) * 8 + 2 * t] = acc[2];
//       s[(g + 8) * 8 + 2 * t + 1] = acc[3];
//   }
//
// and, as the hosts of the tensor cases do today, what the result is as a matrix (`o`, `d`,
// `row_max`, `mx`) and a lemma that the registers of the lanes are that matrix (`lanes`).
//
// What the expansion writes today is below as it writes it, from two kernels:
//   this one without the maximum and the factor (tensor/tile_rounds.rs of the kernel cases,
//       which it follows): all but what is named next;
//   this one, which it checks and does not follow today: the schedule of the warp, five
//       events to a round (`wsched_at`), and the statements of a round after the product.
// Added by hand:
//   m0_at, m1_at: what the locals `m0` and `m1` of a lane hold at the head of a round, as
//       functions of the round and of the lane, made as `mma_0_acc` is made today: the
//       value before the loop, then the right side of the last assignment of a round with
//       every local replaced by what it holds in the round before;
//   shfl_0 to shfl_3: what a lane supplies to each of the four shuffles of a round. What a
//       shuffle gives a lane is that function at the lane it names;
//   operand_inv: that every lane supplies them. The model has this invariant for the
//       operand of a shuffle (the items of `stretch/` use it); the expansion leaves it
//       `true` today, so what a shuffle gives is not followed;
//   mma_0_acc: the register is the fragment by the factor, where it was the fragment;
//       mma_0_frag names the fragment;
//   these functions are folded (`mma_0_acc` too, which is open today), and four lemmas
//       open them by one step (`mma_0_acc_is`, `mma_0_frag_is`, `m_at_is`, `shfl_is`): the
//       expansion calls them, and so does the author's lemma, which then needs no `reveal`.
//       With all of them open, as `mma_0_acc` is today, the stretch with the product took
//       15.4 to 97.5 units of the solver under four seeds when verified on its own, of a
//       limit of 30; folded it takes 2.2 to 3.5 so, 1.5 to 5.0 under six seeds in this
//       file, and 3,226 instantiations of quantifiers;
//   at each shuffle: that the lane's own operand is what `operand_inv` says, and that what
//       it gets is the function at the other lane; after it, what the local holds;
//   the invariant of the loop and the contract of stretch_2 about `m0` and `m1`;
//   the positions: `mma_inv` and `mma_0_kept` say 5 * r where they said r;
//   the author's part: the matrix, the lemmas and the host.
// Nothing of the trusted model is changed.
//
// The device's maximum is a function that is not assumed to commute or to associate. The
// four lanes of a row take the maximum of its eight elements in four orders, so the model
// does not show that they hold one value, and the factor of an element is the one of the
// lane that holds it (`row_max` has the lane as an argument; `TLN7` is the author who
// takes it to be one value).
use crate::gpu::*;
use vstd::prelude::*;

verus! {

#[allow(non_camel_case_types)]
pub struct attend < 'a > {
    pub q: &'a Buf, pub k: &'a Buf, pub c: &'a Buf, pub s: &'a Buf, pub tiles: u32, pub sq: &'a Buf,
}
impl < 'a > attend < 'a > {
    #[doc = r" The launch contract: what the kernel assumes of its arguments and of the launch."]
    pub open spec fn contract(launch: Launch, q: &Buf, k: &Buf, c: &Buf, s: &Buf, tiles: u32) -> bool {
        true && Self::contract_0(launch, q, k, c, s, tiles) && Self::contract_1(launch, q, k, c, s, tiles) && Self::contract_2(launch, q, k, c, s, tiles) && Self::contract_3(launch, q, k, c, s, tiles) && Self::contract_4(launch, q, k, c, s, tiles) && Self::contract_5(launch, q, k, c, s, tiles) && Self::contract_6(launch, q, k, c, s, tiles) && Self::contract_7(launch, q, k, c, s, tiles)
    }
    #[doc = " The clause `grid_dim() == 1` of the launch contract."]
    pub open spec fn contract_0(launch: Launch, q: &Buf, k: &Buf, c: &Buf, s: &Buf, tiles: u32) -> bool {
        (launch.gdim) == 1
    }
    #[doc = " The clause `block_dim() == 32` of the launch contract."]
    pub open spec fn contract_1(launch: Launch, q: &Buf, k: &Buf, c: &Buf, s: &Buf, tiles: u32) -> bool {
        (launch.bdim) == 32
    }
    #[doc = " The clause `tiles >= 1` of the launch contract."]
    pub open spec fn contract_2(launch: Launch, q: &Buf, k: &Buf, c: &Buf, s: &Buf, tiles: u32) -> bool {
        tiles >= 1
    }
    #[doc = " The clause `tiles <= 4` of the launch contract."]
    pub open spec fn contract_3(launch: Launch, q: &Buf, k: &Buf, c: &Buf, s: &Buf, tiles: u32) -> bool {
        tiles <= 4
    }
    #[doc = " The clause `128 * tiles <= q.len()` of the launch contract."]
    pub open spec fn contract_4(launch: Launch, q: &Buf, k: &Buf, c: &Buf, s: &Buf, tiles: u32) -> bool {
        128 * tiles <= q.len()
    }
    #[doc = " The clause `k.len() == 64` of the launch contract."]
    pub open spec fn contract_5(launch: Launch, q: &Buf, k: &Buf, c: &Buf, s: &Buf, tiles: u32) -> bool {
        k.len() == 64
    }
    #[doc = " The clause `c.len() == 128` of the launch contract."]
    pub open spec fn contract_6(launch: Launch, q: &Buf, k: &Buf, c: &Buf, s: &Buf, tiles: u32) -> bool {
        c.len() == 128
    }
    #[doc = " The clause `s.len() == 128` of the launch contract."]
    pub open spec fn contract_7(launch: Launch, q: &Buf, k: &Buf, c: &Buf, s: &Buf, tiles: u32) -> bool {
        s.len() == 128
    }
    #[doc = " Load from a cell of `k` at line 33 of the kernel"]
    pub open spec fn rd_0(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_0_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.k.id() && i == ((8int * ((tid as int) / 4int)) + ((tid as int) % 4int))
    }
    pub open spec fn rd_0_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Load from a cell of `k` at line 33 of the kernel"]
    pub open spec fn rd_1(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_1_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.k.id() && i == (((8int * ((tid as int) / 4int)) + ((tid as int) % 4int)) + 4int)
    }
    pub open spec fn rd_1_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Load from a cell of `c` at line 34 of the kernel"]
    pub open spec fn rd_2(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_2_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.c.id() && i == ((8int * ((tid as int) / 4int)) + (2int * ((tid as int) % 4int)))
    }
    pub open spec fn rd_2_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Load from a cell of `c` at line 34 of the kernel"]
    pub open spec fn rd_3(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_3_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.c.id() && i == (((8int * ((tid as int) / 4int)) + (2int * ((tid as int) % 4int))) + 1int)
    }
    pub open spec fn rd_3_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Load from a cell of `c` at line 34 of the kernel"]
    pub open spec fn rd_4(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_4_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.c.id() && i == (((8int * ((tid as int) / 4int)) + (2int * ((tid as int) % 4int))) + 64int)
    }
    pub open spec fn rd_4_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Load from a cell of `c` at line 34 of the kernel"]
    pub open spec fn rd_5(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_5_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.c.id() && i == (((8int * ((tid as int) / 4int)) + (2int * ((tid as int) % 4int))) + 65int)
    }
    pub open spec fn rd_5_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Asynchronous copy, while it is in flight, to a cell of `sq` at line 36 of the kernel"]
    pub open spec fn wr_6(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        exists | r: int | #![trigger self.wr_6_at(l, tid, r)]
        self.wr_6_at(l, tid, r) && cp == 0 && (2int * (r as int)) <= bp && bp <= (2int * (r as int)) && buf == self.sq.id() && i == (4int * (tid as int))
    }
    pub open spec fn wr_6_at(&self, l: Launch, tid: nat, r: int) -> bool {
        0int <= r && r < (self.tiles as int)
    }
    #[doc = " Asynchronous copy, while it is in flight, from a cell of `q` at line 36 of the kernel"]
    pub open spec fn rd_7(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        exists | r: int | #![trigger self.rd_7_at(l, tid, r)]
        self.rd_7_at(l, tid, r) && cp == 0 && (2int * (r as int)) <= bp && bp <= (2int * (r as int)) && buf == self.q.id() && i == ((4int * (tid as int)) + (128int * (r as int)))
    }
    pub open spec fn rd_7_at(&self, l: Launch, tid: nat, r: int) -> bool {
        0int <= r && r < (self.tiles as int)
    }
    #[doc = " Asynchronous copy, while it is in flight, to a cell of `sq` at line 36 of the kernel"]
    pub open spec fn wr_8(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        exists | r: int | #![trigger self.wr_8_at(l, tid, r)]
        self.wr_8_at(l, tid, r) && cp == 0 && (2int * (r as int)) <= bp && bp <= (2int * (r as int)) && buf == self.sq.id() && i == ((4int * (tid as int)) + 1int)
    }
    pub open spec fn wr_8_at(&self, l: Launch, tid: nat, r: int) -> bool {
        0int <= r && r < (self.tiles as int)
    }
    #[doc = " Asynchronous copy, while it is in flight, from a cell of `q` at line 36 of the kernel"]
    pub open spec fn rd_9(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        exists | r: int | #![trigger self.rd_9_at(l, tid, r)]
        self.rd_9_at(l, tid, r) && cp == 0 && (2int * (r as int)) <= bp && bp <= (2int * (r as int)) && buf == self.q.id() && i == (((4int * (tid as int)) + (128int * (r as int))) + 1int)
    }
    pub open spec fn rd_9_at(&self, l: Launch, tid: nat, r: int) -> bool {
        0int <= r && r < (self.tiles as int)
    }
    #[doc = " Asynchronous copy, while it is in flight, to a cell of `sq` at line 36 of the kernel"]
    pub open spec fn wr_10(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        exists | r: int | #![trigger self.wr_10_at(l, tid, r)]
        self.wr_10_at(l, tid, r) && cp == 0 && (2int * (r as int)) <= bp && bp <= (2int * (r as int)) && buf == self.sq.id() && i == ((4int * (tid as int)) + 2int)
    }
    pub open spec fn wr_10_at(&self, l: Launch, tid: nat, r: int) -> bool {
        0int <= r && r < (self.tiles as int)
    }
    #[doc = " Asynchronous copy, while it is in flight, from a cell of `q` at line 36 of the kernel"]
    pub open spec fn rd_11(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        exists | r: int | #![trigger self.rd_11_at(l, tid, r)]
        self.rd_11_at(l, tid, r) && cp == 0 && (2int * (r as int)) <= bp && bp <= (2int * (r as int)) && buf == self.q.id() && i == (((4int * (tid as int)) + (128int * (r as int))) + 2int)
    }
    pub open spec fn rd_11_at(&self, l: Launch, tid: nat, r: int) -> bool {
        0int <= r && r < (self.tiles as int)
    }
    #[doc = " Asynchronous copy, while it is in flight, to a cell of `sq` at line 36 of the kernel"]
    pub open spec fn wr_12(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        exists | r: int | #![trigger self.wr_12_at(l, tid, r)]
        self.wr_12_at(l, tid, r) && cp == 0 && (2int * (r as int)) <= bp && bp <= (2int * (r as int)) && buf == self.sq.id() && i == ((4int * (tid as int)) + 3int)
    }
    pub open spec fn wr_12_at(&self, l: Launch, tid: nat, r: int) -> bool {
        0int <= r && r < (self.tiles as int)
    }
    #[doc = " Asynchronous copy, while it is in flight, from a cell of `q` at line 36 of the kernel"]
    pub open spec fn rd_13(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        exists | r: int | #![trigger self.rd_13_at(l, tid, r)]
        self.rd_13_at(l, tid, r) && cp == 0 && (2int * (r as int)) <= bp && bp <= (2int * (r as int)) && buf == self.q.id() && i == (((4int * (tid as int)) + (128int * (r as int))) + 3int)
    }
    pub open spec fn rd_13_at(&self, l: Launch, tid: nat, r: int) -> bool {
        0int <= r && r < (self.tiles as int)
    }
    #[doc = " Load from a cell of `sq` at line 40 of the kernel"]
    pub open spec fn rd_14(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        exists | r: int | #![trigger self.rd_14_at(l, tid, r)]
        self.rd_14_at(l, tid, r) && cp == 0 && bp == ((2int * (r as int)) + 1int) && wp == 0int && buf == self.sq.id() && i == ((8int * ((tid as int) / 4int)) + ((tid as int) % 4int))
    }
    pub open spec fn rd_14_at(&self, l: Launch, tid: nat, r: int) -> bool {
        0int <= r && r < (self.tiles as int)
    }
    #[doc = " Load from a cell of `sq` at line 40 of the kernel"]
    pub open spec fn rd_15(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        exists | r: int | #![trigger self.rd_15_at(l, tid, r)]
        self.rd_15_at(l, tid, r) && cp == 0 && bp == ((2int * (r as int)) + 1int) && wp == 0int && buf == self.sq.id() && i == (((8int * ((tid as int) / 4int)) + ((tid as int) % 4int)) + 64int)
    }
    pub open spec fn rd_15_at(&self, l: Launch, tid: nat, r: int) -> bool {
        0int <= r && r < (self.tiles as int)
    }
    #[doc = " Load from a cell of `sq` at line 40 of the kernel"]
    pub open spec fn rd_16(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        exists | r: int | #![trigger self.rd_16_at(l, tid, r)]
        self.rd_16_at(l, tid, r) && cp == 0 && bp == ((2int * (r as int)) + 1int) && wp == 0int && buf == self.sq.id() && i == (((8int * ((tid as int) / 4int)) + ((tid as int) % 4int)) + 4int)
    }
    pub open spec fn rd_16_at(&self, l: Launch, tid: nat, r: int) -> bool {
        0int <= r && r < (self.tiles as int)
    }
    #[doc = " Load from a cell of `sq` at line 40 of the kernel"]
    pub open spec fn rd_17(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        exists | r: int | #![trigger self.rd_17_at(l, tid, r)]
        self.rd_17_at(l, tid, r) && cp == 0 && bp == ((2int * (r as int)) + 1int) && wp == 0int && buf == self.sq.id() && i == (((8int * ((tid as int) / 4int)) + ((tid as int) % 4int)) + 68int)
    }
    pub open spec fn rd_17_at(&self, l: Launch, tid: nat, r: int) -> bool {
        0int <= r && r < (self.tiles as int)
    }
    #[doc = " Store to a cell of `s` at line 44 of the kernel"]
    pub open spec fn wr_18(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_18_at(l, tid) && cp == 0 && bp == (2int * (self.tiles as int)) && wp == 0int && buf == self.s.id() && i == ((8int * ((tid as int) / 4int)) + (2int * ((tid as int) % 4int)))
    }
    pub open spec fn wr_18_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Store to a cell of `s` at line 45 of the kernel"]
    pub open spec fn wr_19(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_19_at(l, tid) && cp == 0 && bp == (2int * (self.tiles as int)) && wp == 0int && buf == self.s.id() && i == (((8int * ((tid as int) / 4int)) + (2int * ((tid as int) % 4int))) + 1int)
    }
    pub open spec fn wr_19_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Store to a cell of `s` at line 46 of the kernel"]
    pub open spec fn wr_20(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_20_at(l, tid) && cp == 0 && bp == (2int * (self.tiles as int)) && wp == 0int && buf == self.s.id() && i == (((8int * ((tid as int) / 4int)) + (2int * ((tid as int) % 4int))) + 64int)
    }
    pub open spec fn wr_20_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Store to a cell of `s` at line 47 of the kernel"]
    pub open spec fn wr_21(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_21_at(l, tid) && cp == 0 && bp == (2int * (self.tiles as int)) && wp == 0int && buf == self.s.id() && i == (((8int * ((tid as int) / 4int)) + (2int * ((tid as int) % 4int))) + 65int)
    }
    pub open spec fn wr_21_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    pub proof fn race_6_6(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_6_at(l, t1, p_r), self.wr_6_at(l, t2, q_r), (4int * (t1 as int)) == (4int * (t2 as int)), (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 and the copy at line 36 can be in flight on the same cell of `sq` from two threads at the same time")]
        assert (false);
    }
    pub proof fn race_6_8(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_6_at(l, t1, p_r), self.wr_8_at(l, t2, q_r), (4int * (t1 as int)) == ((4int * (t2 as int)) + 1int), (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 and the copy at line 36 can be in flight on the same cell of `sq` from two threads at the same time")]
        assert (false);
    }
    pub proof fn race_6_10(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_6_at(l, t1, p_r), self.wr_10_at(l, t2, q_r), (4int * (t1 as int)) == ((4int * (t2 as int)) + 2int), (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 and the copy at line 36 can be in flight on the same cell of `sq` from two threads at the same time")]
        assert (false);
    }
    pub proof fn race_6_12(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_6_at(l, t1, p_r), self.wr_12_at(l, t2, q_r), (4int * (t1 as int)) == ((4int * (t2 as int)) + 3int), (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 and the copy at line 36 can be in flight on the same cell of `sq` from two threads at the same time")]
        assert (false);
    }
    pub proof fn race_6_14(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_6_at(l, t1, p_r), self.rd_14_at(l, t2, q_r), (4int * (t1 as int)) == ((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)), (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 is in flight to a cell of `sq` that the load at line 40 can touch from another thread")]
        assert (false);
    }
    pub proof fn race_6_15(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_6_at(l, t1, p_r), self.rd_15_at(l, t2, q_r), (4int * (t1 as int)) == (((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) + 64int), (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 is in flight to a cell of `sq` that the load at line 40 can touch from another thread")]
        assert (false);
    }
    pub proof fn race_6_16(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_6_at(l, t1, p_r), self.rd_16_at(l, t2, q_r), (4int * (t1 as int)) == (((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) + 4int), (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 is in flight to a cell of `sq` that the load at line 40 can touch from another thread")]
        assert (false);
    }
    pub proof fn race_6_17(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_6_at(l, t1, p_r), self.rd_17_at(l, t2, q_r), (4int * (t1 as int)) == (((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) + 68int), (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 is in flight to a cell of `sq` that the load at line 40 can touch from another thread")]
        assert (false);
    }
    pub proof fn race_8_8(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_8_at(l, t1, p_r), self.wr_8_at(l, t2, q_r), ((4int * (t1 as int)) + 1int) == ((4int * (t2 as int)) + 1int), (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 and the copy at line 36 can be in flight on the same cell of `sq` from two threads at the same time")]
        assert (false);
    }
    pub proof fn race_8_10(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_8_at(l, t1, p_r), self.wr_10_at(l, t2, q_r), ((4int * (t1 as int)) + 1int) == ((4int * (t2 as int)) + 2int), (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 and the copy at line 36 can be in flight on the same cell of `sq` from two threads at the same time")]
        assert (false);
    }
    pub proof fn race_8_12(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_8_at(l, t1, p_r), self.wr_12_at(l, t2, q_r), ((4int * (t1 as int)) + 1int) == ((4int * (t2 as int)) + 3int), (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 and the copy at line 36 can be in flight on the same cell of `sq` from two threads at the same time")]
        assert (false);
    }
    pub proof fn race_8_14(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_8_at(l, t1, p_r), self.rd_14_at(l, t2, q_r), ((4int * (t1 as int)) + 1int) == ((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)), (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 is in flight to a cell of `sq` that the load at line 40 can touch from another thread")]
        assert (false);
    }
    pub proof fn race_8_15(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_8_at(l, t1, p_r), self.rd_15_at(l, t2, q_r), ((4int * (t1 as int)) + 1int) == (((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) + 64int), (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 is in flight to a cell of `sq` that the load at line 40 can touch from another thread")]
        assert (false);
    }
    pub proof fn race_8_16(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_8_at(l, t1, p_r), self.rd_16_at(l, t2, q_r), ((4int * (t1 as int)) + 1int) == (((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) + 4int), (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 is in flight to a cell of `sq` that the load at line 40 can touch from another thread")]
        assert (false);
    }
    pub proof fn race_8_17(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_8_at(l, t1, p_r), self.rd_17_at(l, t2, q_r), ((4int * (t1 as int)) + 1int) == (((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) + 68int), (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 is in flight to a cell of `sq` that the load at line 40 can touch from another thread")]
        assert (false);
    }
    pub proof fn race_10_10(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_10_at(l, t1, p_r), self.wr_10_at(l, t2, q_r), ((4int * (t1 as int)) + 2int) == ((4int * (t2 as int)) + 2int), (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 and the copy at line 36 can be in flight on the same cell of `sq` from two threads at the same time")]
        assert (false);
    }
    pub proof fn race_10_12(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_10_at(l, t1, p_r), self.wr_12_at(l, t2, q_r), ((4int * (t1 as int)) + 2int) == ((4int * (t2 as int)) + 3int), (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 and the copy at line 36 can be in flight on the same cell of `sq` from two threads at the same time")]
        assert (false);
    }
    pub proof fn race_10_14(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_10_at(l, t1, p_r), self.rd_14_at(l, t2, q_r), ((4int * (t1 as int)) + 2int) == ((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)), (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 is in flight to a cell of `sq` that the load at line 40 can touch from another thread")]
        assert (false);
    }
    pub proof fn race_10_15(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_10_at(l, t1, p_r), self.rd_15_at(l, t2, q_r), ((4int * (t1 as int)) + 2int) == (((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) + 64int), (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 is in flight to a cell of `sq` that the load at line 40 can touch from another thread")]
        assert (false);
    }
    pub proof fn race_10_16(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_10_at(l, t1, p_r), self.rd_16_at(l, t2, q_r), ((4int * (t1 as int)) + 2int) == (((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) + 4int), (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 is in flight to a cell of `sq` that the load at line 40 can touch from another thread")]
        assert (false);
    }
    pub proof fn race_10_17(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_10_at(l, t1, p_r), self.rd_17_at(l, t2, q_r), ((4int * (t1 as int)) + 2int) == (((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) + 68int), (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 is in flight to a cell of `sq` that the load at line 40 can touch from another thread")]
        assert (false);
    }
    pub proof fn race_12_12(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_12_at(l, t1, p_r), self.wr_12_at(l, t2, q_r), ((4int * (t1 as int)) + 3int) == ((4int * (t2 as int)) + 3int), (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 and the copy at line 36 can be in flight on the same cell of `sq` from two threads at the same time")]
        assert (false);
    }
    pub proof fn race_12_14(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_12_at(l, t1, p_r), self.rd_14_at(l, t2, q_r), ((4int * (t1 as int)) + 3int) == ((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)), (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 is in flight to a cell of `sq` that the load at line 40 can touch from another thread")]
        assert (false);
    }
    pub proof fn race_12_15(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_12_at(l, t1, p_r), self.rd_15_at(l, t2, q_r), ((4int * (t1 as int)) + 3int) == (((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) + 64int), (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 is in flight to a cell of `sq` that the load at line 40 can touch from another thread")]
        assert (false);
    }
    pub proof fn race_12_16(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_12_at(l, t1, p_r), self.rd_16_at(l, t2, q_r), ((4int * (t1 as int)) + 3int) == (((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) + 4int), (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 is in flight to a cell of `sq` that the load at line 40 can touch from another thread")]
        assert (false);
    }
    pub proof fn race_12_17(&self, l: Launch, t1: nat, t2: nat, p_r: int, q_r: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_12_at(l, t1, p_r), self.rd_17_at(l, t2, q_r), ((4int * (t1 as int)) + 3int) == (((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) + 68int), (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)),
        ensures false, {
        #[verifier::custom_err("data race: the copy at line 36 is in flight to a cell of `sq` that the load at line 40 can touch from another thread")]
        assert (false);
    }
    pub proof fn race_18_18(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_18_at(l, t1), self.wr_18_at(l, t2), ((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) == ((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))), (2int * (self.tiles as int)) == (2int * (self.tiles as int)), (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 44 and the store at line 44 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_18_18(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_18_at(l1, t1), self.wr_18_at(l2, t2), ((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) == ((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 44 and the store at line 44 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_18_19(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_18_at(l, t1), self.wr_19_at(l, t2), ((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 1int), (2int * (self.tiles as int)) == (2int * (self.tiles as int)), (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 44 and the store at line 45 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_18_19(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_18_at(l1, t1), self.wr_19_at(l2, t2), ((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 1int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 44 and the store at line 45 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_18_20(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_18_at(l, t1), self.wr_20_at(l, t2), ((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 64int), (2int * (self.tiles as int)) == (2int * (self.tiles as int)), (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 44 and the store at line 46 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_18_20(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_18_at(l1, t1), self.wr_20_at(l2, t2), ((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 64int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 44 and the store at line 46 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_18_21(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_18_at(l, t1), self.wr_21_at(l, t2), ((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 65int), (2int * (self.tiles as int)) == (2int * (self.tiles as int)), (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 44 and the store at line 47 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_18_21(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_18_at(l1, t1), self.wr_21_at(l2, t2), ((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 65int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 44 and the store at line 47 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_19_19(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_19_at(l, t1), self.wr_19_at(l, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 1int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 1int), (2int * (self.tiles as int)) == (2int * (self.tiles as int)), (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 45 and the store at line 45 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_19_19(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_19_at(l1, t1), self.wr_19_at(l2, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 1int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 1int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 45 and the store at line 45 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_19_20(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_19_at(l, t1), self.wr_20_at(l, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 1int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 64int), (2int * (self.tiles as int)) == (2int * (self.tiles as int)), (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 45 and the store at line 46 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_19_20(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_19_at(l1, t1), self.wr_20_at(l2, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 1int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 64int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 45 and the store at line 46 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_19_21(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_19_at(l, t1), self.wr_21_at(l, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 1int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 65int), (2int * (self.tiles as int)) == (2int * (self.tiles as int)), (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 45 and the store at line 47 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_19_21(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_19_at(l1, t1), self.wr_21_at(l2, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 1int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 65int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 45 and the store at line 47 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_20_20(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_20_at(l, t1), self.wr_20_at(l, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 64int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 64int), (2int * (self.tiles as int)) == (2int * (self.tiles as int)), (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 46 and the store at line 46 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_20_20(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_20_at(l1, t1), self.wr_20_at(l2, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 64int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 64int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 46 and the store at line 46 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_20_21(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_20_at(l, t1), self.wr_21_at(l, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 64int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 65int), (2int * (self.tiles as int)) == (2int * (self.tiles as int)), (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 46 and the store at line 47 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_20_21(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_20_at(l1, t1), self.wr_21_at(l2, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 64int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 65int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 46 and the store at line 47 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_21_21(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_21_at(l, t1), self.wr_21_at(l, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 65int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 65int), (2int * (self.tiles as int)) == (2int * (self.tiles as int)), (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 47 and the store at line 47 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_21_21(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_21_at(l1, t1), self.wr_21_at(l2, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 65int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 65int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 47 and the store at line 47 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    #[doc = " No thread stores to `c`: the kernel has no store to it."]
    pub proof fn quiet__c(&self)
        ensures forall | l: Launch, cp: nat, bp: nat, wp: nat, t: nat, i: int | #![trigger self.wr(l, cp, bp, wp, t, self.c.id(), i)]
    !self.pre(l) || !self.wr(l, cp, bp, wp, t, self.c.id(), i), {}
    #[doc = " No thread stores to `k`: the kernel has no store to it."]
    pub proof fn quiet__k(&self)
        ensures forall | l: Launch, cp: nat, bp: nat, wp: nat, t: nat, i: int | #![trigger self.wr(l, cp, bp, wp, t, self.k.id(), i)]
    !self.pre(l) || !self.wr(l, cp, bp, wp, t, self.k.id(), i), {}
    #[doc = " No thread stores to `q`: the kernel has no store to it."]
    pub proof fn quiet__q(&self)
        ensures forall | l: Launch, cp: nat, bp: nat, wp: nat, t: nat, i: int | #![trigger self.wr(l, cp, bp, wp, t, self.q.id(), i)]
    !self.pre(l) || !self.wr(l, cp, bp, wp, t, self.q.id(), i), {}
    #[doc = " No other lane of the warp stores to a cell of `sq` in another warp phase of the block phase in which a thread loads it: every store to `sq` is an asynchronous copy, which is declared in every warp phase, and the load races with none."]
    pub proof fn undisturbed__sq(&self, st: State < Self >, i: int)
        requires st.kernel == *self, st.launch.wf(), self.pre(st.launch), st.tid < st.launch.bdim, st.block_phases_only(), self.rd(st.launch, st.cphase, st.bphase, st.wphase, st.tid, self.sq.id(), i),
        ensures st.undisturbed(self.sq.id(), i), {
        let l = st.launch;
        let c = st.cphase;
        let b = st.bphase;
        let w = st.wphase;
        assert forall | t2: nat, q2: nat | t2 < l.bdim && t2 != st.tid && q2 != w implies! #[trigger]
        self.wr(l, c, b, q2, t2, self.sq.id(), i) by {
            if self.wr(l, c, b, q2, t2, self.sq.id(), i) {
                assert (self.wr(l, c, b, w, t2, self.sq.id(), i));
                self.race_free(l, t2, c, b, w, st.tid, c, b, w, self.sq.id(), i);
            }
        }
    }
    #[doc = r" The event at position `k` of the block schedule."]
    pub open spec fn bsched_at(&self, l: Launch, k: int) -> BlockEv {
        if k < ((3int * (self.tiles as int)) + 1int) {
            if k == (self.tiles as int) * 3int {
                BlockEv::Guard(false)
            } else if k % 3int == 0int {
                BlockEv::Guard(true)
            } else {
                let r: int = 0int + k / 3int;
                if (k % 3int - 1int) < 1int {
                    BlockEv::Sync
                } else if (k % 3int - 1int) < 2int {
                    BlockEv::Sync
                } else {
                    BlockEv::Sync
                }
            }
        } else {
            BlockEv::Sync
        }
    }
    #[doc = r" The event at position `k` of the schedule of warp `warp`."]
    pub open spec fn wsched_at(&self, l: Launch, warp: nat, k: int) -> WarpEv {
        if k < (5int * (self.tiles as int)) {
            {
                let r: int = 0int + k / 5int;
                if (k % 5int) < 1int {
                    WarpEv::Mma
                } else if (k % 5int) < 2int {
                    WarpEv::ShflXor
                } else if (k % 5int) < 3int {
                    WarpEv::ShflXor
                } else if (k % 5int) < 4int {
                    WarpEv::ShflXor
                } else if (k % 5int) < 5int {
                    WarpEv::ShflXor
                } else {
                    WarpEv::Sync
                }
            }
        } else {
            WarpEv::Sync
        }
    }
    #[doc = " What the store to `sq` at line 36 of the kernel stores, as a function of the storing thread and of the iteration."]
    pub open spec fn val_6(&self, l: Launch, tid: nat, r: int) -> u32 {
        l.run.grid().stable(self.q.id(), ((4int * (tid as int)) + (128int * (r as int))))
    }
    #[doc = r" The thread of that store is the only thread of its block that may store to"]
    #[doc = r" the cell in block phase `bp`: the kernel's race proof."]
    pub proof fn alone_6(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_6(l, 0, bp, 0, tid, self.sq.id(), i),
        ensures sole_writer(*self, l, 0, bp, tid, self.sq.id(), i), {
        assert (self.wr(l, 0, bp, 0, tid, self.sq.id(), i));
        assert forall | t2: nat, q2: nat | t2 < l.bdim && t2 != tid implies! #[trigger]
        self.wr(l, 0, bp, q2, t2, self.sq.id(), i) by {
            if self.wr(l, 0, bp, q2, t2, self.sq.id(), i) {
                self.race_free(l, tid, 0, bp, q2, t2, 0, bp, q2, self.sq.id(), i);
            }
        }
    }
    #[doc = r" When that block phase is over, the cell holds what the thread stored there."]
    pub proof fn held_6(&self, l: Launch, tid: nat, bp: nat, i: int, r: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_6(l, 0, bp, 0, tid, self.sq.id(), i), self.wr_6_at(l, tid, r) && bp == (2int * (r as int)) && i == (4int * (tid as int)), step(*self, l, 0, bp, self.sq.id(), i),
        ensures l.run.at(self.sq.id(), i, 0, (bp + 1) as nat) == self.val_6(l, tid, r), {
        self.alone_6(l, tid, bp, i);
        assert (self.wr(l, 0, bp, 0, tid, self.sq.id(), i));
        assert (self.mine(l, tid, bp, self.sq.id(), i, l.run.at(self.sq.id(), i, 0, (bp + 1) as nat)));
    }
    #[doc = " What the store to `sq` at line 36 of the kernel stores, as a function of the storing thread and of the iteration."]
    pub open spec fn val_8(&self, l: Launch, tid: nat, r: int) -> u32 {
        l.run.grid().stable(self.q.id(), (((4int * (tid as int)) + (128int * (r as int))) + 1int))
    }
    #[doc = r" The thread of that store is the only thread of its block that may store to"]
    #[doc = r" the cell in block phase `bp`: the kernel's race proof."]
    pub proof fn alone_8(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_8(l, 0, bp, 0, tid, self.sq.id(), i),
        ensures sole_writer(*self, l, 0, bp, tid, self.sq.id(), i), {
        assert (self.wr(l, 0, bp, 0, tid, self.sq.id(), i));
        assert forall | t2: nat, q2: nat | t2 < l.bdim && t2 != tid implies! #[trigger]
        self.wr(l, 0, bp, q2, t2, self.sq.id(), i) by {
            if self.wr(l, 0, bp, q2, t2, self.sq.id(), i) {
                self.race_free(l, tid, 0, bp, q2, t2, 0, bp, q2, self.sq.id(), i);
            }
        }
    }
    #[doc = r" When that block phase is over, the cell holds what the thread stored there."]
    pub proof fn held_8(&self, l: Launch, tid: nat, bp: nat, i: int, r: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_8(l, 0, bp, 0, tid, self.sq.id(), i), self.wr_8_at(l, tid, r) && bp == (2int * (r as int)) && i == ((4int * (tid as int)) + 1int), step(*self, l, 0, bp, self.sq.id(), i),
        ensures l.run.at(self.sq.id(), i, 0, (bp + 1) as nat) == self.val_8(l, tid, r), {
        self.alone_8(l, tid, bp, i);
        assert (self.wr(l, 0, bp, 0, tid, self.sq.id(), i));
        assert (self.mine(l, tid, bp, self.sq.id(), i, l.run.at(self.sq.id(), i, 0, (bp + 1) as nat)));
    }
    #[doc = " What the store to `sq` at line 36 of the kernel stores, as a function of the storing thread and of the iteration."]
    pub open spec fn val_10(&self, l: Launch, tid: nat, r: int) -> u32 {
        l.run.grid().stable(self.q.id(), (((4int * (tid as int)) + (128int * (r as int))) + 2int))
    }
    #[doc = r" The thread of that store is the only thread of its block that may store to"]
    #[doc = r" the cell in block phase `bp`: the kernel's race proof."]
    pub proof fn alone_10(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_10(l, 0, bp, 0, tid, self.sq.id(), i),
        ensures sole_writer(*self, l, 0, bp, tid, self.sq.id(), i), {
        assert (self.wr(l, 0, bp, 0, tid, self.sq.id(), i));
        assert forall | t2: nat, q2: nat | t2 < l.bdim && t2 != tid implies! #[trigger]
        self.wr(l, 0, bp, q2, t2, self.sq.id(), i) by {
            if self.wr(l, 0, bp, q2, t2, self.sq.id(), i) {
                self.race_free(l, tid, 0, bp, q2, t2, 0, bp, q2, self.sq.id(), i);
            }
        }
    }
    #[doc = r" When that block phase is over, the cell holds what the thread stored there."]
    pub proof fn held_10(&self, l: Launch, tid: nat, bp: nat, i: int, r: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_10(l, 0, bp, 0, tid, self.sq.id(), i), self.wr_10_at(l, tid, r) && bp == (2int * (r as int)) && i == ((4int * (tid as int)) + 2int), step(*self, l, 0, bp, self.sq.id(), i),
        ensures l.run.at(self.sq.id(), i, 0, (bp + 1) as nat) == self.val_10(l, tid, r), {
        self.alone_10(l, tid, bp, i);
        assert (self.wr(l, 0, bp, 0, tid, self.sq.id(), i));
        assert (self.mine(l, tid, bp, self.sq.id(), i, l.run.at(self.sq.id(), i, 0, (bp + 1) as nat)));
    }
    #[doc = " What the store to `sq` at line 36 of the kernel stores, as a function of the storing thread and of the iteration."]
    pub open spec fn val_12(&self, l: Launch, tid: nat, r: int) -> u32 {
        l.run.grid().stable(self.q.id(), (((4int * (tid as int)) + (128int * (r as int))) + 3int))
    }
    #[doc = r" The thread of that store is the only thread of its block that may store to"]
    #[doc = r" the cell in block phase `bp`: the kernel's race proof."]
    pub proof fn alone_12(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_12(l, 0, bp, 0, tid, self.sq.id(), i),
        ensures sole_writer(*self, l, 0, bp, tid, self.sq.id(), i), {
        assert (self.wr(l, 0, bp, 0, tid, self.sq.id(), i));
        assert forall | t2: nat, q2: nat | t2 < l.bdim && t2 != tid implies! #[trigger]
        self.wr(l, 0, bp, q2, t2, self.sq.id(), i) by {
            if self.wr(l, 0, bp, q2, t2, self.sq.id(), i) {
                self.race_free(l, tid, 0, bp, q2, t2, 0, bp, q2, self.sq.id(), i);
            }
        }
    }
    #[doc = r" When that block phase is over, the cell holds what the thread stored there."]
    pub proof fn held_12(&self, l: Launch, tid: nat, bp: nat, i: int, r: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_12(l, 0, bp, 0, tid, self.sq.id(), i), self.wr_12_at(l, tid, r) && bp == (2int * (r as int)) && i == ((4int * (tid as int)) + 3int), step(*self, l, 0, bp, self.sq.id(), i),
        ensures l.run.at(self.sq.id(), i, 0, (bp + 1) as nat) == self.val_12(l, tid, r), {
        self.alone_12(l, tid, bp, i);
        assert (self.wr(l, 0, bp, 0, tid, self.sq.id(), i));
        assert (self.mine(l, tid, bp, self.sq.id(), i, l.run.at(self.sq.id(), i, 0, (bp + 1) as nat)));
    }
    #[doc = " What the store to `s` at line 44 of the kernel stores, as a function of the storing thread."]
    pub open spec fn val_18(&self, l: Launch, tid: nat) -> u32 {
        f32_to_bits((Self::mma_0_acc(| i__: int | (l.run.grid().stable(self.q.id(), i__)), | i__: int | (l.run.grid().stable(self.k.id(), i__)), | i__: int | (l.run.grid().stable(self.c.id(), i__)), (self.tiles as int), (((tid as int)) as nat), 0)))
    }
    #[doc = r" The thread of that store is the only thread of its block that may store to"]
    #[doc = r" the cell in block phase `bp`: the kernel's race proof."]
    pub proof fn alone_18(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_18(l, 0, bp, 0, tid, self.s.id(), i),
        ensures sole_writer(*self, l, 0, bp, tid, self.s.id(), i), {
        assert (self.wr(l, 0, bp, 0, tid, self.s.id(), i));
        assert forall | t2: nat, q2: nat | t2 < l.bdim && t2 != tid implies! #[trigger]
        self.wr(l, 0, bp, q2, t2, self.s.id(), i) by {
            if self.wr(l, 0, bp, q2, t2, self.s.id(), i) {
                self.race_free(l, tid, 0, bp, 0, t2, 0, bp, q2, self.s.id(), i);
            }
        }
    }
    #[doc = r" When that block phase is over, the cell holds what the thread stored there."]
    pub proof fn held_18(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_18(l, 0, bp, 0, tid, self.s.id(), i), true, step(*self, l, 0, bp, self.s.id(), i),
        ensures l.run.at(self.s.id(), i, 0, (bp + 1) as nat) == self.val_18(l, tid), {
        self.alone_18(l, tid, bp, i);
        assert (self.wr(l, 0, bp, 0, tid, self.s.id(), i));
        assert (self.mine(l, tid, bp, self.s.id(), i, l.run.at(self.s.id(), i, 0, (bp + 1) as nat)));
    }
    #[doc = " What the store to `s` at line 45 of the kernel stores, as a function of the storing thread."]
    pub open spec fn val_19(&self, l: Launch, tid: nat) -> u32 {
        f32_to_bits((Self::mma_0_acc(| i__: int | (l.run.grid().stable(self.q.id(), i__)), | i__: int | (l.run.grid().stable(self.k.id(), i__)), | i__: int | (l.run.grid().stable(self.c.id(), i__)), (self.tiles as int), (((tid as int)) as nat), 1)))
    }
    #[doc = r" The thread of that store is the only thread of its block that may store to"]
    #[doc = r" the cell in block phase `bp`: the kernel's race proof."]
    pub proof fn alone_19(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_19(l, 0, bp, 0, tid, self.s.id(), i),
        ensures sole_writer(*self, l, 0, bp, tid, self.s.id(), i), {
        assert (self.wr(l, 0, bp, 0, tid, self.s.id(), i));
        assert forall | t2: nat, q2: nat | t2 < l.bdim && t2 != tid implies! #[trigger]
        self.wr(l, 0, bp, q2, t2, self.s.id(), i) by {
            if self.wr(l, 0, bp, q2, t2, self.s.id(), i) {
                self.race_free(l, tid, 0, bp, 0, t2, 0, bp, q2, self.s.id(), i);
            }
        }
    }
    #[doc = r" When that block phase is over, the cell holds what the thread stored there."]
    pub proof fn held_19(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_19(l, 0, bp, 0, tid, self.s.id(), i), true, step(*self, l, 0, bp, self.s.id(), i),
        ensures l.run.at(self.s.id(), i, 0, (bp + 1) as nat) == self.val_19(l, tid), {
        self.alone_19(l, tid, bp, i);
        assert (self.wr(l, 0, bp, 0, tid, self.s.id(), i));
        assert (self.mine(l, tid, bp, self.s.id(), i, l.run.at(self.s.id(), i, 0, (bp + 1) as nat)));
    }
    #[doc = " What the store to `s` at line 46 of the kernel stores, as a function of the storing thread."]
    pub open spec fn val_20(&self, l: Launch, tid: nat) -> u32 {
        f32_to_bits((Self::mma_0_acc(| i__: int | (l.run.grid().stable(self.q.id(), i__)), | i__: int | (l.run.grid().stable(self.k.id(), i__)), | i__: int | (l.run.grid().stable(self.c.id(), i__)), (self.tiles as int), (((tid as int)) as nat), 2)))
    }
    #[doc = r" The thread of that store is the only thread of its block that may store to"]
    #[doc = r" the cell in block phase `bp`: the kernel's race proof."]
    pub proof fn alone_20(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_20(l, 0, bp, 0, tid, self.s.id(), i),
        ensures sole_writer(*self, l, 0, bp, tid, self.s.id(), i), {
        assert (self.wr(l, 0, bp, 0, tid, self.s.id(), i));
        assert forall | t2: nat, q2: nat | t2 < l.bdim && t2 != tid implies! #[trigger]
        self.wr(l, 0, bp, q2, t2, self.s.id(), i) by {
            if self.wr(l, 0, bp, q2, t2, self.s.id(), i) {
                self.race_free(l, tid, 0, bp, 0, t2, 0, bp, q2, self.s.id(), i);
            }
        }
    }
    #[doc = r" When that block phase is over, the cell holds what the thread stored there."]
    pub proof fn held_20(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_20(l, 0, bp, 0, tid, self.s.id(), i), true, step(*self, l, 0, bp, self.s.id(), i),
        ensures l.run.at(self.s.id(), i, 0, (bp + 1) as nat) == self.val_20(l, tid), {
        self.alone_20(l, tid, bp, i);
        assert (self.wr(l, 0, bp, 0, tid, self.s.id(), i));
        assert (self.mine(l, tid, bp, self.s.id(), i, l.run.at(self.s.id(), i, 0, (bp + 1) as nat)));
    }
    #[doc = " What the store to `s` at line 47 of the kernel stores, as a function of the storing thread."]
    pub open spec fn val_21(&self, l: Launch, tid: nat) -> u32 {
        f32_to_bits((Self::mma_0_acc(| i__: int | (l.run.grid().stable(self.q.id(), i__)), | i__: int | (l.run.grid().stable(self.k.id(), i__)), | i__: int | (l.run.grid().stable(self.c.id(), i__)), (self.tiles as int), (((tid as int)) as nat), 3)))
    }
    #[doc = r" The thread of that store is the only thread of its block that may store to"]
    #[doc = r" the cell in block phase `bp`: the kernel's race proof."]
    pub proof fn alone_21(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_21(l, 0, bp, 0, tid, self.s.id(), i),
        ensures sole_writer(*self, l, 0, bp, tid, self.s.id(), i), {
        assert (self.wr(l, 0, bp, 0, tid, self.s.id(), i));
        assert forall | t2: nat, q2: nat | t2 < l.bdim && t2 != tid implies! #[trigger]
        self.wr(l, 0, bp, q2, t2, self.s.id(), i) by {
            if self.wr(l, 0, bp, q2, t2, self.s.id(), i) {
                self.race_free(l, tid, 0, bp, 0, t2, 0, bp, q2, self.s.id(), i);
            }
        }
    }
    #[doc = r" When that block phase is over, the cell holds what the thread stored there."]
    pub proof fn held_21(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_21(l, 0, bp, 0, tid, self.s.id(), i), true, step(*self, l, 0, bp, self.s.id(), i),
        ensures l.run.at(self.s.id(), i, 0, (bp + 1) as nat) == self.val_21(l, tid), {
        self.alone_21(l, tid, bp, i);
        assert (self.wr(l, 0, bp, 0, tid, self.s.id(), i));
        assert (self.mine(l, tid, bp, self.s.id(), i, l.run.at(self.s.id(), i, 0, (bp + 1) as nat)));
    }
    #[doc = r" What the stores of thread `tid` in block phase `bp` promise for cell (buf, i):"]
    #[doc = r" if one of them is to that cell, the cell holds the value of that store."]
    pub open spec fn mine(&self, l: Launch, tid: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        (forall | r: int | #![trigger self.wr_6_at(l, tid, r)]
            self.wr_6_at(l, tid, r) && bp == (2int * (r as int)) && buf == self.sq.id() && i == (4int * (tid as int)) ==> v == self.val_6(l, tid, r)) && (forall | r: int | #![trigger self.wr_8_at(l, tid, r)]
            self.wr_8_at(l, tid, r) && bp == (2int * (r as int)) && buf == self.sq.id() && i == ((4int * (tid as int)) + 1int) ==> v == self.val_8(l, tid, r)) && (forall | r: int | #![trigger self.wr_10_at(l, tid, r)]
            self.wr_10_at(l, tid, r) && bp == (2int * (r as int)) && buf == self.sq.id() && i == ((4int * (tid as int)) + 2int) ==> v == self.val_10(l, tid, r)) && (forall | r: int | #![trigger self.wr_12_at(l, tid, r)]
            self.wr_12_at(l, tid, r) && bp == (2int * (r as int)) && buf == self.sq.id() && i == ((4int * (tid as int)) + 3int) ==> v == self.val_12(l, tid, r)) && (self.wr_18(l, 0, bp, 0, tid, buf, i) ==> v == self.val_18(l, tid)) && (self.wr_19(l, 0, bp, 0, tid, buf, i) ==> v == self.val_19(l, tid)) && (self.wr_20(l, 0, bp, 0, tid, buf, i) ==> v == self.val_20(l, tid)) && (self.wr_21(l, 0, bp, 0, tid, buf, i) ==> v == self.val_21(l, tid))
    }
    #[doc = " A name for the cells of `s` that thread `t__` of block `b__` stores to (lines 44, 45, 46, 47 of the kernel): `assert` it to ask the postcondition of `launch` about those cells."]
    pub open spec fn s_cell(b__: nat, t__: nat) -> bool {
        true
    }
    #[doc = r" The cell on the device after the launch, for thread `t__` of block `l__`: the"]
    #[doc = r" store of the thread, the stores of earlier phases that its value was loaded"]
    #[doc = r" from, and Condition 1 between blocks. `mem0__` is the device before."]
    pub proof fn s_holds_18(&self, l__: Launch, mem0__: Device, after__: Device, t__: nat)
        requires l__.wf(), self.pre(l__), t__ < l__.bdim, block_ran(*self, l__, mem0__, after__), mem0__.allocated().contains(self.q.id()), mem0__.allocated().contains(self.k.id()), mem0__.allocated().contains(self.c.id()), mem0__.allocated().contains(self.s.id()), after__.allocated().contains(self.q.id()), after__.allocated().contains(self.k.id()), after__.allocated().contains(self.c.id()), after__.allocated().contains(self.s.id()), true,
        ensures f32_of_bits(after__.mem(self.s.id(), ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))))) == (Self::mma_0_acc(| i__: int | (mem0__.mem(self.q.id(), i__)), | i__: int | (mem0__.mem(self.k.id(), i__)), | i__: int | (mem0__.mem(self.c.id(), i__)), (self.tiles as int), (((t__ as int)) as nat), 0)), {
        assert (self.wr_18(l__, 0, (((2int * (self.tiles as int))) as nat), 0, ((t__ as int)) as nat, self.s.id(), ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int)))));
        assert (self.wr(l__, 0, (((2int * (self.tiles as int))) as nat), 0, ((t__ as int)) as nat, self.s.id(), ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int)))));
        self.alone_18(l__, ((t__ as int)) as nat, (((2int * (self.tiles as int))) as nat), ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))));
        assert (step(*self, l__, 0, (((2int * (self.tiles as int))) as nat), self.s.id(), ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int)))));
        lemma_owner_alone(*self, l__, 0, (((2int * (self.tiles as int))) as nat), 0, t__, self.s.id(), ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))));
        lemma_f32_of_its_bits((Self::mma_0_acc(| i__: int | (mem0__.mem(self.q.id(), i__)), | i__: int | (mem0__.mem(self.k.id(), i__)), | i__: int | (mem0__.mem(self.c.id(), i__)), (self.tiles as int), (((t__ as int)) as nat), 0)));
        assert ((| i__: int | (l__.run.grid().stable(self.q.id(), i__))) =~= (| i__: int | (mem0__.mem(self.q.id(), i__))));
        assert ((| i__: int | (l__.run.grid().stable(self.k.id(), i__))) =~= (| i__: int | (mem0__.mem(self.k.id(), i__))));
        assert ((| i__: int | (l__.run.grid().stable(self.c.id(), i__))) =~= (| i__: int | (mem0__.mem(self.c.id(), i__))));
    }
    #[doc = r" The cell on the device after the launch, for thread `t__` of block `l__`: the"]
    #[doc = r" store of the thread, the stores of earlier phases that its value was loaded"]
    #[doc = r" from, and Condition 1 between blocks. `mem0__` is the device before."]
    pub proof fn s_holds_19(&self, l__: Launch, mem0__: Device, after__: Device, t__: nat)
        requires l__.wf(), self.pre(l__), t__ < l__.bdim, block_ran(*self, l__, mem0__, after__), mem0__.allocated().contains(self.q.id()), mem0__.allocated().contains(self.k.id()), mem0__.allocated().contains(self.c.id()), mem0__.allocated().contains(self.s.id()), after__.allocated().contains(self.q.id()), after__.allocated().contains(self.k.id()), after__.allocated().contains(self.c.id()), after__.allocated().contains(self.s.id()), true,
        ensures f32_of_bits(after__.mem(self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int))) == (Self::mma_0_acc(| i__: int | (mem0__.mem(self.q.id(), i__)), | i__: int | (mem0__.mem(self.k.id(), i__)), | i__: int | (mem0__.mem(self.c.id(), i__)), (self.tiles as int), (((t__ as int)) as nat), 1)), {
        assert (self.wr_19(l__, 0, (((2int * (self.tiles as int))) as nat), 0, ((t__ as int)) as nat, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int)));
        assert (self.wr(l__, 0, (((2int * (self.tiles as int))) as nat), 0, ((t__ as int)) as nat, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int)));
        self.alone_19(l__, ((t__ as int)) as nat, (((2int * (self.tiles as int))) as nat), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int));
        assert (step(*self, l__, 0, (((2int * (self.tiles as int))) as nat), self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int)));
        lemma_owner_alone(*self, l__, 0, (((2int * (self.tiles as int))) as nat), 0, t__, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int));
        lemma_f32_of_its_bits((Self::mma_0_acc(| i__: int | (mem0__.mem(self.q.id(), i__)), | i__: int | (mem0__.mem(self.k.id(), i__)), | i__: int | (mem0__.mem(self.c.id(), i__)), (self.tiles as int), (((t__ as int)) as nat), 1)));
        assert ((| i__: int | (l__.run.grid().stable(self.q.id(), i__))) =~= (| i__: int | (mem0__.mem(self.q.id(), i__))));
        assert ((| i__: int | (l__.run.grid().stable(self.k.id(), i__))) =~= (| i__: int | (mem0__.mem(self.k.id(), i__))));
        assert ((| i__: int | (l__.run.grid().stable(self.c.id(), i__))) =~= (| i__: int | (mem0__.mem(self.c.id(), i__))));
    }
    #[doc = r" The cell on the device after the launch, for thread `t__` of block `l__`: the"]
    #[doc = r" store of the thread, the stores of earlier phases that its value was loaded"]
    #[doc = r" from, and Condition 1 between blocks. `mem0__` is the device before."]
    pub proof fn s_holds_20(&self, l__: Launch, mem0__: Device, after__: Device, t__: nat)
        requires l__.wf(), self.pre(l__), t__ < l__.bdim, block_ran(*self, l__, mem0__, after__), mem0__.allocated().contains(self.q.id()), mem0__.allocated().contains(self.k.id()), mem0__.allocated().contains(self.c.id()), mem0__.allocated().contains(self.s.id()), after__.allocated().contains(self.q.id()), after__.allocated().contains(self.k.id()), after__.allocated().contains(self.c.id()), after__.allocated().contains(self.s.id()), true,
        ensures f32_of_bits(after__.mem(self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int))) == (Self::mma_0_acc(| i__: int | (mem0__.mem(self.q.id(), i__)), | i__: int | (mem0__.mem(self.k.id(), i__)), | i__: int | (mem0__.mem(self.c.id(), i__)), (self.tiles as int), (((t__ as int)) as nat), 2)), {
        assert (self.wr_20(l__, 0, (((2int * (self.tiles as int))) as nat), 0, ((t__ as int)) as nat, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int)));
        assert (self.wr(l__, 0, (((2int * (self.tiles as int))) as nat), 0, ((t__ as int)) as nat, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int)));
        self.alone_20(l__, ((t__ as int)) as nat, (((2int * (self.tiles as int))) as nat), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int));
        assert (step(*self, l__, 0, (((2int * (self.tiles as int))) as nat), self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int)));
        lemma_owner_alone(*self, l__, 0, (((2int * (self.tiles as int))) as nat), 0, t__, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int));
        lemma_f32_of_its_bits((Self::mma_0_acc(| i__: int | (mem0__.mem(self.q.id(), i__)), | i__: int | (mem0__.mem(self.k.id(), i__)), | i__: int | (mem0__.mem(self.c.id(), i__)), (self.tiles as int), (((t__ as int)) as nat), 2)));
        assert ((| i__: int | (l__.run.grid().stable(self.q.id(), i__))) =~= (| i__: int | (mem0__.mem(self.q.id(), i__))));
        assert ((| i__: int | (l__.run.grid().stable(self.k.id(), i__))) =~= (| i__: int | (mem0__.mem(self.k.id(), i__))));
        assert ((| i__: int | (l__.run.grid().stable(self.c.id(), i__))) =~= (| i__: int | (mem0__.mem(self.c.id(), i__))));
    }
    #[doc = r" The cell on the device after the launch, for thread `t__` of block `l__`: the"]
    #[doc = r" store of the thread, the stores of earlier phases that its value was loaded"]
    #[doc = r" from, and Condition 1 between blocks. `mem0__` is the device before."]
    pub proof fn s_holds_21(&self, l__: Launch, mem0__: Device, after__: Device, t__: nat)
        requires l__.wf(), self.pre(l__), t__ < l__.bdim, block_ran(*self, l__, mem0__, after__), mem0__.allocated().contains(self.q.id()), mem0__.allocated().contains(self.k.id()), mem0__.allocated().contains(self.c.id()), mem0__.allocated().contains(self.s.id()), after__.allocated().contains(self.q.id()), after__.allocated().contains(self.k.id()), after__.allocated().contains(self.c.id()), after__.allocated().contains(self.s.id()), true,
        ensures f32_of_bits(after__.mem(self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int))) == (Self::mma_0_acc(| i__: int | (mem0__.mem(self.q.id(), i__)), | i__: int | (mem0__.mem(self.k.id(), i__)), | i__: int | (mem0__.mem(self.c.id(), i__)), (self.tiles as int), (((t__ as int)) as nat), 3)), {
        assert (self.wr_21(l__, 0, (((2int * (self.tiles as int))) as nat), 0, ((t__ as int)) as nat, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int)));
        assert (self.wr(l__, 0, (((2int * (self.tiles as int))) as nat), 0, ((t__ as int)) as nat, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int)));
        self.alone_21(l__, ((t__ as int)) as nat, (((2int * (self.tiles as int))) as nat), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int));
        assert (step(*self, l__, 0, (((2int * (self.tiles as int))) as nat), self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int)));
        lemma_owner_alone(*self, l__, 0, (((2int * (self.tiles as int))) as nat), 0, t__, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int));
        lemma_f32_of_its_bits((Self::mma_0_acc(| i__: int | (mem0__.mem(self.q.id(), i__)), | i__: int | (mem0__.mem(self.k.id(), i__)), | i__: int | (mem0__.mem(self.c.id(), i__)), (self.tiles as int), (((t__ as int)) as nat), 3)));
        assert ((| i__: int | (l__.run.grid().stable(self.q.id(), i__))) =~= (| i__: int | (mem0__.mem(self.q.id(), i__))));
        assert ((| i__: int | (l__.run.grid().stable(self.k.id(), i__))) =~= (| i__: int | (mem0__.mem(self.k.id(), i__))));
        assert ((| i__: int | (l__.run.grid().stable(self.c.id(), i__))) =~= (| i__: int | (mem0__.mem(self.c.id(), i__))));
    }
    #[doc(hidden)]
    pub open spec fn s_other__(b__: nat, t__: nat) -> bool {
        true
    }
    #[doc = " What cell `i` of the tile that the threads of the block stage in `sq` with the copy at line 36 holds when the block has left the block phase of that copy: the cell of `q` at the same place, whichever thread's copy the cell is in. A load from the tile uses it at its own cell."]
    pub proof fn tile_6(&self, l: Launch, i: int, r: int)
        requires l.wf(), self.pre(l), 0int <= r, r < (self.tiles as int), #![verifier::custom_err("the kernel inference takes what a thread loads from `sq` to be what the copy at line 36 carried there; that the cell is one of those that the copies of the threads of the block stage could not be shown")]
    0int <= i, #![verifier::custom_err("the kernel inference takes what a thread loads from `sq` to be what the copy at line 36 carried there; that the cell is one of those that the copies of the threads of the block stage could not be shown")]
    i < (4int * (l.bdim as int)), step(*self, l, 0, ((2int * (r as int))) as nat, self.sq.id(), i),
        ensures (l.run.at(self.sq.id(), i, 0, (((2int * (r as int))) + 1) as nat) as int) == (l.run.grid().stable(self.q.id(), ((128int * (r as int)) + i)) as int), {
        let tid: nat = (i / 4int) as nat;
        if i % 4int == 0 {
            #[verifier::custom_err("the kernel inference takes a cell of `sq` to hold what the copy at line 36 carried there, once the block has left the block phase of that copy; that a thread of the block executes the copy that the cell is in could not be shown")]
            assert (self.wr_6_at(l, tid, (r as int)));
            #[verifier::custom_err("the kernel inference takes a cell of `sq` to hold what the copy at line 36 carried there, once the block has left the block phase of that copy; that a thread of the block executes the copy that the cell is in could not be shown")]
            assert (self.wr_6(l, 0, ((2int * (r as int))) as nat, 0, tid, self.sq.id(), i));
            self.held_6(l, tid, ((2int * (r as int))) as nat, i, (r as int));
        }
        if i % 4int == 1 {
            #[verifier::custom_err("the kernel inference takes a cell of `sq` to hold what the copy at line 36 carried there, once the block has left the block phase of that copy; that a thread of the block executes the copy that the cell is in could not be shown")]
            assert (self.wr_8_at(l, tid, (r as int)));
            #[verifier::custom_err("the kernel inference takes a cell of `sq` to hold what the copy at line 36 carried there, once the block has left the block phase of that copy; that a thread of the block executes the copy that the cell is in could not be shown")]
            assert (self.wr_8(l, 0, ((2int * (r as int))) as nat, 0, tid, self.sq.id(), i));
            self.held_8(l, tid, ((2int * (r as int))) as nat, i, (r as int));
        }
        if i % 4int == 2 {
            #[verifier::custom_err("the kernel inference takes a cell of `sq` to hold what the copy at line 36 carried there, once the block has left the block phase of that copy; that a thread of the block executes the copy that the cell is in could not be shown")]
            assert (self.wr_10_at(l, tid, (r as int)));
            #[verifier::custom_err("the kernel inference takes a cell of `sq` to hold what the copy at line 36 carried there, once the block has left the block phase of that copy; that a thread of the block executes the copy that the cell is in could not be shown")]
            assert (self.wr_10(l, 0, ((2int * (r as int))) as nat, 0, tid, self.sq.id(), i));
            self.held_10(l, tid, ((2int * (r as int))) as nat, i, (r as int));
        }
        if i % 4int == 3 {
            #[verifier::custom_err("the kernel inference takes a cell of `sq` to hold what the copy at line 36 carried there, once the block has left the block phase of that copy; that a thread of the block executes the copy that the cell is in could not be shown")]
            assert (self.wr_12_at(l, tid, (r as int)));
            #[verifier::custom_err("the kernel inference takes a cell of `sq` to hold what the copy at line 36 carried there, once the block has left the block phase of that copy; that a thread of the block executes the copy that the cell is in could not be shown")]
            assert (self.wr_12(l, 0, ((2int * (r as int))) as nat, 0, tid, self.sq.id(), i));
            self.held_12(l, tid, ((2int * (r as int))) as nat, i, (r as int));
        }
    }
    #[doc = " Word `slot__` of what thread `tid__` supplies as A and B to the multiply-accumulate at line 41 of the kernel, in the iteration in which the loop variable is `v__`: registers 0 to 3 of A, 4 and 5 of B. A buffer is a function of the cell."]
    pub open spec fn mma_0_ab(q: spec_fn(int) -> u32, k: spec_fn(int) -> u32, c: spec_fn(int) -> u32, v__: int, tid__: nat, slot__: nat) -> u32 {
        if slot__ == 0 {
            q((((128int * (v__ as int)) + (8int * ((tid__ as int) / 4int))) + ((tid__ as int) % 4int)))
        } else if slot__ == 1 {
            q(((((128int * (v__ as int)) + (8int * ((tid__ as int) / 4int))) + ((tid__ as int) % 4int)) + 64int))
        } else if slot__ == 2 {
            q(((((128int * (v__ as int)) + (8int * ((tid__ as int) / 4int))) + ((tid__ as int) % 4int)) + 4int))
        } else if slot__ == 3 {
            q(((((128int * (v__ as int)) + (8int * ((tid__ as int) / 4int))) + ((tid__ as int) % 4int)) + 68int))
        } else if slot__ == 4 {
            k(((8int * ((tid__ as int) / 4int)) + ((tid__ as int) % 4int)))
        } else {
            k((((8int * ((tid__ as int) / 4int)) + ((tid__ as int) % 4int)) + 4int))
        }
    }
    #[doc = " Element `e__` of what the register `acc` of thread `tid__` holds before the loop."]
    pub open spec fn mma_0_init(q: spec_fn(int) -> u32, k: spec_fn(int) -> u32, c: spec_fn(int) -> u32, tid__: nat, e__: nat) -> f32 {
        if e__ == 0 {
            f32_of_bits(c(((8int * ((tid__ as int) / 4int)) + (2int * ((tid__ as int) % 4int)))))
        } else if e__ == 1 {
            f32_of_bits(c((((8int * ((tid__ as int) / 4int)) + (2int * ((tid__ as int) % 4int))) + 1int)))
        } else if e__ == 2 {
            f32_of_bits(c((((8int * ((tid__ as int) / 4int)) + (2int * ((tid__ as int) % 4int))) + 64int)))
        } else {
            f32_of_bits(c((((8int * ((tid__ as int) / 4int)) + (2int * ((tid__ as int) % 4int))) + 65int)))
        }
    }
    #[doc = " Element `e__` of what the register `acc` of thread `tid__` holds at the head of the iteration in which the loop variable is `v__` (and after the loop, with the value the variable has then): what it held before the loop, then what the iteration before assigned to it last, the thread's fragment of what the multiply-accumulate at line 41 computed by the factor of the row."]
    #[verifier::opaque]
    pub open spec fn mma_0_acc(q: spec_fn(int) -> u32, k: spec_fn(int) -> u32, c: spec_fn(int) -> u32, v__: int, tid__: nat, e__: nat) -> f32
        decreases v__ - 0int, 1int {
        if v__ <= 0int {
            Self::mma_0_init(q, k, c, tid__, e__)
        } else if e__ == 0 {
            fmul(Self::mma_0_frag(q, k, c, v__ - 1, tid__, 0), fexp2(fsub(Self::m0_at(q, k, c, v__ - 1, tid__), Self::m0_at(q, k, c, v__, tid__))))
        } else if e__ == 1 {
            fmul(Self::mma_0_frag(q, k, c, v__ - 1, tid__, 1), fexp2(fsub(Self::m0_at(q, k, c, v__ - 1, tid__), Self::m0_at(q, k, c, v__, tid__))))
        } else if e__ == 2 {
            fmul(Self::mma_0_frag(q, k, c, v__ - 1, tid__, 2), fexp2(fsub(Self::m1_at(q, k, c, v__ - 1, tid__), Self::m1_at(q, k, c, v__, tid__))))
        } else {
            fmul(Self::mma_0_frag(q, k, c, v__ - 1, tid__, 3), fexp2(fsub(Self::m1_at(q, k, c, v__ - 1, tid__), Self::m1_at(q, k, c, v__, tid__))))
        }
    }
    #[doc = " Element `e__` of the fragment of thread `tid__` of what the multiply-accumulate at line 41 computes in the iteration in which the loop variable is `v__`."]
    #[verifier::opaque]
    pub open spec fn mma_0_frag(q: spec_fn(int) -> u32, k: spec_fn(int) -> u32, c: spec_fn(int) -> u32, v__: int, tid__: nat, e__: nat) -> f32
        decreases v__ - 0int, 4int {
        Self::mma_0_d(q, k, c, v__, tid__ / 32, mma_row(tid__ % 32, e__), mma_col(tid__ % 32, e__))
    }
    #[doc = " What the local `m0` of thread `tid__` holds at the head of the iteration in which the loop variable is `v__` (and after the loop): what it held before the loop, then what the iteration before assigned to it."]
    #[verifier::opaque]
    pub open spec fn m0_at(q: spec_fn(int) -> u32, k: spec_fn(int) -> u32, c: spec_fn(int) -> u32, v__: int, tid__: nat) -> f32
        decreases v__ - 0int, 0int {
        if v__ <= 0int {
            f32_of_bits(0xff80_0000)
        } else {
            fmax(Self::m0_at(q, k, c, v__ - 1, tid__), fmax(Self::shfl_1(q, k, c, v__ - 1, tid__), Self::shfl_1(q, k, c, v__ - 1, (tid__ / 32) * 32 + xor_lane(tid__ % 32, 2u32))))
        }
    }
    #[doc = " The same of the local `m1`."]
    #[verifier::opaque]
    pub open spec fn m1_at(q: spec_fn(int) -> u32, k: spec_fn(int) -> u32, c: spec_fn(int) -> u32, v__: int, tid__: nat) -> f32
        decreases v__ - 0int, 0int {
        if v__ <= 0int {
            f32_of_bits(0xff80_0000)
        } else {
            fmax(Self::m1_at(q, k, c, v__ - 1, tid__), fmax(Self::shfl_3(q, k, c, v__ - 1, tid__), Self::shfl_3(q, k, c, v__ - 1, (tid__ / 32) * 32 + xor_lane(tid__ % 32, 2u32))))
        }
    }
    #[doc = " What thread `tid__` supplies to the first shuffle of an iteration (the first of `n0`) in the iteration in which the loop variable is `v__`. A shuffle gives a lane what the lane it names supplies: this function at that lane."]
    #[verifier::opaque]
    pub open spec fn shfl_0(q: spec_fn(int) -> u32, k: spec_fn(int) -> u32, c: spec_fn(int) -> u32, v__: int, tid__: nat) -> f32
        decreases v__ - 0int, 5int {
        fmax(Self::mma_0_frag(q, k, c, v__, tid__, 0), Self::mma_0_frag(q, k, c, v__, tid__, 1))
    }
    #[doc = " What it supplies to the second (the second of `n0`)."]
    #[verifier::opaque]
    pub open spec fn shfl_1(q: spec_fn(int) -> u32, k: spec_fn(int) -> u32, c: spec_fn(int) -> u32, v__: int, tid__: nat) -> f32
        decreases v__ - 0int, 6int {
        fmax(Self::shfl_0(q, k, c, v__, tid__), Self::shfl_0(q, k, c, v__, (tid__ / 32) * 32 + xor_lane(tid__ % 32, 1u32)))
    }
    #[doc = " What it supplies to the third (the first of `n1`)."]
    #[verifier::opaque]
    pub open spec fn shfl_2(q: spec_fn(int) -> u32, k: spec_fn(int) -> u32, c: spec_fn(int) -> u32, v__: int, tid__: nat) -> f32
        decreases v__ - 0int, 5int {
        fmax(Self::mma_0_frag(q, k, c, v__, tid__, 2), Self::mma_0_frag(q, k, c, v__, tid__, 3))
    }
    #[doc = " What it supplies to the fourth (the second of `n1`)."]
    #[verifier::opaque]
    pub open spec fn shfl_3(q: spec_fn(int) -> u32, k: spec_fn(int) -> u32, c: spec_fn(int) -> u32, v__: int, tid__: nat) -> f32
        decreases v__ - 0int, 6int {
        fmax(Self::shfl_2(q, k, c, v__, tid__), Self::shfl_2(q, k, c, v__, (tid__ / 32) * 32 + xor_lane(tid__ % 32, 1u32)))
    }
    #[doc = " Word `slot__` of what thread `tid__` supplies to it in that iteration: in 6 to 9 the bits of the register."]
    pub open spec fn mma_0_word(q: spec_fn(int) -> u32, k: spec_fn(int) -> u32, c: spec_fn(int) -> u32, v__: int, tid__: nat, slot__: nat) -> u32 {
        if slot__ < 6 {
            Self::mma_0_ab(q, k, c, v__, tid__, slot__)
        } else {
            f32_to_bits(Self::mma_0_acc(q, k, c, v__, tid__, (slot__ - 6) as nat))
        }
    }
    #[doc = " Element (r__, j__) of what that multiply-accumulate computes in warp `warp__`: the device's function of row r__ of A, column j__ of B and C[r__][j__], each taken from the lane and the register that hold it (PTX's layout of the fragments). The definition is folded: a proof that needs it opens it with `reveal`."]
    #[verifier::opaque]
    pub open spec fn mma_0_d(q: spec_fn(int) -> u32, k: spec_fn(int) -> u32, c: spec_fn(int) -> u32, v__: int, warp__: nat, r__: int, j__: int) -> f32
        decreases v__ - 0int, 3int {
        mma_bf16_elem(r__, j__, Seq::new(16, | k__: int | Self::mma_0_a(q, k, c, v__, warp__, r__, k__)), Seq::new(16, | k__: int | Self::mma_0_b(q, k, c, v__, warp__, k__, j__)), Self::mma_0_c(q, k, c, v__, warp__, r__, j__))
    }
    #[doc = " Element (r__, k__) of its A: one half of a register of a lane."]
    pub open spec fn mma_0_a(q: spec_fn(int) -> u32, k: spec_fn(int) -> u32, c: spec_fn(int) -> u32, v__: int, warp__: nat, r__: int, k__: int) -> u32 {
        {
            let lane__ = ((r__ % 8) * 4 + (k__ % 8) / 2) as nat;
            let reg__ = ((if k__ >= 8 {
                        2int
                    } else {
                        0
                    }) + (if r__ >= 8 {
                        1int
                    } else {
                        0
                    })) as nat;
            half(Self::mma_0_ab(q, k, c, v__, warp__ * 32 + lane__, reg__), (k__ % 2) as nat)
        }
    }
    #[doc = " Element (k__, j__) of its B: one half of a register of a lane."]
    pub open spec fn mma_0_b(q: spec_fn(int) -> u32, k: spec_fn(int) -> u32, c: spec_fn(int) -> u32, v__: int, warp__: nat, k__: int, j__: int) -> u32 {
        {
            let lane__ = (j__ * 4 + (k__ % 8) / 2) as nat;
            let reg__ = (if k__ >= 8 {
                    5int
                } else {
                    4
                }) as nat;
            half(Self::mma_0_ab(q, k, c, v__, warp__ * 32 + lane__, reg__), (k__ % 2) as nat)
        }
    }
    #[doc = " Element (r__, j__) of its C: an element of the register of a lane."]
    pub open spec fn mma_0_c(q: spec_fn(int) -> u32, k: spec_fn(int) -> u32, c: spec_fn(int) -> u32, v__: int, warp__: nat, r__: int, j__: int) -> f32
        decreases v__ - 0int, 2int {
        {
            let lane__ = ((r__ % 8) * 4 + j__ / 2) as nat;
            let i__ = ((if r__ >= 8 {
                        2int
                    } else {
                        0
                    }) + j__ % 2) as nat;
            Self::mma_0_acc(q, k, c, v__, warp__ * 32 + lane__, i__)
        }
    }
    #[doc = " Every lane of the warp supplied what `mma_inv` says (the model gives this to a lane after the instruction): the device then computed `mma_0_d`."]
    pub proof fn mma_0_kept(&self, l: Launch, v: int, pos: nat, warp: nat, r: int, j: int)
        requires 0int <= v < (self.tiles as int), pos == 5int * (v as int), 0 <= r < 16, 0 <= j < 8, forall | lane: nat, slot: nat | lane < 32 && slot < 10 ==> self.mma_inv(l, warp, pos, lane, slot, #[trigger]
        l.run.mma_operand(warp, pos, lane, slot)),
        ensures mma_d(l.run, warp, pos, r, j) == Self::mma_0_d(| i__: int | (l.run.grid().stable(self.q.id(), i__)), | i__: int | (l.run.grid().stable(self.k.id(), i__)), | i__: int | (l.run.grid().stable(self.c.id(), i__)), v, warp, r, j), {
        reveal(attend::mma_0_d);
        reveal(attend::mma_0_acc);
        assert forall | k__: int | 0 <= k__ < 16 implies mma_a(l.run, warp, pos, r, k__) == Self::mma_0_a(| i__: int | (l.run.grid().stable(self.q.id(), i__)), | i__: int | (l.run.grid().stable(self.k.id(), i__)), | i__: int | (l.run.grid().stable(self.c.id(), i__)), v, warp, r, k__) by {
            let lane__ = ((r % 8) * 4 + (k__ % 8) / 2) as nat;
            let i__ = ((if k__ >= 8 {
                        4int
                    } else {
                        0
                    }) + (if r >= 8 {
                        2int
                    } else {
                        0
                    }) + k__ % 2) as nat;
            assert (self.mma_inv(l, warp, pos, lane__, i__ / 2, l.run.mma_operand(warp, pos, lane__, i__ / 2)));
        }
        assert forall | k__: int | 0 <= k__ < 16 implies mma_b(l.run, warp, pos, k__, j) == Self::mma_0_b(| i__: int | (l.run.grid().stable(self.q.id(), i__)), | i__: int | (l.run.grid().stable(self.k.id(), i__)), | i__: int | (l.run.grid().stable(self.c.id(), i__)), v, warp, k__, j) by {
            let lane__ = (j * 4 + (k__ % 8) / 2) as nat;
            let i__ = ((if k__ >= 8 {
                        2int
                    } else {
                        0
                    }) + k__ % 2) as nat;
            assert (self.mma_inv(l, warp, pos, lane__, 4 + i__ / 2, l.run.mma_operand(warp, pos, lane__, 4 + i__ / 2)));
        }
        assert (self.mma_inv(l, warp, pos, ((r % 8) * 4 + j / 2) as nat, (6 + (if r >= 8 {
                            2int
                        } else {
                            0
                        }) + j % 2) as nat, l.run.mma_operand(warp, pos, ((r % 8) * 4 + j / 2) as nat, (6 + (if r >= 8 {
                                2int
                            } else {
                                0
                            }) + j % 2) as nat)));
        lemma_f32_of_its_bits(Self::mma_0_acc(| i__: int | (l.run.grid().stable(self.q.id(), i__)), | i__: int | (l.run.grid().stable(self.k.id(), i__)), | i__: int | (l.run.grid().stable(self.c.id(), i__)), v, warp * 32 + ((r % 8) * 4 + j / 2) as nat, ((if r >= 8 {
                            2int
                        } else {
                            0
                        }) + j % 2) as nat));
        assert (Seq::new(16, | k__: int | mma_a(l.run, warp, pos, r, k__)) =~= Seq::new(16, | k__: int | Self::mma_0_a(| i__: int | (l.run.grid().stable(self.q.id(), i__)), | i__: int | (l.run.grid().stable(self.k.id(), i__)), | i__: int | (l.run.grid().stable(self.c.id(), i__)), v, warp, r, k__)));
        assert (Seq::new(16, | k__: int | mma_b(l.run, warp, pos, k__, j)) =~= Seq::new(16, | k__: int | Self::mma_0_b(| i__: int | (l.run.grid().stable(self.q.id(), i__)), | i__: int | (l.run.grid().stable(self.k.id(), i__)), | i__: int | (l.run.grid().stable(self.c.id(), i__)), v, warp, k__, j)));
    }
    #[doc = " The functions of the locals are folded. These lemmas open them, each by one step; a buffer is a function of the cell, as in the functions themselves."]
    #[doc = " What the register `acc` holds: before the loop, and at the head of an iteration from what the iteration before computed."]
    pub proof fn mma_0_acc_is(q: spec_fn(int) -> u32, k: spec_fn(int) -> u32, c: spec_fn(int) -> u32, v__: int, tid__: nat)
        ensures v__ <= 0int ==> Self::mma_0_acc(q, k, c, v__, tid__, 0) == Self::mma_0_init(q, k, c, tid__, 0) && Self::mma_0_acc(q, k, c, v__, tid__, 1) == Self::mma_0_init(q, k, c, tid__, 1) && Self::mma_0_acc(q, k, c, v__, tid__, 2) == Self::mma_0_init(q, k, c, tid__, 2) && Self::mma_0_acc(q, k, c, v__, tid__, 3) == Self::mma_0_init(q, k, c, tid__, 3), v__ > 0int ==> Self::mma_0_acc(q, k, c, v__, tid__, 0) == fmul(Self::mma_0_frag(q, k, c, v__ - 1, tid__, 0), fexp2(fsub(Self::m0_at(q, k, c, v__ - 1, tid__), Self::m0_at(q, k, c, v__, tid__)))) && Self::mma_0_acc(q, k, c, v__, tid__, 1) == fmul(Self::mma_0_frag(q, k, c, v__ - 1, tid__, 1), fexp2(fsub(Self::m0_at(q, k, c, v__ - 1, tid__), Self::m0_at(q, k, c, v__, tid__)))) && Self::mma_0_acc(q, k, c, v__, tid__, 2) == fmul(Self::mma_0_frag(q, k, c, v__ - 1, tid__, 2), fexp2(fsub(Self::m1_at(q, k, c, v__ - 1, tid__), Self::m1_at(q, k, c, v__, tid__)))) && Self::mma_0_acc(q, k, c, v__, tid__, 3) == fmul(Self::mma_0_frag(q, k, c, v__ - 1, tid__, 3), fexp2(fsub(Self::m1_at(q, k, c, v__ - 1, tid__), Self::m1_at(q, k, c, v__, tid__)))), {
        reveal(attend::mma_0_acc);
        reveal(attend::mma_0_frag);
        reveal(attend::m0_at);
        reveal(attend::m1_at);
    }
    #[doc = " The fragment of a lane, as an element of what the instruction computes."]
    pub proof fn mma_0_frag_d(q: spec_fn(int) -> u32, k: spec_fn(int) -> u32, c: spec_fn(int) -> u32, v__: int, tid__: nat, e__: nat)
        ensures Self::mma_0_frag(q, k, c, v__, tid__, e__) == Self::mma_0_d(q, k, c, v__, tid__ / 32, mma_row(tid__ % 32, e__), mma_col(tid__ % 32, e__)), {
        reveal(attend::mma_0_d);
        reveal(attend::mma_0_frag);
    }
    #[doc = " The fragment of a lane: the device's function of a row of A, a column of B and the element of the lane's own register."]
    pub proof fn mma_0_frag_is(q: spec_fn(int) -> u32, k: spec_fn(int) -> u32, c: spec_fn(int) -> u32, v__: int, tid__: nat, e__: nat)
        requires e__ < 4,
        ensures Self::mma_0_frag(q, k, c, v__, tid__, e__) == mma_bf16_elem(mma_row(tid__ % 32, e__), mma_col(tid__ % 32, e__), Seq::new(16, | k__: int | Self::mma_0_a(q, k, c, v__, tid__ / 32, mma_row(tid__ % 32, e__), k__)), Seq::new(16, | k__: int | Self::mma_0_b(q, k, c, v__, tid__ / 32, k__, mma_col(tid__ % 32, e__))), Self::mma_0_acc(q, k, c, v__, tid__, e__)), {
        reveal(attend::mma_0_d);
        reveal(attend::mma_0_frag);
        reveal(attend::mma_0_acc);
        assert (tid__ == (tid__ / 32) * 32 + tid__ % 32);
    }
    #[doc = " What `m0` and `m1` hold: before the loop, and at the head of an iteration from what the iteration before computed."]
    pub proof fn m_at_is(q: spec_fn(int) -> u32, k: spec_fn(int) -> u32, c: spec_fn(int) -> u32, v__: int, tid__: nat)
        ensures v__ <= 0int ==> Self::m0_at(q, k, c, v__, tid__) == f32_of_bits(0xff80_0000) && Self::m1_at(q, k, c, v__, tid__) == f32_of_bits(0xff80_0000), v__ > 0int ==> Self::m0_at(q, k, c, v__, tid__) == fmax(Self::m0_at(q, k, c, v__ - 1, tid__), fmax(Self::shfl_1(q, k, c, v__ - 1, tid__), Self::shfl_1(q, k, c, v__ - 1, (tid__ / 32) * 32 + xor_lane(tid__ % 32, 2u32)))) && Self::m1_at(q, k, c, v__, tid__) == fmax(Self::m1_at(q, k, c, v__ - 1, tid__), fmax(Self::shfl_3(q, k, c, v__ - 1, tid__), Self::shfl_3(q, k, c, v__ - 1, (tid__ / 32) * 32 + xor_lane(tid__ % 32, 2u32)))), {
        reveal(attend::m0_at);
        reveal(attend::m1_at);
        reveal(attend::shfl_1);
        reveal(attend::shfl_3);
    }
    #[doc = " What a thread supplies to the four shuffles of an iteration."]
    pub proof fn shfl_is(q: spec_fn(int) -> u32, k: spec_fn(int) -> u32, c: spec_fn(int) -> u32, v__: int, tid__: nat)
        ensures Self::shfl_0(q, k, c, v__, tid__) == fmax(Self::mma_0_frag(q, k, c, v__, tid__, 0), Self::mma_0_frag(q, k, c, v__, tid__, 1)), Self::shfl_1(q, k, c, v__, tid__) == fmax(Self::shfl_0(q, k, c, v__, tid__), Self::shfl_0(q, k, c, v__, (tid__ / 32) * 32 + xor_lane(tid__ % 32, 1u32))), Self::shfl_2(q, k, c, v__, tid__) == fmax(Self::mma_0_frag(q, k, c, v__, tid__, 2), Self::mma_0_frag(q, k, c, v__, tid__, 3)), Self::shfl_3(q, k, c, v__, tid__) == fmax(Self::shfl_2(q, k, c, v__, tid__), Self::shfl_2(q, k, c, v__, (tid__ / 32) * 32 + xor_lane(tid__ % 32, 1u32))), {
        reveal(attend::shfl_0);
        reveal(attend::shfl_1);
        reveal(attend::shfl_2);
        reveal(attend::shfl_3);
        reveal(attend::mma_0_frag);
    }
    #[doc = r" The lane that a shuffle of a lane of a full warp names is a lane of the warp."]
    pub proof fn xor_in_warp(lane: nat, mask: u32)
        requires lane < 32, mask < 32,
        ensures xor_lane(lane, mask) < 32, {
        let x__ = lane as u32;
        assert (x__ < 32 && mask < 32 ==> (x__ ^ mask) < 32) by (bit_vector);
    }
    #[doc = r" A copy in flight, but for the value it carries: the cell it reads and its group."]
    pub open spec fn flight_is__(f: Flight, src: nat, at: int, group: Option < nat >) -> bool {
        f.src == src && f.at == at && f.group == group
    }
    #[doc = r" A stretch of an iteration of a loop with barriers: verified on its own, and"]
    #[doc = r" the iteration with what this ensures."]
    #[verifier::loop_isolation(false)]
    #[allow(unused_variables, unused_mut, unused_parens, unused_braces, unused_assignments, non_snake_case)]
    #[verifier::rlimit(30)]
    #[verifier::block(convergent)]
    fn stretch_0(&self, th__: &mut Thread < Self >, e__: Ghost < State < Self >>, r: u32)
        requires e__@.at_entry(*self), e__@ == (State {
            bphase: e__@.bphase, bpc: e__@.bpc, wphase: e__@.wphase, wpc: e__@.wpc, ..old(th__)@
        }), 0int <= (r as int) && (r as int) < (self.tiles as int), old(th__)@ == (State {
            bphase: ((2int * (r as int))) as nat, bpc: (((3int * (r as int)) + 1int)) as nat, wphase: (0int) as nat, wpc: ((5int * (r as int))) as nat, ..e__@
        }), forall | d__: (nat, int) | #![trigger old(th__).flights().contains_key(d__)]
    old(th__).flights().contains_key(d__) <==> (false), old(th__).stores() == Map::< (nat, int), u32 >::empty(),
        ensures final(th__)@ == (State {
            bphase: ((2int * (r as int))) as nat, bpc: (((3int * (r as int)) + 1int)) as nat, wphase: (0int) as nat, wpc: ((5int * (r as int))) as nat, ..e__@
        }), forall | d__: (nat, int) | #![trigger final(th__).flights().contains_key(d__)]
    final(th__).flights().contains_key(d__) <==> ((true && d__ == (self.sq.id(), (4int * (final(th__)@.tid as int)))) || (true && d__ == (self.sq.id(), ((4int * (final(th__)@.tid as int)) + 1int))) || (true && d__ == (self.sq.id(), ((4int * (final(th__)@.tid as int)) + 2int))) || (true && d__ == (self.sq.id(), ((4int * (final(th__)@.tid as int)) + 3int)))), (true) ==> Self::flight_is__(final(th__).flights()[(self.sq.id(), (4int * (final(th__)@.tid as int)))], self.q.id(), ((4int * (final(th__)@.tid as int)) + (128int * (r as int))), None::< nat >) && final(th__).flights()[(self.sq.id(), (4int * (final(th__)@.tid as int)))].value == self.val_6(final(th__)@.launch, final(th__)@.tid, (r as int)), (true) ==> Self::flight_is__(final(th__).flights()[(self.sq.id(), ((4int * (final(th__)@.tid as int)) + 1int))], self.q.id(), (((4int * (final(th__)@.tid as int)) + (128int * (r as int))) + 1int), None::< nat >) && final(th__).flights()[(self.sq.id(), ((4int * (final(th__)@.tid as int)) + 1int))].value == self.val_8(final(th__)@.launch, final(th__)@.tid, (r as int)), (true) ==> Self::flight_is__(final(th__).flights()[(self.sq.id(), ((4int * (final(th__)@.tid as int)) + 2int))], self.q.id(), (((4int * (final(th__)@.tid as int)) + (128int * (r as int))) + 2int), None::< nat >) && final(th__).flights()[(self.sq.id(), ((4int * (final(th__)@.tid as int)) + 2int))].value == self.val_10(final(th__)@.launch, final(th__)@.tid, (r as int)), (true) ==> Self::flight_is__(final(th__).flights()[(self.sq.id(), ((4int * (final(th__)@.tid as int)) + 3int))], self.q.id(), (((4int * (final(th__)@.tid as int)) + (128int * (r as int))) + 3int), None::< nat >) && final(th__).flights()[(self.sq.id(), ((4int * (final(th__)@.tid as int)) + 3int))].value == self.val_12(final(th__)@.launch, final(th__)@.tid, (r as int)), final(th__).stores() == Map::< (nat, int), u32 >::empty(), opens_invariants none {
        let q = self.q;
        let k = self.k;
        let c = self.c;
        let s = self.s;
        let tiles = self.tiles;
        let sq = self.sq;
        {
            let dst__6 = 4 * th__.thread_idx();
            let src__6 = 128 * r + 4 * th__.thread_idx();
            proof {
                assert (self.wr_6_at(th__@.launch, th__@.tid, r as int));
            }
            proof {
                assert (self.rd_7_at(th__@.launch, th__@.tid, r as int));
            }
            proof {
                assert (self.wr_8_at(th__@.launch, th__@.tid, r as int));
            }
            proof {
                assert (self.rd_9_at(th__@.launch, th__@.tid, r as int));
            }
            proof {
                assert (self.wr_10_at(th__@.launch, th__@.tid, r as int));
            }
            proof {
                assert (self.rd_11_at(th__@.launch, th__@.tid, r as int));
            }
            proof {
                assert (self.wr_12_at(th__@.launch, th__@.tid, r as int));
            }
            proof {
                assert (self.rd_13_at(th__@.launch, th__@.tid, r as int));
            }
            proof {
                self.quiet__q();
                #[verifier::custom_err("the kernel inference uses the value that the copy takes from `q` as one that every thread of the launch gets; that needs that no thread stores to `q`, which could not be shown")]
                assert (th__@.grid_quiescent(self.q.id(), src__6 as int + 0));
            }
            proof {
                self.quiet__q();
                #[verifier::custom_err("the kernel inference uses the value that the copy takes from `q` as one that every thread of the launch gets; that needs that no thread stores to `q`, which could not be shown")]
                assert (th__@.grid_quiescent(self.q.id(), src__6 as int + 1));
            }
            proof {
                self.quiet__q();
                #[verifier::custom_err("the kernel inference uses the value that the copy takes from `q` as one that every thread of the launch gets; that needs that no thread stores to `q`, which could not be shown")]
                assert (th__@.grid_quiescent(self.q.id(), src__6 as int + 2));
            }
            proof {
                self.quiet__q();
                #[verifier::custom_err("the kernel inference uses the value that the copy takes from `q` as one that every thread of the launch gets; that needs that no thread stores to `q`, which could not be shown")]
                assert (th__@.grid_quiescent(self.q.id(), src__6 as int + 3));
            }
            let c__6 = sq.cp_async16(dst__6, q, src__6, true, th__);
            proof {
                assert ((c__6@ [0] as int) == (th__@.launch.run.grid().stable(self.q.id(), ((4int * (th__@.tid as int)) + (128int * (r as int)))) as int));
            }
            proof {
                assert ((c__6@ [1] as int) == (th__@.launch.run.grid().stable(self.q.id(), (((4int * (th__@.tid as int)) + (128int * (r as int))) + 1int)) as int));
            }
            proof {
                assert ((c__6@ [2] as int) == (th__@.launch.run.grid().stable(self.q.id(), (((4int * (th__@.tid as int)) + (128int * (r as int))) + 2int)) as int));
            }
            proof {
                assert ((c__6@ [3] as int) == (th__@.launch.run.grid().stable(self.q.id(), (((4int * (th__@.tid as int)) + (128int * (r as int))) + 3int)) as int));
            }
            proof {
                {
                    assert forall | d__: (nat, int) | #[trigger]
                    th__.flights().contains_key(d__) <==> ((true && d__ == (self.sq.id(), (4int * (th__@.tid as int)))) || (true && d__ == (self.sq.id(), ((4int * (th__@.tid as int)) + 1int))) || (true && d__ == (self.sq.id(), ((4int * (th__@.tid as int)) + 2int))) || (true && d__ == (self.sq.id(), ((4int * (th__@.tid as int)) + 3int)))) by {}
                }
                assert ((true) ==> Self::flight_is__(th__.flights()[(self.sq.id(), (4int * (th__@.tid as int)))], self.q.id(), ((4int * (th__@.tid as int)) + (128int * (r as int))), None::< nat >) && th__.flights()[(self.sq.id(), (4int * (th__@.tid as int)))].value == self.val_6(th__@.launch, th__@.tid, (r as int)));
                assert ((true) ==> Self::flight_is__(th__.flights()[(self.sq.id(), ((4int * (th__@.tid as int)) + 1int))], self.q.id(), (((4int * (th__@.tid as int)) + (128int * (r as int))) + 1int), None::< nat >) && th__.flights()[(self.sq.id(), ((4int * (th__@.tid as int)) + 1int))].value == self.val_8(th__@.launch, th__@.tid, (r as int)));
                assert ((true) ==> Self::flight_is__(th__.flights()[(self.sq.id(), ((4int * (th__@.tid as int)) + 2int))], self.q.id(), (((4int * (th__@.tid as int)) + (128int * (r as int))) + 2int), None::< nat >) && th__.flights()[(self.sq.id(), ((4int * (th__@.tid as int)) + 2int))].value == self.val_10(th__@.launch, th__@.tid, (r as int)));
                assert ((true) ==> Self::flight_is__(th__.flights()[(self.sq.id(), ((4int * (th__@.tid as int)) + 3int))], self.q.id(), (((4int * (th__@.tid as int)) + (128int * (r as int))) + 3int), None::< nat >) && th__.flights()[(self.sq.id(), ((4int * (th__@.tid as int)) + 3int))].value == self.val_12(th__@.launch, th__@.tid, (r as int)));
            }
        };
    }
    #[doc = r" A stretch of an iteration of a loop with barriers: verified on its own, and"]
    #[doc = r" the iteration with what this ensures."]
    #[verifier::loop_isolation(false)]
    #[allow(unused_variables, unused_mut, unused_parens, unused_braces, unused_assignments, non_snake_case)]
    #[verifier::rlimit(30)]
    #[verifier::block(convergent)]
    fn stretch_1(&self, th__: &mut Thread < Self >, e__: Ghost < State < Self >>, r: u32)
        requires e__@.at_entry(*self), e__@ == (State {
            bphase: e__@.bphase, bpc: e__@.bpc, wphase: e__@.wphase, wpc: e__@.wpc, ..old(th__)@
        }), 0int <= (r as int) && (r as int) < (self.tiles as int), old(th__)@ == (State {
            bphase: ((2int * (r as int))) as nat, bpc: (((3int * (r as int)) + 1int)) as nat, wphase: (0int) as nat, wpc: ((5int * (r as int))) as nat, ..e__@
        }), forall | d__: (nat, int) | #![trigger old(th__).flights().contains_key(d__)]
    old(th__).flights().contains_key(d__) <==> ((true && d__ == (self.sq.id(), (4int * (old(th__)@.tid as int)))) || (true && d__ == (self.sq.id(), ((4int * (old(th__)@.tid as int)) + 1int))) || (true && d__ == (self.sq.id(), ((4int * (old(th__)@.tid as int)) + 2int))) || (true && d__ == (self.sq.id(), ((4int * (old(th__)@.tid as int)) + 3int)))), (true) ==> Self::flight_is__(old(th__).flights()[(self.sq.id(), (4int * (old(th__)@.tid as int)))], self.q.id(), ((4int * (old(th__)@.tid as int)) + (128int * (r as int))), None::< nat >) && old(th__).flights()[(self.sq.id(), (4int * (old(th__)@.tid as int)))].value == self.val_6(old(th__)@.launch, old(th__)@.tid, (r as int)), (true) ==> Self::flight_is__(old(th__).flights()[(self.sq.id(), ((4int * (old(th__)@.tid as int)) + 1int))], self.q.id(), (((4int * (old(th__)@.tid as int)) + (128int * (r as int))) + 1int), None::< nat >) && old(th__).flights()[(self.sq.id(), ((4int * (old(th__)@.tid as int)) + 1int))].value == self.val_8(old(th__)@.launch, old(th__)@.tid, (r as int)), (true) ==> Self::flight_is__(old(th__).flights()[(self.sq.id(), ((4int * (old(th__)@.tid as int)) + 2int))], self.q.id(), (((4int * (old(th__)@.tid as int)) + (128int * (r as int))) + 2int), None::< nat >) && old(th__).flights()[(self.sq.id(), ((4int * (old(th__)@.tid as int)) + 2int))].value == self.val_10(old(th__)@.launch, old(th__)@.tid, (r as int)), (true) ==> Self::flight_is__(old(th__).flights()[(self.sq.id(), ((4int * (old(th__)@.tid as int)) + 3int))], self.q.id(), (((4int * (old(th__)@.tid as int)) + (128int * (r as int))) + 3int), None::< nat >) && old(th__).flights()[(self.sq.id(), ((4int * (old(th__)@.tid as int)) + 3int))].value == self.val_12(old(th__)@.launch, old(th__)@.tid, (r as int)), old(th__).stores() == Map::< (nat, int), u32 >::empty(),
        ensures final(th__)@ == (State {
            bphase: (((2int * (r as int)) + 1int)) as nat, bpc: (((3int * (r as int)) + 2int)) as nat, wphase: (0int) as nat, wpc: ((5int * (r as int))) as nat, ..e__@
        }), forall | d__: (nat, int) | #![trigger final(th__).flights().contains_key(d__)]
    final(th__).flights().contains_key(d__) <==> (false), final(th__).stores() == Map::< (nat, int), u32 >::empty(), opens_invariants none {
        let q = self.q;
        let k = self.k;
        let c = self.c;
        let s = self.s;
        let tiles = self.tiles;
        let sq = self.sq;
        {
            th__.cp_async_commit();
            proof {
                {
                    assert forall | d__: (nat, int) | #[trigger]
                    th__.flights().contains_key(d__) <==> ((true && d__ == (self.sq.id(), (4int * (th__@.tid as int)))) || (true && d__ == (self.sq.id(), ((4int * (th__@.tid as int)) + 1int))) || (true && d__ == (self.sq.id(), ((4int * (th__@.tid as int)) + 2int))) || (true && d__ == (self.sq.id(), ((4int * (th__@.tid as int)) + 3int)))) by {}
                }
                assert ((true) ==> Self::flight_is__(th__.flights()[(self.sq.id(), (4int * (th__@.tid as int)))], self.q.id(), ((4int * (th__@.tid as int)) + (128int * (r as int))), Some(0nat)) && th__.flights()[(self.sq.id(), (4int * (th__@.tid as int)))].value == self.val_6(th__@.launch, th__@.tid, (r as int)));
                assert ((true) ==> Self::flight_is__(th__.flights()[(self.sq.id(), ((4int * (th__@.tid as int)) + 1int))], self.q.id(), (((4int * (th__@.tid as int)) + (128int * (r as int))) + 1int), Some(0nat)) && th__.flights()[(self.sq.id(), ((4int * (th__@.tid as int)) + 1int))].value == self.val_8(th__@.launch, th__@.tid, (r as int)));
                assert ((true) ==> Self::flight_is__(th__.flights()[(self.sq.id(), ((4int * (th__@.tid as int)) + 2int))], self.q.id(), (((4int * (th__@.tid as int)) + (128int * (r as int))) + 2int), Some(0nat)) && th__.flights()[(self.sq.id(), ((4int * (th__@.tid as int)) + 2int))].value == self.val_10(th__@.launch, th__@.tid, (r as int)));
                assert ((true) ==> Self::flight_is__(th__.flights()[(self.sq.id(), ((4int * (th__@.tid as int)) + 3int))], self.q.id(), (((4int * (th__@.tid as int)) + (128int * (r as int))) + 3int), Some(0nat)) && th__.flights()[(self.sq.id(), ((4int * (th__@.tid as int)) + 3int))].value == self.val_12(th__@.launch, th__@.tid, (r as int)));
            }
        };
        {
            th__.cp_async_wait(0);
            proof {
                assert (th__.flights() =~= Map::< (nat, int), Flight >::empty());
            }
        };
        {
            proof {
                let l__ = th__@.launch;
                let t__ = th__@.tid;
                assert forall | buf__: nat, i__: int, q__: nat | #[trigger]
                self.wr(l__, 0, (((2int * (r as int))) as nat), q__, t__, buf__, i__) implies self.next(l__, 0, (((2int * (r as int))) as nat), buf__, i__, th__.leaves(buf__, i__),) by {
                    assert forall | t2__: nat, q2__: nat | t2__ < l__.bdim && #[trigger]
                    self.wr(l__, 0, (((2int * (r as int))) as nat), q2__, t2__, buf__, i__) implies self.mine(l__, t2__, (((2int * (r as int))) as nat), buf__, i__, th__.leaves(buf__, i__),) by {
                        if t2__ != t__ {
                            self.race_free(l__, t__, 0, (((2int * (r as int))) as nat), q__, t2__, 0, (((2int * (r as int))) as nat), q2__, buf__, i__);
                        }
                    }
                }
            }
            th__.sync_threads()
        };
    }
    #[doc = r" A stretch of an iteration of a loop with barriers: verified on its own, and"]
    #[doc = r" the iteration with what this ensures."]
    #[verifier::loop_isolation(false)]
    #[allow(unused_variables, unused_mut, unused_parens, unused_braces, unused_assignments, non_snake_case)]
    #[verifier::rlimit(30)]
    #[verifier::block(convergent)]
    fn stretch_2(&self, th__: &mut Thread < Self >, e__: Ghost < State < Self >>, r: u32, acc: [f32;
            4], b: [u32;
            2], g: u32, m0: f32, m1: f32, t: u32) -> (out__: ([f32;
                4], f32, f32))
        requires e__@.at_entry(*self), e__@ == (State {
            bphase: e__@.bphase, bpc: e__@.bpc, wphase: e__@.wphase, wpc: e__@.wpc, ..old(th__)@
        }), 0int <= (r as int) && (r as int) < (self.tiles as int), old(th__)@ == (State {
            bphase: (((2int * (r as int)) + 1int)) as nat, bpc: (((3int * (r as int)) + 2int)) as nat, wphase: (0int) as nat, wpc: ((5int * (r as int))) as nat, ..e__@
        }), forall | d__: (nat, int) | #![trigger old(th__).flights().contains_key(d__)]
    old(th__).flights().contains_key(d__) <==> (false), old(th__).stores() == Map::< (nat, int), u32 >::empty(), acc@ [0] == (Self::mma_0_acc(| i__: int | (old(th__)@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (old(th__)@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (old(th__)@.launch.run.grid().stable(self.c.id(), i__)), (r as int), (((old(th__)@.tid as int)) as nat), 0)), acc@ [1] == (Self::mma_0_acc(| i__: int | (old(th__)@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (old(th__)@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (old(th__)@.launch.run.grid().stable(self.c.id(), i__)), (r as int), (((old(th__)@.tid as int)) as nat), 1)), acc@ [2] == (Self::mma_0_acc(| i__: int | (old(th__)@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (old(th__)@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (old(th__)@.launch.run.grid().stable(self.c.id(), i__)), (r as int), (((old(th__)@.tid as int)) as nat), 2)), acc@ [3] == (Self::mma_0_acc(| i__: int | (old(th__)@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (old(th__)@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (old(th__)@.launch.run.grid().stable(self.c.id(), i__)), (r as int), (((old(th__)@.tid as int)) as nat), 3)), (b@ [0] as int) == (old(th__)@.launch.run.grid().stable(self.k.id(), ((8int * ((old(th__)@.tid as int) / 4int)) + ((old(th__)@.tid as int) % 4int))) as int), (b@ [1] as int) == (old(th__)@.launch.run.grid().stable(self.k.id(), (((8int * ((old(th__)@.tid as int) / 4int)) + ((old(th__)@.tid as int) % 4int)) + 4int)) as int), m0 == (Self::m0_at(| i__: int | (old(th__)@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (old(th__)@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (old(th__)@.launch.run.grid().stable(self.c.id(), i__)), (r as int), (((old(th__)@.tid as int)) as nat))), m1 == (Self::m1_at(| i__: int | (old(th__)@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (old(th__)@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (old(th__)@.launch.run.grid().stable(self.c.id(), i__)), (r as int), (((old(th__)@.tid as int)) as nat))), (g as int) == ((old(th__)@.tid as int) / 4int), (t as int) == ((old(th__)@.tid as int) % 4int),
        ensures final(th__)@ == (State {
            bphase: (((2int * (r as int)) + 2int)) as nat, bpc: (((3int * (r as int)) + 3int)) as nat, wphase: (0int) as nat, wpc: (((5int * (r as int)) + 5int)) as nat, ..e__@
        }), forall | d__: (nat, int) | #![trigger final(th__).flights().contains_key(d__)]
    final(th__).flights().contains_key(d__) <==> (false), final(th__).stores() == Map::< (nat, int), u32 >::empty(), out__.0@ [0] == (Self::mma_0_acc(| i__: int | (final(th__)@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (final(th__)@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (final(th__)@.launch.run.grid().stable(self.c.id(), i__)), ((r as int) + 1int), (((final(th__)@.tid as int)) as nat), 0)), out__.0@ [1] == (Self::mma_0_acc(| i__: int | (final(th__)@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (final(th__)@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (final(th__)@.launch.run.grid().stable(self.c.id(), i__)), ((r as int) + 1int), (((final(th__)@.tid as int)) as nat), 1)), out__.0@ [2] == (Self::mma_0_acc(| i__: int | (final(th__)@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (final(th__)@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (final(th__)@.launch.run.grid().stable(self.c.id(), i__)), ((r as int) + 1int), (((final(th__)@.tid as int)) as nat), 2)), out__.0@ [3] == (Self::mma_0_acc(| i__: int | (final(th__)@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (final(th__)@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (final(th__)@.launch.run.grid().stable(self.c.id(), i__)), ((r as int) + 1int), (((final(th__)@.tid as int)) as nat), 3)), out__.1 == (Self::m0_at(| i__: int | (final(th__)@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (final(th__)@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (final(th__)@.launch.run.grid().stable(self.c.id(), i__)), ((r as int) + 1int), (((final(th__)@.tid as int)) as nat))), out__.2 == (Self::m1_at(| i__: int | (final(th__)@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (final(th__)@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (final(th__)@.launch.run.grid().stable(self.c.id(), i__)), ((r as int) + 1int), (((final(th__)@.tid as int)) as nat))), opens_invariants none {
        let q = self.q;
        let k = self.k;
        let c = self.c;
        let s = self.s;
        let tiles = self.tiles;
        let sq = self.sq;
        let mut acc = acc;
        let mut m0 = m0;
        let mut m1 = m1;
        let a = [({
                    let idx__7 = g * 8 + t;
                    proof {
                        assert (self.rd_14_at(th__@.launch, th__@.tid, r as int));
                    }
                    let ld__7 = sq.read(idx__7, th__);
                    th__.left_phase(Ghost(((2int * (r as int))) as nat), Ghost(self.sq.id()), Ghost(((8int * ((th__@.tid as int) / 4int)) + ((th__@.tid as int) % 4int))));
                    proof {
                        self.undisturbed__sq(th__@, ((8int * ((th__@.tid as int) / 4int)) + ((th__@.tid as int) % 4int)));
                        self.tile_6(th__@.launch, ((8int * ((th__@.tid as int) / 4int)) + ((th__@.tid as int) % 4int)), (r as int));
                        #[verifier::custom_err("the kernel inference takes what the thread loads from `sq` here to be what the copy at line 36 carried, in the same iteration; that could not be shown")]
                        assert ((ld__7 as int) == (th__@.launch.run.grid().stable(self.q.id(), (((128int * (r as int)) + (8int * ((th__@.tid as int) / 4int))) + ((th__@.tid as int) % 4int))) as int));
                    }
                    ld__7
                }), ({
                    let idx__8 = (g + 8) * 8 + t;
                    proof {
                        assert (self.rd_15_at(th__@.launch, th__@.tid, r as int));
                    }
                    let ld__8 = sq.read(idx__8, th__);
                    th__.left_phase(Ghost(((2int * (r as int))) as nat), Ghost(self.sq.id()), Ghost((((8int * ((th__@.tid as int) / 4int)) + ((th__@.tid as int) % 4int)) + 64int)));
                    proof {
                        self.undisturbed__sq(th__@, (((8int * ((th__@.tid as int) / 4int)) + ((th__@.tid as int) % 4int)) + 64int));
                        self.tile_6(th__@.launch, (((8int * ((th__@.tid as int) / 4int)) + ((th__@.tid as int) % 4int)) + 64int), (r as int));
                        #[verifier::custom_err("the kernel inference takes what the thread loads from `sq` here to be what the copy at line 36 carried, in the same iteration; that could not be shown")]
                        assert ((ld__8 as int) == (th__@.launch.run.grid().stable(self.q.id(), ((((128int * (r as int)) + (8int * ((th__@.tid as int) / 4int))) + ((th__@.tid as int) % 4int)) + 64int)) as int));
                    }
                    ld__8
                }), ({
                    let idx__9 = g * 8 + t + 4;
                    proof {
                        assert (self.rd_16_at(th__@.launch, th__@.tid, r as int));
                    }
                    let ld__9 = sq.read(idx__9, th__);
                    th__.left_phase(Ghost(((2int * (r as int))) as nat), Ghost(self.sq.id()), Ghost((((8int * ((th__@.tid as int) / 4int)) + ((th__@.tid as int) % 4int)) + 4int)));
                    proof {
                        self.undisturbed__sq(th__@, (((8int * ((th__@.tid as int) / 4int)) + ((th__@.tid as int) % 4int)) + 4int));
                        self.tile_6(th__@.launch, (((8int * ((th__@.tid as int) / 4int)) + ((th__@.tid as int) % 4int)) + 4int), (r as int));
                        #[verifier::custom_err("the kernel inference takes what the thread loads from `sq` here to be what the copy at line 36 carried, in the same iteration; that could not be shown")]
                        assert ((ld__9 as int) == (th__@.launch.run.grid().stable(self.q.id(), ((((128int * (r as int)) + (8int * ((th__@.tid as int) / 4int))) + ((th__@.tid as int) % 4int)) + 4int)) as int));
                    }
                    ld__9
                }), ({
                    let idx__10 = (g + 8) * 8 + t + 4;
                    proof {
                        assert (self.rd_17_at(th__@.launch, th__@.tid, r as int));
                    }
                    let ld__10 = sq.read(idx__10, th__);
                    th__.left_phase(Ghost(((2int * (r as int))) as nat), Ghost(self.sq.id()), Ghost((((8int * ((th__@.tid as int) / 4int)) + ((th__@.tid as int) % 4int)) + 68int)));
                    proof {
                        self.undisturbed__sq(th__@, (((8int * ((th__@.tid as int) / 4int)) + ((th__@.tid as int) % 4int)) + 68int));
                        self.tile_6(th__@.launch, (((8int * ((th__@.tid as int) / 4int)) + ((th__@.tid as int) % 4int)) + 68int), (r as int));
                        #[verifier::custom_err("the kernel inference takes what the thread loads from `sq` here to be what the copy at line 36 carried, in the same iteration; that could not be shown")]
                        assert ((ld__10 as int) == (th__@.launch.run.grid().stable(self.q.id(), ((((128int * (r as int)) + (8int * ((th__@.tid as int) / 4int))) + ((th__@.tid as int) % 4int)) + 68int)) as int));
                    }
                    ld__10
                })];
        acc = ({
                let mma_c__11 = acc;
                let mma_a__11 = a;
                let mma_b__11 = b;
                let ghost mma_l__11 = th__@.launch;
                let ghost mma_t__11 = th__@.tid;
                let ghost mma_p__11 = th__@.wpc;
                let ghost mma_s__11 = th__@;
                proof {
                    assert (mma_t__11 == (mma_t__11 / 32) * 32 + mma_t__11 % 32);
                    assert forall | s__: nat | s__ < 10 implies th__@.mma_ok(th__@.lane(), s__, #[trigger]
                        mma_word(mma_c__11, mma_a__11, mma_b__11, s__)) by {}
                }
                let mma_d__11 = th__.mma_bf16(mma_c__11, mma_a__11, mma_b__11);
                proof {
                    assert forall | lane__: nat, slot__: nat | lane__ < 32 && slot__ < 10 implies self.mma_inv(mma_l__11, mma_t__11 / 32, mma_p__11, lane__, slot__, #[trigger]
                        mma_l__11.run.mma_operand(mma_t__11 / 32, mma_p__11, lane__, slot__)) by {
                        assert (mma_s__11.wpc == mma_p__11);
                        assert (mma_s__11.warp() == mma_t__11 / 32);
                        assert (mma_s__11.mma_ok(lane__, slot__, mma_s__11.launch.run.mma_operand(mma_s__11.warp(), mma_s__11.wpc, lane__, slot__)));
                    }
                    self.mma_0_kept(mma_l__11, (r as int), mma_p__11, mma_t__11 / 32, mma_row(mma_t__11 % 32, 0), mma_col(mma_t__11 % 32, 0));
                    self.mma_0_kept(mma_l__11, (r as int), mma_p__11, mma_t__11 / 32, mma_row(mma_t__11 % 32, 1), mma_col(mma_t__11 % 32, 1));
                    self.mma_0_kept(mma_l__11, (r as int), mma_p__11, mma_t__11 / 32, mma_row(mma_t__11 % 32, 2), mma_col(mma_t__11 % 32, 2));
                    self.mma_0_kept(mma_l__11, (r as int), mma_p__11, mma_t__11 / 32, mma_row(mma_t__11 % 32, 3), mma_col(mma_t__11 % 32, 3));
                    Self::mma_0_frag_d(| i__: int | (mma_l__11.run.grid().stable(self.q.id(), i__)), | i__: int | (mma_l__11.run.grid().stable(self.k.id(), i__)), | i__: int | (mma_l__11.run.grid().stable(self.c.id(), i__)), (r as int), mma_t__11, 0);
                    Self::mma_0_frag_d(| i__: int | (mma_l__11.run.grid().stable(self.q.id(), i__)), | i__: int | (mma_l__11.run.grid().stable(self.k.id(), i__)), | i__: int | (mma_l__11.run.grid().stable(self.c.id(), i__)), (r as int), mma_t__11, 1);
                    Self::mma_0_frag_d(| i__: int | (mma_l__11.run.grid().stable(self.q.id(), i__)), | i__: int | (mma_l__11.run.grid().stable(self.k.id(), i__)), | i__: int | (mma_l__11.run.grid().stable(self.c.id(), i__)), (r as int), mma_t__11, 2);
                    Self::mma_0_frag_d(| i__: int | (mma_l__11.run.grid().stable(self.q.id(), i__)), | i__: int | (mma_l__11.run.grid().stable(self.k.id(), i__)), | i__: int | (mma_l__11.run.grid().stable(self.c.id(), i__)), (r as int), mma_t__11, 3);
                }
                mma_d__11
            });
        proof {
            assert (acc@ [0] == Self::mma_0_frag(| i__: int | (th__@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.c.id(), i__)), (r as int), th__@.tid, 0));
            assert (acc@ [1] == Self::mma_0_frag(| i__: int | (th__@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.c.id(), i__)), (r as int), th__@.tid, 1));
            assert (acc@ [2] == Self::mma_0_frag(| i__: int | (th__@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.c.id(), i__)), (r as int), th__@.tid, 2));
            assert (acc@ [3] == Self::mma_0_frag(| i__: int | (th__@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.c.id(), i__)), (r as int), th__@.tid, 3));
        }
        let mut n0 = f_max(acc[0], acc[1]);
        let mut n1 = f_max(acc[2], acc[3]);
        proof {
            Self::shfl_is(| i__: int | (th__@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.c.id(), i__)), (r as int), th__@.tid);
        }
        proof {
            #[verifier::custom_err("the kernel inference takes the local `n0` to hold here what the thread supplies to the next shuffle, `shfl_0`; that could not be shown")]
            assert (n0 == Self::shfl_0(| i__: int | (th__@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.c.id(), i__)), (r as int), th__@.tid));
        }
        n0 = f_max(n0, uint_as_float(({
                    let shf_v__0 = float_as_uint(n0);
                    let ghost shf_s__0 = th__@;
                    proof {
                        assert (shf_s__0.wpc == ((5int * (r as int)) + 1int));
                        #[verifier::custom_err("the kernel inference takes what this lane supplies to the shuffle to be what `shfl_0` says of it; that could not be shown")]
                        assert (shf_s__0.operand_ok(shf_s__0.lane(), shf_v__0));
                        Self::xor_in_warp(shf_s__0.lane(), 1);
                    }
                    let shf_r__0 = th__.shfl_xor(shf_v__0, 1);
                    proof {
                        assert (shf_s__0.operand_ok(xor_lane(shf_s__0.lane(), 1), shf_r__0));
                        lemma_f32_of_its_bits(Self::shfl_0(| i__: int | (shf_s__0.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (shf_s__0.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (shf_s__0.launch.run.grid().stable(self.c.id(), i__)), (r as int), shf_s__0.warp() * 32 + xor_lane(shf_s__0.lane(), 1)));
                    }
                    shf_r__0
                })));
        proof {
            #[verifier::custom_err("the kernel inference takes the local `n0` to hold here what the thread supplies to the next shuffle, `shfl_1`; that could not be shown")]
            assert (n0 == Self::shfl_1(| i__: int | (th__@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.c.id(), i__)), (r as int), th__@.tid));
        }
        n0 = f_max(n0, uint_as_float(({
                    let shf_v__1 = float_as_uint(n0);
                    let ghost shf_s__1 = th__@;
                    proof {
                        assert (shf_s__1.wpc == ((5int * (r as int)) + 2int));
                        #[verifier::custom_err("the kernel inference takes what this lane supplies to the shuffle to be what `shfl_1` says of it; that could not be shown")]
                        assert (shf_s__1.operand_ok(shf_s__1.lane(), shf_v__1));
                        Self::xor_in_warp(shf_s__1.lane(), 2);
                    }
                    let shf_r__1 = th__.shfl_xor(shf_v__1, 2);
                    proof {
                        assert (shf_s__1.operand_ok(xor_lane(shf_s__1.lane(), 2), shf_r__1));
                        lemma_f32_of_its_bits(Self::shfl_1(| i__: int | (shf_s__1.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (shf_s__1.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (shf_s__1.launch.run.grid().stable(self.c.id(), i__)), (r as int), shf_s__1.warp() * 32 + xor_lane(shf_s__1.lane(), 2)));
                    }
                    shf_r__1
                })));
        proof {
            #[verifier::custom_err("the kernel inference takes the local `n1` to hold here what the thread supplies to the next shuffle, `shfl_2`; that could not be shown")]
            assert (n1 == Self::shfl_2(| i__: int | (th__@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.c.id(), i__)), (r as int), th__@.tid));
        }
        n1 = f_max(n1, uint_as_float(({
                    let shf_v__2 = float_as_uint(n1);
                    let ghost shf_s__2 = th__@;
                    proof {
                        assert (shf_s__2.wpc == ((5int * (r as int)) + 3int));
                        #[verifier::custom_err("the kernel inference takes what this lane supplies to the shuffle to be what `shfl_2` says of it; that could not be shown")]
                        assert (shf_s__2.operand_ok(shf_s__2.lane(), shf_v__2));
                        Self::xor_in_warp(shf_s__2.lane(), 1);
                    }
                    let shf_r__2 = th__.shfl_xor(shf_v__2, 1);
                    proof {
                        assert (shf_s__2.operand_ok(xor_lane(shf_s__2.lane(), 1), shf_r__2));
                        lemma_f32_of_its_bits(Self::shfl_2(| i__: int | (shf_s__2.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (shf_s__2.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (shf_s__2.launch.run.grid().stable(self.c.id(), i__)), (r as int), shf_s__2.warp() * 32 + xor_lane(shf_s__2.lane(), 1)));
                    }
                    shf_r__2
                })));
        proof {
            #[verifier::custom_err("the kernel inference takes the local `n1` to hold here what the thread supplies to the next shuffle, `shfl_3`; that could not be shown")]
            assert (n1 == Self::shfl_3(| i__: int | (th__@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.c.id(), i__)), (r as int), th__@.tid));
        }
        n1 = f_max(n1, uint_as_float(({
                    let shf_v__3 = float_as_uint(n1);
                    let ghost shf_s__3 = th__@;
                    proof {
                        assert (shf_s__3.wpc == ((5int * (r as int)) + 4int));
                        #[verifier::custom_err("the kernel inference takes what this lane supplies to the shuffle to be what `shfl_3` says of it; that could not be shown")]
                        assert (shf_s__3.operand_ok(shf_s__3.lane(), shf_v__3));
                        Self::xor_in_warp(shf_s__3.lane(), 2);
                    }
                    let shf_r__3 = th__.shfl_xor(shf_v__3, 2);
                    proof {
                        assert (shf_s__3.operand_ok(xor_lane(shf_s__3.lane(), 2), shf_r__3));
                        lemma_f32_of_its_bits(Self::shfl_3(| i__: int | (shf_s__3.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (shf_s__3.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (shf_s__3.launch.run.grid().stable(self.c.id(), i__)), (r as int), shf_s__3.warp() * 32 + xor_lane(shf_s__3.lane(), 2)));
                    }
                    shf_r__3
                })));
        let p0 = m0;
        let p1 = m1;
        m0 = f_max(m0, n0);
        m1 = f_max(m1, n1);
        let f0 = f_exp2((f_sub(p0, m0)));
        let f1 = f_exp2((f_sub(p1, m1)));
        acc = [f_mul(acc[0], f0), f_mul(acc[1], f0), f_mul(acc[2], f1), f_mul(acc[3], f1)];
        proof {
            Self::m_at_is(| i__: int | (th__@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.c.id(), i__)), (r as int) + 1, th__@.tid);
            Self::mma_0_acc_is(| i__: int | (th__@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.c.id(), i__)), (r as int) + 1, th__@.tid);
        }
        {
            proof {
                let l__ = th__@.launch;
                let t__ = th__@.tid;
                assert forall | buf__: nat, i__: int, q__: nat | #[trigger]
                self.wr(l__, 0, ((((2int * (r as int)) + 1int)) as nat), q__, t__, buf__, i__) implies self.next(l__, 0, ((((2int * (r as int)) + 1int)) as nat), buf__, i__, th__.leaves(buf__, i__),) by {
                    assert forall | t2__: nat, q2__: nat | t2__ < l__.bdim && #[trigger]
                    self.wr(l__, 0, ((((2int * (r as int)) + 1int)) as nat), q2__, t2__, buf__, i__) implies self.mine(l__, t2__, ((((2int * (r as int)) + 1int)) as nat), buf__, i__, th__.leaves(buf__, i__),) by {
                        if t2__ != t__ {
                            self.race_free(l__, t__, 0, ((((2int * (r as int)) + 1int)) as nat), q__, t2__, 0, ((((2int * (r as int)) + 1int)) as nat), q2__, buf__, i__);
                        }
                    }
                }
            }
            th__.sync_threads()
        };
        (acc, m0, m1)
    }
    #[doc = " `attend<<<grid_dim, block_dim>>>(..)`: launch the kernel on a grid of `grid_dim` blocks of `block_dim` threads. Its postcondition says, for every store of the kernel to a buffer argument, what the device holds in the cell that thread `t__` of block `b__` stores to, in terms of the device before the launch (`assert(K::BUF_cell(b, t))` asks it about one cell), and that every other cell of the buffer arguments holds what it held."]
    #[allow(unused_variables)]
    pub fn launch(dev: &mut Device, grid_dim: u32, block_dim: u32, q: &'a Buf, k: &'a Buf, c: &'a Buf, s: &'a Buf, tiles: u32)
        requires #![verifier::custom_err("launch of `attend`: the grid needs at least one block")]
    0 < grid_dim, #![verifier::custom_err("launch of `attend`: a block has between 1 and 1024 threads")]
    0 < block_dim <= 1024, #![verifier::custom_err("launch of `attend`: the buffer `q` does not belong to this device")]
    old(dev).allocated().contains(q.id()), #![verifier::custom_err("launch of `attend`: the buffer `k` does not belong to this device")]
    old(dev).allocated().contains(k.id()), #![verifier::custom_err("launch of `attend`: the buffer `c` does not belong to this device")]
    old(dev).allocated().contains(c.id()), #![verifier::custom_err("launch of `attend`: the buffer `s` does not belong to this device")]
    old(dev).allocated().contains(s.id()), #![verifier::custom_err("launch of `attend`: `q` must be a global buffer (`Device::alloc`), not a shared array")]
    !q.shared(), #![verifier::custom_err("launch of `attend`: `k` must be a global buffer (`Device::alloc`), not a shared array")]
    !k.shared(), #![verifier::custom_err("launch of `attend`: `c` must be a global buffer (`Device::alloc`), not a shared array")]
    !c.shared(), #![verifier::custom_err("launch of `attend`: `s` must be a global buffer (`Device::alloc`), not a shared array")]
    !s.shared(), #![verifier::custom_err("launch of `attend`: `q` and `k` must be distinct buffers")]
    q.id() != k.id(), #![verifier::custom_err("launch of `attend`: `q` and `c` must be distinct buffers")]
    q.id() != c.id(), #![verifier::custom_err("launch of `attend`: `q` and `s` must be distinct buffers")]
    q.id() != s.id(), #![verifier::custom_err("launch of `attend`: `k` and `c` must be distinct buffers")]
    k.id() != c.id(), #![verifier::custom_err("launch of `attend`: `k` and `s` must be distinct buffers")]
    k.id() != s.id(), #![verifier::custom_err("launch of `attend`: `c` and `s` must be distinct buffers")]
    c.id() != s.id(), #![verifier::custom_err("launch of `attend`: the kernel requires `grid_dim() == 1`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_0(l__, q, k, c, s, tiles)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_0(l__, q, k, c, s, tiles), #![verifier::custom_err("launch of `attend`: the kernel requires `block_dim() == 32`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_1(l__, q, k, c, s, tiles)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_1(l__, q, k, c, s, tiles), #![verifier::custom_err("launch of `attend`: the kernel requires `tiles >= 1`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_2(l__, q, k, c, s, tiles)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_2(l__, q, k, c, s, tiles), #![verifier::custom_err("launch of `attend`: the kernel requires `tiles <= 4`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_3(l__, q, k, c, s, tiles)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_3(l__, q, k, c, s, tiles), #![verifier::custom_err("launch of `attend`: the kernel requires `128 * tiles <= q.len()`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_4(l__, q, k, c, s, tiles)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_4(l__, q, k, c, s, tiles), #![verifier::custom_err("launch of `attend`: the kernel requires `k.len() == 64`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_5(l__, q, k, c, s, tiles)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_5(l__, q, k, c, s, tiles), #![verifier::custom_err("launch of `attend`: the kernel requires `c.len() == 128`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_6(l__, q, k, c, s, tiles)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_6(l__, q, k, c, s, tiles), #![verifier::custom_err("launch of `attend`: the kernel requires `s.len() == 128`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_7(l__, q, k, c, s, tiles)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_7(l__, q, k, c, s, tiles),
        ensures forall | id: nat | #![trigger final(dev).allocated().contains(id)]
    !old(dev).allocated().contains(id) || final(dev).allocated().contains(id), forall | b__: nat, t__: nat | #![trigger Self::s_cell(b__, t__)]
    Self::s_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) ==> f32_of_bits(final(dev).mem(s.id(), ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))))) == (Self::mma_0_acc(| i__: int | ((*old(dev)).mem(q.id(), i__)), | i__: int | ((*old(dev)).mem(k.id(), i__)), | i__: int | ((*old(dev)).mem(c.id(), i__)), (tiles as int), (((t__ as int)) as nat), 0)), forall | b__: nat, t__: nat | #![trigger Self::s_cell(b__, t__)]
    Self::s_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) ==> f32_of_bits(final(dev).mem(s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int))) == (Self::mma_0_acc(| i__: int | ((*old(dev)).mem(q.id(), i__)), | i__: int | ((*old(dev)).mem(k.id(), i__)), | i__: int | ((*old(dev)).mem(c.id(), i__)), (tiles as int), (((t__ as int)) as nat), 1)), forall | b__: nat, t__: nat | #![trigger Self::s_cell(b__, t__)]
    Self::s_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) ==> f32_of_bits(final(dev).mem(s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int))) == (Self::mma_0_acc(| i__: int | ((*old(dev)).mem(q.id(), i__)), | i__: int | ((*old(dev)).mem(k.id(), i__)), | i__: int | ((*old(dev)).mem(c.id(), i__)), (tiles as int), (((t__ as int)) as nat), 2)), forall | b__: nat, t__: nat | #![trigger Self::s_cell(b__, t__)]
    Self::s_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) ==> f32_of_bits(final(dev).mem(s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int))) == (Self::mma_0_acc(| i__: int | ((*old(dev)).mem(q.id(), i__)), | i__: int | ((*old(dev)).mem(k.id(), i__)), | i__: int | ((*old(dev)).mem(c.id(), i__)), (tiles as int), (((t__ as int)) as nat), 3)), forall | i__: int | #![trigger final(dev).mem(s.id(), i__)]
    (forall | b__: nat, t__: nat | #![trigger Self::s_other__(b__, t__)]
        Self::s_other__(b__, t__) && b__ < grid_dim && t__ < block_dim ==> ((true) ==> ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) != i__) && ((true) ==> (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int) != i__) && ((true) ==> (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int) != i__) && ((true) ==> (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int) != i__)) ==> final(dev).mem(s.id(), i__) == old(dev).mem(s.id(), i__), forall | i__: int | #![trigger final(dev).mem(q.id(), i__)]
    final(dev).mem(q.id(), i__) == old(dev).mem(q.id(), i__), forall | i__: int | #![trigger final(dev).mem(k.id(), i__)]
    final(dev).mem(k.id(), i__) == old(dev).mem(k.id(), i__), forall | i__: int | #![trigger final(dev).mem(c.id(), i__)]
    final(dev).mem(c.id(), i__) == old(dev).mem(c.id(), i__), {
        let ghost mem0__ = *dev;
        let sq = dev.alloc_shared(128);
        let k__ = attend {
            q, k, c, s, tiles, sq: &sq,
        };
        let ghost before__ = *dev;
        let run__ = launch_grid_v(dev, &k__, grid_dim, block_dim);
        proof {
            {
                assert forall | b__: nat, t__: nat | #[trigger]
                Self::s_cell(b__, t__) && b__ < grid_dim && t__ < block_dim implies((true) ==> f32_of_bits(dev.mem(s.id(), ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))))) == (Self::mma_0_acc(| i__: int | (mem0__.mem(q.id(), i__)), | i__: int | (mem0__.mem(k.id(), i__)), | i__: int | (mem0__.mem(c.id(), i__)), (tiles as int), (((t__ as int)) as nat), 0))) && ((true) ==> f32_of_bits(dev.mem(s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int))) == (Self::mma_0_acc(| i__: int | (mem0__.mem(q.id(), i__)), | i__: int | (mem0__.mem(k.id(), i__)), | i__: int | (mem0__.mem(c.id(), i__)), (tiles as int), (((t__ as int)) as nat), 1))) && ((true) ==> f32_of_bits(dev.mem(s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int))) == (Self::mma_0_acc(| i__: int | (mem0__.mem(q.id(), i__)), | i__: int | (mem0__.mem(k.id(), i__)), | i__: int | (mem0__.mem(c.id(), i__)), (tiles as int), (((t__ as int)) as nat), 2))) && ((true) ==> f32_of_bits(dev.mem(s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int))) == (Self::mma_0_acc(| i__: int | (mem0__.mem(q.id(), i__)), | i__: int | (mem0__.mem(k.id(), i__)), | i__: int | (mem0__.mem(c.id(), i__)), (tiles as int), (((t__ as int)) as nat), 3))) by {
                    if true {
                        let l__ = block_of(run__@, grid_dim as nat, b__, block_dim as nat);
                        assert (block_ran(k__, l__, mem0__, *dev));
                        k__.s_holds_18(l__, mem0__, *dev, t__);
                    }
                    if true {
                        let l__ = block_of(run__@, grid_dim as nat, b__, block_dim as nat);
                        assert (block_ran(k__, l__, mem0__, *dev));
                        k__.s_holds_19(l__, mem0__, *dev, t__);
                    }
                    if true {
                        let l__ = block_of(run__@, grid_dim as nat, b__, block_dim as nat);
                        assert (block_ran(k__, l__, mem0__, *dev));
                        k__.s_holds_20(l__, mem0__, *dev, t__);
                    }
                    if true {
                        let l__ = block_of(run__@, grid_dim as nat, b__, block_dim as nat);
                        assert (block_ran(k__, l__, mem0__, *dev));
                        k__.s_holds_21(l__, mem0__, *dev, t__);
                    }
                }
            }
            {
                assert forall | i__: int | (forall | b__: nat, t__: nat | #![trigger Self::s_other__(b__, t__)]
                    Self::s_other__(b__, t__) && b__ < grid_dim && t__ < block_dim ==> ((true) ==> ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) != i__) && ((true) ==> (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int) != i__) && ((true) ==> (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int) != i__) && ((true) ==> (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int) != i__)) implies #[trigger]
                dev.mem(s.id(), i__) == mem0__.mem(s.id(), i__) by {
                    assert forall | b__: nat | b__ < grid_dim implies never_writes(k__, #[trigger]
                        block_of(run__@, grid_dim as nat, b__, block_dim as nat), s.id(), i__) by {
                        assert forall | c__: nat, p__: nat, q__: nat, t__: nat | t__ < block_dim implies! #[trigger]
                        k__.wr(block_of(run__@, grid_dim as nat, b__, block_dim as nat), c__, p__, q__, t__, s.id(), i__) by {
                            assert (Self::s_other__(b__, t__));
                        }
                    }
                }
            }
            {
                assert forall | i__: int | #[trigger]
                dev.mem(q.id(), i__) == mem0__.mem(q.id(), i__) by {
                    assert forall | b__: nat | b__ < grid_dim implies never_writes(k__, #[trigger]
                        block_of(run__@, grid_dim as nat, b__, block_dim as nat), q.id(), i__) by {}
                }
            }
            {
                assert forall | i__: int | #[trigger]
                dev.mem(k.id(), i__) == mem0__.mem(k.id(), i__) by {
                    assert forall | b__: nat | b__ < grid_dim implies never_writes(k__, #[trigger]
                        block_of(run__@, grid_dim as nat, b__, block_dim as nat), k.id(), i__) by {}
                }
            }
            {
                assert forall | i__: int | #[trigger]
                dev.mem(c.id(), i__) == mem0__.mem(c.id(), i__) by {
                    assert forall | b__: nat | b__ < grid_dim implies never_writes(k__, #[trigger]
                        block_of(run__@, grid_dim as nat, b__, block_dim as nat), c.id(), i__) by {}
                }
            }
        }
    }
}
impl < 'a > Protocol for attend < 'a > {
    open spec fn pre(&self, l: Launch) -> bool {
        Self::contract(l, self.q, self.k, self.c, self.s, self.tiles) && self.q.id() != self.k.id() && self.q.id() != self.c.id() && self.q.id() != self.s.id() && self.q.id() != self.sq.id() && self.k.id() != self.c.id() && self.k.id() != self.s.id() && self.k.id() != self.sq.id() && self.c.id() != self.s.id() && self.c.id() != self.sq.id() && self.s.id() != self.sq.id() && self.sq.len() == 128 && self.sq.shared() && !self.q.shared() && !self.k.shared() && !self.c.shared() && !self.s.shared()
    }
    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.wr_6(l, cp, bp, wp, tid, buf, i) || self.wr_8(l, cp, bp, wp, tid, buf, i) || self.wr_10(l, cp, bp, wp, tid, buf, i) || self.wr_12(l, cp, bp, wp, tid, buf, i) || self.wr_18(l, cp, bp, wp, tid, buf, i) || self.wr_19(l, cp, bp, wp, tid, buf, i) || self.wr_20(l, cp, bp, wp, tid, buf, i) || self.wr_21(l, cp, bp, wp, tid, buf, i)
    }
    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.rd_0(l, cp, bp, wp, tid, buf, i) || self.rd_1(l, cp, bp, wp, tid, buf, i) || self.rd_2(l, cp, bp, wp, tid, buf, i) || self.rd_3(l, cp, bp, wp, tid, buf, i) || self.rd_4(l, cp, bp, wp, tid, buf, i) || self.rd_5(l, cp, bp, wp, tid, buf, i) || self.rd_7(l, cp, bp, wp, tid, buf, i) || self.rd_9(l, cp, bp, wp, tid, buf, i) || self.rd_11(l, cp, bp, wp, tid, buf, i) || self.rd_13(l, cp, bp, wp, tid, buf, i) || self.rd_14(l, cp, bp, wp, tid, buf, i) || self.rd_15(l, cp, bp, wp, tid, buf, i) || self.rd_16(l, cp, bp, wp, tid, buf, i) || self.rd_17(l, cp, bp, wp, tid, buf, i)
    }
    open spec fn bsched(&self, l: Launch) -> Seq < BlockEv > {
        Seq::new((((3int * (self.tiles as int)) + 1int)) as nat, | k: int | self.bsched_at(l, k))
    }
    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq < WarpEv > {
        Seq::new(((5int * (self.tiles as int))) as nat, | k: int | self.wsched_at(l, warp, k))
    }
    #[doc = r" The promise of every block phase: a cell holds what the stores of every thread"]
    #[doc = r" that may store to it promise (`mine`)."]
    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        forall | t__: nat, q__: nat | #![trigger self.wr(l, cp, bp, q__, t__, buf, i)]
        t__ < l.bdim && self.wr(l, cp, bp, q__, t__, buf, i) ==> self.mine(l, t__, bp, buf, i, v)
    }
    #[doc = r" What every lane supplies to a multiply-accumulate: each lane proves it of"]
    #[doc = r" its own ten words and may assume it of the words of the other lanes."]
    open spec fn mma_inv(&self, l: Launch, warp: nat, pos: nat, lane: nat, slot: nat, v: u32) -> bool {
        ({
                let v__: int = 0int + ((pos as int) - 0int) / 5int;
                (0int <= (pos as int) && ((pos as int) - 0int) % 5int == 0 && v__ < (self.tiles as int)) ==> v == Self::mma_0_word(| i__: int | (l.run.grid().stable(self.q.id(), i__)), | i__: int | (l.run.grid().stable(self.k.id(), i__)), | i__: int | (l.run.grid().stable(self.c.id(), i__)), v__, warp * 32 + lane, slot)
            })
    }
    #[doc = r" What every lane supplies to a shuffle: each lane proves it of its own operand"]
    #[doc = r" and may assume it of the operand of the lane it reads. By the position in the"]
    #[doc = r" schedule of the warp, as `wsched_at`."]
    open spec fn operand_inv(&self, l: Launch, warp: nat, pos: nat, lane: nat, v: u32) -> bool {
        ({
                let k: int = pos as int;
                if k < (5int * (self.tiles as int)) {
                    {
                        let r: int = 0int + k / 5int;
                        if (k % 5int) < 1int {
                            true
                        } else if (k % 5int) < 2int {
                            v == f32_to_bits(Self::shfl_0(| i__: int | (l.run.grid().stable(self.q.id(), i__)), | i__: int | (l.run.grid().stable(self.k.id(), i__)), | i__: int | (l.run.grid().stable(self.c.id(), i__)), r, warp * 32 + lane))
                        } else if (k % 5int) < 3int {
                            v == f32_to_bits(Self::shfl_1(| i__: int | (l.run.grid().stable(self.q.id(), i__)), | i__: int | (l.run.grid().stable(self.k.id(), i__)), | i__: int | (l.run.grid().stable(self.c.id(), i__)), r, warp * 32 + lane))
                        } else if (k % 5int) < 4int {
                            v == f32_to_bits(Self::shfl_2(| i__: int | (l.run.grid().stable(self.q.id(), i__)), | i__: int | (l.run.grid().stable(self.k.id(), i__)), | i__: int | (l.run.grid().stable(self.c.id(), i__)), r, warp * 32 + lane))
                        } else {
                            v == f32_to_bits(Self::shfl_3(| i__: int | (l.run.grid().stable(self.q.id(), i__)), | i__: int | (l.run.grid().stable(self.k.id(), i__)), | i__: int | (l.run.grid().stable(self.c.id(), i__)), r, warp * 32 + lane))
                        }
                    }
                } else {
                    true
                }
            })
    }
    #[doc = r" The number of block barriers every thread executes."]
    open spec fn last_phase(&self, l: Launch) -> Option < nat > {
        Some(((2int * (self.tiles as int))) as nat)
    }
    #[doc = r" The kernel issues asynchronous copies."]
    open spec fn async_copies(&self) -> bool {
        true
    }
    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_6(l, cp1, bp1, wp1, t1, buf, i) && self.wr_6(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_6_at(l, t1, p_r), self.wr_6_at(l, t2, q_r)] self.wr_6_at(l, t1, p_r) && self.wr_6_at(l, t2, q_r) && (4int * (t1 as int)) == (4int * (t2 as int)) && (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)) implies false by {
                self.race_6_6(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_6(l, cp1, bp1, wp1, t1, buf, i) && self.wr_8(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_6_at(l, t1, p_r), self.wr_8_at(l, t2, q_r)] self.wr_6_at(l, t1, p_r) && self.wr_8_at(l, t2, q_r) && (4int * (t1 as int)) == ((4int * (t2 as int)) + 1int) && (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)) implies false by {
                self.race_6_8(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_6(l, cp1, bp1, wp1, t1, buf, i) && self.wr_10(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_6_at(l, t1, p_r), self.wr_10_at(l, t2, q_r)] self.wr_6_at(l, t1, p_r) && self.wr_10_at(l, t2, q_r) && (4int * (t1 as int)) == ((4int * (t2 as int)) + 2int) && (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)) implies false by {
                self.race_6_10(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_6(l, cp1, bp1, wp1, t1, buf, i) && self.wr_12(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_6_at(l, t1, p_r), self.wr_12_at(l, t2, q_r)] self.wr_6_at(l, t1, p_r) && self.wr_12_at(l, t2, q_r) && (4int * (t1 as int)) == ((4int * (t2 as int)) + 3int) && (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)) implies false by {
                self.race_6_12(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_6(l, cp1, bp1, wp1, t1, buf, i) && self.rd_14(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_6_at(l, t1, p_r), self.rd_14_at(l, t2, q_r)] self.wr_6_at(l, t1, p_r) && self.rd_14_at(l, t2, q_r) && (4int * (t1 as int)) == ((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) && (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)) implies false by {
                self.race_6_14(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_6(l, cp1, bp1, wp1, t1, buf, i) && self.rd_15(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_6_at(l, t1, p_r), self.rd_15_at(l, t2, q_r)] self.wr_6_at(l, t1, p_r) && self.rd_15_at(l, t2, q_r) && (4int * (t1 as int)) == (((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) + 64int) && (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)) implies false by {
                self.race_6_15(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_6(l, cp1, bp1, wp1, t1, buf, i) && self.rd_16(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_6_at(l, t1, p_r), self.rd_16_at(l, t2, q_r)] self.wr_6_at(l, t1, p_r) && self.rd_16_at(l, t2, q_r) && (4int * (t1 as int)) == (((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) + 4int) && (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)) implies false by {
                self.race_6_16(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_6(l, cp1, bp1, wp1, t1, buf, i) && self.rd_17(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_6_at(l, t1, p_r), self.rd_17_at(l, t2, q_r)] self.wr_6_at(l, t1, p_r) && self.rd_17_at(l, t2, q_r) && (4int * (t1 as int)) == (((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) + 68int) && (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)) implies false by {
                self.race_6_17(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_8(l, cp1, bp1, wp1, t1, buf, i) && self.wr_6(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_8_at(l, t1, p_r), self.wr_6_at(l, t2, q_r)] self.wr_8_at(l, t1, p_r) && self.wr_6_at(l, t2, q_r) && ((4int * (t1 as int)) + 1int) == (4int * (t2 as int)) && (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)) implies false by {
                self.race_6_8(l, t2, t1, q_r, p_r);
            }
        }
        if self.wr_8(l, cp1, bp1, wp1, t1, buf, i) && self.wr_8(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_8_at(l, t1, p_r), self.wr_8_at(l, t2, q_r)] self.wr_8_at(l, t1, p_r) && self.wr_8_at(l, t2, q_r) && ((4int * (t1 as int)) + 1int) == ((4int * (t2 as int)) + 1int) && (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)) implies false by {
                self.race_8_8(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_8(l, cp1, bp1, wp1, t1, buf, i) && self.wr_10(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_8_at(l, t1, p_r), self.wr_10_at(l, t2, q_r)] self.wr_8_at(l, t1, p_r) && self.wr_10_at(l, t2, q_r) && ((4int * (t1 as int)) + 1int) == ((4int * (t2 as int)) + 2int) && (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)) implies false by {
                self.race_8_10(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_8(l, cp1, bp1, wp1, t1, buf, i) && self.wr_12(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_8_at(l, t1, p_r), self.wr_12_at(l, t2, q_r)] self.wr_8_at(l, t1, p_r) && self.wr_12_at(l, t2, q_r) && ((4int * (t1 as int)) + 1int) == ((4int * (t2 as int)) + 3int) && (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)) implies false by {
                self.race_8_12(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_8(l, cp1, bp1, wp1, t1, buf, i) && self.rd_14(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_8_at(l, t1, p_r), self.rd_14_at(l, t2, q_r)] self.wr_8_at(l, t1, p_r) && self.rd_14_at(l, t2, q_r) && ((4int * (t1 as int)) + 1int) == ((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) && (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)) implies false by {
                self.race_8_14(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_8(l, cp1, bp1, wp1, t1, buf, i) && self.rd_15(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_8_at(l, t1, p_r), self.rd_15_at(l, t2, q_r)] self.wr_8_at(l, t1, p_r) && self.rd_15_at(l, t2, q_r) && ((4int * (t1 as int)) + 1int) == (((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) + 64int) && (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)) implies false by {
                self.race_8_15(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_8(l, cp1, bp1, wp1, t1, buf, i) && self.rd_16(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_8_at(l, t1, p_r), self.rd_16_at(l, t2, q_r)] self.wr_8_at(l, t1, p_r) && self.rd_16_at(l, t2, q_r) && ((4int * (t1 as int)) + 1int) == (((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) + 4int) && (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)) implies false by {
                self.race_8_16(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_8(l, cp1, bp1, wp1, t1, buf, i) && self.rd_17(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_8_at(l, t1, p_r), self.rd_17_at(l, t2, q_r)] self.wr_8_at(l, t1, p_r) && self.rd_17_at(l, t2, q_r) && ((4int * (t1 as int)) + 1int) == (((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) + 68int) && (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)) implies false by {
                self.race_8_17(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_10(l, cp1, bp1, wp1, t1, buf, i) && self.wr_6(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_10_at(l, t1, p_r), self.wr_6_at(l, t2, q_r)] self.wr_10_at(l, t1, p_r) && self.wr_6_at(l, t2, q_r) && ((4int * (t1 as int)) + 2int) == (4int * (t2 as int)) && (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)) implies false by {
                self.race_6_10(l, t2, t1, q_r, p_r);
            }
        }
        if self.wr_10(l, cp1, bp1, wp1, t1, buf, i) && self.wr_8(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_10_at(l, t1, p_r), self.wr_8_at(l, t2, q_r)] self.wr_10_at(l, t1, p_r) && self.wr_8_at(l, t2, q_r) && ((4int * (t1 as int)) + 2int) == ((4int * (t2 as int)) + 1int) && (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)) implies false by {
                self.race_8_10(l, t2, t1, q_r, p_r);
            }
        }
        if self.wr_10(l, cp1, bp1, wp1, t1, buf, i) && self.wr_10(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_10_at(l, t1, p_r), self.wr_10_at(l, t2, q_r)] self.wr_10_at(l, t1, p_r) && self.wr_10_at(l, t2, q_r) && ((4int * (t1 as int)) + 2int) == ((4int * (t2 as int)) + 2int) && (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)) implies false by {
                self.race_10_10(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_10(l, cp1, bp1, wp1, t1, buf, i) && self.wr_12(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_10_at(l, t1, p_r), self.wr_12_at(l, t2, q_r)] self.wr_10_at(l, t1, p_r) && self.wr_12_at(l, t2, q_r) && ((4int * (t1 as int)) + 2int) == ((4int * (t2 as int)) + 3int) && (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)) implies false by {
                self.race_10_12(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_10(l, cp1, bp1, wp1, t1, buf, i) && self.rd_14(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_10_at(l, t1, p_r), self.rd_14_at(l, t2, q_r)] self.wr_10_at(l, t1, p_r) && self.rd_14_at(l, t2, q_r) && ((4int * (t1 as int)) + 2int) == ((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) && (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)) implies false by {
                self.race_10_14(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_10(l, cp1, bp1, wp1, t1, buf, i) && self.rd_15(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_10_at(l, t1, p_r), self.rd_15_at(l, t2, q_r)] self.wr_10_at(l, t1, p_r) && self.rd_15_at(l, t2, q_r) && ((4int * (t1 as int)) + 2int) == (((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) + 64int) && (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)) implies false by {
                self.race_10_15(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_10(l, cp1, bp1, wp1, t1, buf, i) && self.rd_16(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_10_at(l, t1, p_r), self.rd_16_at(l, t2, q_r)] self.wr_10_at(l, t1, p_r) && self.rd_16_at(l, t2, q_r) && ((4int * (t1 as int)) + 2int) == (((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) + 4int) && (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)) implies false by {
                self.race_10_16(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_10(l, cp1, bp1, wp1, t1, buf, i) && self.rd_17(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_10_at(l, t1, p_r), self.rd_17_at(l, t2, q_r)] self.wr_10_at(l, t1, p_r) && self.rd_17_at(l, t2, q_r) && ((4int * (t1 as int)) + 2int) == (((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) + 68int) && (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)) implies false by {
                self.race_10_17(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_12(l, cp1, bp1, wp1, t1, buf, i) && self.wr_6(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_12_at(l, t1, p_r), self.wr_6_at(l, t2, q_r)] self.wr_12_at(l, t1, p_r) && self.wr_6_at(l, t2, q_r) && ((4int * (t1 as int)) + 3int) == (4int * (t2 as int)) && (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)) implies false by {
                self.race_6_12(l, t2, t1, q_r, p_r);
            }
        }
        if self.wr_12(l, cp1, bp1, wp1, t1, buf, i) && self.wr_8(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_12_at(l, t1, p_r), self.wr_8_at(l, t2, q_r)] self.wr_12_at(l, t1, p_r) && self.wr_8_at(l, t2, q_r) && ((4int * (t1 as int)) + 3int) == ((4int * (t2 as int)) + 1int) && (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)) implies false by {
                self.race_8_12(l, t2, t1, q_r, p_r);
            }
        }
        if self.wr_12(l, cp1, bp1, wp1, t1, buf, i) && self.wr_10(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_12_at(l, t1, p_r), self.wr_10_at(l, t2, q_r)] self.wr_12_at(l, t1, p_r) && self.wr_10_at(l, t2, q_r) && ((4int * (t1 as int)) + 3int) == ((4int * (t2 as int)) + 2int) && (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)) implies false by {
                self.race_10_12(l, t2, t1, q_r, p_r);
            }
        }
        if self.wr_12(l, cp1, bp1, wp1, t1, buf, i) && self.wr_12(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_12_at(l, t1, p_r), self.wr_12_at(l, t2, q_r)] self.wr_12_at(l, t1, p_r) && self.wr_12_at(l, t2, q_r) && ((4int * (t1 as int)) + 3int) == ((4int * (t2 as int)) + 3int) && (2int * (p_r as int)) <= (2int * (q_r as int)) && (2int * (q_r as int)) <= (2int * (p_r as int)) implies false by {
                self.race_12_12(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_12(l, cp1, bp1, wp1, t1, buf, i) && self.rd_14(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_12_at(l, t1, p_r), self.rd_14_at(l, t2, q_r)] self.wr_12_at(l, t1, p_r) && self.rd_14_at(l, t2, q_r) && ((4int * (t1 as int)) + 3int) == ((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) && (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)) implies false by {
                self.race_12_14(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_12(l, cp1, bp1, wp1, t1, buf, i) && self.rd_15(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_12_at(l, t1, p_r), self.rd_15_at(l, t2, q_r)] self.wr_12_at(l, t1, p_r) && self.rd_15_at(l, t2, q_r) && ((4int * (t1 as int)) + 3int) == (((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) + 64int) && (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)) implies false by {
                self.race_12_15(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_12(l, cp1, bp1, wp1, t1, buf, i) && self.rd_16(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_12_at(l, t1, p_r), self.rd_16_at(l, t2, q_r)] self.wr_12_at(l, t1, p_r) && self.rd_16_at(l, t2, q_r) && ((4int * (t1 as int)) + 3int) == (((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) + 4int) && (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)) implies false by {
                self.race_12_16(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_12(l, cp1, bp1, wp1, t1, buf, i) && self.rd_17(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_r: int, q_r: int | #! [trigger self.wr_12_at(l, t1, p_r), self.rd_17_at(l, t2, q_r)] self.wr_12_at(l, t1, p_r) && self.rd_17_at(l, t2, q_r) && ((4int * (t1 as int)) + 3int) == (((8int * ((t2 as int) / 4int)) + ((t2 as int) % 4int)) + 68int) && (2int * (p_r as int)) <= ((2int * (q_r as int)) + 1int) && ((2int * (q_r as int)) + 1int) <= (2int * (p_r as int)) implies false by {
                self.race_12_17(l, t1, t2, p_r, q_r);
            }
        }
        if self.wr_18(l, cp1, bp1, wp1, t1, buf, i) && self.wr_18(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_18_18(l, t1, t2);
        }
        if self.wr_18(l, cp1, bp1, wp1, t1, buf, i) && self.wr_19(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_18_19(l, t1, t2);
        }
        if self.wr_18(l, cp1, bp1, wp1, t1, buf, i) && self.wr_20(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_18_20(l, t1, t2);
        }
        if self.wr_18(l, cp1, bp1, wp1, t1, buf, i) && self.wr_21(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_18_21(l, t1, t2);
        }
        if self.wr_19(l, cp1, bp1, wp1, t1, buf, i) && self.wr_18(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_18_19(l, t2, t1);
        }
        if self.wr_19(l, cp1, bp1, wp1, t1, buf, i) && self.wr_19(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_19_19(l, t1, t2);
        }
        if self.wr_19(l, cp1, bp1, wp1, t1, buf, i) && self.wr_20(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_19_20(l, t1, t2);
        }
        if self.wr_19(l, cp1, bp1, wp1, t1, buf, i) && self.wr_21(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_19_21(l, t1, t2);
        }
        if self.wr_20(l, cp1, bp1, wp1, t1, buf, i) && self.wr_18(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_18_20(l, t2, t1);
        }
        if self.wr_20(l, cp1, bp1, wp1, t1, buf, i) && self.wr_19(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_19_20(l, t2, t1);
        }
        if self.wr_20(l, cp1, bp1, wp1, t1, buf, i) && self.wr_20(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_20_20(l, t1, t2);
        }
        if self.wr_20(l, cp1, bp1, wp1, t1, buf, i) && self.wr_21(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_20_21(l, t1, t2);
        }
        if self.wr_21(l, cp1, bp1, wp1, t1, buf, i) && self.wr_18(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_18_21(l, t2, t1);
        }
        if self.wr_21(l, cp1, bp1, wp1, t1, buf, i) && self.wr_19(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_19_21(l, t2, t1);
        }
        if self.wr_21(l, cp1, bp1, wp1, t1, buf, i) && self.wr_20(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_20_21(l, t2, t1);
        }
        if self.wr_21(l, cp1, bp1, wp1, t1, buf, i) && self.wr_21(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_21_21(l, t1, t2);
        }
    }
}
impl < 'a > GridProtocol for attend < 'a > {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_18(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_18(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_18_18(l1, t1, l2, t2);
        }
        if self.wr_18(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_19(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_18_19(l1, t1, l2, t2);
        }
        if self.wr_18(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_20(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_18_20(l1, t1, l2, t2);
        }
        if self.wr_18(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_21(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_18_21(l1, t1, l2, t2);
        }
        if self.wr_19(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_18(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_18_19(l2, t2, l1, t1);
        }
        if self.wr_19(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_19(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_19_19(l1, t1, l2, t2);
        }
        if self.wr_19(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_20(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_19_20(l1, t1, l2, t2);
        }
        if self.wr_19(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_21(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_19_21(l1, t1, l2, t2);
        }
        if self.wr_20(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_18(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_18_20(l2, t2, l1, t1);
        }
        if self.wr_20(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_19(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_19_20(l2, t2, l1, t1);
        }
        if self.wr_20(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_20(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_20_20(l1, t1, l2, t2);
        }
        if self.wr_20(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_21(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_20_21(l1, t1, l2, t2);
        }
        if self.wr_21(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_18(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_18_21(l2, t2, l1, t1);
        }
        if self.wr_21(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_19(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_19_21(l2, t2, l1, t1);
        }
        if self.wr_21(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_20(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_20_21(l2, t2, l1, t1);
        }
        if self.wr_21(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_21(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_21_21(l1, t1, l2, t2);
        }
    }
}
impl < 'a > Kernel for attend < 'a > {
    #[verifier::loop_isolation(false)]
    #[allow(unused_variables, unused_mut, unused_parens, unused_braces, unused_assignments, non_snake_case)]
    #[verifier::rlimit(50)]
    fn body(&self, th__: &mut Thread < Self >) {
        let q = self.q;
        let k = self.k;
        let c = self.c;
        let s = self.s;
        let tiles = self.tiles;
        let sq = self.sq;
        let g = th__.thread_idx() / 4;
        let t = th__.thread_idx() % 4;
        let b = [({
                    let idx__0 = g * 8 + t;
                    let ld__0 = k.read(idx__0, th__);
                    proof {
                        self.quiet__k();
                        #[verifier::custom_err("the kernel inference uses the value loaded from `k` as one that every thread of the launch gets; that needs that no thread stores to `k`, which could not be shown")]
                        assert (th__@.grid_quiescent(self.k.id(), idx__0 as int));
                    }
                    ld__0
                }), ({
                    let idx__1 = g * 8 + t + 4;
                    let ld__1 = k.read(idx__1, th__);
                    proof {
                        self.quiet__k();
                        #[verifier::custom_err("the kernel inference uses the value loaded from `k` as one that every thread of the launch gets; that needs that no thread stores to `k`, which could not be shown")]
                        assert (th__@.grid_quiescent(self.k.id(), idx__1 as int));
                    }
                    ld__1
                })];
        let mut acc = [uint_as_float(({
                        let idx__2 = g * 8 + 2 * t;
                        let ld__2 = c.read(idx__2, th__);
                        proof {
                            self.quiet__c();
                            #[verifier::custom_err("the kernel inference uses the value loaded from `c` as one that every thread of the launch gets; that needs that no thread stores to `c`, which could not be shown")]
                            assert (th__@.grid_quiescent(self.c.id(), idx__2 as int));
                        }
                        ld__2
                    })), uint_as_float(({
                        let idx__3 = g * 8 + 2 * t + 1;
                        let ld__3 = c.read(idx__3, th__);
                        proof {
                            self.quiet__c();
                            #[verifier::custom_err("the kernel inference uses the value loaded from `c` as one that every thread of the launch gets; that needs that no thread stores to `c`, which could not be shown")]
                            assert (th__@.grid_quiescent(self.c.id(), idx__3 as int));
                        }
                        ld__3
                    })), uint_as_float(({
                        let idx__4 = (g + 8) * 8 + 2 * t;
                        let ld__4 = c.read(idx__4, th__);
                        proof {
                            self.quiet__c();
                            #[verifier::custom_err("the kernel inference uses the value loaded from `c` as one that every thread of the launch gets; that needs that no thread stores to `c`, which could not be shown")]
                            assert (th__@.grid_quiescent(self.c.id(), idx__4 as int));
                        }
                        ld__4
                    })), uint_as_float(({
                        let idx__5 = (g + 8) * 8 + 2 * t + 1;
                        let ld__5 = c.read(idx__5, th__);
                        proof {
                            self.quiet__c();
                            #[verifier::custom_err("the kernel inference uses the value loaded from `c` as one that every thread of the launch gets; that needs that no thread stores to `c`, which could not be shown")]
                            assert (th__@.grid_quiescent(self.c.id(), idx__5 as int));
                        }
                        ld__5
                    }))];
        let mut m0: f32 = uint_as_float(0xff80_0000);
        let mut m1: f32 = uint_as_float(0xff80_0000);
        proof {
            Self::mma_0_acc_is(| i__: int | (th__@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.c.id(), i__)), 0, th__@.tid);
            Self::m_at_is(| i__: int | (th__@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.c.id(), i__)), 0, th__@.tid);
        }
        {
            let r__lo = 0;
            let r__hi = tiles;
            let mut r = r__lo;
            let e__: Ghost < State < Self > > = Ghost(old(th__)@);
            proof {
                assert (th__.flights() =~= Map::< (nat, int), Flight >::empty());
            }
            #[verifier::loop_isolation(true)]
            while th__.uniform_block(r < r__hi)
                invariant r__lo <= r && r <= r__hi, th__@ == (State {
                    bphase: ((2int * (r as int))) as nat, bpc: ((3int * (r as int))) as nat, wphase: (0int) as nat, wpc: ((5int * (r as int))) as nat, ..old(th__)@
                }), acc@ [0] == (Self::mma_0_acc(| i__: int | (th__@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.c.id(), i__)), (r as int), (((th__@.tid as int)) as nat), 0)), acc@ [1] == (Self::mma_0_acc(| i__: int | (th__@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.c.id(), i__)), (r as int), (((th__@.tid as int)) as nat), 1)), acc@ [2] == (Self::mma_0_acc(| i__: int | (th__@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.c.id(), i__)), (r as int), (((th__@.tid as int)) as nat), 2)), acc@ [3] == (Self::mma_0_acc(| i__: int | (th__@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.c.id(), i__)), (r as int), (((th__@.tid as int)) as nat), 3)), m0 == (Self::m0_at(| i__: int | (th__@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.c.id(), i__)), (r as int), (((th__@.tid as int)) as nat))), m1 == (Self::m1_at(| i__: int | (th__@.launch.run.grid().stable(self.q.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.k.id(), i__)), | i__: int | (th__@.launch.run.grid().stable(self.c.id(), i__)), (r as int), (((th__@.tid as int)) as nat))), th__.stores() == Map::< (nat, int), u32 >::empty(), forall | d__: (nat, int) | #![trigger th__.flights().contains_key(d__)]
            th__.flights().contains_key(d__) <==> (false), th__.stores() == Map::< (nat, int), u32 >::empty(), old(th__)@.at_entry(*self), e__@ == old(th__)@, (r__lo as int) == 0int, (r__hi as int) == (self.tiles as int), (b@ [0] as int) == (th__@.launch.run.grid().stable(self.k.id(), ((8int * ((th__@.tid as int) / 4int)) + ((th__@.tid as int) % 4int))) as int), (b@ [1] as int) == (th__@.launch.run.grid().stable(self.k.id(), (((8int * ((th__@.tid as int) / 4int)) + ((th__@.tid as int) % 4int)) + 4int)) as int), (g as int) == ((th__@.tid as int) / 4int), (t as int) == ((th__@.tid as int) % 4int),
                decreases r__hi - r, {
                {
                    self.stretch_0(th__, e__, r);
                    self.stretch_1(th__, e__, r);
                    {
                        let out__ = self.stretch_2(th__, e__, r, acc, b, g, m0, m1, t);
                        acc = out__.0;
                        m0 = out__.1;
                        m1 = out__.2;
                    }
                }
                proof {
                    assert (th__.flights() =~= Map::< (nat, int), Flight >::empty());
                }
                r = r + 1;
            };
            proof {
                assert (th__.flights() =~= Map::< (nat, int), Flight >::empty());
            }
        }
        {
            let val__12 = float_as_uint(acc[0]);
            let idx__12 = g * 8 + 2 * t;
            s.write(idx__12, val__12, th__);
        };
        {
            let val__13 = float_as_uint(acc[1]);
            let idx__13 = g * 8 + 2 * t + 1;
            s.write(idx__13, val__13, th__);
        };
        {
            let val__14 = float_as_uint(acc[2]);
            let idx__14 = (g + 8) * 8 + 2 * t;
            s.write(idx__14, val__14, th__);
        };
        {
            let val__15 = float_as_uint(acc[3]);
            let idx__15 = (g + 8) * 8 + 2 * t + 1;
            s.write(idx__15, val__15, th__);
        };
        proof {
            assert ((forall | d__: (nat, int) | #![trigger th__.flights().contains_key(d__)]
                    !th__.flights().contains_key(d__)) ==> th__.flights() =~= Map::< (nat, int), Flight >::empty());
        };
        proof {
            let l__ = th__@.launch;
            let t__ = th__@.tid;
            assert forall | buf__: nat, i__: int, q__: nat | #[trigger]
            self.wr(l__, 0, (((2int * (self.tiles as int))) as nat), q__, t__, buf__, i__) implies self.next(l__, 0, (((2int * (self.tiles as int))) as nat), buf__, i__, th__.leaves(buf__, i__),) by {
                assert forall | t2__: nat, q2__: nat | t2__ < l__.bdim && #[trigger]
                self.wr(l__, 0, (((2int * (self.tiles as int))) as nat), q2__, t2__, buf__, i__) implies self.mine(l__, t2__, (((2int * (self.tiles as int))) as nat), buf__, i__, th__.leaves(buf__, i__),) by {
                    if t2__ != t__ {
                        self.race_free(l__, t__, 0, (((2int * (self.tiles as int))) as nat), q__, t2__, 0, (((2int * (self.tiles as int))) as nat), q2__, buf__, i__);
                    }
                }
            }
        }
    }
}
/// Row `r` of a matrix of sixteen BF16 columns that `m` holds from cell `at` on, two elements
/// to a cell and eight cells to a row.
pub open spec fn row(m: spec_fn(int) -> u32, at: int, r: int) -> Seq<u32> {
    Seq::new(16, |k: int| half(m(at + r * 8 + k / 2), (k % 2) as nat))
}

pub open spec fn neg_inf() -> f32 {
    f32_of_bits(0xff80_0000)
}

/// Element (i, j) of the accumulator (sixteen rows, eight columns) before tile `n`: what the
/// host supplied, then what the product on the tile before left there, multiplied by the
/// factor of its row. The factor is the one of the lane that holds the element, lane j / 2
/// of the four lanes of the row.
pub open spec fn o(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, i: int, j: int) -> f32
    decreases n, 1int,
{
    if n == 0 {
        f32_of_bits(cm(i * 8 + j))
    } else {
        fmul(
            d(qm, km, cm, (n - 1) as nat, i, j),
            fexp2(fsub(mx(qm, km, cm, (n - 1) as nat, i, j / 2), mx(qm, km, cm, n, i, j / 2))),
        )
    }
}

/// Element (i, j) of what the product on tile `n` leaves: a step of the device's function,
/// on row i of the sixteen rows of that tile.
pub open spec fn d(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, i: int, j: int) -> f32
    decreases n, 2int,
{
    mma_bf16_elem(i, j, row(qm, 128 * (n as int), i), row(km, 0, j), o(qm, km, cm, n, i, j))
}

/// The maximum of row i of that product, as lane t of the four lanes of the row takes it.
/// The device's maximum is not assumed to commute or to associate, so the four lanes do not
/// take the same expression: a lane takes its own two elements (columns 2t and 2t + 1),
/// then the pair of its neighbour, then what the other two lanes have at that point.
pub open spec fn pair(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, i: int, t: int) -> f32
    decreases n, 3int,
{
    fmax(d(qm, km, cm, n, i, 2 * t), d(qm, km, cm, n, i, 2 * t + 1))
}

pub open spec fn quad(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, i: int, t: int) -> f32
    decreases n, 4int,
{
    fmax(pair(qm, km, cm, n, i, t), pair(qm, km, cm, n, i, if t % 2 == 0 { t + 1 } else { t - 1 }))
}

pub open spec fn row_max(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, i: int, t: int) -> f32
    decreases n, 5int,
{
    fmax(quad(qm, km, cm, n, i, t), quad(qm, km, cm, n, i, (t + 2) % 4))
}

/// The running maximum of row i before tile `n`, as that lane keeps it.
pub open spec fn mx(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, i: int, t: int) -> f32
    decreases n, 0int,
{
    if n == 0 {
        neg_inf()
    } else {
        fmax(mx(qm, km, cm, (n - 1) as nat, i, t), row_max(qm, km, cm, (n - 1) as nat, i, t))
    }
}

/// The lane that a shuffle names is in the same group of four lanes, so it holds elements of
/// the same two rows: the neighbour for 1, the lane two further or two back for 2.
proof fn xor_lanes(lane: nat)
    requires
        lane < 32,
    ensures
        xor_lane(lane, 1) < 32,
        xor_lane(lane, 1) / 4 == lane / 4,
        (xor_lane(lane, 1) % 4) as int == (if (lane % 4) % 2 == 0 { (lane % 4) as int + 1 } else { (lane % 4) as int - 1 }),
        xor_lane(lane, 2) < 32,
        xor_lane(lane, 2) / 4 == lane / 4,
        (xor_lane(lane, 2) % 4) as int == (lane % 4 + 2) % 4,
{
    let x = lane as u32;
    assert(x < 32 ==> (x ^ 1) < 32 && (x ^ 1) / 4 == x / 4 && (x ^ 2) < 32 && (x ^ 2) / 4 == x / 4) by (bit_vector);
    assert(x < 32 && (x % 4) % 2 == 0 ==> (x ^ 1) % 4 == x % 4 + 1) by (bit_vector);
    assert(x < 32 && (x % 4) % 2 != 0 ==> (x ^ 1) % 4 + 1 == x % 4) by (bit_vector);
    assert(x < 32 ==> (x ^ 2) % 4 == (x % 4 + 2) % 4) by (bit_vector);
}

/// Row i of the A of the product on tile `n` is row i of that tile.
proof fn a_row(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, i: int)
    requires
        0 <= i < 16,
    ensures
        Seq::new(16, |k: int| attend::mma_0_a(qm, km, cm, n as int, 0, i, k)) =~= row(qm, 128 * (n as int), i),
{
}

/// Column j of its B is row j of the keys.
proof fn b_column(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, j: int)
    requires
        0 <= j < 8,
    ensures
        Seq::new(16, |k: int| attend::mma_0_b(qm, km, cm, n as int, 0, k, j)) =~= row(km, 0, j),
{
}

/// The fragment of a lane is its four elements of the product, when its register held its
/// four elements of the accumulator.
proof fn fragment(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, lane: nat, e: nat)
    requires
        lane < 32,
        e < 4,
        attend::mma_0_acc(qm, km, cm, n as int, lane, e) == o(qm, km, cm, n, mma_row(lane, e), mma_col(lane, e)),
    ensures
        attend::mma_0_frag(qm, km, cm, n as int, lane, e) == d(qm, km, cm, n, mma_row(lane, e), mma_col(lane, e)),
{
    attend::mma_0_frag_is(qm, km, cm, n as int, lane, e);
    a_row(qm, km, cm, n, mma_row(lane, e));
    b_column(qm, km, cm, n, mma_col(lane, e));
}

/// The registers of every lane before tile `n` are the accumulator: lane 4g + t holds
/// elements (g, 2t), (g, 2t + 1), (g + 8, 2t) and (g + 8, 2t + 1).
pub open spec fn registers(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat) -> bool {
    forall|lane: nat, e: nat|
        lane < 32 && e < 4 ==> (#[trigger] attend::mma_0_acc(qm, km, cm, n as int, lane, e)) == o(
            qm,
            km,
            cm,
            n,
            mma_row(lane, e),
            mma_col(lane, e),
        )
}

/// The running maxima that every lane keeps before tile `n` are those of its two rows.
pub open spec fn maxima(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat) -> bool {
    &&& forall|lane: nat|
        lane < 32 ==> (#[trigger] attend::m0_at(qm, km, cm, n as int, lane)) == mx(qm, km, cm, n, (lane / 4) as int, (lane % 4) as int)
    &&& forall|lane: nat|
        lane < 32 ==> (#[trigger] attend::m1_at(qm, km, cm, n as int, lane)) == mx(qm, km, cm, n, (lane / 4) as int + 8, (lane % 4) as int)
}

/// What a lane supplies to its shuffles, and what it has of a row after them: the maximum of
/// its pair, of its pair and its neighbour's, of the row.
proof fn own_pair(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, lane: nat)
    requires
        lane < 32,
        registers(qm, km, cm, n),
    ensures
        attend::shfl_0(qm, km, cm, n as int, lane) == pair(qm, km, cm, n, (lane / 4) as int, (lane % 4) as int),
        attend::shfl_2(qm, km, cm, n as int, lane) == pair(qm, km, cm, n, (lane / 4) as int + 8, (lane % 4) as int),
{
    attend::shfl_is(qm, km, cm, n as int, lane);
    fragment(qm, km, cm, n, lane, 0);
    fragment(qm, km, cm, n, lane, 1);
    fragment(qm, km, cm, n, lane, 2);
    fragment(qm, km, cm, n, lane, 3);
}

proof fn two_pairs(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, lane: nat)
    requires
        lane < 32,
        registers(qm, km, cm, n),
    ensures
        attend::shfl_1(qm, km, cm, n as int, lane) == quad(qm, km, cm, n, (lane / 4) as int, (lane % 4) as int),
        attend::shfl_3(qm, km, cm, n as int, lane) == quad(qm, km, cm, n, (lane / 4) as int + 8, (lane % 4) as int),
{
    attend::shfl_is(qm, km, cm, n as int, lane);
    let other = xor_lane(lane, 1);
    xor_lanes(lane);
    own_pair(qm, km, cm, n, lane);
    own_pair(qm, km, cm, n, other);
    assert(attend::shfl_1(qm, km, cm, n as int, lane) == fmax(
        attend::shfl_0(qm, km, cm, n as int, lane),
        attend::shfl_0(qm, km, cm, n as int, other),
    ));
    assert(attend::shfl_3(qm, km, cm, n as int, lane) == fmax(
        attend::shfl_2(qm, km, cm, n as int, lane),
        attend::shfl_2(qm, km, cm, n as int, other),
    ));
}

proof fn whole_row(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, lane: nat)
    requires
        lane < 32,
        registers(qm, km, cm, n),
    ensures
        fmax(attend::shfl_1(qm, km, cm, n as int, lane), attend::shfl_1(qm, km, cm, n as int, xor_lane(lane, 2)))
            == row_max(qm, km, cm, n, (lane / 4) as int, (lane % 4) as int),
        fmax(attend::shfl_3(qm, km, cm, n as int, lane), attend::shfl_3(qm, km, cm, n as int, xor_lane(lane, 2)))
            == row_max(qm, km, cm, n, (lane / 4) as int + 8, (lane % 4) as int),
{
    xor_lanes(lane);
    two_pairs(qm, km, cm, n, lane);
    two_pairs(qm, km, cm, n, xor_lane(lane, 2));
}

/// Before the first tile a lane holds what the host supplied, and no maximum yet.
proof fn first(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, lane: nat)
    requires
        lane < 32,
    ensures
        forall|e: nat| e < 4 ==> (#[trigger] attend::mma_0_acc(qm, km, cm, 0, lane, e)) == o(qm, km, cm, 0, mma_row(lane, e), mma_col(lane, e)),
        attend::m0_at(qm, km, cm, 0, lane) == mx(qm, km, cm, 0, (lane / 4) as int, (lane % 4) as int),
        attend::m1_at(qm, km, cm, 0, lane) == mx(qm, km, cm, 0, (lane / 4) as int + 8, (lane % 4) as int),
{
    attend::mma_0_acc_is(qm, km, cm, 0, lane);
    attend::m_at_is(qm, km, cm, 0, lane);
}

/// A round keeps the running maxima of a lane: the old one and the maximum of the row.
proof fn next_maxima(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, p: nat, lane: nat)
    requires
        lane < 32,
        registers(qm, km, cm, p),
        maxima(qm, km, cm, p),
    ensures
        attend::m0_at(qm, km, cm, (p + 1) as int, lane) == mx(qm, km, cm, p + 1, (lane / 4) as int, (lane % 4) as int),
        attend::m1_at(qm, km, cm, (p + 1) as int, lane) == mx(qm, km, cm, p + 1, (lane / 4) as int + 8, (lane % 4) as int),
{
    whole_row(qm, km, cm, p, lane);
    attend::m_at_is(qm, km, cm, (p + 1) as int, lane);
    assert(attend::m0_at(qm, km, cm, p as int, lane) == mx(qm, km, cm, p, (lane / 4) as int, (lane % 4) as int));
    assert(attend::m1_at(qm, km, cm, p as int, lane) == mx(qm, km, cm, p, (lane / 4) as int + 8, (lane % 4) as int));
}

/// A round keeps the register of a lane: its fragment of the product by the factor of the row.
proof fn next_register(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, p: nat, lane: nat, e: nat)
    requires
        lane < 32,
        e < 4,
        registers(qm, km, cm, p),
        maxima(qm, km, cm, p),
    ensures
        attend::mma_0_acc(qm, km, cm, (p + 1) as int, lane, e) == o(qm, km, cm, p + 1, mma_row(lane, e), mma_col(lane, e)),
{
    next_maxima(qm, km, cm, p, lane);
    fragment(qm, km, cm, p, lane, e);
    attend::mma_0_acc_is(qm, km, cm, (p + 1) as int, lane);
    assert(attend::m0_at(qm, km, cm, p as int, lane) == mx(qm, km, cm, p, (lane / 4) as int, (lane % 4) as int));
    assert(attend::m1_at(qm, km, cm, p as int, lane) == mx(qm, km, cm, p, (lane / 4) as int + 8, (lane % 4) as int));
}

/// What the lanes hold is the matrix.
proof fn lanes(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat)
    ensures
        registers(qm, km, cm, n),
        maxima(qm, km, cm, n),
    decreases n,
{
    if n == 0 {
        assert forall|lane: nat| lane < 32 implies (forall|e: nat|
            e < 4 ==> (#[trigger] attend::mma_0_acc(qm, km, cm, 0, lane, e)) == o(qm, km, cm, 0, mma_row(lane, e), mma_col(lane, e)))
            && (#[trigger] attend::m0_at(qm, km, cm, 0, lane)) == mx(qm, km, cm, 0, (lane / 4) as int, (lane % 4) as int)
            && attend::m1_at(qm, km, cm, 0, lane) == mx(qm, km, cm, 0, (lane / 4) as int + 8, (lane % 4) as int) by {
            first(qm, km, cm, lane);
        }
        assert forall|lane: nat| lane < 32 implies (#[trigger] attend::m1_at(qm, km, cm, 0, lane)) == mx(
            qm,
            km,
            cm,
            0,
            (lane / 4) as int + 8,
            (lane % 4) as int,
        ) by {
            first(qm, km, cm, lane);
        }
        assert forall|lane: nat, e: nat| lane < 32 && e < 4 implies (#[trigger] attend::mma_0_acc(qm, km, cm, 0, lane, e)) == o(
            qm,
            km,
            cm,
            0,
            mma_row(lane, e),
            mma_col(lane, e),
        ) by {
            first(qm, km, cm, lane);
        }
    } else {
        let p = (n - 1) as nat;
        lanes(qm, km, cm, p);
        assert forall|lane: nat| lane < 32 implies (#[trigger] attend::m0_at(qm, km, cm, n as int, lane)) == mx(
            qm,
            km,
            cm,
            n,
            (lane / 4) as int,
            (lane % 4) as int,
        ) by {
            next_maxima(qm, km, cm, p, lane);
        }
        assert forall|lane: nat| lane < 32 implies (#[trigger] attend::m1_at(qm, km, cm, n as int, lane)) == mx(
            qm,
            km,
            cm,
            n,
            (lane / 4) as int + 8,
            (lane % 4) as int,
        ) by {
            next_maxima(qm, km, cm, p, lane);
        }
        assert forall|lane: nat, e: nat| lane < 32 && e < 4 implies (#[trigger] attend::mma_0_acc(
            qm,
            km,
            cm,
            n as int,
            lane,
            e,
        )) == o(qm, km, cm, n, mma_row(lane, e), mma_col(lane, e)) by {
            next_register(qm, km, cm, p, lane, e);
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(256);  // two tiles of sixteen rows
    let k = dev.alloc(64);
    let c = dev.alloc(128);
    let s = dev.alloc(128);
    dev.upload(&c, 9 * 8 + 3, float_as_uint(3.0));
    let ghost before = dev;
    attend::launch(&mut dev, 1, 32, &q, &k, &c, &s, 2);
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost km = |i: int| before.mem(k.id(), i);
    let ghost cm = |i: int| before.mem(c.id(), i);
    // element (9, 3) of the result is element 3 of the fragment of lane 5
    assert(attend::s_cell(0, 5));
    let r = uint_as_float(dev.download(&s, 9 * 8 + 3));
    proof {
        lanes(qm, km, cm, 2);
        assert(attend::mma_0_acc(qm, km, cm, 2, 5, 3) == o(qm, km, cm, 2, mma_row(5, 3), mma_col(5, 3)));
    }
    // what the two rounds leave of element (9, 3)
    assert(r == o(qm, km, cm, 2, 9, 3));
    proof {
        lemma_f32_of_its_bits(3.0f32);
        reveal_with_fuel(o, 3);
        reveal_with_fuel(mx, 3);
    }
    // and its first round, written out: the product on tile 0 from what the host supplied,
    // by the factor of row 9 as lane 5 has it (it holds columns 2 and 3)
    assert(o(qm, km, cm, 1, 9, 3) == fmul(
        mma_bf16_elem(9, 3, row(qm, 0, 9), row(km, 0, 3), 3.0f32),
        fexp2(fsub(neg_inf(), fmax(neg_inf(), row_max(qm, km, cm, 0, 9, 1)))),
    ));
}

} // verus!
