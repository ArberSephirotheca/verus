// CT2  a target for the kernel syntax, written by hand (gpu/rfcs/0013): the keys of a
// product on the tensor cores are read through a page table, and the host learns a score
// in terms of the key in the page that the table names. It is checked against the model as
// it is.
//
//   kernel fn scores(q: &Buf, pt: &Buf, kv: &Buf, s: &Buf<f32>)
//       requires
//           grid_dim() == 1,
//           block_dim() == 32,
//           q.len() == 128,       // 16 queries of 16 elements of 16 bits, two to a cell
//           pt.len() == 8,        // key j is in page pt[j]
//           kv.len() == 4 * 8,    // four pages of one key: 16 elements, two to a cell
//           s.len() == 128,       // 16 x 8 scores
//           forall|j: int| 0 <= j < 8 ==> pt[j] < 4,
//   {
//       let g = thread_idx() / 4;
//       let t = thread_idx() % 4;
//       let a = [q[g * 8 + t], q[(g + 8) * 8 + t], q[g * 8 + t + 4], q[(g + 8) * 8 + t + 4]];
//       let page = pt[g];
//       let b = [kv[page * 8 + t], kv[page * 8 + t + 4]];
//       let d = mma_bf16([0.0; 4], a, b);
//       s[g * 8 + 2 * t] = d[0];
//       s[g * 8 + 2 * t + 1] = d[1];
//       s[(g + 8) * 8 + 2 * t] = d[2];
//       s[(g + 8) * 8 + 2 * t + 1] = d[3];
//   }
//
// Column j of B is the key in page `pt[j]`: the four lanes of column j load it from `kv` at
// `pt[j] * 8`. That those loads are in bounds is the clause about `pt`. The host puts key j
// in page 3 * j mod 4 and learns (the last lines of this file):
//
//   s[9 * 8 + 3] as a float == mma_bf16_elem(9, 3, row 9 of q, row 1 of kv, 0.0)
//
// for the buffers as they were before the launch: key 3 is in page 1.
//
// The rest of the file is what the generator prints today for the same kernel with the
// cell of the clause written as the model's term. By hand, and what the generator is to
// write:
//   contract_6
//                the cell `pt[j]` of the clause is `launch.run.grid().stable(pt.id(), j)`:
//                the value that a cell nobody stores to has for the whole launch,
//                which is what every load of it returns;
//   launch       the requirement for the clause is asked of the runs that start from the
//                device's memory (`starts_from(l__, *old(dev))`), which is how the model's
//                `launch_grid_v` asks for the precondition of a kernel.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

#[allow(non_camel_case_types)]
pub struct scores < 'a > {
    pub q: &'a Buf, pub pt: &'a Buf, pub kv: &'a Buf, pub s: &'a Buf,
}
impl < 'a > scores < 'a > {
    #[doc = r" The launch contract: what the kernel assumes of its arguments and of the launch."]
    pub open spec fn contract(launch: Launch, q: &Buf, pt: &Buf, kv: &Buf, s: &Buf) -> bool {
        true && Self::contract_0(launch, q, pt, kv, s) && Self::contract_1(launch, q, pt, kv, s) && Self::contract_2(launch, q, pt, kv, s) && Self::contract_3(launch, q, pt, kv, s) && Self::contract_4(launch, q, pt, kv, s) && Self::contract_5(launch, q, pt, kv, s) && Self::contract_6(launch, q, pt, kv, s)
    }
    #[doc = " The clause `grid_dim() == 1` of the launch contract."]
    pub open spec fn contract_0(launch: Launch, q: &Buf, pt: &Buf, kv: &Buf, s: &Buf) -> bool {
        (launch.gdim) == 1
    }
    #[doc = " The clause `block_dim() == 32` of the launch contract."]
    pub open spec fn contract_1(launch: Launch, q: &Buf, pt: &Buf, kv: &Buf, s: &Buf) -> bool {
        (launch.bdim) == 32
    }
    #[doc = " The clause `q.len() == 128` of the launch contract."]
    pub open spec fn contract_2(launch: Launch, q: &Buf, pt: &Buf, kv: &Buf, s: &Buf) -> bool {
        q.len() == 128
    }
    #[doc = " The clause `pt.len() == 8` of the launch contract."]
    pub open spec fn contract_3(launch: Launch, q: &Buf, pt: &Buf, kv: &Buf, s: &Buf) -> bool {
        pt.len() == 8
    }
    #[doc = " The clause `kv.len() == 4 * 8` of the launch contract."]
    pub open spec fn contract_4(launch: Launch, q: &Buf, pt: &Buf, kv: &Buf, s: &Buf) -> bool {
        kv.len() == 4 * 8
    }
    #[doc = " The clause `s.len() == 128` of the launch contract."]
    pub open spec fn contract_5(launch: Launch, q: &Buf, pt: &Buf, kv: &Buf, s: &Buf) -> bool {
        s.len() == 128
    }
    #[doc = " The clause `forall | j: int | 0 <= j < 8 ==> pt[j] < 4` of the launch contract."]
    pub open spec fn contract_6(launch: Launch, q: &Buf, pt: &Buf, kv: &Buf, s: &Buf) -> bool {
        forall | j: int | 0 <= j < 8 ==> launch.run.grid().stable(pt.id(), j) < 4
    }
    #[doc = " Load from a cell of `q` at line 18 of the kernel"]
    pub open spec fn rd_0(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_0_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.q.id() && i == ((8int * ((tid as int) / 4int)) + ((tid as int) % 4int))
    }
    pub open spec fn rd_0_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Load from a cell of `q` at line 18 of the kernel"]
    pub open spec fn rd_1(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_1_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.q.id() && i == (((8int * ((tid as int) / 4int)) + ((tid as int) % 4int)) + 64int)
    }
    pub open spec fn rd_1_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Load from a cell of `q` at line 18 of the kernel"]
    pub open spec fn rd_2(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_2_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.q.id() && i == (((8int * ((tid as int) / 4int)) + ((tid as int) % 4int)) + 4int)
    }
    pub open spec fn rd_2_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Load from a cell of `q` at line 18 of the kernel"]
    pub open spec fn rd_3(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_3_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.q.id() && i == (((8int * ((tid as int) / 4int)) + ((tid as int) % 4int)) + 68int)
    }
    pub open spec fn rd_3_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Load from a cell of `pt` at line 19 of the kernel"]
    pub open spec fn rd_4(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_4_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.pt.id() && i == ((tid as int) / 4int)
    }
    pub open spec fn rd_4_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Load from a cell of `kv` at line 20 of the kernel"]
    pub open spec fn rd_5(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_5_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.kv.id() && i == ((8int * (l.run.grid().stable(self.pt.id(), ((tid as int) / 4int)) as int)) + ((tid as int) % 4int))
    }
    pub open spec fn rd_5_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Load from a cell of `kv` at line 20 of the kernel"]
    pub open spec fn rd_6(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_6_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.kv.id() && i == (((8int * (l.run.grid().stable(self.pt.id(), ((tid as int) / 4int)) as int)) + ((tid as int) % 4int)) + 4int)
    }
    pub open spec fn rd_6_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Store to a cell of `s` at line 22 of the kernel"]
    pub open spec fn wr_7(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_7_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.s.id() && i == ((8int * ((tid as int) / 4int)) + (2int * ((tid as int) % 4int)))
    }
    pub open spec fn wr_7_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Store to a cell of `s` at line 23 of the kernel"]
    pub open spec fn wr_8(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_8_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.s.id() && i == (((8int * ((tid as int) / 4int)) + (2int * ((tid as int) % 4int))) + 1int)
    }
    pub open spec fn wr_8_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Store to a cell of `s` at line 24 of the kernel"]
    pub open spec fn wr_9(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_9_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.s.id() && i == (((8int * ((tid as int) / 4int)) + (2int * ((tid as int) % 4int))) + 64int)
    }
    pub open spec fn wr_9_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Store to a cell of `s` at line 25 of the kernel"]
    pub open spec fn wr_10(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_10_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.s.id() && i == (((8int * ((tid as int) / 4int)) + (2int * ((tid as int) % 4int))) + 65int)
    }
    pub open spec fn wr_10_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    pub proof fn race_7_7(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_7_at(l, t1), self.wr_7_at(l, t2), ((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) == ((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 22 and the store at line 22 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_7_7(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_7_at(l1, t1), self.wr_7_at(l2, t2), ((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) == ((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 22 and the store at line 22 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_7_8(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_7_at(l, t1), self.wr_8_at(l, t2), ((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 1int), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 22 and the store at line 23 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_7_8(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_7_at(l1, t1), self.wr_8_at(l2, t2), ((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 1int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 22 and the store at line 23 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_7_9(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_7_at(l, t1), self.wr_9_at(l, t2), ((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 64int), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 22 and the store at line 24 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_7_9(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_7_at(l1, t1), self.wr_9_at(l2, t2), ((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 64int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 22 and the store at line 24 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_7_10(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_7_at(l, t1), self.wr_10_at(l, t2), ((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 65int), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 22 and the store at line 25 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_7_10(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_7_at(l1, t1), self.wr_10_at(l2, t2), ((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 65int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 22 and the store at line 25 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_8_8(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_8_at(l, t1), self.wr_8_at(l, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 1int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 1int), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 23 and the store at line 23 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_8_8(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_8_at(l1, t1), self.wr_8_at(l2, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 1int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 1int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 23 and the store at line 23 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_8_9(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_8_at(l, t1), self.wr_9_at(l, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 1int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 64int), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 23 and the store at line 24 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_8_9(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_8_at(l1, t1), self.wr_9_at(l2, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 1int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 64int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 23 and the store at line 24 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_8_10(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_8_at(l, t1), self.wr_10_at(l, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 1int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 65int), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 23 and the store at line 25 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_8_10(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_8_at(l1, t1), self.wr_10_at(l2, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 1int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 65int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 23 and the store at line 25 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_9_9(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_9_at(l, t1), self.wr_9_at(l, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 64int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 64int), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 24 and the store at line 24 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_9_9(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_9_at(l1, t1), self.wr_9_at(l2, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 64int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 64int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 24 and the store at line 24 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_9_10(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_9_at(l, t1), self.wr_10_at(l, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 64int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 65int), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 24 and the store at line 25 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_9_10(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_9_at(l1, t1), self.wr_10_at(l2, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 64int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 65int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 24 and the store at line 25 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_10_10(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_10_at(l, t1), self.wr_10_at(l, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 65int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 65int), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 25 and the store at line 25 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_10_10(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_10_at(l1, t1), self.wr_10_at(l2, t2), (((8int * ((t1 as int) / 4int)) + (2int * ((t1 as int) % 4int))) + 65int) == (((8int * ((t2 as int) / 4int)) + (2int * ((t2 as int) % 4int))) + 65int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 25 and the store at line 25 can touch the same cell of `s` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    #[doc = " No thread stores to `kv`: the kernel has no store to it."]
    pub proof fn quiet__kv(&self)
        ensures forall | l: Launch, cp: nat, bp: nat, wp: nat, t: nat, i: int | #![trigger self.wr(l, cp, bp, wp, t, self.kv.id(), i)]
    !self.pre(l) || !self.wr(l, cp, bp, wp, t, self.kv.id(), i), {}
    #[doc = " No thread stores to `pt`: the kernel has no store to it."]
    pub proof fn quiet__pt(&self)
        ensures forall | l: Launch, cp: nat, bp: nat, wp: nat, t: nat, i: int | #![trigger self.wr(l, cp, bp, wp, t, self.pt.id(), i)]
    !self.pre(l) || !self.wr(l, cp, bp, wp, t, self.pt.id(), i), {}
    #[doc = " No thread stores to `q`: the kernel has no store to it."]
    pub proof fn quiet__q(&self)
        ensures forall | l: Launch, cp: nat, bp: nat, wp: nat, t: nat, i: int | #![trigger self.wr(l, cp, bp, wp, t, self.q.id(), i)]
    !self.pre(l) || !self.wr(l, cp, bp, wp, t, self.q.id(), i), {}
    #[doc = r" The event at position `k` of the schedule of warp `warp`."]
    pub open spec fn wsched_at(&self, l: Launch, warp: nat, k: int) -> WarpEv {
        if k < 1int {
            WarpEv::Mma
        } else {
            WarpEv::Sync
        }
    }
    #[doc = " What the store to `s` at line 22 of the kernel stores, as a function of the storing thread."]
    pub open spec fn val_7(&self, l: Launch, tid: nat) -> u32 {
        f32_to_bits((Self::mma_0_d(| i__: int | (l.run.grid().stable(self.q.id(), i__)), | i__: int | (l.run.grid().stable(self.pt.id(), i__)), | i__: int | (l.run.grid().stable(self.kv.id(), i__)), (((tid as int)) as nat) / 32, mma_row((((tid as int)) as nat) % 32, 0), mma_col((((tid as int)) as nat) % 32, 0))))
    }
    #[doc = r" The thread of that store is the only thread of its block that may store to"]
    #[doc = r" the cell in block phase `bp`: the kernel's race proof."]
    pub proof fn alone_7(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_7(l, 0, bp, 0, tid, self.s.id(), i),
        ensures sole_writer(*self, l, 0, bp, tid, self.s.id(), i), {
        assert (self.wr(l, 0, bp, 0, tid, self.s.id(), i));
        assert forall | t2: nat, q2: nat | t2 < l.bdim && t2 != tid implies! #[trigger]
        self.wr(l, 0, bp, q2, t2, self.s.id(), i) by {
            if self.wr(l, 0, bp, q2, t2, self.s.id(), i) {
                self.race_free(l, tid, 0, bp, 0, t2, 0, bp, q2, self.s.id(), i);
            }
        }
    }
    #[doc = " What the store to `s` at line 23 of the kernel stores, as a function of the storing thread."]
    pub open spec fn val_8(&self, l: Launch, tid: nat) -> u32 {
        f32_to_bits((Self::mma_0_d(| i__: int | (l.run.grid().stable(self.q.id(), i__)), | i__: int | (l.run.grid().stable(self.pt.id(), i__)), | i__: int | (l.run.grid().stable(self.kv.id(), i__)), (((tid as int)) as nat) / 32, mma_row((((tid as int)) as nat) % 32, 1), mma_col((((tid as int)) as nat) % 32, 1))))
    }
    #[doc = r" The thread of that store is the only thread of its block that may store to"]
    #[doc = r" the cell in block phase `bp`: the kernel's race proof."]
    pub proof fn alone_8(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_8(l, 0, bp, 0, tid, self.s.id(), i),
        ensures sole_writer(*self, l, 0, bp, tid, self.s.id(), i), {
        assert (self.wr(l, 0, bp, 0, tid, self.s.id(), i));
        assert forall | t2: nat, q2: nat | t2 < l.bdim && t2 != tid implies! #[trigger]
        self.wr(l, 0, bp, q2, t2, self.s.id(), i) by {
            if self.wr(l, 0, bp, q2, t2, self.s.id(), i) {
                self.race_free(l, tid, 0, bp, 0, t2, 0, bp, q2, self.s.id(), i);
            }
        }
    }
    #[doc = " What the store to `s` at line 24 of the kernel stores, as a function of the storing thread."]
    pub open spec fn val_9(&self, l: Launch, tid: nat) -> u32 {
        f32_to_bits((Self::mma_0_d(| i__: int | (l.run.grid().stable(self.q.id(), i__)), | i__: int | (l.run.grid().stable(self.pt.id(), i__)), | i__: int | (l.run.grid().stable(self.kv.id(), i__)), (((tid as int)) as nat) / 32, mma_row((((tid as int)) as nat) % 32, 2), mma_col((((tid as int)) as nat) % 32, 2))))
    }
    #[doc = r" The thread of that store is the only thread of its block that may store to"]
    #[doc = r" the cell in block phase `bp`: the kernel's race proof."]
    pub proof fn alone_9(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_9(l, 0, bp, 0, tid, self.s.id(), i),
        ensures sole_writer(*self, l, 0, bp, tid, self.s.id(), i), {
        assert (self.wr(l, 0, bp, 0, tid, self.s.id(), i));
        assert forall | t2: nat, q2: nat | t2 < l.bdim && t2 != tid implies! #[trigger]
        self.wr(l, 0, bp, q2, t2, self.s.id(), i) by {
            if self.wr(l, 0, bp, q2, t2, self.s.id(), i) {
                self.race_free(l, tid, 0, bp, 0, t2, 0, bp, q2, self.s.id(), i);
            }
        }
    }
    #[doc = " What the store to `s` at line 25 of the kernel stores, as a function of the storing thread."]
    pub open spec fn val_10(&self, l: Launch, tid: nat) -> u32 {
        f32_to_bits((Self::mma_0_d(| i__: int | (l.run.grid().stable(self.q.id(), i__)), | i__: int | (l.run.grid().stable(self.pt.id(), i__)), | i__: int | (l.run.grid().stable(self.kv.id(), i__)), (((tid as int)) as nat) / 32, mma_row((((tid as int)) as nat) % 32, 3), mma_col((((tid as int)) as nat) % 32, 3))))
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
    #[doc = r" What the stores of thread `tid` in block phase `bp` promise for cell (buf, i):"]
    #[doc = r" if one of them is to that cell, the cell holds the value of that store."]
    pub open spec fn mine(&self, l: Launch, tid: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        (self.wr_7(l, 0, bp, 0, tid, buf, i) ==> v == self.val_7(l, tid)) && (self.wr_8(l, 0, bp, 0, tid, buf, i) ==> v == self.val_8(l, tid)) && (self.wr_9(l, 0, bp, 0, tid, buf, i) ==> v == self.val_9(l, tid)) && (self.wr_10(l, 0, bp, 0, tid, buf, i) ==> v == self.val_10(l, tid))
    }
    #[doc = " A name for the cells of `s` that thread `t__` of block `b__` stores to (lines 22, 23, 24, 25 of the kernel): `assert` it to ask the postcondition of `launch` about those cells."]
    pub open spec fn s_cell(b__: nat, t__: nat) -> bool {
        true
    }
    #[doc = r" The cell on the device after the launch, for thread `t__` of block `l__`: the"]
    #[doc = r" store of the thread, the stores of earlier phases that its value was loaded"]
    #[doc = r" from, and Condition 1 between blocks. `mem0__` is the device before."]
    pub proof fn s_holds_7(&self, l__: Launch, mem0__: Device, after__: Device, t__: nat)
        requires l__.wf(), self.pre(l__), t__ < l__.bdim, block_ran(*self, l__, mem0__, after__), mem0__.allocated().contains(self.q.id()), mem0__.allocated().contains(self.pt.id()), mem0__.allocated().contains(self.kv.id()), mem0__.allocated().contains(self.s.id()), after__.allocated().contains(self.q.id()), after__.allocated().contains(self.pt.id()), after__.allocated().contains(self.kv.id()), after__.allocated().contains(self.s.id()), true,
        ensures f32_of_bits(after__.mem(self.s.id(), ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))))) == (Self::mma_0_d(| i__: int | (mem0__.mem(self.q.id(), i__)), | i__: int | (mem0__.mem(self.pt.id(), i__)), | i__: int | (mem0__.mem(self.kv.id(), i__)), (((t__ as int)) as nat) / 32, mma_row((((t__ as int)) as nat) % 32, 0), mma_col((((t__ as int)) as nat) % 32, 0))), {
        assert (self.wr_7(l__, 0, 0, 0, ((t__ as int)) as nat, self.s.id(), ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int)))));
        assert (self.wr(l__, 0, 0, 0, ((t__ as int)) as nat, self.s.id(), ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int)))));
        self.alone_7(l__, ((t__ as int)) as nat, 0, ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))));
        assert (step(*self, l__, 0, 0, self.s.id(), ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int)))));
        lemma_owner_alone(*self, l__, 0, 0, 0, t__, self.s.id(), ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))));
        lemma_f32_of_its_bits((Self::mma_0_d(| i__: int | (mem0__.mem(self.q.id(), i__)), | i__: int | (mem0__.mem(self.pt.id(), i__)), | i__: int | (mem0__.mem(self.kv.id(), i__)), (((t__ as int)) as nat) / 32, mma_row((((t__ as int)) as nat) % 32, 0), mma_col((((t__ as int)) as nat) % 32, 0))));
        assert ((| i__: int | (l__.run.grid().stable(self.q.id(), i__))) =~= (| i__: int | (mem0__.mem(self.q.id(), i__))));
        assert ((| i__: int | (l__.run.grid().stable(self.pt.id(), i__))) =~= (| i__: int | (mem0__.mem(self.pt.id(), i__))));
        assert ((| i__: int | (l__.run.grid().stable(self.kv.id(), i__))) =~= (| i__: int | (mem0__.mem(self.kv.id(), i__))));
    }
    #[doc = r" The cell on the device after the launch, for thread `t__` of block `l__`: the"]
    #[doc = r" store of the thread, the stores of earlier phases that its value was loaded"]
    #[doc = r" from, and Condition 1 between blocks. `mem0__` is the device before."]
    pub proof fn s_holds_8(&self, l__: Launch, mem0__: Device, after__: Device, t__: nat)
        requires l__.wf(), self.pre(l__), t__ < l__.bdim, block_ran(*self, l__, mem0__, after__), mem0__.allocated().contains(self.q.id()), mem0__.allocated().contains(self.pt.id()), mem0__.allocated().contains(self.kv.id()), mem0__.allocated().contains(self.s.id()), after__.allocated().contains(self.q.id()), after__.allocated().contains(self.pt.id()), after__.allocated().contains(self.kv.id()), after__.allocated().contains(self.s.id()), true,
        ensures f32_of_bits(after__.mem(self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int))) == (Self::mma_0_d(| i__: int | (mem0__.mem(self.q.id(), i__)), | i__: int | (mem0__.mem(self.pt.id(), i__)), | i__: int | (mem0__.mem(self.kv.id(), i__)), (((t__ as int)) as nat) / 32, mma_row((((t__ as int)) as nat) % 32, 1), mma_col((((t__ as int)) as nat) % 32, 1))), {
        assert (self.wr_8(l__, 0, 0, 0, ((t__ as int)) as nat, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int)));
        assert (self.wr(l__, 0, 0, 0, ((t__ as int)) as nat, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int)));
        self.alone_8(l__, ((t__ as int)) as nat, 0, (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int));
        assert (step(*self, l__, 0, 0, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int)));
        lemma_owner_alone(*self, l__, 0, 0, 0, t__, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int));
        lemma_f32_of_its_bits((Self::mma_0_d(| i__: int | (mem0__.mem(self.q.id(), i__)), | i__: int | (mem0__.mem(self.pt.id(), i__)), | i__: int | (mem0__.mem(self.kv.id(), i__)), (((t__ as int)) as nat) / 32, mma_row((((t__ as int)) as nat) % 32, 1), mma_col((((t__ as int)) as nat) % 32, 1))));
        assert ((| i__: int | (l__.run.grid().stable(self.q.id(), i__))) =~= (| i__: int | (mem0__.mem(self.q.id(), i__))));
        assert ((| i__: int | (l__.run.grid().stable(self.pt.id(), i__))) =~= (| i__: int | (mem0__.mem(self.pt.id(), i__))));
        assert ((| i__: int | (l__.run.grid().stable(self.kv.id(), i__))) =~= (| i__: int | (mem0__.mem(self.kv.id(), i__))));
    }
    #[doc = r" The cell on the device after the launch, for thread `t__` of block `l__`: the"]
    #[doc = r" store of the thread, the stores of earlier phases that its value was loaded"]
    #[doc = r" from, and Condition 1 between blocks. `mem0__` is the device before."]
    pub proof fn s_holds_9(&self, l__: Launch, mem0__: Device, after__: Device, t__: nat)
        requires l__.wf(), self.pre(l__), t__ < l__.bdim, block_ran(*self, l__, mem0__, after__), mem0__.allocated().contains(self.q.id()), mem0__.allocated().contains(self.pt.id()), mem0__.allocated().contains(self.kv.id()), mem0__.allocated().contains(self.s.id()), after__.allocated().contains(self.q.id()), after__.allocated().contains(self.pt.id()), after__.allocated().contains(self.kv.id()), after__.allocated().contains(self.s.id()), true,
        ensures f32_of_bits(after__.mem(self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int))) == (Self::mma_0_d(| i__: int | (mem0__.mem(self.q.id(), i__)), | i__: int | (mem0__.mem(self.pt.id(), i__)), | i__: int | (mem0__.mem(self.kv.id(), i__)), (((t__ as int)) as nat) / 32, mma_row((((t__ as int)) as nat) % 32, 2), mma_col((((t__ as int)) as nat) % 32, 2))), {
        assert (self.wr_9(l__, 0, 0, 0, ((t__ as int)) as nat, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int)));
        assert (self.wr(l__, 0, 0, 0, ((t__ as int)) as nat, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int)));
        self.alone_9(l__, ((t__ as int)) as nat, 0, (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int));
        assert (step(*self, l__, 0, 0, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int)));
        lemma_owner_alone(*self, l__, 0, 0, 0, t__, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int));
        lemma_f32_of_its_bits((Self::mma_0_d(| i__: int | (mem0__.mem(self.q.id(), i__)), | i__: int | (mem0__.mem(self.pt.id(), i__)), | i__: int | (mem0__.mem(self.kv.id(), i__)), (((t__ as int)) as nat) / 32, mma_row((((t__ as int)) as nat) % 32, 2), mma_col((((t__ as int)) as nat) % 32, 2))));
        assert ((| i__: int | (l__.run.grid().stable(self.q.id(), i__))) =~= (| i__: int | (mem0__.mem(self.q.id(), i__))));
        assert ((| i__: int | (l__.run.grid().stable(self.pt.id(), i__))) =~= (| i__: int | (mem0__.mem(self.pt.id(), i__))));
        assert ((| i__: int | (l__.run.grid().stable(self.kv.id(), i__))) =~= (| i__: int | (mem0__.mem(self.kv.id(), i__))));
    }
    #[doc = r" The cell on the device after the launch, for thread `t__` of block `l__`: the"]
    #[doc = r" store of the thread, the stores of earlier phases that its value was loaded"]
    #[doc = r" from, and Condition 1 between blocks. `mem0__` is the device before."]
    pub proof fn s_holds_10(&self, l__: Launch, mem0__: Device, after__: Device, t__: nat)
        requires l__.wf(), self.pre(l__), t__ < l__.bdim, block_ran(*self, l__, mem0__, after__), mem0__.allocated().contains(self.q.id()), mem0__.allocated().contains(self.pt.id()), mem0__.allocated().contains(self.kv.id()), mem0__.allocated().contains(self.s.id()), after__.allocated().contains(self.q.id()), after__.allocated().contains(self.pt.id()), after__.allocated().contains(self.kv.id()), after__.allocated().contains(self.s.id()), true,
        ensures f32_of_bits(after__.mem(self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int))) == (Self::mma_0_d(| i__: int | (mem0__.mem(self.q.id(), i__)), | i__: int | (mem0__.mem(self.pt.id(), i__)), | i__: int | (mem0__.mem(self.kv.id(), i__)), (((t__ as int)) as nat) / 32, mma_row((((t__ as int)) as nat) % 32, 3), mma_col((((t__ as int)) as nat) % 32, 3))), {
        assert (self.wr_10(l__, 0, 0, 0, ((t__ as int)) as nat, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int)));
        assert (self.wr(l__, 0, 0, 0, ((t__ as int)) as nat, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int)));
        self.alone_10(l__, ((t__ as int)) as nat, 0, (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int));
        assert (step(*self, l__, 0, 0, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int)));
        lemma_owner_alone(*self, l__, 0, 0, 0, t__, self.s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int));
        lemma_f32_of_its_bits((Self::mma_0_d(| i__: int | (mem0__.mem(self.q.id(), i__)), | i__: int | (mem0__.mem(self.pt.id(), i__)), | i__: int | (mem0__.mem(self.kv.id(), i__)), (((t__ as int)) as nat) / 32, mma_row((((t__ as int)) as nat) % 32, 3), mma_col((((t__ as int)) as nat) % 32, 3))));
        assert ((| i__: int | (l__.run.grid().stable(self.q.id(), i__))) =~= (| i__: int | (mem0__.mem(self.q.id(), i__))));
        assert ((| i__: int | (l__.run.grid().stable(self.pt.id(), i__))) =~= (| i__: int | (mem0__.mem(self.pt.id(), i__))));
        assert ((| i__: int | (l__.run.grid().stable(self.kv.id(), i__))) =~= (| i__: int | (mem0__.mem(self.kv.id(), i__))));
    }
    #[doc = " Word `slot__` of what thread `tid__` supplies to the multiply-accumulate at line 21 of the kernel: registers 0 to 3 of A, 4 and 5 of B, and in 6 to 9 the bits of its four elements of C. A buffer is a function of the cell."]
    pub open spec fn mma_0_word(q: spec_fn(int) -> u32, pt: spec_fn(int) -> u32, kv: spec_fn(int) -> u32, tid__: nat, slot__: nat) -> u32 {
        if slot__ == 0 {
            q(((8int * ((tid__ as int) / 4int)) + ((tid__ as int) % 4int)))
        } else if slot__ == 1 {
            q((((8int * ((tid__ as int) / 4int)) + ((tid__ as int) % 4int)) + 64int))
        } else if slot__ == 2 {
            q((((8int * ((tid__ as int) / 4int)) + ((tid__ as int) % 4int)) + 4int))
        } else if slot__ == 3 {
            q((((8int * ((tid__ as int) / 4int)) + ((tid__ as int) % 4int)) + 68int))
        } else if slot__ == 4 {
            kv(((8int * (pt(((tid__ as int) / 4int)) as int)) + ((tid__ as int) % 4int)))
        } else if slot__ == 5 {
            kv((((8int * (pt(((tid__ as int) / 4int)) as int)) + ((tid__ as int) % 4int)) + 4int))
        } else if slot__ == 6 {
            f32_to_bits(0.0f32)
        } else if slot__ == 7 {
            f32_to_bits(0.0f32)
        } else if slot__ == 8 {
            f32_to_bits(0.0f32)
        } else {
            f32_to_bits(0.0f32)
        }
    }
    #[doc = " Element (r__, j__) of what that multiply-accumulate computes in warp `warp__`: the device's function of row r__ of A, column j__ of B and C[r__][j__], each taken from the lane and the register that hold it (PTX's layout of the fragments)."]
    pub open spec fn mma_0_d(q: spec_fn(int) -> u32, pt: spec_fn(int) -> u32, kv: spec_fn(int) -> u32, warp__: nat, r__: int, j__: int) -> f32 {
        mma_bf16_elem(r__, j__, Seq::new(16, | k__: int | Self::mma_0_a(q, pt, kv, warp__, r__, k__)), Seq::new(16, | k__: int | Self::mma_0_b(q, pt, kv, warp__, k__, j__)), Self::mma_0_c(q, pt, kv, warp__, r__, j__))
    }
    #[doc = " Element (r__, k__) of its A: one half of a register of a lane."]
    pub open spec fn mma_0_a(q: spec_fn(int) -> u32, pt: spec_fn(int) -> u32, kv: spec_fn(int) -> u32, warp__: nat, r__: int, k__: int) -> u32 {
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
            half(Self::mma_0_word(q, pt, kv, warp__ * 32 + lane__, reg__), (k__ % 2) as nat)
        }
    }
    #[doc = " Element (k__, j__) of its B: one half of a register of a lane."]
    pub open spec fn mma_0_b(q: spec_fn(int) -> u32, pt: spec_fn(int) -> u32, kv: spec_fn(int) -> u32, warp__: nat, k__: int, j__: int) -> u32 {
        {
            let lane__ = (j__ * 4 + (k__ % 8) / 2) as nat;
            let reg__ = (if k__ >= 8 {
                    5int
                } else {
                    4
                }) as nat;
            half(Self::mma_0_word(q, pt, kv, warp__ * 32 + lane__, reg__), (k__ % 2) as nat)
        }
    }
    #[doc = " Element (r__, j__) of its C: the float whose bits a lane supplies."]
    pub open spec fn mma_0_c(q: spec_fn(int) -> u32, pt: spec_fn(int) -> u32, kv: spec_fn(int) -> u32, warp__: nat, r__: int, j__: int) -> f32 {
        {
            let lane__ = ((r__ % 8) * 4 + j__ / 2) as nat;
            let i__ = ((if r__ >= 8 {
                        2int
                    } else {
                        0
                    }) + j__ % 2) as nat;
            f32_of_bits(Self::mma_0_word(q, pt, kv, warp__ * 32 + lane__, 6 + i__))
        }
    }
    #[doc = " Every lane of the warp supplied what `mma_inv` says (the model gives this to a lane after the instruction): the device then computed `mma_0_d`."]
    pub proof fn mma_0_kept(&self, l: Launch, warp: nat, r: int, j: int)
        requires 0 <= r < 16, 0 <= j < 8, forall | lane: nat, slot: nat | lane < 32 && slot < 10 ==> self.mma_inv(l, warp, 0, lane, slot, #[trigger]
        l.run.mma_operand(warp, 0, lane, slot)),
        ensures mma_d(l.run, warp, 0, r, j) == Self::mma_0_d(| i__: int | (l.run.grid().stable(self.q.id(), i__)), | i__: int | (l.run.grid().stable(self.pt.id(), i__)), | i__: int | (l.run.grid().stable(self.kv.id(), i__)), warp, r, j), {
        assert forall | k__: int | 0 <= k__ < 16 implies mma_a(l.run, warp, 0, r, k__) == Self::mma_0_a(| i__: int | (l.run.grid().stable(self.q.id(), i__)), | i__: int | (l.run.grid().stable(self.pt.id(), i__)), | i__: int | (l.run.grid().stable(self.kv.id(), i__)), warp, r, k__) by {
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
            assert (self.mma_inv(l, warp, 0, lane__, i__ / 2, l.run.mma_operand(warp, 0, lane__, i__ / 2)));
        }
        assert forall | k__: int | 0 <= k__ < 16 implies mma_b(l.run, warp, 0, k__, j) == Self::mma_0_b(| i__: int | (l.run.grid().stable(self.q.id(), i__)), | i__: int | (l.run.grid().stable(self.pt.id(), i__)), | i__: int | (l.run.grid().stable(self.kv.id(), i__)), warp, k__, j) by {
            let lane__ = (j * 4 + (k__ % 8) / 2) as nat;
            let i__ = ((if k__ >= 8 {
                        2int
                    } else {
                        0
                    }) + k__ % 2) as nat;
            assert (self.mma_inv(l, warp, 0, lane__, 4 + i__ / 2, l.run.mma_operand(warp, 0, lane__, 4 + i__ / 2)));
        }
        assert (self.mma_inv(l, warp, 0, ((r % 8) * 4 + j / 2) as nat, (6 + (if r >= 8 {
                            2int
                        } else {
                            0
                        }) + j % 2) as nat, l.run.mma_operand(warp, 0, ((r % 8) * 4 + j / 2) as nat, (6 + (if r >= 8 {
                                2int
                            } else {
                                0
                            }) + j % 2) as nat)));
        assert (Seq::new(16, | k__: int | mma_a(l.run, warp, 0, r, k__)) =~= Seq::new(16, | k__: int | Self::mma_0_a(| i__: int | (l.run.grid().stable(self.q.id(), i__)), | i__: int | (l.run.grid().stable(self.pt.id(), i__)), | i__: int | (l.run.grid().stable(self.kv.id(), i__)), warp, r, k__)));
        assert (Seq::new(16, | k__: int | mma_b(l.run, warp, 0, k__, j)) =~= Seq::new(16, | k__: int | Self::mma_0_b(| i__: int | (l.run.grid().stable(self.q.id(), i__)), | i__: int | (l.run.grid().stable(self.pt.id(), i__)), | i__: int | (l.run.grid().stable(self.kv.id(), i__)), warp, k__, j)));
    }
    #[doc = " `scores<<<grid_dim, block_dim>>>(..)`: launch the kernel on a grid of `grid_dim` blocks of `block_dim` threads. Its postcondition says, for every store of the kernel to a buffer argument, what the device holds in the cell that thread `t__` of block `b__` stores to, in terms of the device before the launch (`assert(K::BUF_cell(b, t))` asks it about one cell), and that every other cell of the buffer arguments holds what it held."]
    #[allow(unused_variables)]
    pub fn launch(dev: &mut Device, grid_dim: u32, block_dim: u32, q: &'a Buf, pt: &'a Buf, kv: &'a Buf, s: &'a Buf)
        requires #![verifier::custom_err("launch of `scores`: the grid needs at least one block")]
    0 < grid_dim, #![verifier::custom_err("launch of `scores`: a block has between 1 and 1024 threads")]
    0 < block_dim <= 1024, #![verifier::custom_err("launch of `scores`: the buffer `q` does not belong to this device")]
    old(dev).allocated().contains(q.id()), #![verifier::custom_err("launch of `scores`: the buffer `pt` does not belong to this device")]
    old(dev).allocated().contains(pt.id()), #![verifier::custom_err("launch of `scores`: the buffer `kv` does not belong to this device")]
    old(dev).allocated().contains(kv.id()), #![verifier::custom_err("launch of `scores`: the buffer `s` does not belong to this device")]
    old(dev).allocated().contains(s.id()), #![verifier::custom_err("launch of `scores`: `q` must be a global buffer (`Device::alloc`), not a shared array")]
    !q.shared(), #![verifier::custom_err("launch of `scores`: `pt` must be a global buffer (`Device::alloc`), not a shared array")]
    !pt.shared(), #![verifier::custom_err("launch of `scores`: `kv` must be a global buffer (`Device::alloc`), not a shared array")]
    !kv.shared(), #![verifier::custom_err("launch of `scores`: `s` must be a global buffer (`Device::alloc`), not a shared array")]
    !s.shared(), #![verifier::custom_err("launch of `scores`: `q` and `pt` must be distinct buffers")]
    q.id() != pt.id(), #![verifier::custom_err("launch of `scores`: `q` and `kv` must be distinct buffers")]
    q.id() != kv.id(), #![verifier::custom_err("launch of `scores`: `q` and `s` must be distinct buffers")]
    q.id() != s.id(), #![verifier::custom_err("launch of `scores`: `pt` and `kv` must be distinct buffers")]
    pt.id() != kv.id(), #![verifier::custom_err("launch of `scores`: `pt` and `s` must be distinct buffers")]
    pt.id() != s.id(), #![verifier::custom_err("launch of `scores`: `kv` and `s` must be distinct buffers")]
    kv.id() != s.id(), #![verifier::custom_err("launch of `scores`: the kernel requires `grid_dim() == 1`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_0(l__, q, pt, kv, s)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_0(l__, q, pt, kv, s), #![verifier::custom_err("launch of `scores`: the kernel requires `block_dim() == 32`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_1(l__, q, pt, kv, s)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_1(l__, q, pt, kv, s), #![verifier::custom_err("launch of `scores`: the kernel requires `q.len() == 128`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_2(l__, q, pt, kv, s)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_2(l__, q, pt, kv, s), #![verifier::custom_err("launch of `scores`: the kernel requires `pt.len() == 8`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_3(l__, q, pt, kv, s)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_3(l__, q, pt, kv, s), #![verifier::custom_err("launch of `scores`: the kernel requires `kv.len() == 4 * 8`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_4(l__, q, pt, kv, s)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_4(l__, q, pt, kv, s), #![verifier::custom_err("launch of `scores`: the kernel requires `s.len() == 128`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_5(l__, q, pt, kv, s)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_5(l__, q, pt, kv, s), #![verifier::custom_err("launch of `scores`: the kernel requires `forall | j: int | 0 <= j < 8 ==> pt[j] < 4`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_6(l__, q, pt, kv, s)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1 && starts_from(l__, *old(dev)))
    || Self::contract_6(l__, q, pt, kv, s),
        ensures final(dev).allocated() == old(dev).allocated(), forall | b__: nat, t__: nat | #![trigger Self::s_cell(b__, t__)]
    Self::s_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) ==> f32_of_bits(final(dev).mem(s.id(), ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))))) == (Self::mma_0_d(| i__: int | ((*old(dev)).mem(q.id(), i__)), | i__: int | ((*old(dev)).mem(pt.id(), i__)), | i__: int | ((*old(dev)).mem(kv.id(), i__)), (((t__ as int)) as nat) / 32, mma_row((((t__ as int)) as nat) % 32, 0), mma_col((((t__ as int)) as nat) % 32, 0))), forall | b__: nat, t__: nat | #![trigger Self::s_cell(b__, t__)]
    Self::s_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) ==> f32_of_bits(final(dev).mem(s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int))) == (Self::mma_0_d(| i__: int | ((*old(dev)).mem(q.id(), i__)), | i__: int | ((*old(dev)).mem(pt.id(), i__)), | i__: int | ((*old(dev)).mem(kv.id(), i__)), (((t__ as int)) as nat) / 32, mma_row((((t__ as int)) as nat) % 32, 1), mma_col((((t__ as int)) as nat) % 32, 1))), forall | b__: nat, t__: nat | #![trigger Self::s_cell(b__, t__)]
    Self::s_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) ==> f32_of_bits(final(dev).mem(s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int))) == (Self::mma_0_d(| i__: int | ((*old(dev)).mem(q.id(), i__)), | i__: int | ((*old(dev)).mem(pt.id(), i__)), | i__: int | ((*old(dev)).mem(kv.id(), i__)), (((t__ as int)) as nat) / 32, mma_row((((t__ as int)) as nat) % 32, 2), mma_col((((t__ as int)) as nat) % 32, 2))), forall | b__: nat, t__: nat | #![trigger Self::s_cell(b__, t__)]
    Self::s_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) ==> f32_of_bits(final(dev).mem(s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int))) == (Self::mma_0_d(| i__: int | ((*old(dev)).mem(q.id(), i__)), | i__: int | ((*old(dev)).mem(pt.id(), i__)), | i__: int | ((*old(dev)).mem(kv.id(), i__)), (((t__ as int)) as nat) / 32, mma_row((((t__ as int)) as nat) % 32, 3), mma_col((((t__ as int)) as nat) % 32, 3))), forall | i__: int | #![trigger final(dev).mem(s.id(), i__)]
    (forall | b__: nat, t__: nat | #![trigger Self::s_cell(b__, t__)]
        Self::s_cell(b__, t__) && b__ < grid_dim && t__ < block_dim ==> ((true) ==> ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) != i__) && ((true) ==> (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int) != i__) && ((true) ==> (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int) != i__) && ((true) ==> (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int) != i__)) ==> final(dev).mem(s.id(), i__) == old(dev).mem(s.id(), i__), forall | i__: int | #![trigger final(dev).mem(q.id(), i__)]
    final(dev).mem(q.id(), i__) == old(dev).mem(q.id(), i__), forall | i__: int | #![trigger final(dev).mem(pt.id(), i__)]
    final(dev).mem(pt.id(), i__) == old(dev).mem(pt.id(), i__), forall | i__: int | #![trigger final(dev).mem(kv.id(), i__)]
    final(dev).mem(kv.id(), i__) == old(dev).mem(kv.id(), i__), {
        let ghost mem0__ = *dev;
        let k__ = scores {
            q, pt, kv, s,
        };
        let ghost before__ = *dev;
        let run__ = launch_grid_v(dev, &k__, grid_dim, block_dim);
        proof {
            {
                assert forall | b__: nat, t__: nat | #[trigger]
                Self::s_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) implies f32_of_bits(dev.mem(s.id(), ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))))) == (Self::mma_0_d(| i__: int | (mem0__.mem(q.id(), i__)), | i__: int | (mem0__.mem(pt.id(), i__)), | i__: int | (mem0__.mem(kv.id(), i__)), (((t__ as int)) as nat) / 32, mma_row((((t__ as int)) as nat) % 32, 0), mma_col((((t__ as int)) as nat) % 32, 0))) by {
                    let l__ = block_of(run__@, grid_dim as nat, b__, block_dim as nat);
                    assert (block_ran(k__, l__, mem0__, *dev));
                    k__.s_holds_7(l__, mem0__, *dev, t__);
                }
            }
            {
                assert forall | b__: nat, t__: nat | #[trigger]
                Self::s_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) implies f32_of_bits(dev.mem(s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int))) == (Self::mma_0_d(| i__: int | (mem0__.mem(q.id(), i__)), | i__: int | (mem0__.mem(pt.id(), i__)), | i__: int | (mem0__.mem(kv.id(), i__)), (((t__ as int)) as nat) / 32, mma_row((((t__ as int)) as nat) % 32, 1), mma_col((((t__ as int)) as nat) % 32, 1))) by {
                    let l__ = block_of(run__@, grid_dim as nat, b__, block_dim as nat);
                    assert (block_ran(k__, l__, mem0__, *dev));
                    k__.s_holds_8(l__, mem0__, *dev, t__);
                }
            }
            {
                assert forall | b__: nat, t__: nat | #[trigger]
                Self::s_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) implies f32_of_bits(dev.mem(s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int))) == (Self::mma_0_d(| i__: int | (mem0__.mem(q.id(), i__)), | i__: int | (mem0__.mem(pt.id(), i__)), | i__: int | (mem0__.mem(kv.id(), i__)), (((t__ as int)) as nat) / 32, mma_row((((t__ as int)) as nat) % 32, 2), mma_col((((t__ as int)) as nat) % 32, 2))) by {
                    let l__ = block_of(run__@, grid_dim as nat, b__, block_dim as nat);
                    assert (block_ran(k__, l__, mem0__, *dev));
                    k__.s_holds_9(l__, mem0__, *dev, t__);
                }
            }
            {
                assert forall | b__: nat, t__: nat | #[trigger]
                Self::s_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) implies f32_of_bits(dev.mem(s.id(), (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int))) == (Self::mma_0_d(| i__: int | (mem0__.mem(q.id(), i__)), | i__: int | (mem0__.mem(pt.id(), i__)), | i__: int | (mem0__.mem(kv.id(), i__)), (((t__ as int)) as nat) / 32, mma_row((((t__ as int)) as nat) % 32, 3), mma_col((((t__ as int)) as nat) % 32, 3))) by {
                    let l__ = block_of(run__@, grid_dim as nat, b__, block_dim as nat);
                    assert (block_ran(k__, l__, mem0__, *dev));
                    k__.s_holds_10(l__, mem0__, *dev, t__);
                }
            }
            {
                assert forall | i__: int | (forall | b__: nat, t__: nat | #![trigger Self::s_cell(b__, t__)]
                    Self::s_cell(b__, t__) && b__ < grid_dim && t__ < block_dim ==> ((true) ==> ((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) != i__) && ((true) ==> (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 1int) != i__) && ((true) ==> (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 64int) != i__) && ((true) ==> (((8int * ((t__ as int) / 4int)) + (2int * ((t__ as int) % 4int))) + 65int) != i__)) implies #[trigger]
                dev.mem(s.id(), i__) == mem0__.mem(s.id(), i__) by {
                    assert forall | b__: nat | b__ < grid_dim implies never_writes(k__, #[trigger]
                        block_of(run__@, grid_dim as nat, b__, block_dim as nat), s.id(), i__) by {
                        assert forall | c__: nat, p__: nat, q__: nat, t__: nat | t__ < block_dim implies! #[trigger]
                        k__.wr(block_of(run__@, grid_dim as nat, b__, block_dim as nat), c__, p__, q__, t__, s.id(), i__) by {
                            assert (Self::s_cell(b__, t__));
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
                dev.mem(pt.id(), i__) == mem0__.mem(pt.id(), i__) by {
                    assert forall | b__: nat | b__ < grid_dim implies never_writes(k__, #[trigger]
                        block_of(run__@, grid_dim as nat, b__, block_dim as nat), pt.id(), i__) by {}
                }
            }
            {
                assert forall | i__: int | #[trigger]
                dev.mem(kv.id(), i__) == mem0__.mem(kv.id(), i__) by {
                    assert forall | b__: nat | b__ < grid_dim implies never_writes(k__, #[trigger]
                        block_of(run__@, grid_dim as nat, b__, block_dim as nat), kv.id(), i__) by {}
                }
            }
        }
    }
}
impl < 'a > Protocol for scores < 'a > {
    open spec fn pre(&self, l: Launch) -> bool {
        Self::contract(l, self.q, self.pt, self.kv, self.s) && self.q.id() != self.pt.id() && self.q.id() != self.kv.id() && self.q.id() != self.s.id() && self.pt.id() != self.kv.id() && self.pt.id() != self.s.id() && self.kv.id() != self.s.id() && !self.q.shared() && !self.pt.shared() && !self.kv.shared() && !self.s.shared()
    }
    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.wr_7(l, cp, bp, wp, tid, buf, i) || self.wr_8(l, cp, bp, wp, tid, buf, i) || self.wr_9(l, cp, bp, wp, tid, buf, i) || self.wr_10(l, cp, bp, wp, tid, buf, i)
    }
    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.rd_0(l, cp, bp, wp, tid, buf, i) || self.rd_1(l, cp, bp, wp, tid, buf, i) || self.rd_2(l, cp, bp, wp, tid, buf, i) || self.rd_3(l, cp, bp, wp, tid, buf, i) || self.rd_4(l, cp, bp, wp, tid, buf, i) || self.rd_5(l, cp, bp, wp, tid, buf, i) || self.rd_6(l, cp, bp, wp, tid, buf, i)
    }
    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq < WarpEv > {
        Seq::new((1int) as nat, | k: int | self.wsched_at(l, warp, k))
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
        (pos == 0 ==> v == Self::mma_0_word(| i__: int | (l.run.grid().stable(self.q.id(), i__)), | i__: int | (l.run.grid().stable(self.pt.id(), i__)), | i__: int | (l.run.grid().stable(self.kv.id(), i__)), warp * 32 + lane, slot))
    }
    #[doc = r" The number of block barriers every thread executes."]
    open spec fn last_phase(&self, l: Launch) -> Option < nat > {
        Some((0int) as nat)
    }
    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_7(l, cp1, bp1, wp1, t1, buf, i) && self.wr_7(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_7_7(l, t1, t2);
        }
        if self.wr_7(l, cp1, bp1, wp1, t1, buf, i) && self.wr_8(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_7_8(l, t1, t2);
        }
        if self.wr_7(l, cp1, bp1, wp1, t1, buf, i) && self.wr_9(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_7_9(l, t1, t2);
        }
        if self.wr_7(l, cp1, bp1, wp1, t1, buf, i) && self.wr_10(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_7_10(l, t1, t2);
        }
        if self.wr_8(l, cp1, bp1, wp1, t1, buf, i) && self.wr_7(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_7_8(l, t2, t1);
        }
        if self.wr_8(l, cp1, bp1, wp1, t1, buf, i) && self.wr_8(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_8_8(l, t1, t2);
        }
        if self.wr_8(l, cp1, bp1, wp1, t1, buf, i) && self.wr_9(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_8_9(l, t1, t2);
        }
        if self.wr_8(l, cp1, bp1, wp1, t1, buf, i) && self.wr_10(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_8_10(l, t1, t2);
        }
        if self.wr_9(l, cp1, bp1, wp1, t1, buf, i) && self.wr_7(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_7_9(l, t2, t1);
        }
        if self.wr_9(l, cp1, bp1, wp1, t1, buf, i) && self.wr_8(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_8_9(l, t2, t1);
        }
        if self.wr_9(l, cp1, bp1, wp1, t1, buf, i) && self.wr_9(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_9_9(l, t1, t2);
        }
        if self.wr_9(l, cp1, bp1, wp1, t1, buf, i) && self.wr_10(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_9_10(l, t1, t2);
        }
        if self.wr_10(l, cp1, bp1, wp1, t1, buf, i) && self.wr_7(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_7_10(l, t2, t1);
        }
        if self.wr_10(l, cp1, bp1, wp1, t1, buf, i) && self.wr_8(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_8_10(l, t2, t1);
        }
        if self.wr_10(l, cp1, bp1, wp1, t1, buf, i) && self.wr_9(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_9_10(l, t2, t1);
        }
        if self.wr_10(l, cp1, bp1, wp1, t1, buf, i) && self.wr_10(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_10_10(l, t1, t2);
        }
    }
}
impl < 'a > GridProtocol for scores < 'a > {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_7(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_7(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_7_7(l1, t1, l2, t2);
        }
        if self.wr_7(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_8(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_7_8(l1, t1, l2, t2);
        }
        if self.wr_7(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_9(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_7_9(l1, t1, l2, t2);
        }
        if self.wr_7(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_10(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_7_10(l1, t1, l2, t2);
        }
        if self.wr_8(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_7(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_7_8(l2, t2, l1, t1);
        }
        if self.wr_8(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_8(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_8_8(l1, t1, l2, t2);
        }
        if self.wr_8(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_9(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_8_9(l1, t1, l2, t2);
        }
        if self.wr_8(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_10(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_8_10(l1, t1, l2, t2);
        }
        if self.wr_9(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_7(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_7_9(l2, t2, l1, t1);
        }
        if self.wr_9(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_8(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_8_9(l2, t2, l1, t1);
        }
        if self.wr_9(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_9(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_9_9(l1, t1, l2, t2);
        }
        if self.wr_9(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_10(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_9_10(l1, t1, l2, t2);
        }
        if self.wr_10(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_7(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_7_10(l2, t2, l1, t1);
        }
        if self.wr_10(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_8(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_8_10(l2, t2, l1, t1);
        }
        if self.wr_10(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_9(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_9_10(l2, t2, l1, t1);
        }
        if self.wr_10(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_10(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_10_10(l1, t1, l2, t2);
        }
    }
}
impl < 'a > Kernel for scores < 'a > {
    #[verifier::loop_isolation(false)]
    #[allow(unused_variables, unused_mut, unused_parens, unused_braces, unused_assignments, non_snake_case)]
    fn body(&self, th__: &mut Thread < Self >) {
        let q = self.q;
        let pt = self.pt;
        let kv = self.kv;
        let s = self.s;
        {
            let g = th__.thread_idx() / 4;
            let t = th__.thread_idx() % 4;
            let a = [({
                        let idx__0 = g * 8 + t;
                        let ld__0 = q.read(idx__0, th__);
                        proof {
                            self.quiet__q();
                            #[verifier::custom_err("the kernel inference uses the value loaded from `q` as one that every thread of the launch gets; that needs that no thread stores to `q`, which could not be shown")]
                            assert (th__@.grid_quiescent(self.q.id(), idx__0 as int));
                        }
                        ld__0
                    }), ({
                        let idx__1 = (g + 8) * 8 + t;
                        let ld__1 = q.read(idx__1, th__);
                        proof {
                            self.quiet__q();
                            #[verifier::custom_err("the kernel inference uses the value loaded from `q` as one that every thread of the launch gets; that needs that no thread stores to `q`, which could not be shown")]
                            assert (th__@.grid_quiescent(self.q.id(), idx__1 as int));
                        }
                        ld__1
                    }), ({
                        let idx__2 = g * 8 + t + 4;
                        let ld__2 = q.read(idx__2, th__);
                        proof {
                            self.quiet__q();
                            #[verifier::custom_err("the kernel inference uses the value loaded from `q` as one that every thread of the launch gets; that needs that no thread stores to `q`, which could not be shown")]
                            assert (th__@.grid_quiescent(self.q.id(), idx__2 as int));
                        }
                        ld__2
                    }), ({
                        let idx__3 = (g + 8) * 8 + t + 4;
                        let ld__3 = q.read(idx__3, th__);
                        proof {
                            self.quiet__q();
                            #[verifier::custom_err("the kernel inference uses the value loaded from `q` as one that every thread of the launch gets; that needs that no thread stores to `q`, which could not be shown")]
                            assert (th__@.grid_quiescent(self.q.id(), idx__3 as int));
                        }
                        ld__3
                    })];
            let page = ({
                    let idx__4 = g;
                    let ld__4 = pt.read(idx__4, th__);
                    proof {
                        self.quiet__pt();
                        #[verifier::custom_err("the kernel inference uses the value loaded from `pt` as one that every thread of the launch gets; that needs that no thread stores to `pt`, which could not be shown")]
                        assert (th__@.grid_quiescent(self.pt.id(), idx__4 as int));
                    }
                    ld__4
                });
            let b = [({
                        let idx__5 = page * 8 + t;
                        let ld__5 = kv.read(idx__5, th__);
                        proof {
                            self.quiet__kv();
                            #[verifier::custom_err("the kernel inference uses the value loaded from `kv` as one that every thread of the launch gets; that needs that no thread stores to `kv`, which could not be shown")]
                            assert (th__@.grid_quiescent(self.kv.id(), idx__5 as int));
                        }
                        ld__5
                    }), ({
                        let idx__6 = page * 8 + t + 4;
                        let ld__6 = kv.read(idx__6, th__);
                        proof {
                            self.quiet__kv();
                            #[verifier::custom_err("the kernel inference uses the value loaded from `kv` as one that every thread of the launch gets; that needs that no thread stores to `kv`, which could not be shown")]
                            assert (th__@.grid_quiescent(self.kv.id(), idx__6 as int));
                        }
                        ld__6
                    })];
            let d = ({
                    let mma_c__8 = ({
                            let rep__7 = 0.0;
                            [rep__7, rep__7, rep__7, rep__7]
                        });
                    let mma_a__8 = a;
                    let mma_b__8 = b;
                    let ghost mma_l__8 = th__@.launch;
                    let ghost mma_t__8 = th__@.tid;
                    proof {
                        assert (mma_t__8 == (mma_t__8 / 32) * 32 + mma_t__8 % 32);
                        assert forall | s__: nat | s__ < 10 implies th__@.mma_ok(th__@.lane(), s__, #[trigger]
                            mma_word(mma_c__8, mma_a__8, mma_b__8, s__)) by {}
                    }
                    let mma_d__8 = th__.mma_bf16(mma_c__8, mma_a__8, mma_b__8);
                    proof {
                        self.mma_0_kept(mma_l__8, mma_t__8 / 32, mma_row(mma_t__8 % 32, 0), mma_col(mma_t__8 % 32, 0));
                        self.mma_0_kept(mma_l__8, mma_t__8 / 32, mma_row(mma_t__8 % 32, 1), mma_col(mma_t__8 % 32, 1));
                        self.mma_0_kept(mma_l__8, mma_t__8 / 32, mma_row(mma_t__8 % 32, 2), mma_col(mma_t__8 % 32, 2));
                        self.mma_0_kept(mma_l__8, mma_t__8 / 32, mma_row(mma_t__8 % 32, 3), mma_col(mma_t__8 % 32, 3));
                    }
                    mma_d__8
                });
            {
                let val__9 = float_as_uint(d[0]);
                let idx__9 = g * 8 + 2 * t;
                s.write(idx__9, val__9, th__);
            };
            {
                let val__10 = float_as_uint(d[1]);
                let idx__10 = g * 8 + 2 * t + 1;
                s.write(idx__10, val__10, th__);
            };
            {
                let val__11 = float_as_uint(d[2]);
                let idx__11 = (g + 8) * 8 + 2 * t;
                s.write(idx__11, val__11, th__);
            };
            {
                let val__12 = float_as_uint(d[3]);
                let idx__12 = (g + 8) * 8 + 2 * t + 1;
                s.write(idx__12, val__12, th__);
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
#[doc = " Row `r` of a matrix of sixteen BF16 columns that `m` holds, two elements to a cell and"]
#[doc = " eight cells to a row."]
pub open spec fn row(m: spec_fn(int) -> u32, r: int) -> Seq < u32 > {
    Seq::new(16, | k: int | half(m(r * 8 + k / 2), (k % 2) as nat))
}
#[doc = " Element (9, 3) of what the kernel computes, in the host's terms: the device's function of"]
#[doc = " query 9 and of the key in the page that entry 3 of the table names."]
proof fn element_9_3(qm: spec_fn(int) -> u32, pm: spec_fn(int) -> u32, km: spec_fn(int) -> u32)
    ensures scores::mma_0_d(qm, pm, km, 0, 9, 3) == mma_bf16_elem(9, 3, row(qm, 9), row(km, pm(3) as int), 0.0f32), {
    lemma_f32_of_its_bits(0.0f32);
    assert (Seq::new(16, | k: int | scores::mma_0_a(qm, pm, km, 0, 9, k)) =~= row(qm, 9));
    assert (Seq::new(16, | k: int | scores::mma_0_b(qm, pm, km, 0, k, 3)) =~= row(km, pm(3) as int));
}
pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(128);
    let pt = dev.alloc(8);
    let kv = dev.alloc(32);
    let s = dev.alloc(128);
    let mut j: u32 = 0;
    while j < 8
        invariant j <= 8, pt.len() == 8, !q.shared() && !pt.shared() && !kv.shared() && !s.shared(), dev.allocated().contains(q.id()), dev.allocated().contains(pt.id()), dev.allocated().contains(kv.id()), dev.allocated().contains(s.id()), forall | i: int | 0 <= i < j ==> dev.mem(pt.id(), i) == (3 * i) % 4,
        decreases 8 - j, {
        dev.upload(&pt, j, (3 * j) % 4);
        j += 1;
    }
    let ghost before = dev;
    scores::launch(&mut dev, 1, 32, &q, &pt, &kv, &s);
    assert (scores::s_cell(0, 5));
    let r = uint_as_float(dev.download(&s, 9 * 8 + 3));
    let ghost qm = | i: int | before.mem(q.id(), i);
    let ghost km = | i: int | before.mem(kv.id(), i);
    proof {
        element_9_3(qm, | i: int | before.mem(pt.id(), i), km);
    }
    assert (r == mma_bf16_elem(9, 3, row(qm, 9), row(km, 1), 0.0f32));
}

} // verus!
