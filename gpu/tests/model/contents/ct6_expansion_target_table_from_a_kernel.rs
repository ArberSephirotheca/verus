// CT6  a target for the kernel syntax, written by hand (gpu/rfcs/0013): one kernel writes
// the table, and the next one requires a fact about it. It is checked against the model as
// it is.
//
//   kernel fn assign(pt: &Buf)
//       requires
//           grid_dim() == 1,
//           block_dim() == 8,
//           pt.len() == 8,
//   {
//       pt[thread_idx()] = (3 * thread_idx()) % 4;
//   }
//
//   kernel fn gather(pt: &Buf, kv: &Buf, out: &Buf)
//       requires
//           grid_dim() <= 2,
//           block_dim() == 64,
//           pt.len() == 8,        // row r of a block is in page pt[r]
//           kv.len() == 4 * 8,    // four pages of eight cells
//           out.len() == 2 * 64,
//           forall|i: int| 0 <= i < 8 ==> pt[i] < 4,
//   {
//       let r = thread_idx() / 8;
//       let c = thread_idx() % 8;
//       out[block_idx() * 64 + thread_idx()] = kv[pt[r] * 8 + c];
//   }
//
// The host uploads nothing to the table. The launch of `assign` tells it what every cell of
// `pt` holds afterwards, from that it shows the clause of `gather`, and the launch of
// `gather` is accepted: the two kernels and the host are checked as one program.
//
// The rest of the file is what the generator prints today for the same two kernels with the
// cell of the clause written as the model's term. By hand, and what the generator is to
// write:
//   contract_5 of `gather`
//                the cell `pt[i]` of the clause is `launch.run.grid().stable(pt.id(), i)`:
//                the value that a cell nobody stores to has for the whole launch,
//                which is what every load of it returns;
//   launch       the requirement for the clause is asked of the runs that start from the
//                device's memory (`starts_from(l__, *old(dev))`), which is how the model's
//                `launch_grid_v` asks for the precondition of a kernel.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

#[allow(non_camel_case_types)]
pub struct assign < 'a > {
    pub pt: &'a Buf,
}
impl < 'a > assign < 'a > {
    #[doc = r" The launch contract: what the kernel assumes of its arguments and of the launch."]
    pub open spec fn contract(launch: Launch, pt: &Buf) -> bool {
        true && Self::contract_0(launch, pt) && Self::contract_1(launch, pt) && Self::contract_2(launch, pt)
    }
    #[doc = " The clause `grid_dim() == 1` of the launch contract."]
    pub open spec fn contract_0(launch: Launch, pt: &Buf) -> bool {
        (launch.gdim) == 1
    }
    #[doc = " The clause `block_dim() == 8` of the launch contract."]
    pub open spec fn contract_1(launch: Launch, pt: &Buf) -> bool {
        (launch.bdim) == 8
    }
    #[doc = " The clause `pt.len() == 8` of the launch contract."]
    pub open spec fn contract_2(launch: Launch, pt: &Buf) -> bool {
        pt.len() == 8
    }
    #[doc = " Store to a cell of `pt` at line 12 of the kernel"]
    pub open spec fn wr_0(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_0_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.pt.id() && i == (tid as int)
    }
    pub open spec fn wr_0_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    pub proof fn race_0_0(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_0_at(l, t1), self.wr_0_at(l, t2), (t1 as int) == (t2 as int), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 12 and the store at line 12 can touch the same cell of `pt` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_0_0(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_0_at(l1, t1), self.wr_0_at(l2, t2), (t1 as int) == (t2 as int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 12 and the store at line 12 can touch the same cell of `pt` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    #[doc = " What the store to `pt` at line 12 of the kernel stores, as a function of the storing thread."]
    pub open spec fn val_0(&self, l: Launch, tid: nat) -> u32 {
        (((3int * (tid as int)) % 4int)) as u32
    }
    #[doc = r" The thread of that store is the only thread of its block that may store to"]
    #[doc = r" the cell in block phase `bp`: the kernel's race proof."]
    pub proof fn alone_0(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_0(l, 0, bp, 0, tid, self.pt.id(), i),
        ensures sole_writer(*self, l, 0, bp, tid, self.pt.id(), i), {
        assert (self.wr(l, 0, bp, 0, tid, self.pt.id(), i));
        assert forall | t2: nat, q2: nat | t2 < l.bdim && t2 != tid implies! #[trigger]
        self.wr(l, 0, bp, q2, t2, self.pt.id(), i) by {
            if self.wr(l, 0, bp, q2, t2, self.pt.id(), i) {
                self.race_free(l, tid, 0, bp, 0, t2, 0, bp, q2, self.pt.id(), i);
            }
        }
    }
    #[doc = r" What the stores of thread `tid` in block phase `bp` promise for cell (buf, i):"]
    #[doc = r" if one of them is to that cell, the cell holds the value of that store."]
    pub open spec fn mine(&self, l: Launch, tid: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        (self.wr_0(l, 0, bp, 0, tid, buf, i) ==> v == self.val_0(l, tid))
    }
    #[doc = " A name for the cell of `pt` that thread `t__` of block `b__` stores to (line 12 of the kernel): `assert` it to ask the postcondition of `launch` about that cell."]
    pub open spec fn pt_cell(b__: nat, t__: nat) -> bool {
        true
    }
    #[doc = r" The cell on the device after the launch, for thread `t__` of block `l__`: the"]
    #[doc = r" store of the thread, the stores of earlier phases that its value was loaded"]
    #[doc = r" from, and Condition 1 between blocks. `mem0__` is the device before."]
    pub proof fn pt_holds(&self, l__: Launch, mem0__: Device, after__: Device, t__: nat)
        requires l__.wf(), self.pre(l__), t__ < l__.bdim, block_ran(*self, l__, mem0__, after__), mem0__.allocated().contains(self.pt.id()), after__.allocated().contains(self.pt.id()), true,
        ensures after__.mem(self.pt.id(), (t__ as int)) == (((3int * (t__ as int)) % 4int)) as u32, {
        assert (self.wr_0(l__, 0, 0, 0, ((t__ as int)) as nat, self.pt.id(), (t__ as int)));
        assert (self.wr(l__, 0, 0, 0, ((t__ as int)) as nat, self.pt.id(), (t__ as int)));
        self.alone_0(l__, ((t__ as int)) as nat, 0, (t__ as int));
        assert (step(*self, l__, 0, 0, self.pt.id(), (t__ as int)));
        lemma_owner_alone(*self, l__, 0, 0, 0, t__, self.pt.id(), (t__ as int));
    }
    #[doc = " `assign<<<grid_dim, block_dim>>>(..)`: launch the kernel on a grid of `grid_dim` blocks of `block_dim` threads. Its postcondition says, for every store of the kernel to a buffer argument, what the device holds in the cell that thread `t__` of block `b__` stores to, in terms of the device before the launch (`assert(K::BUF_cell(b, t))` asks it about one cell), and that every other cell of the buffer arguments holds what it held."]
    #[allow(unused_variables)]
    pub fn launch(dev: &mut Device, grid_dim: u32, block_dim: u32, pt: &'a Buf)
        requires #![verifier::custom_err("launch of `assign`: the grid needs at least one block")]
    0 < grid_dim, #![verifier::custom_err("launch of `assign`: a block has between 1 and 1024 threads")]
    0 < block_dim <= 1024, #![verifier::custom_err("launch of `assign`: the buffer `pt` does not belong to this device")]
    old(dev).allocated().contains(pt.id()), #![verifier::custom_err("launch of `assign`: `pt` must be a global buffer (`Device::alloc`), not a shared array")]
    !pt.shared(), #![verifier::custom_err("launch of `assign`: the kernel requires `grid_dim() == 1`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_0(l__, pt)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_0(l__, pt), #![verifier::custom_err("launch of `assign`: the kernel requires `block_dim() == 8`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_1(l__, pt)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_1(l__, pt), #![verifier::custom_err("launch of `assign`: the kernel requires `pt.len() == 8`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_2(l__, pt)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_2(l__, pt),
        ensures final(dev).allocated() == old(dev).allocated(), forall | b__: nat, t__: nat | #![trigger Self::pt_cell(b__, t__)]
    Self::pt_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) ==> final(dev).mem(pt.id(), (t__ as int)) == (((3int * (t__ as int)) % 4int)) as u32, forall | i__: int | #![trigger final(dev).mem(pt.id(), i__)]
    (forall | b__: nat, t__: nat | #![trigger Self::pt_cell(b__, t__)]
        Self::pt_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) ==> (t__ as int) != i__) ==> final(dev).mem(pt.id(), i__) == old(dev).mem(pt.id(), i__), {
        let ghost mem0__ = *dev;
        let k__ = assign {
            pt,
        };
        let ghost before__ = *dev;
        let run__ = launch_grid_v(dev, &k__, grid_dim, block_dim);
        proof {
            {
                assert forall | b__: nat, t__: nat | #[trigger]
                Self::pt_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) implies dev.mem(pt.id(), (t__ as int)) == (((3int * (t__ as int)) % 4int)) as u32 by {
                    k__.pt_holds(block_of(run__@, grid_dim as nat, b__, block_dim as nat), before__, *dev, t__);
                }
            }
            {
                assert forall | i__: int | (forall | b__: nat, t__: nat | #![trigger Self::pt_cell(b__, t__)]
                    Self::pt_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) ==> (t__ as int) != i__) implies #[trigger]
                dev.mem(pt.id(), i__) == mem0__.mem(pt.id(), i__) by {
                    assert forall | b__: nat | b__ < grid_dim implies never_writes(k__, #[trigger]
                        block_of(run__@, grid_dim as nat, b__, block_dim as nat), pt.id(), i__) by {
                        assert forall | c__: nat, p__: nat, q__: nat, t__: nat | t__ < block_dim implies! #[trigger]
                        k__.wr(block_of(run__@, grid_dim as nat, b__, block_dim as nat), c__, p__, q__, t__, pt.id(), i__) by {
                            assert (Self::pt_cell(b__, t__));
                        }
                    }
                }
            }
        }
    }
}
impl < 'a > Protocol for assign < 'a > {
    open spec fn pre(&self, l: Launch) -> bool {
        Self::contract(l, self.pt) && !self.pt.shared()
    }
    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.wr_0(l, cp, bp, wp, tid, buf, i)
    }
    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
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
        if self.wr_0(l, cp1, bp1, wp1, t1, buf, i) && self.wr_0(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_0_0(l, t1, t2);
        }
    }
}
impl < 'a > GridProtocol for assign < 'a > {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_0(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_0(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_0_0(l1, t1, l2, t2);
        }
    }
}
impl < 'a > Kernel for assign < 'a > {
    #[verifier::loop_isolation(false)]
    #[allow(unused_variables, unused_mut, unused_parens, unused_braces, unused_assignments, non_snake_case)]
    fn body(&self, th__: &mut Thread < Self >) {
        let pt = self.pt;
        {
            {
                let val__0 = (3 * th__.thread_idx()) % 4;
                let idx__0 = th__.thread_idx();
                pt.write(idx__0, val__0, th__);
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
#[allow(non_camel_case_types)]
pub struct gather < 'a > {
    pub pt: &'a Buf, pub kv: &'a Buf, pub out: &'a Buf,
}
impl < 'a > gather < 'a > {
    #[doc = r" The launch contract: what the kernel assumes of its arguments and of the launch."]
    pub open spec fn contract(launch: Launch, pt: &Buf, kv: &Buf, out: &Buf) -> bool {
        true && Self::contract_0(launch, pt, kv, out) && Self::contract_1(launch, pt, kv, out) && Self::contract_2(launch, pt, kv, out) && Self::contract_3(launch, pt, kv, out) && Self::contract_4(launch, pt, kv, out) && Self::contract_5(launch, pt, kv, out)
    }
    #[doc = " The clause `grid_dim() <= 2` of the launch contract."]
    pub open spec fn contract_0(launch: Launch, pt: &Buf, kv: &Buf, out: &Buf) -> bool {
        (launch.gdim) <= 2
    }
    #[doc = " The clause `block_dim() == 64` of the launch contract."]
    pub open spec fn contract_1(launch: Launch, pt: &Buf, kv: &Buf, out: &Buf) -> bool {
        (launch.bdim) == 64
    }
    #[doc = " The clause `pt.len() == 8` of the launch contract."]
    pub open spec fn contract_2(launch: Launch, pt: &Buf, kv: &Buf, out: &Buf) -> bool {
        pt.len() == 8
    }
    #[doc = " The clause `kv.len() == 4 * 8` of the launch contract."]
    pub open spec fn contract_3(launch: Launch, pt: &Buf, kv: &Buf, out: &Buf) -> bool {
        kv.len() == 4 * 8
    }
    #[doc = " The clause `out.len() == 2 * 64` of the launch contract."]
    pub open spec fn contract_4(launch: Launch, pt: &Buf, kv: &Buf, out: &Buf) -> bool {
        out.len() == 2 * 64
    }
    #[doc = " The clause `forall | i: int | 0 <= i < 8 ==> pt[i] < 4` of the launch contract."]
    pub open spec fn contract_5(launch: Launch, pt: &Buf, kv: &Buf, out: &Buf) -> bool {
        forall | i: int | 0 <= i < 8 ==> launch.run.grid().stable(pt.id(), i) < 4
    }
    #[doc = " Load from a cell of `pt` at line 26 of the kernel"]
    pub open spec fn rd_0(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_0_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.pt.id() && i == ((tid as int) / 8int)
    }
    pub open spec fn rd_0_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Load from a cell of `kv` at line 26 of the kernel"]
    pub open spec fn rd_1(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_1_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.kv.id() && i == ((8int * (l.run.grid().stable(self.pt.id(), ((tid as int) / 8int)) as int)) + ((tid as int) % 8int))
    }
    pub open spec fn rd_1_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Store to a cell of `out` at line 26 of the kernel"]
    pub open spec fn wr_2(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_2_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.out.id() && i == ((tid as int) + (64int * (l.bidx as int)))
    }
    pub open spec fn wr_2_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    pub proof fn race_2_2(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_2_at(l, t1), self.wr_2_at(l, t2), ((t1 as int) + (64int * (l.bidx as int))) == ((t2 as int) + (64int * (l.bidx as int))), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 26 and the store at line 26 can touch the same cell of `out` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_2_2(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_2_at(l1, t1), self.wr_2_at(l2, t2), ((t1 as int) + (64int * (l1.bidx as int))) == ((t2 as int) + (64int * (l2.bidx as int))),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 26 and the store at line 26 can touch the same cell of `out` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    #[doc = " No thread stores to `pt`: the kernel has no store to it."]
    pub proof fn quiet__pt(&self)
        ensures forall | l: Launch, cp: nat, bp: nat, wp: nat, t: nat, i: int | #![trigger self.wr(l, cp, bp, wp, t, self.pt.id(), i)]
    !self.pre(l) || !self.wr(l, cp, bp, wp, t, self.pt.id(), i), {}
    #[doc = " `gather<<<grid_dim, block_dim>>>(..)`: launch the kernel on a grid of `grid_dim` blocks of `block_dim` threads. Its postcondition says that a buffer argument the kernel has no store to holds what it held. It says nothing about the buffers the kernel stores to: the kernel has a store to `out` whose value mentions a load at a loaded index."]
    #[allow(unused_variables)]
    pub fn launch(dev: &mut Device, grid_dim: u32, block_dim: u32, pt: &'a Buf, kv: &'a Buf, out: &'a Buf)
        requires #![verifier::custom_err("launch of `gather`: the grid needs at least one block")]
    0 < grid_dim, #![verifier::custom_err("launch of `gather`: a block has between 1 and 1024 threads")]
    0 < block_dim <= 1024, #![verifier::custom_err("launch of `gather`: the buffer `pt` does not belong to this device")]
    old(dev).allocated().contains(pt.id()), #![verifier::custom_err("launch of `gather`: the buffer `kv` does not belong to this device")]
    old(dev).allocated().contains(kv.id()), #![verifier::custom_err("launch of `gather`: the buffer `out` does not belong to this device")]
    old(dev).allocated().contains(out.id()), #![verifier::custom_err("launch of `gather`: `pt` must be a global buffer (`Device::alloc`), not a shared array")]
    !pt.shared(), #![verifier::custom_err("launch of `gather`: `kv` must be a global buffer (`Device::alloc`), not a shared array")]
    !kv.shared(), #![verifier::custom_err("launch of `gather`: `out` must be a global buffer (`Device::alloc`), not a shared array")]
    !out.shared(), #![verifier::custom_err("launch of `gather`: `pt` and `kv` must be distinct buffers")]
    pt.id() != kv.id(), #![verifier::custom_err("launch of `gather`: `pt` and `out` must be distinct buffers")]
    pt.id() != out.id(), #![verifier::custom_err("launch of `gather`: `kv` and `out` must be distinct buffers")]
    kv.id() != out.id(), #![verifier::custom_err("launch of `gather`: the kernel requires `grid_dim() <= 2`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_0(l__, pt, kv, out)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_0(l__, pt, kv, out), #![verifier::custom_err("launch of `gather`: the kernel requires `block_dim() == 64`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_1(l__, pt, kv, out)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_1(l__, pt, kv, out), #![verifier::custom_err("launch of `gather`: the kernel requires `pt.len() == 8`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_2(l__, pt, kv, out)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_2(l__, pt, kv, out), #![verifier::custom_err("launch of `gather`: the kernel requires `kv.len() == 4 * 8`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_3(l__, pt, kv, out)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_3(l__, pt, kv, out), #![verifier::custom_err("launch of `gather`: the kernel requires `out.len() == 2 * 64`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_4(l__, pt, kv, out)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_4(l__, pt, kv, out), #![verifier::custom_err("launch of `gather`: the kernel requires `forall | i: int | 0 <= i < 8 ==> pt[i] < 4`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_5(l__, pt, kv, out)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1 && starts_from(l__, *old(dev)))
    || Self::contract_5(l__, pt, kv, out),
        ensures final(dev).allocated() == old(dev).allocated(), forall | i__: int | #![trigger final(dev).mem(pt.id(), i__)]
    final(dev).mem(pt.id(), i__) == old(dev).mem(pt.id(), i__), forall | i__: int | #![trigger final(dev).mem(kv.id(), i__)]
    final(dev).mem(kv.id(), i__) == old(dev).mem(kv.id(), i__), {
        let ghost mem0__ = *dev;
        let k__ = gather {
            pt, kv, out,
        };
        let ghost before__ = *dev;
        let run__ = launch_grid_v(dev, &k__, grid_dim, block_dim);
        proof {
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
impl < 'a > Protocol for gather < 'a > {
    open spec fn pre(&self, l: Launch) -> bool {
        Self::contract(l, self.pt, self.kv, self.out) && self.pt.id() != self.kv.id() && self.pt.id() != self.out.id() && self.kv.id() != self.out.id() && !self.pt.shared() && !self.kv.shared() && !self.out.shared()
    }
    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.wr_2(l, cp, bp, wp, tid, buf, i)
    }
    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.rd_0(l, cp, bp, wp, tid, buf, i) || self.rd_1(l, cp, bp, wp, tid, buf, i)
    }
    #[doc = r" The number of block barriers every thread executes."]
    open spec fn last_phase(&self, l: Launch) -> Option < nat > {
        Some((0int) as nat)
    }
    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_2(l, cp1, bp1, wp1, t1, buf, i) && self.wr_2(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_2_2(l, t1, t2);
        }
    }
}
impl < 'a > GridProtocol for gather < 'a > {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_2(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_2(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_2_2(l1, t1, l2, t2);
        }
    }
}
impl < 'a > Kernel for gather < 'a > {
    #[verifier::loop_isolation(false)]
    #[allow(unused_variables, unused_mut, unused_parens, unused_braces, unused_assignments, non_snake_case)]
    fn body(&self, th__: &mut Thread < Self >) {
        let pt = self.pt;
        let kv = self.kv;
        let out = self.out;
        {
            let r = th__.thread_idx() / 8;
            let c = th__.thread_idx() % 8;
            {
                let val__2 = ({
                        let idx__1 = ({
                                let idx__0 = r;
                                let ld__0 = pt.read(idx__0, th__);
                                proof {
                                    self.quiet__pt();
                                    #[verifier::custom_err("the kernel inference uses the value loaded from `pt` as one that every thread of the launch gets; that needs that no thread stores to `pt`, which could not be shown")]
                                    assert (th__@.grid_quiescent(self.pt.id(), idx__0 as int));
                                }
                                ld__0
                            }) * 8 + c;
                        kv.read(idx__1, th__)
                    });
                let idx__2 = th__.block_idx() * 64 + th__.thread_idx();
                out.write(idx__2, val__2, th__);
            };
        }
    }
}
pub fn host() {
    let mut dev = Device::new();
    let pt = dev.alloc(8);
    let kv = dev.alloc(32);
    let out = dev.alloc(128);
    assign::launch(&mut dev, 1, 8, &pt);
    assert forall | i: int | 0 <= i < 8 implies #[trigger]
    dev.mem(pt.id(), i) < 4 by {
        assert (assign::pt_cell(0, i as nat));
    }
    gather::launch(&mut dev, 2, 64, &pt, &kv, &out);
}

} // verus!
