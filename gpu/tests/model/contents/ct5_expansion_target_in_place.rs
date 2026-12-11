// CT5  a target for the kernel syntax, written by hand (gpu/rfcs/0013), for the second
// answer to its choice 2: a clause about what a buffer holds at the launch, for a buffer that
// the kernel stores to. It is checked against the model as it is.
//
//   kernel fn bump(x: &Buf)
//       requires
//           grid_dim() == 1,
//           block_dim() <= x.len(),
//           forall|i: int| 0 <= i < x.len() ==> x[i] < 1000,
//   {
//       x[thread_idx()] = x[thread_idx()] + 1;
//   }
//
// Every thread adds one to its cell. That the sum does not overflow is the clause, about
// what the cell holds when the thread loads it: before the first barrier and before any
// store to it. The host learns the new value.
//
// The rest of the file is what the generator prints today for the same kernel with the
// cell of the clause written as the model's term. By hand, and what the generator is to
// write:
//   contract_2
//                the cell `x[i]` of the clause is `launch.run.at(x.id(), i, 0, 0)`:
//                what the block finds in the cell at its first phase, which is
//                what a load returns there before anybody stored to the cell;
//   launch       the requirement for the clause is asked of the runs that start from the
//                device's memory (`starts_from(l__, *old(dev))`), which is how the model's
//                `launch_grid_v` asks for the precondition of a kernel.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

#[allow(non_camel_case_types)]
pub struct bump < 'a > {
    pub x: &'a Buf,
}
impl < 'a > bump < 'a > {
    #[doc = r" The launch contract: what the kernel assumes of its arguments and of the launch."]
    pub open spec fn contract(launch: Launch, x: &Buf) -> bool {
        true && Self::contract_0(launch, x) && Self::contract_1(launch, x) && Self::contract_2(launch, x)
    }
    #[doc = " The clause `grid_dim() == 1` of the launch contract."]
    pub open spec fn contract_0(launch: Launch, x: &Buf) -> bool {
        (launch.gdim) == 1
    }
    #[doc = " The clause `block_dim() <= x.len()` of the launch contract."]
    pub open spec fn contract_1(launch: Launch, x: &Buf) -> bool {
        (launch.bdim) <= x.len()
    }
    #[doc = " The clause `forall | i: int | 0 <= i < x.len() ==> x[i] < 1000` of the launch contract."]
    pub open spec fn contract_2(launch: Launch, x: &Buf) -> bool {
        forall | i: int | 0 <= i < x.len() ==> launch.run.at(x.id(), i, 0, 0) < 1000
    }
    #[doc = " Load from a cell of `x` at line 12 of the kernel"]
    pub open spec fn rd_0(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_0_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.x.id() && i == (tid as int)
    }
    pub open spec fn rd_0_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Store to a cell of `x` at line 12 of the kernel"]
    pub open spec fn wr_1(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_1_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.x.id() && i == (tid as int)
    }
    pub open spec fn wr_1_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    pub proof fn race_1_0(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_1_at(l, t1), self.rd_0_at(l, t2), (t1 as int) == (t2 as int), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 12 and the load at line 12 can touch the same cell of `x` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_1_0(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_1_at(l1, t1), self.rd_0_at(l2, t2), (t1 as int) == (t2 as int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 12 and the load at line 12 can touch the same cell of `x` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_1_1(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_1_at(l, t1), self.wr_1_at(l, t2), (t1 as int) == (t2 as int), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 12 and the store at line 12 can touch the same cell of `x` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_1_1(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_1_at(l1, t1), self.wr_1_at(l2, t2), (t1 as int) == (t2 as int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 12 and the store at line 12 can touch the same cell of `x` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    #[doc = " What the store to `x` at line 12 of the kernel stores, as a function of the storing thread."]
    pub open spec fn val_1(&self, l: Launch, tid: nat) -> u32 {
        (((l.run.at(self.x.id(), (tid as int), 0nat, (0int) as nat) as int) + 1int)) as u32
    }
    #[doc = r" The thread of that store is the only thread of its block that may store to"]
    #[doc = r" the cell in block phase `bp`: the kernel's race proof."]
    pub proof fn alone_1(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_1(l, 0, bp, 0, tid, self.x.id(), i),
        ensures sole_writer(*self, l, 0, bp, tid, self.x.id(), i), {
        assert (self.wr(l, 0, bp, 0, tid, self.x.id(), i));
        assert forall | t2: nat, q2: nat | t2 < l.bdim && t2 != tid implies! #[trigger]
        self.wr(l, 0, bp, q2, t2, self.x.id(), i) by {
            if self.wr(l, 0, bp, q2, t2, self.x.id(), i) {
                self.race_free(l, tid, 0, bp, 0, t2, 0, bp, q2, self.x.id(), i);
            }
        }
    }
    #[doc = r" What the stores of thread `tid` in block phase `bp` promise for cell (buf, i):"]
    #[doc = r" if one of them is to that cell, the cell holds the value of that store."]
    pub open spec fn mine(&self, l: Launch, tid: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        (self.wr_1(l, 0, bp, 0, tid, buf, i) ==> v == self.val_1(l, tid))
    }
    #[doc = " A name for the cell of `x` that thread `t__` of block `b__` stores to (line 12 of the kernel): `assert` it to ask the postcondition of `launch` about that cell."]
    pub open spec fn x_cell(b__: nat, t__: nat) -> bool {
        true
    }
    #[doc = r" The cell on the device after the launch, for thread `t__` of block `l__`: the"]
    #[doc = r" store of the thread, the stores of earlier phases that its value was loaded"]
    #[doc = r" from, and Condition 1 between blocks. `mem0__` is the device before."]
    pub proof fn x_holds(&self, l__: Launch, mem0__: Device, after__: Device, t__: nat)
        requires l__.wf(), self.pre(l__), t__ < l__.bdim, block_ran(*self, l__, mem0__, after__), mem0__.allocated().contains(self.x.id()), after__.allocated().contains(self.x.id()), true,
        ensures after__.mem(self.x.id(), (t__ as int)) == (((mem0__.mem(self.x.id(), (t__ as int)) as int) + 1int)) as u32, {
        assert (self.wr_1(l__, 0, 0, 0, ((t__ as int)) as nat, self.x.id(), (t__ as int)));
        assert (self.wr(l__, 0, 0, 0, ((t__ as int)) as nat, self.x.id(), (t__ as int)));
        self.alone_1(l__, ((t__ as int)) as nat, 0, (t__ as int));
        assert (step(*self, l__, 0, 0, self.x.id(), (t__ as int)));
        lemma_owner_alone(*self, l__, 0, 0, 0, t__, self.x.id(), (t__ as int));
    }
    #[doc = " `bump<<<grid_dim, block_dim>>>(..)`: launch the kernel on a grid of `grid_dim` blocks of `block_dim` threads. Its postcondition says, for every store of the kernel to a buffer argument, what the device holds in the cell that thread `t__` of block `b__` stores to, in terms of the device before the launch (`assert(K::BUF_cell(b, t))` asks it about one cell), and that every other cell of the buffer arguments holds what it held."]
    #[allow(unused_variables)]
    pub fn launch(dev: &mut Device, grid_dim: u32, block_dim: u32, x: &'a Buf)
        requires #![verifier::custom_err("launch of `bump`: the grid needs at least one block")]
    0 < grid_dim, #![verifier::custom_err("launch of `bump`: a block has between 1 and 1024 threads")]
    0 < block_dim <= 1024, #![verifier::custom_err("launch of `bump`: the buffer `x` does not belong to this device")]
    old(dev).allocated().contains(x.id()), #![verifier::custom_err("launch of `bump`: `x` must be a global buffer (`Device::alloc`), not a shared array")]
    !x.shared(), #![verifier::custom_err("launch of `bump`: the kernel requires `grid_dim() == 1`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_0(l__, x)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_0(l__, x), #![verifier::custom_err("launch of `bump`: the kernel requires `block_dim() <= x.len()`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_1(l__, x)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_1(l__, x), #![verifier::custom_err("launch of `bump`: the kernel requires `forall | i: int | 0 <= i < x.len() ==> x[i] < 1000`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_2(l__, x)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1 && starts_from(l__, *old(dev)))
    || Self::contract_2(l__, x),
        ensures final(dev).allocated() == old(dev).allocated(), forall | b__: nat, t__: nat | #![trigger Self::x_cell(b__, t__)]
    Self::x_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) ==> final(dev).mem(x.id(), (t__ as int)) == ((((*old(dev)).mem(x.id(), (t__ as int)) as int) + 1int)) as u32, forall | i__: int | #![trigger final(dev).mem(x.id(), i__)]
    (forall | b__: nat, t__: nat | #![trigger Self::x_cell(b__, t__)]
        Self::x_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) ==> (t__ as int) != i__) ==> final(dev).mem(x.id(), i__) == old(dev).mem(x.id(), i__), {
        let ghost mem0__ = *dev;
        let k__ = bump {
            x,
        };
        let ghost before__ = *dev;
        let run__ = launch_grid_v(dev, &k__, grid_dim, block_dim);
        proof {
            {
                assert forall | b__: nat, t__: nat | #[trigger]
                Self::x_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) implies dev.mem(x.id(), (t__ as int)) == (((mem0__.mem(x.id(), (t__ as int)) as int) + 1int)) as u32 by {
                    k__.x_holds(block_of(run__@, grid_dim as nat, b__, block_dim as nat), before__, *dev, t__);
                }
            }
            {
                assert forall | i__: int | (forall | b__: nat, t__: nat | #![trigger Self::x_cell(b__, t__)]
                    Self::x_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) ==> (t__ as int) != i__) implies #[trigger]
                dev.mem(x.id(), i__) == mem0__.mem(x.id(), i__) by {
                    assert forall | b__: nat | b__ < grid_dim implies never_writes(k__, #[trigger]
                        block_of(run__@, grid_dim as nat, b__, block_dim as nat), x.id(), i__) by {
                        assert forall | c__: nat, p__: nat, q__: nat, t__: nat | t__ < block_dim implies! #[trigger]
                        k__.wr(block_of(run__@, grid_dim as nat, b__, block_dim as nat), c__, p__, q__, t__, x.id(), i__) by {
                            assert (Self::x_cell(b__, t__));
                        }
                    }
                }
            }
        }
    }
}
impl < 'a > Protocol for bump < 'a > {
    open spec fn pre(&self, l: Launch) -> bool {
        Self::contract(l, self.x) && !self.x.shared()
    }
    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.wr_1(l, cp, bp, wp, tid, buf, i)
    }
    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.rd_0(l, cp, bp, wp, tid, buf, i)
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
        if self.wr_1(l, cp1, bp1, wp1, t1, buf, i) && self.rd_0(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_1_0(l, t1, t2);
        }
        if self.wr_1(l, cp1, bp1, wp1, t1, buf, i) && self.wr_1(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_1_1(l, t1, t2);
        }
    }
}
impl < 'a > GridProtocol for bump < 'a > {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_1(l1, cp1, bp1, wp1, t1, buf, i) && self.rd_0(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_1_0(l1, t1, l2, t2);
        }
        if self.wr_1(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_1(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_1_1(l1, t1, l2, t2);
        }
    }
}
impl < 'a > Kernel for bump < 'a > {
    #[verifier::loop_isolation(false)]
    #[allow(unused_variables, unused_mut, unused_parens, unused_braces, unused_assignments, non_snake_case)]
    fn body(&self, th__: &mut Thread < Self >) {
        let x = self.x;
        {
            {
                let val__1 = ({
                        let idx__0 = th__.thread_idx();
                        x.read(idx__0, th__)
                    }) + 1;
                let idx__1 = th__.thread_idx();
                x.write(idx__1, val__1, th__);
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
    let x = dev.alloc(4);
    dev.upload(&x, 0, 5);
    dev.upload(&x, 1, 999);
    dev.upload(&x, 2, 7);
    dev.upload(&x, 3, 0);
    bump::launch(&mut dev, 1, 4, &x);
    assert (bump::x_cell(0, 2));
    let v = dev.download(&x, 2);
    assert (v == 8);
}

} // verus!
