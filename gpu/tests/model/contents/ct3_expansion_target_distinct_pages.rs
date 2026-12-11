// CT3  a target for the kernel syntax, written by hand (gpu/rfcs/0013): two blocks do not
// store to the same cell because the table has no page twice. It is checked against the
// model as it is.
//
//   kernel fn paged(table: &Buf, out: &Buf)
//       requires
//           block_dim() <= 16,
//           grid_dim() <= table.len(),
//           4096 <= out.len(),
//           forall|i: int| 0 <= i < table.len() ==> table[i] < 256,
//           forall|i: int, j: int| 0 <= i < j < table.len() ==> table[i] != table[j],
//   {
//       let page = table[block_idx()];
//       out[page * 16 + thread_idx()] = thread_idx();
//   }
//
// Block b stores into the page that `table[b]` names. Inside a block every thread loads the
// same entry. Two blocks load two entries, and the second clause says that they differ:
// that is all the proof of race freedom between blocks takes (`grid_1_1`, as the generator
// prints it today). The host uploads three pages and is asked for both clauses.
//
// The rest of the file is what the generator prints today for the same kernel with the
// cell of the clause written as the model's term. By hand, and what the generator is to
// write:
//   contract_3, contract_4
//                the cell `table[i]` of the clause is `launch.run.grid().stable(table.id(), i)`:
//                the value that a cell nobody stores to has for the whole launch,
//                which is what every load of it returns;
//   launch       the requirement for the clause is asked of the runs that start from the
//                device's memory (`starts_from(l__, *old(dev))`), which is how the model's
//                `launch_grid_v` asks for the precondition of a kernel.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

#[allow(non_camel_case_types)]
pub struct paged < 'a > {
    pub table: &'a Buf, pub out: &'a Buf,
}
impl < 'a > paged < 'a > {
    #[doc = r" The launch contract: what the kernel assumes of its arguments and of the launch."]
    pub open spec fn contract(launch: Launch, table: &Buf, out: &Buf) -> bool {
        true && Self::contract_0(launch, table, out) && Self::contract_1(launch, table, out) && Self::contract_2(launch, table, out) && Self::contract_3(launch, table, out) && Self::contract_4(launch, table, out)
    }
    #[doc = " The clause `block_dim() <= 16` of the launch contract."]
    pub open spec fn contract_0(launch: Launch, table: &Buf, out: &Buf) -> bool {
        (launch.bdim) <= 16
    }
    #[doc = " The clause `grid_dim() <= table.len()` of the launch contract."]
    pub open spec fn contract_1(launch: Launch, table: &Buf, out: &Buf) -> bool {
        (launch.gdim) <= table.len()
    }
    #[doc = " The clause `4096 <= out.len()` of the launch contract."]
    pub open spec fn contract_2(launch: Launch, table: &Buf, out: &Buf) -> bool {
        4096 <= out.len()
    }
    #[doc = " The clause `forall | i: int | 0 <= i < table.len() ==> table[i] < 256` of the launch contract."]
    pub open spec fn contract_3(launch: Launch, table: &Buf, out: &Buf) -> bool {
        forall | i: int | 0 <= i < table.len() ==> launch.run.grid().stable(table.id(), i) < 256
    }
    #[doc = " The clause `forall | i: int, j: int | 0 <= i < j < table.len() ==> table[i] != table[j]` of the launch contract."]
    pub open spec fn contract_4(launch: Launch, table: &Buf, out: &Buf) -> bool {
        forall | i: int, j: int | 0 <= i < j < table.len() ==> launch.run.grid().stable(table.id(), i) != launch.run.grid().stable(table.id(), j)
    }
    #[doc = " Load from a cell of `table` at line 14 of the kernel"]
    pub open spec fn rd_0(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_0_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.table.id() && i == (l.bidx as int)
    }
    pub open spec fn rd_0_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Store to a cell of `out` at line 15 of the kernel"]
    pub open spec fn wr_1(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_1_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.out.id() && i == ((tid as int) + (16int * (l.run.grid().stable(self.table.id(), (l.bidx as int)) as int)))
    }
    pub open spec fn wr_1_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    pub proof fn race_1_1(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_1_at(l, t1), self.wr_1_at(l, t2), ((t1 as int) + (16int * (l.run.grid().stable(self.table.id(), (l.bidx as int)) as int))) == ((t2 as int) + (16int * (l.run.grid().stable(self.table.id(), (l.bidx as int)) as int))), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 15 and the store at line 15 can touch the same cell of `out` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_1_1(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_1_at(l1, t1), self.wr_1_at(l2, t2), ((t1 as int) + (16int * (l1.run.grid().stable(self.table.id(), (l1.bidx as int)) as int))) == ((t2 as int) + (16int * (l2.run.grid().stable(self.table.id(), (l2.bidx as int)) as int))),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 15 and the store at line 15 can touch the same cell of `out` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    #[doc = " No thread stores to `table`: the kernel has no store to it."]
    pub proof fn quiet__table(&self)
        ensures forall | l: Launch, cp: nat, bp: nat, wp: nat, t: nat, i: int | #![trigger self.wr(l, cp, bp, wp, t, self.table.id(), i)]
    !self.pre(l) || !self.wr(l, cp, bp, wp, t, self.table.id(), i), {}
    #[doc = " `paged<<<grid_dim, block_dim>>>(..)`: launch the kernel on a grid of `grid_dim` blocks of `block_dim` threads. Its postcondition says that a buffer argument the kernel has no store to holds what it held. It says nothing about the buffers the kernel stores to: the kernel has a store to `out` whose index or condition depends on a loaded value."]
    #[allow(unused_variables)]
    pub fn launch(dev: &mut Device, grid_dim: u32, block_dim: u32, table: &'a Buf, out: &'a Buf)
        requires #![verifier::custom_err("launch of `paged`: the grid needs at least one block")]
    0 < grid_dim, #![verifier::custom_err("launch of `paged`: a block has between 1 and 1024 threads")]
    0 < block_dim <= 1024, #![verifier::custom_err("launch of `paged`: the buffer `table` does not belong to this device")]
    old(dev).allocated().contains(table.id()), #![verifier::custom_err("launch of `paged`: the buffer `out` does not belong to this device")]
    old(dev).allocated().contains(out.id()), #![verifier::custom_err("launch of `paged`: `table` must be a global buffer (`Device::alloc`), not a shared array")]
    !table.shared(), #![verifier::custom_err("launch of `paged`: `out` must be a global buffer (`Device::alloc`), not a shared array")]
    !out.shared(), #![verifier::custom_err("launch of `paged`: `table` and `out` must be distinct buffers")]
    table.id() != out.id(), #![verifier::custom_err("launch of `paged`: the kernel requires `block_dim() <= 16`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_0(l__, table, out)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_0(l__, table, out), #![verifier::custom_err("launch of `paged`: the kernel requires `grid_dim() <= table.len()`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_1(l__, table, out)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_1(l__, table, out), #![verifier::custom_err("launch of `paged`: the kernel requires `4096 <= out.len()`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_2(l__, table, out)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_2(l__, table, out), #![verifier::custom_err("launch of `paged`: the kernel requires `forall | i: int | 0 <= i < table.len() ==> table[i] < 256`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_3(l__, table, out)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1 && starts_from(l__, *old(dev)))
    || Self::contract_3(l__, table, out), #![verifier::custom_err("launch of `paged`: the kernel requires `forall | i: int, j: int | 0 <= i < j < table.len() ==> table[i] != table[j]`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_4(l__, table, out)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1 && starts_from(l__, *old(dev)))
    || Self::contract_4(l__, table, out),
        ensures final(dev).allocated() == old(dev).allocated(), forall | i__: int | #![trigger final(dev).mem(table.id(), i__)]
    final(dev).mem(table.id(), i__) == old(dev).mem(table.id(), i__), {
        let ghost mem0__ = *dev;
        let k__ = paged {
            table, out,
        };
        let ghost before__ = *dev;
        let run__ = launch_grid_v(dev, &k__, grid_dim, block_dim);
        proof {
            {
                assert forall | i__: int | #[trigger]
                dev.mem(table.id(), i__) == mem0__.mem(table.id(), i__) by {
                    assert forall | b__: nat | b__ < grid_dim implies never_writes(k__, #[trigger]
                        block_of(run__@, grid_dim as nat, b__, block_dim as nat), table.id(), i__) by {}
                }
            }
        }
    }
}
impl < 'a > Protocol for paged < 'a > {
    open spec fn pre(&self, l: Launch) -> bool {
        Self::contract(l, self.table, self.out) && self.table.id() != self.out.id() && !self.table.shared() && !self.out.shared()
    }
    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.wr_1(l, cp, bp, wp, tid, buf, i)
    }
    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.rd_0(l, cp, bp, wp, tid, buf, i)
    }
    #[doc = r" The number of block barriers every thread executes."]
    open spec fn last_phase(&self, l: Launch) -> Option < nat > {
        Some((0int) as nat)
    }
    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_1(l, cp1, bp1, wp1, t1, buf, i) && self.wr_1(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_1_1(l, t1, t2);
        }
    }
}
impl < 'a > GridProtocol for paged < 'a > {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_1(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_1(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_1_1(l1, t1, l2, t2);
        }
    }
}
impl < 'a > Kernel for paged < 'a > {
    #[verifier::loop_isolation(false)]
    #[allow(unused_variables, unused_mut, unused_parens, unused_braces, unused_assignments, non_snake_case)]
    fn body(&self, th__: &mut Thread < Self >) {
        let table = self.table;
        let out = self.out;
        {
            let page = ({
                    let idx__0 = th__.block_idx();
                    let ld__0 = table.read(idx__0, th__);
                    proof {
                        self.quiet__table();
                        #[verifier::custom_err("the kernel inference uses the value loaded from `table` as one that every thread of the launch gets; that needs that no thread stores to `table`, which could not be shown")]
                        assert (th__@.grid_quiescent(self.table.id(), idx__0 as int));
                    }
                    ld__0
                });
            {
                let val__1 = th__.thread_idx();
                let idx__1 = page * 16 + th__.thread_idx();
                out.write(idx__1, val__1, th__);
            };
        }
    }
}
pub fn host() {
    let mut dev = Device::new();
    let table = dev.alloc(3);
    let out = dev.alloc(4096);
    dev.upload(&table, 0, 200);
    dev.upload(&table, 1, 7);
    dev.upload(&table, 2, 31);
    paged::launch(&mut dev, 3, 16, &table, &out);
}

} // verus!
