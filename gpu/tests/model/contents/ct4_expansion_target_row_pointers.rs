// CT4  a target for the kernel syntax, written by hand (gpu/rfcs/0013): loop bounds loaded
// from memory, and a clause that keeps them inside the buffer the loop reads. It is checked
// against the model as it is.
//
//   kernel fn row_sums(n: u32, nnz: u32, row: &Buf, val: &Buf, y: &Buf)
//       requires
//           n < row.len(),
//           n <= y.len(),
//           nnz <= val.len(),
//           block_idx() * block_dim() + block_dim() <= u32::MAX,
//           forall|i: int| 0 <= i <= n ==> row[i] <= nnz,
//   {
//       let i = block_idx() * block_dim() + thread_idx();
//       if i < n {
//           let mut acc: u32 = 0;
//           for j in row[i]..row[i + 1] {
//               acc = acc.wrapping_add(val[j]);
//           }
//           y[i] = acc;
//       }
//   }
//
// The sums of the rows of a matrix in compressed sparse rows, as KL7 of ../../kernels, which
// checks `j < nnz` at run time in every iteration. Here the clause about `row` says it, and
// the load of `val` is in bounds without a check. The host uploads the pointers of three
// rows.
//
// The rest of the file is what the generator prints today for the same kernel with the
// cell of the clause written as the model's term. By hand, and what the generator is to
// write:
//   contract_4
//                the cell `row[i]` of the clause is `launch.run.grid().stable(row.id(), i)`:
//                the value that a cell nobody stores to has for the whole launch,
//                which is what every load of it returns;
//   launch       the requirement for the clause is asked of the runs that start from the
//                device's memory (`starts_from(l__, *old(dev))`), which is how the model's
//                `launch_grid_v` asks for the precondition of a kernel.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

#[allow(non_camel_case_types)]
pub struct row_sums < 'a > {
    pub n: u32, pub nnz: u32, pub row: &'a Buf, pub val: &'a Buf, pub y: &'a Buf,
}
impl < 'a > row_sums < 'a > {
    #[doc = r" The launch contract: what the kernel assumes of its arguments and of the launch."]
    pub open spec fn contract(launch: Launch, n: u32, nnz: u32, row: &Buf, val: &Buf, y: &Buf) -> bool {
        true && Self::contract_0(launch, n, nnz, row, val, y) && Self::contract_1(launch, n, nnz, row, val, y) && Self::contract_2(launch, n, nnz, row, val, y) && Self::contract_3(launch, n, nnz, row, val, y) && Self::contract_4(launch, n, nnz, row, val, y)
    }
    #[doc = " The clause `n < row.len()` of the launch contract."]
    pub open spec fn contract_0(launch: Launch, n: u32, nnz: u32, row: &Buf, val: &Buf, y: &Buf) -> bool {
        n < row.len()
    }
    #[doc = " The clause `n <= y.len()` of the launch contract."]
    pub open spec fn contract_1(launch: Launch, n: u32, nnz: u32, row: &Buf, val: &Buf, y: &Buf) -> bool {
        n <= y.len()
    }
    #[doc = " The clause `nnz <= val.len()` of the launch contract."]
    pub open spec fn contract_2(launch: Launch, n: u32, nnz: u32, row: &Buf, val: &Buf, y: &Buf) -> bool {
        nnz <= val.len()
    }
    #[doc = " The clause `block_idx() * block_dim() + block_dim() <= u32::MAX` of the launch contract."]
    pub open spec fn contract_3(launch: Launch, n: u32, nnz: u32, row: &Buf, val: &Buf, y: &Buf) -> bool {
        (launch.bidx) * (launch.bdim) + (launch.bdim) <= u32::MAX
    }
    #[doc = " The clause `forall | i: int | 0 <= i <= n ==> row[i] <= nnz` of the launch contract."]
    pub open spec fn contract_4(launch: Launch, n: u32, nnz: u32, row: &Buf, val: &Buf, y: &Buf) -> bool {
        forall | i: int | 0 <= i <= n ==> launch.run.grid().stable(row.id(), i) <= nnz
    }
    #[doc = " Load from a cell of `row` at line 17 of the kernel"]
    pub open spec fn rd_0(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_0_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.row.id() && i == ((tid as int) + ((l.bdim as int) * (l.bidx as int)))
    }
    pub open spec fn rd_0_at(&self, l: Launch, tid: nat) -> bool {
        (((tid as int) + ((l.bdim as int) * (l.bidx as int))) < (self.n as int))
    }
    #[doc = " Load from a cell of `row` at line 17 of the kernel"]
    pub open spec fn rd_1(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_1_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.row.id() && i == (((tid as int) + ((l.bdim as int) * (l.bidx as int))) + 1int)
    }
    pub open spec fn rd_1_at(&self, l: Launch, tid: nat) -> bool {
        (((tid as int) + ((l.bdim as int) * (l.bidx as int))) < (self.n as int))
    }
    #[doc = " Load from a cell of `val` at line 18 of the kernel"]
    pub open spec fn rd_2(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        exists | j: int | #![trigger self.rd_2_at(l, tid, j)]
        self.rd_2_at(l, tid, j) && cp == 0 && bp == 0int && wp == 0int && buf == self.val.id() && i == (j as int)
    }
    pub open spec fn rd_2_at(&self, l: Launch, tid: nat, j: int) -> bool {
        (l.run.grid().stable(self.row.id(), ((tid as int) + ((l.bdim as int) * (l.bidx as int)))) as int) <= j && j < (l.run.grid().stable(self.row.id(), (((tid as int) + ((l.bdim as int) * (l.bidx as int))) + 1int)) as int) && (((tid as int) + ((l.bdim as int) * (l.bidx as int))) < (self.n as int))
    }
    #[doc = " Store to a cell of `y` at line 20 of the kernel"]
    pub open spec fn wr_3(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_3_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.y.id() && i == ((tid as int) + ((l.bdim as int) * (l.bidx as int)))
    }
    pub open spec fn wr_3_at(&self, l: Launch, tid: nat) -> bool {
        (((tid as int) + ((l.bdim as int) * (l.bidx as int))) < (self.n as int))
    }
    pub proof fn race_3_3(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_3_at(l, t1), self.wr_3_at(l, t2), ((t1 as int) + ((l.bdim as int) * (l.bidx as int))) == ((t2 as int) + ((l.bdim as int) * (l.bidx as int))), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        assert (((t1 as int) + ((l.bdim as int) * (l.bidx as int))) == (l.bidx as int) * (l.bdim as int) + (t1 as int)) by (nonlinear_arith);
        assert (((t2 as int) + ((l.bdim as int) * (l.bidx as int))) == (l.bidx as int) * (l.bdim as int) + (t2 as int)) by (nonlinear_arith);
        Self::radix__((l.bidx as int), (t1 as int), (l.bidx as int), (t2 as int), (l.bdim as int));
        #[verifier::custom_err("data race: the store at line 20 and the store at line 20 can touch the same cell of `y` from two threads in the same phase")]
        assert (false) by (nonlinear_arith)
            requires l.bidx < l.gdim, 0 < l.bdim, l.bdim <= 1024, self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, (((t1 as int) + ((l.bdim as int) * (l.bidx as int))) < (self.n as int)), (((t2 as int) + ((l.bdim as int) * (l.bidx as int))) < (self.n as int)), ((t1 as int) + ((l.bdim as int) * (l.bidx as int))) == ((t2 as int) + ((l.bdim as int) * (l.bidx as int))), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int), (l.bidx as int) == (l.bidx as int), (t1 as int) == (t2 as int);
    }
    pub proof fn grid_3_3(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_3_at(l1, t1), self.wr_3_at(l2, t2), ((t1 as int) + ((l1.bdim as int) * (l1.bidx as int))) == ((t2 as int) + ((l2.bdim as int) * (l2.bidx as int))),
        ensures false, {
        assert (((t1 as int) + ((l1.bdim as int) * (l1.bidx as int))) == (l1.bidx as int) * (l1.bdim as int) + (t1 as int)) by (nonlinear_arith);
        assert (((t2 as int) + ((l2.bdim as int) * (l2.bidx as int))) == (l2.bidx as int) * (l2.bdim as int) + (t2 as int)) by (nonlinear_arith);
        Self::radix__((l1.bidx as int), (t1 as int), (l2.bidx as int), (t2 as int), (l1.bdim as int));
        #[verifier::custom_err("data race between blocks: the store at line 20 and the store at line 20 can touch the same cell of `y` from two blocks, and no barrier orders two blocks")]
        assert (false) by (nonlinear_arith)
            requires l1.bidx < l1.gdim, l2.bidx < l2.gdim, l1.gdim == l2.gdim, l1.bdim == l2.bdim, 0 < l1.bdim, l1.bdim <= 1024, l1.bidx != l2.bidx, self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, (((t1 as int) + ((l1.bdim as int) * (l1.bidx as int))) < (self.n as int)), (((t2 as int) + ((l2.bdim as int) * (l2.bidx as int))) < (self.n as int)), ((t1 as int) + ((l1.bdim as int) * (l1.bidx as int))) == ((t2 as int) + ((l2.bdim as int) * (l2.bidx as int))), (l1.bidx as int) == (l2.bidx as int), (t1 as int) == (t2 as int);
    }
    #[doc = " Quotient and remainder are unique."]
    pub proof fn radix__(q1: int, r1: int, q2: int, r2: int, m: int)
        requires 0 <= r1 < m, 0 <= r2 < m, q1 * m + r1 == q2 * m + r2,
        ensures q1 == q2, r1 == r2, {
        if q1 < q2 {
            assert (q1 * m + m <= q2 * m) by (nonlinear_arith)
                requires q1 < q2, 0 < m;
        }
        if q2 < q1 {
            assert (q2 * m + m <= q1 * m) by (nonlinear_arith)
                requires q2 < q1, 0 < m;
        }
    }
    #[doc = " A digit followed by a digit string is a digit string."]
    pub proof fn digit__(a: int, x: int, n: int, r: int)
        requires 0 <= a < x, 0 <= r < n,
        ensures 0 <= a * n + r < x * n, {
        assert (a * n + n <= x * n) by (nonlinear_arith)
            requires a < x, 0 < n;
        assert (0 <= a * n) by (nonlinear_arith)
            requires 0 <= a, 0 <= n;
    }
    #[doc = " No thread stores to `row`: the kernel has no store to it."]
    pub proof fn quiet__row(&self)
        ensures forall | l: Launch, cp: nat, bp: nat, wp: nat, t: nat, i: int | #![trigger self.wr(l, cp, bp, wp, t, self.row.id(), i)]
    !self.pre(l) || !self.wr(l, cp, bp, wp, t, self.row.id(), i), {}
    #[doc = " `row_sums<<<grid_dim, block_dim>>>(..)`: launch the kernel on a grid of `grid_dim` blocks of `block_dim` threads. Its postcondition says that a buffer argument the kernel has no store to holds what it held. It says nothing about the buffers the kernel stores to: the kernel has a store to `y` of a value the inference does not know (computed in a loop, loaded after the thread's own store, or by an operation it does not follow)."]
    #[allow(unused_variables)]
    pub fn launch(dev: &mut Device, grid_dim: u32, block_dim: u32, n: u32, nnz: u32, row: &'a Buf, val: &'a Buf, y: &'a Buf)
        requires #![verifier::custom_err("launch of `row_sums`: the grid needs at least one block")]
    0 < grid_dim, #![verifier::custom_err("launch of `row_sums`: a block has between 1 and 1024 threads")]
    0 < block_dim <= 1024, #![verifier::custom_err("launch of `row_sums`: the buffer `row` does not belong to this device")]
    old(dev).allocated().contains(row.id()), #![verifier::custom_err("launch of `row_sums`: the buffer `val` does not belong to this device")]
    old(dev).allocated().contains(val.id()), #![verifier::custom_err("launch of `row_sums`: the buffer `y` does not belong to this device")]
    old(dev).allocated().contains(y.id()), #![verifier::custom_err("launch of `row_sums`: `row` must be a global buffer (`Device::alloc`), not a shared array")]
    !row.shared(), #![verifier::custom_err("launch of `row_sums`: `val` must be a global buffer (`Device::alloc`), not a shared array")]
    !val.shared(), #![verifier::custom_err("launch of `row_sums`: `y` must be a global buffer (`Device::alloc`), not a shared array")]
    !y.shared(), #![verifier::custom_err("launch of `row_sums`: `row` and `val` must be distinct buffers")]
    row.id() != val.id(), #![verifier::custom_err("launch of `row_sums`: `row` and `y` must be distinct buffers")]
    row.id() != y.id(), #![verifier::custom_err("launch of `row_sums`: `val` and `y` must be distinct buffers")]
    val.id() != y.id(), #![verifier::custom_err("launch of `row_sums`: the kernel requires `n < row.len()`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_0(l__, n, nnz, row, val, y)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_0(l__, n, nnz, row, val, y), #![verifier::custom_err("launch of `row_sums`: the kernel requires `n <= y.len()`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_1(l__, n, nnz, row, val, y)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_1(l__, n, nnz, row, val, y), #![verifier::custom_err("launch of `row_sums`: the kernel requires `nnz <= val.len()`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_2(l__, n, nnz, row, val, y)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_2(l__, n, nnz, row, val, y), #![verifier::custom_err("launch of `row_sums`: the kernel requires `block_idx() * block_dim() + block_dim() <= u32::MAX`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_3(l__, n, nnz, row, val, y)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1)
    || Self::contract_3(l__, n, nnz, row, val, y), #![verifier::custom_err("launch of `row_sums`: the kernel requires `forall | i: int | 0 <= i <= n ==> row[i] <= nnz`, and this launch does not establish it for every block")]
    forall | l__: Launch | #![trigger Self::contract_4(l__, n, nnz, row, val, y)]
    !(l__.gdim == grid_dim && l__.bidx < grid_dim && l__.bdim == block_dim && l__.cdim == 1 && starts_from(l__, *old(dev)))
    || Self::contract_4(l__, n, nnz, row, val, y),
        ensures final(dev).allocated() == old(dev).allocated(), forall | i__: int | #![trigger final(dev).mem(row.id(), i__)]
    final(dev).mem(row.id(), i__) == old(dev).mem(row.id(), i__), forall | i__: int | #![trigger final(dev).mem(val.id(), i__)]
    final(dev).mem(val.id(), i__) == old(dev).mem(val.id(), i__), {
        let ghost mem0__ = *dev;
        let k__ = row_sums {
            n, nnz, row, val, y,
        };
        let ghost before__ = *dev;
        let run__ = launch_grid_v(dev, &k__, grid_dim, block_dim);
        proof {
            {
                assert forall | i__: int | #[trigger]
                dev.mem(row.id(), i__) == mem0__.mem(row.id(), i__) by {
                    assert forall | b__: nat | b__ < grid_dim implies never_writes(k__, #[trigger]
                        block_of(run__@, grid_dim as nat, b__, block_dim as nat), row.id(), i__) by {}
                }
            }
            {
                assert forall | i__: int | #[trigger]
                dev.mem(val.id(), i__) == mem0__.mem(val.id(), i__) by {
                    assert forall | b__: nat | b__ < grid_dim implies never_writes(k__, #[trigger]
                        block_of(run__@, grid_dim as nat, b__, block_dim as nat), val.id(), i__) by {}
                }
            }
        }
    }
}
impl < 'a > Protocol for row_sums < 'a > {
    open spec fn pre(&self, l: Launch) -> bool {
        Self::contract(l, self.n, self.nnz, self.row, self.val, self.y) && self.row.id() != self.val.id() && self.row.id() != self.y.id() && self.val.id() != self.y.id() && !self.row.shared() && !self.val.shared() && !self.y.shared()
    }
    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.wr_3(l, cp, bp, wp, tid, buf, i)
    }
    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.rd_0(l, cp, bp, wp, tid, buf, i) || self.rd_1(l, cp, bp, wp, tid, buf, i) || self.rd_2(l, cp, bp, wp, tid, buf, i)
    }
    #[doc = r" The number of block barriers every thread executes."]
    open spec fn last_phase(&self, l: Launch) -> Option < nat > {
        Some((0int) as nat)
    }
    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_3(l, cp1, bp1, wp1, t1, buf, i) && self.wr_3(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_3_3(l, t1, t2);
        }
    }
}
impl < 'a > GridProtocol for row_sums < 'a > {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_3(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_3(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_3_3(l1, t1, l2, t2);
        }
    }
}
impl < 'a > Kernel for row_sums < 'a > {
    #[verifier::loop_isolation(false)]
    #[allow(unused_variables, unused_mut, unused_parens, unused_braces, unused_assignments, non_snake_case)]
    fn body(&self, th__: &mut Thread < Self >) {
        let n = self.n;
        let nnz = self.nnz;
        let row = self.row;
        let val = self.val;
        let y = self.y;
        {
            let i = th__.block_idx() * th__.block_dim() + th__.thread_idx();
            if i < n {
                let mut acc: u32 = 0;
                {
                    let j__lo = ({
                            let idx__0 = i;
                            proof {
                                assert ((th__@.launch.bdim as int) * (th__@.launch.bidx as int) == (th__@.launch.bidx as int) * (th__@.launch.bdim as int)) by (nonlinear_arith);
                            }
                            let ld__0 = row.read(idx__0, th__);
                            proof {
                                self.quiet__row();
                                #[verifier::custom_err("the kernel inference uses the value loaded from `row` as one that every thread of the launch gets; that needs that no thread stores to `row`, which could not be shown")]
                                assert (th__@.grid_quiescent(self.row.id(), idx__0 as int));
                            }
                            ld__0
                        });
                    let j__hi = {
                        let h__ = ({
                                let idx__1 = i + 1;
                                proof {
                                    assert ((th__@.launch.bdim as int) * (th__@.launch.bidx as int) == (th__@.launch.bidx as int) * (th__@.launch.bdim as int)) by (nonlinear_arith);
                                }
                                let ld__1 = row.read(idx__1, th__);
                                proof {
                                    self.quiet__row();
                                    #[verifier::custom_err("the kernel inference uses the value loaded from `row` as one that every thread of the launch gets; that needs that no thread stores to `row`, which could not be shown")]
                                    assert (th__@.grid_quiescent(self.row.id(), idx__1 as int));
                                }
                                ld__1
                            });
                        if h__ < j__lo {
                            j__lo
                        } else {
                            h__
                        }
                    };
                    let mut j = j__lo;
                    while j < j__hi
                        invariant j__lo <= j && j <= j__hi, th__@ == (State {
                            bphase: (0int) as nat, bpc: (0int) as nat, wphase: (0int) as nat, wpc: (0int) as nat, ..old(th__)@
                        }),
                        decreases j__hi - j, {
                        {
                            acc = acc.wrapping_add(({
                                        let idx__2 = j;
                                        proof {
                                            assert ((th__@.launch.bdim as int) * (th__@.launch.bidx as int) == (th__@.launch.bidx as int) * (th__@.launch.bdim as int)) by (nonlinear_arith);
                                            assert (self.rd_2_at(th__@.launch, th__@.tid, j as int));
                                        }
                                        val.read(idx__2, th__)
                                    }));
                        }
                        j = j + 1;
                    }
                }
                {
                    let val__3 = acc;
                    let idx__3 = i;
                    proof {
                        assert ((th__@.launch.bdim as int) * (th__@.launch.bidx as int) == (th__@.launch.bidx as int) * (th__@.launch.bdim as int)) by (nonlinear_arith);
                    }
                    y.write(idx__3, val__3, th__);
                };
            }
        }
    }
}
pub fn host() {
    let mut dev = Device::new();
    let row = dev.alloc(4);
    let val = dev.alloc(5);
    let y = dev.alloc(3);
    dev.upload(&row, 0, 0);
    dev.upload(&row, 1, 2);
    dev.upload(&row, 2, 2);
    dev.upload(&row, 3, 5);
    row_sums::launch(&mut dev, 1, 4, 3, 5, &row, &val, &y);
}

} // verus!
