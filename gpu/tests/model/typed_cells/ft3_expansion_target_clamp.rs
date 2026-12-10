// FT3  a target for the kernel syntax, written by hand (gpu/rfcs/0011, stage 2): a comparison
// of floats as a condition that the inference knows.
//
//   kernel fn clamp(lo: f32, hi: f32, x: &Buf<f32>, out: &Buf<f32>)
//       requires
//           grid_dim() == 1,
//           block_dim() <= x.len(),
//           block_dim() <= out.len(),
//   {
//       let mut v = x[thread_idx()];
//       if v < lo {
//           v = lo;
//       }
//       if v > hi {
//           v = hi;
//       }
//       out[thread_idx()] = v;
//   }
//
// The device's comparison has a name in the model, `flt(a, b)` (`setp.lt.f32`), as its
// operations have. The value that the kernel stores is chosen by two comparisons, and the
// host learns it in those terms (the last lines of this file):
//
//   out[t] == if flt(hi, c) { hi } else { c }    where c == if flt(x[t], lo) { lo } else { x[t] }
//
// It does not learn which way a comparison went: the model does not say whether 1.5 < 2.0.
//
// This file is what the generator prints today for the same kernel over `u32` cells, with
// these places changed by hand (a comment "float" marks them in the code, except in `launch`
// and in the host):
//   the parameters   `lo` and `hi` are `f32` fields of the kernel;
//   val_1            the value of the store is the bits of the float that the two comparisons
//                    choose; `v > hi` is the device's `hi < v`;
//   out_holds, launch  the postcondition is about the cell as a float (one call of the model's
//                    `lemma_f32_of_its_bits`);
//   the body         `v < lo` is the model's `f_lt(v, lo)`, and `v > hi` is `f_lt(hi, v)` with
//                    `v` evaluated first, as written; the load and the store go through
//                    `uint_as_float` and `float_as_uint`;
//   the host         uploads and downloads floats through the same two conversions.
// The declarations of the accesses, the race proofs and the proof of the promise of the phase
// are the text of the `u32` kernel.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

#[allow(non_camel_case_types)]
pub struct clamp < 'a > {
    pub lo: f32, pub hi: f32, pub x: &'a Buf, pub out: &'a Buf,  // float: the parameters
}
impl < 'a > clamp < 'a > {
    #[doc = r" The launch contract: what the kernel assumes of its arguments and of the launch."]
    pub open spec fn contract(launch: Launch, lo: f32, hi: f32, x: &Buf, out: &Buf) -> bool {
        true && Self::contract_0(launch, lo, hi, x, out) && Self::contract_1(launch, lo, hi, x, out) && Self::contract_2(launch, lo, hi, x, out)
    }
    #[doc = " The clause `grid_dim() == 1` of the launch contract."]
    pub open spec fn contract_0(launch: Launch, lo: f32, hi: f32, x: &Buf, out: &Buf) -> bool {
        (launch.gdim) == 1
    }
    #[doc = " The clause `block_dim() <= x.len()` of the launch contract."]
    pub open spec fn contract_1(launch: Launch, lo: f32, hi: f32, x: &Buf, out: &Buf) -> bool {
        (launch.bdim) <= x.len()
    }
    #[doc = " The clause `block_dim() <= out.len()` of the launch contract."]
    pub open spec fn contract_2(launch: Launch, lo: f32, hi: f32, x: &Buf, out: &Buf) -> bool {
        (launch.bdim) <= out.len()
    }
    #[doc = " Load from a cell of `x` at line 12 of the kernel"]
    pub open spec fn rd_0(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_0_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.x.id() && i == (tid as int)
    }
    pub open spec fn rd_0_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Store to a cell of `out` at line 19 of the kernel"]
    pub open spec fn wr_1(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_1_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.out.id() && i == (tid as int)
    }
    pub open spec fn wr_1_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    pub proof fn race_1_1(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_1_at(l, t1), self.wr_1_at(l, t2), (t1 as int) == (t2 as int), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 19 and the store at line 19 can touch the same cell of `out` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_1_1(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_1_at(l1, t1), self.wr_1_at(l2, t2), (t1 as int) == (t2 as int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 19 and the store at line 19 can touch the same cell of `out` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    #[doc = " No thread stores to `x`: the kernel has no store to it."]
    pub proof fn quiet__x(&self)
        ensures forall | l: Launch, cp: nat, bp: nat, wp: nat, t: nat, i: int | #![trigger self.wr(l, cp, bp, wp, t, self.x.id(), i)]
    !self.pre(l) || !self.wr(l, cp, bp, wp, t, self.x.id(), i), {}
    #[doc = " What the store to `out` at line 19 of the kernel stores, as a function of the storing thread."]
    pub open spec fn val_1(&self, l: Launch, tid: nat) -> u32 {
        // float: the bits of the float; `flt` is the device's comparison, a condition like any other
        f32_to_bits((if flt(self.hi, (if flt(f32_of_bits(l.run.grid().stable(self.x.id(), (tid as int))), self.lo) { self.lo } else { f32_of_bits(l.run.grid().stable(self.x.id(), (tid as int))) })) { self.hi } else { (if flt(f32_of_bits(l.run.grid().stable(self.x.id(), (tid as int))), self.lo) { self.lo } else { f32_of_bits(l.run.grid().stable(self.x.id(), (tid as int))) }) }))
    }
    #[doc = r" The thread of that store is the only thread of its block that may store to"]
    #[doc = r" the cell in block phase `bp`: the kernel's race proof."]
    pub proof fn alone_1(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_1(l, 0, bp, 0, tid, self.out.id(), i),
        ensures sole_writer(*self, l, 0, bp, tid, self.out.id(), i), {
        assert (self.wr(l, 0, bp, 0, tid, self.out.id(), i));
        assert forall | t2: nat, q2: nat | t2 < l.bdim && t2 != tid implies! #[trigger]
        self.wr(l, 0, bp, q2, t2, self.out.id(), i) by {
            if self.wr(l, 0, bp, q2, t2, self.out.id(), i) {
                self.race_free(l, tid, 0, bp, 0, t2, 0, bp, q2, self.out.id(), i);
            }
        }
    }
    #[doc = r" What the stores of thread `tid` in block phase `bp` promise for cell (buf, i):"]
    #[doc = r" if one of them is to that cell, the cell holds the value of that store."]
    pub open spec fn mine(&self, l: Launch, tid: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        (self.wr_1(l, 0, bp, 0, tid, buf, i) ==> v == self.val_1(l, tid))
    }
    #[doc = " A name for the cell of `out` that thread `t__` of block `b__` stores to (line 19 of the kernel): `assert` it to ask the postcondition of `launch` about that cell."]
    pub open spec fn out_cell(b__: nat, t__: nat) -> bool {
        true
    }
    #[doc = r" The cell on the device after the launch, for thread `t__` of block `l__`: the"]
    #[doc = r" store of the thread, the stores of earlier phases that its value was loaded"]
    #[doc = r" from, and Condition 1 between blocks. `mem0__` is the device before."]
    pub proof fn out_holds(&self, l__: Launch, mem0__: Device, after__: Device, t__: nat)
        requires l__.wf(), self.pre(l__), t__ < l__.bdim, block_ran(*self, l__, mem0__, after__), mem0__.allocated().contains(self.x.id()), mem0__.allocated().contains(self.out.id()), after__.allocated().contains(self.x.id()), after__.allocated().contains(self.out.id()), true,
        ensures f32_of_bits(after__.mem(self.out.id(), (t__ as int))) == (if flt(self.hi, (if flt(f32_of_bits(mem0__.mem(self.x.id(), (t__ as int))), self.lo) { self.lo } else { f32_of_bits(mem0__.mem(self.x.id(), (t__ as int))) })) { self.hi } else { (if flt(f32_of_bits(mem0__.mem(self.x.id(), (t__ as int))), self.lo) { self.lo } else { f32_of_bits(mem0__.mem(self.x.id(), (t__ as int))) }) }), {
        // float: the cell holds the bits of the float, and a float is its bits
        lemma_f32_of_its_bits((if flt(self.hi, (if flt(f32_of_bits(mem0__.mem(self.x.id(), (t__ as int))), self.lo) { self.lo } else { f32_of_bits(mem0__.mem(self.x.id(), (t__ as int))) })) { self.hi } else { (if flt(f32_of_bits(mem0__.mem(self.x.id(), (t__ as int))), self.lo) { self.lo } else { f32_of_bits(mem0__.mem(self.x.id(), (t__ as int))) }) }));
        assert (self.wr_1(l__, 0, 0, 0, ((t__ as int)) as nat, self.out.id(), (t__ as int)));
        assert (self.wr(l__, 0, 0, 0, ((t__ as int)) as nat, self.out.id(), (t__ as int)));
        self.alone_1(l__, ((t__ as int)) as nat, 0, (t__ as int));
        assert (step(*self, l__, 0, 0, self.out.id(), (t__ as int)));
        lemma_owner_alone(*self, l__, 0, 0, 0, t__, self.out.id(), (t__ as int));
    }
    #[doc = " `clamp<<<grid_dim, block_dim>>>(..)`: launch the kernel on a grid of `grid_dim` blocks of `block_dim` threads. Its postcondition says, for every store of the kernel to a buffer argument, what the device holds in the cell that thread `t__` of block `b__` stores to, in terms of the device before the launch (`assert(K::BUF_cell(b, t))` asks it about one cell), and that every other cell of the buffer arguments holds what it held."]
    #[allow(unused_variables)]
    pub fn launch(dev: &mut Device, grid_dim: u32, block_dim: u32, lo: f32, hi: f32, x: &'a Buf, out: &'a Buf)
        requires #![verifier::custom_err("launch of `clamp`: the grid needs at least one block")]
    0 < grid_dim, #![verifier::custom_err("launch of `clamp`: a block has between 1 and 1024 threads")]
    0 < block_dim <= 1024, #![verifier::custom_err("launch of `clamp`: the buffer `x` does not belong to this device")]
    old(dev).allocated().contains(x.id()), #![verifier::custom_err("launch of `clamp`: the buffer `out` does not belong to this device")]
    old(dev).allocated().contains(out.id()), #![verifier::custom_err("launch of `clamp`: `x` must be a global buffer (`Device::alloc`), not a shared array")]
    !x.shared(), #![verifier::custom_err("launch of `clamp`: `out` must be a global buffer (`Device::alloc`), not a shared array")]
    !out.shared(), #![verifier::custom_err("launch of `clamp`: `x` and `out` must be distinct buffers")]
    x.id() != out.id(), #![verifier::custom_err("launch of `clamp`: the kernel requires `grid_dim() == 1`, and this launch does not establish it for every block")]
    forall | l: Launch | #![trigger Self::contract_0(l, lo, hi, x, out)]
    !(l.gdim == grid_dim && l.bidx < grid_dim && l.bdim == block_dim && l.cdim == 1)
    || Self::contract_0(l, lo, hi, x, out), #![verifier::custom_err("launch of `clamp`: the kernel requires `block_dim() <= x.len()`, and this launch does not establish it for every block")]
    forall | l: Launch | #![trigger Self::contract_1(l, lo, hi, x, out)]
    !(l.gdim == grid_dim && l.bidx < grid_dim && l.bdim == block_dim && l.cdim == 1)
    || Self::contract_1(l, lo, hi, x, out), #![verifier::custom_err("launch of `clamp`: the kernel requires `block_dim() <= out.len()`, and this launch does not establish it for every block")]
    forall | l: Launch | #![trigger Self::contract_2(l, lo, hi, x, out)]
    !(l.gdim == grid_dim && l.bidx < grid_dim && l.bdim == block_dim && l.cdim == 1)
    || Self::contract_2(l, lo, hi, x, out),
        ensures final(dev).allocated() == old(dev).allocated(), forall | b__: nat, t__: nat | #![trigger Self::out_cell(b__, t__)]
    Self::out_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) ==> f32_of_bits(final(dev).mem(out.id(), (t__ as int))) == (if flt(hi, (if flt(f32_of_bits((*old(dev)).mem(x.id(), (t__ as int))), lo) { lo } else { f32_of_bits((*old(dev)).mem(x.id(), (t__ as int))) })) { hi } else { (if flt(f32_of_bits((*old(dev)).mem(x.id(), (t__ as int))), lo) { lo } else { f32_of_bits((*old(dev)).mem(x.id(), (t__ as int))) }) }), forall | i__: int | #![trigger final(dev).mem(out.id(), i__)]
    (forall | b__: nat, t__: nat | #![trigger Self::out_cell(b__, t__)]
        Self::out_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) ==> (t__ as int) != i__) ==> final(dev).mem(out.id(), i__) == old(dev).mem(out.id(), i__), forall | i__: int | #![trigger final(dev).mem(x.id(), i__)]
    final(dev).mem(x.id(), i__) == old(dev).mem(x.id(), i__), {
        let ghost mem0__ = *dev;
        let k = clamp {
            lo, hi, x, out,
        };
        let ghost before__ = *dev;
        let run__ = launch_grid_v(dev, &k, grid_dim, block_dim);
        proof {
            {
                assert forall | b__: nat, t__: nat | #[trigger]
                Self::out_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) implies f32_of_bits(dev.mem(out.id(), (t__ as int))) == (if flt(hi, (if flt(f32_of_bits(mem0__.mem(x.id(), (t__ as int))), lo) { lo } else { f32_of_bits(mem0__.mem(x.id(), (t__ as int))) })) { hi } else { (if flt(f32_of_bits(mem0__.mem(x.id(), (t__ as int))), lo) { lo } else { f32_of_bits(mem0__.mem(x.id(), (t__ as int))) }) }) by {
                    k.out_holds(block_of(run__@, grid_dim as nat, b__, block_dim as nat), before__, *dev, t__);
                }
            }
            {
                assert forall | i__: int | (forall | b__: nat, t__: nat | #![trigger Self::out_cell(b__, t__)]
                    Self::out_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) ==> (t__ as int) != i__) implies #[trigger]
                dev.mem(out.id(), i__) == mem0__.mem(out.id(), i__) by {
                    assert forall | b__: nat | b__ < grid_dim implies never_writes(k, #[trigger]
                        block_of(run__@, grid_dim as nat, b__, block_dim as nat), out.id(), i__) by {
                        assert forall | c__: nat, p__: nat, q__: nat, t__: nat | t__ < block_dim implies! #[trigger]
                        k.wr(block_of(run__@, grid_dim as nat, b__, block_dim as nat), c__, p__, q__, t__, out.id(), i__) by {
                            assert (Self::out_cell(b__, t__));
                        }
                    }
                }
            }
            {
                assert forall | i__: int | #[trigger]
                dev.mem(x.id(), i__) == mem0__.mem(x.id(), i__) by {
                    assert forall | b__: nat | b__ < grid_dim implies never_writes(k, #[trigger]
                        block_of(run__@, grid_dim as nat, b__, block_dim as nat), x.id(), i__) by {}
                }
            }
        }
    }
}
impl < 'a > Protocol for clamp < 'a > {
    open spec fn pre(&self, l: Launch) -> bool {
        Self::contract(l, self.lo, self.hi, self.x, self.out) && self.x.id() != self.out.id() && !self.x.shared() && !self.out.shared()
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
        if self.wr_1(l, cp1, bp1, wp1, t1, buf, i) && self.wr_1(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_1_1(l, t1, t2);
        }
    }
}
impl < 'a > GridProtocol for clamp < 'a > {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_1(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_1(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_1_1(l1, t1, l2, t2);
        }
    }
}
impl < 'a > Kernel for clamp < 'a > {
    #[verifier::loop_isolation(false)]
    #[allow(unused_variables, unused_mut, unused_parens, unused_braces, unused_assignments, non_snake_case)]
    fn body(&self, th__: &mut Thread < Self >) {
        let lo = self.lo;
        let hi = self.hi;
        let x = self.x;
        let out = self.out;
        {
            // float: a load from a float buffer
            let mut v = uint_as_float({
                    let idx__0 = th__.thread_idx();
                    let ld__0 = x.read(idx__0, th__);
                    proof {
                        self.quiet__x();
                        #[verifier::custom_err("the kernel inference uses the value loaded from `x` as one that every thread of the launch gets; that needs that no thread stores to `x`, which could not be shown")]
                        assert (th__@.grid_quiescent(self.x.id(), idx__0 as int));
                    }
                    ld__0
                });
            // float: `v < lo`
            if f_lt(v, lo) {
                v = lo;
            }
            // float: `v > hi` is `hi < v`, with `v` evaluated first as written
            if ({
                let gt_left__0 = v;
                let gt_right__0 = hi;
                f_lt(gt_right__0, gt_left__0)
            }) {
                v = hi;
            }
            {
                let val__1 = float_as_uint(v);  // float: a store to a float buffer
                let idx__1 = th__.thread_idx();
                out.write(idx__1, val__1, th__);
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
    let x = dev.alloc(2);
    let out = dev.alloc(2);
    dev.upload(&x, 1, float_as_uint(1.5));
    clamp::launch(&mut dev, 1, 2, 2.0, 8.0, &x, &out);
    assert(clamp::out_cell(0, 1));  // block 0, thread 1
    let r = uint_as_float(dev.download(&out, 1));
    // what the device's two comparisons chose: the model does not say whether 1.5 < 2.0
    let ghost c = if flt(1.5f32, 2.0f32) { 2.0f32 } else { 1.5f32 };
    assert(r == if flt(8.0f32, c) { 8.0f32 } else { c });
}

} // verus!
