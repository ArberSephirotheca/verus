// FT2  a target for the kernel syntax, written by hand (gpu/rfcs/0011): a float kept in a
// local across barriers, through a shared array of floats. It is the shape of the running row
// maximum of an attention kernel: every tile is scaled, staged in shared memory, and folded
// into a maximum that a thread keeps in a register.
//
//   pub open spec fn neg_inf() -> f32 {
//       f32_of_bits(0xff80_0000)
//   }
//
//   pub open spec fn running_max(x: spec_fn(int) -> f32, c: nat, t: nat) -> f32
//       decreases t,
//   {
//       if t == 0 {
//           neg_inf()
//       } else {
//           fmax(running_max(x, c, (t - 1) as nat), x((t - 1) * 64 + c))
//       }
//   }
//
//   kernel fn tile_max(n: u32, scale: f32, x: &Buf<f32>, out: &Buf<f32>)
//       requires
//           grid_dim() == 1,
//           block_dim() == 64,
//           n <= 1000,
//           n * 64 <= x.len(),
//           64 <= out.len(),
//   {
//       let s = shared_buf::<f32>(64);
//       let mut m: f32 = uint_as_float(0xff80_0000);
//       for t in 0..n
//           invariant
//               m == running_max(|i: int| fmul(old(x)[i], scale), (thread_idx() + 1) % 64, t as nat),
//       {
//           s[thread_idx()] = x[t * 64 + thread_idx()] * scale;
//           sync_threads();
//           m = m.max(s[(thread_idx() + 1) % 64]);
//           sync_threads();
//       }
//       out[thread_idx()] = m;
//   }
//
// The host learns the maximum as the device took it, tile after tile, from minus infinity
// (the last lines of this file).
//
// This file is what the generator prints today for `gpu/tests/kernels/values/tiles.rs` (the
// same kernel over `u32` cells, with a wrapping sum in place of the maximum), with these
// places changed by hand (a comment "float" marks them in the code, except in `launch` and
// in the host):
//   the parameter    `scale` is an `f32` field of the kernel;
//   val_1            the value of the store to `s` is the bits of the product, and the cell of
//                    `x` is read through `f32_of_bits`;
//   val_3, the invariant   what the invariant says the local holds, with `old(x)[i]` a float;
//                    the store to `out` is of its bits;
//   out_holds, launch  the postcondition is about the cell as a float (one call of the model's
//                    `lemma_f32_of_its_bits`);
//   the body         the local is an `f32`, minus infinity by its bits; `*` and `.max(..)` are
//                    the model's `f_mul` and `f_max`; loads and stores of float cells go
//                    through `uint_as_float` and `float_as_uint`;
//   the host         uploads and downloads floats through the same two conversions.
// The load from `s` needs no float lemma: `uint_as_float` says that the bits of its result are
// the bits that were loaded, and two floats with the same bits are the same float for Verus.
// The step from one block phase to the next, the declarations and the race proofs are the
// text of the `u32` kernel.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

/// Minus infinity: a float that is known by its bits.
pub open spec fn neg_inf() -> f32 {
    f32_of_bits(0xff80_0000)
}
#[doc = " The sum of cell `c` of the first `t` tile_max of 64 cells."]
pub open spec fn running_max(x: spec_fn(int) -> f32, c: nat, t: nat) -> f32
    decreases t, {
    if t == 0 {
        neg_inf()
    } else {
        fmax(running_max(x, c, (t - 1) as nat), x((t - 1) * 64 + c))
    }
}
#[allow(non_camel_case_types)]
pub struct tile_max < 'a > {
    pub n: u32, pub scale: f32, pub x: &'a Buf, pub out: &'a Buf, pub s: &'a Buf,  // float: the parameter
}
impl < 'a > tile_max < 'a > {
    #[doc = r" The launch contract: what the kernel assumes of its arguments and of the launch."]
    pub open spec fn contract(launch: Launch, n: u32, scale: f32, x: &Buf, out: &Buf) -> bool {
        true && Self::contract_0(launch, n, scale, x, out) && Self::contract_1(launch, n, scale, x, out) && Self::contract_2(launch, n, scale, x, out) && Self::contract_3(launch, n, scale, x, out) && Self::contract_4(launch, n, scale, x, out)
    }
    #[doc = " The clause `grid_dim() == 1` of the launch contract."]
    pub open spec fn contract_0(launch: Launch, n: u32, scale: f32, x: &Buf, out: &Buf) -> bool {
        (launch.gdim) == 1
    }
    #[doc = " The clause `block_dim() == 64` of the launch contract."]
    pub open spec fn contract_1(launch: Launch, n: u32, scale: f32, x: &Buf, out: &Buf) -> bool {
        (launch.bdim) == 64
    }
    #[doc = " The clause `n <= 1000` of the launch contract."]
    pub open spec fn contract_2(launch: Launch, n: u32, scale: f32, x: &Buf, out: &Buf) -> bool {
        n <= 1000
    }
    #[doc = " The clause `n * 64 <= x.len()` of the launch contract."]
    pub open spec fn contract_3(launch: Launch, n: u32, scale: f32, x: &Buf, out: &Buf) -> bool {
        n * 64 <= x.len()
    }
    #[doc = " The clause `64 <= out.len()` of the launch contract."]
    pub open spec fn contract_4(launch: Launch, n: u32, scale: f32, x: &Buf, out: &Buf) -> bool {
        64 <= out.len()
    }
    #[doc = " Load from a cell of `x` at line 51 of the kernel"]
    pub open spec fn rd_0(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        exists | t: int | #![trigger self.rd_0_at(l, tid, t)]
        self.rd_0_at(l, tid, t) && cp == 0 && bp == (2int * (t as int)) && wp == 0int && buf == self.x.id() && i == ((tid as int) + (64int * (t as int)))
    }
    pub open spec fn rd_0_at(&self, l: Launch, tid: nat, t: int) -> bool {
        0int <= t && t < (self.n as int)
    }
    #[doc = " Store to a cell of `s` at line 51 of the kernel"]
    pub open spec fn wr_1(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        exists | t: int | #![trigger self.wr_1_at(l, tid, t)]
        self.wr_1_at(l, tid, t) && cp == 0 && bp == (2int * (t as int)) && wp == 0int && buf == self.s.id() && i == (tid as int)
    }
    pub open spec fn wr_1_at(&self, l: Launch, tid: nat, t: int) -> bool {
        0int <= t && t < (self.n as int)
    }
    #[doc = " Load from a cell of `s` at line 53 of the kernel"]
    pub open spec fn rd_2(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        exists | t: int | #![trigger self.rd_2_at(l, tid, t)]
        self.rd_2_at(l, tid, t) && cp == 0 && bp == ((2int * (t as int)) + 1int) && wp == 0int && buf == self.s.id() && i == (((tid as int) + 1int) % 64int)
    }
    pub open spec fn rd_2_at(&self, l: Launch, tid: nat, t: int) -> bool {
        0int <= t && t < (self.n as int)
    }
    #[doc = " Store to a cell of `out` at line 56 of the kernel"]
    pub open spec fn wr_3(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_3_at(l, tid) && cp == 0 && bp == (2int * (self.n as int)) && wp == 0int && buf == self.out.id() && i == (tid as int)
    }
    pub open spec fn wr_3_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    pub proof fn race_1_1(&self, l: Launch, t1: nat, t2: nat, p_t: int, q_t: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_1_at(l, t1, p_t), self.wr_1_at(l, t2, q_t), (t1 as int) == (t2 as int), (2int * (p_t as int)) == (2int * (q_t as int)), (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 51 and the store at line 51 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn race_1_2(&self, l: Launch, t1: nat, t2: nat, p_t: int, q_t: int)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_1_at(l, t1, p_t), self.rd_2_at(l, t2, q_t), (t1 as int) == (((t2 as int) + 1int) % 64int), (2int * (p_t as int)) == ((2int * (q_t as int)) + 1int), (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 51 and the load at line 53 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn race_3_3(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_3_at(l, t1), self.wr_3_at(l, t2), (t1 as int) == (t2 as int), (2int * (self.n as int)) == (2int * (self.n as int)), (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 56 and the store at line 56 can touch the same cell of `out` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_3_3(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_3_at(l1, t1), self.wr_3_at(l2, t2), (t1 as int) == (t2 as int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 56 and the store at line 56 can touch the same cell of `out` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    #[doc = " No thread stores to `x`: the kernel has no store to it."]
    pub proof fn quiet__x(&self)
        ensures forall | l: Launch, cp: nat, bp: nat, wp: nat, t: nat, i: int | #![trigger self.wr(l, cp, bp, wp, t, self.x.id(), i)]
    !self.pre(l) || !self.wr(l, cp, bp, wp, t, self.x.id(), i), {}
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
        } else {
            BlockEv::Sync
        }
    }
    #[doc = " What the store to `s` at line 51 of the kernel stores, as a function of the storing thread and of the iteration."]
    pub open spec fn val_1(&self, l: Launch, tid: nat, t: int) -> u32 {
        // float: the bits of the product; the cell of `x` is read through `f32_of_bits`
        f32_to_bits(fmul(f32_of_bits(l.run.grid().stable(self.x.id(), ((tid as int) + (64int * (t as int))))), self.scale))
    }
    #[doc = r" The thread of that store is the only thread of its block that may store to"]
    #[doc = r" the cell in block phase `bp`: the kernel's race proof."]
    pub proof fn alone_1(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_1(l, 0, bp, 0, tid, self.s.id(), i),
        ensures sole_writer(*self, l, 0, bp, tid, self.s.id(), i), {
        assert (self.wr(l, 0, bp, 0, tid, self.s.id(), i));
        assert forall | t2: nat, q2: nat | t2 < l.bdim && t2 != tid implies! #[trigger]
        self.wr(l, 0, bp, q2, t2, self.s.id(), i) by {
            if self.wr(l, 0, bp, q2, t2, self.s.id(), i) {
                self.race_free(l, tid, 0, bp, 0, t2, 0, bp, q2, self.s.id(), i);
            }
        }
    }
    #[doc = " What the store to `out` at line 56 of the kernel stores, as a function of the storing thread."]
    pub open spec fn val_3(&self, l: Launch, tid: nat) -> u32 {
        // float: the bits of what the invariant says the local holds
        f32_to_bits(running_max(| i: int | fmul(f32_of_bits(l.run.grid().stable(self.x.id(), (i) as int)), self.scale), (((tid as int) as nat) + 1) % 64, ((self.n as int) as u32) as nat))
    }
    #[doc = r" The thread of that store is the only thread of its block that may store to"]
    #[doc = r" the cell in block phase `bp`: the kernel's race proof."]
    pub proof fn alone_3(&self, l: Launch, tid: nat, bp: nat, i: int)
        requires l.wf(), self.pre(l), tid < l.bdim, self.wr_3(l, 0, bp, 0, tid, self.out.id(), i),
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
        (forall | t: int | #![trigger self.wr_1_at(l, tid, t)]
            self.wr_1_at(l, tid, t) && bp == (2int * (t as int)) && buf == self.s.id() && i == (tid as int) ==> v == self.val_1(l, tid, t)) && (self.wr_3(l, 0, bp, 0, tid, buf, i) ==> v == self.val_3(l, tid))
    }
    #[doc = " A name for the cell of `out` that thread `t__` of block `b__` stores to (line 56 of the kernel): `assert` it to ask the postcondition of `launch` about that cell."]
    pub open spec fn out_cell(b__: nat, t__: nat) -> bool {
        true
    }
    #[doc = r" The cell on the device after the launch, for thread `t__` of block `l__`: the"]
    #[doc = r" store of the thread, the stores of earlier phases that its value was loaded"]
    #[doc = r" from, and Condition 1 between blocks. `mem0__` is the device before."]
    pub proof fn out_holds(&self, l__: Launch, mem0__: Device, after__: Device, t__: nat)
        requires l__.wf(), self.pre(l__), t__ < l__.bdim, block_ran(*self, l__, mem0__, after__), mem0__.allocated().contains(self.x.id()), mem0__.allocated().contains(self.out.id()), after__.allocated().contains(self.x.id()), after__.allocated().contains(self.out.id()), true,
        ensures f32_of_bits(after__.mem(self.out.id(), (t__ as int))) == running_max(| i: int | fmul(f32_of_bits(mem0__.mem(self.x.id(), (i) as int)), self.scale), (((t__ as int) as nat) + 1) % 64, ((self.n as int) as u32) as nat), {
        assert (self.wr_3(l__, 0, (((2int * (self.n as int))) as nat), 0, ((t__ as int)) as nat, self.out.id(), (t__ as int)));
        assert (self.wr(l__, 0, (((2int * (self.n as int))) as nat), 0, ((t__ as int)) as nat, self.out.id(), (t__ as int)));
        self.alone_3(l__, ((t__ as int)) as nat, (((2int * (self.n as int))) as nat), (t__ as int));
        assert (step(*self, l__, 0, (((2int * (self.n as int))) as nat), self.out.id(), (t__ as int)));
        lemma_owner_alone(*self, l__, 0, (((2int * (self.n as int))) as nat), 0, t__, self.out.id(), (t__ as int));
        assert ((| i: int | fmul(f32_of_bits(l__.run.grid().stable(self.x.id(), (i) as int)), self.scale)) =~= (| i: int | fmul(f32_of_bits(mem0__.mem(self.x.id(), (i) as int)), self.scale)));
        // float: the cell holds the bits of the float, and a float is its bits
        lemma_f32_of_its_bits(running_max(| i: int | fmul(f32_of_bits(mem0__.mem(self.x.id(), (i) as int)), self.scale), (((t__ as int) as nat) + 1) % 64, ((self.n as int) as u32) as nat));
    }
    #[doc = " `tile_max<<<grid_dim, block_dim>>>(..)`: launch the kernel on a grid of `grid_dim` blocks of `block_dim` threads. Its postcondition says, for every store of the kernel to a buffer argument, what the device holds in the cell that thread `t__` of block `b__` stores to, in terms of the device before the launch (`assert(K::BUF_cell(b, t))` asks it about one cell), and that every other cell of the buffer arguments holds what it held."]
    #[allow(unused_variables)]
    pub fn launch(dev: &mut Device, grid_dim: u32, block_dim: u32, n: u32, scale: f32, x: &'a Buf, out: &'a Buf)
        requires #![verifier::custom_err("launch of `tile_max`: the grid needs at least one block")]
    0 < grid_dim, #![verifier::custom_err("launch of `tile_max`: a block has between 1 and 1024 threads")]
    0 < block_dim <= 1024, #![verifier::custom_err("launch of `tile_max`: the buffer `x` does not belong to this device")]
    old(dev).allocated().contains(x.id()), #![verifier::custom_err("launch of `tile_max`: the buffer `out` does not belong to this device")]
    old(dev).allocated().contains(out.id()), #![verifier::custom_err("launch of `tile_max`: `x` must be a global buffer (`Device::alloc`), not a shared array")]
    !x.shared(), #![verifier::custom_err("launch of `tile_max`: `out` must be a global buffer (`Device::alloc`), not a shared array")]
    !out.shared(), #![verifier::custom_err("launch of `tile_max`: `x` and `out` must be distinct buffers")]
    x.id() != out.id(), #![verifier::custom_err("launch of `tile_max`: the kernel requires `grid_dim() == 1`, and this launch does not establish it for every block")]
    forall | l: Launch | #![trigger Self::contract_0(l, n, scale, x, out)]
    !(l.gdim == grid_dim && l.bidx < grid_dim && l.bdim == block_dim && l.cdim == 1)
    || Self::contract_0(l, n, scale, x, out), #![verifier::custom_err("launch of `tile_max`: the kernel requires `block_dim() == 64`, and this launch does not establish it for every block")]
    forall | l: Launch | #![trigger Self::contract_1(l, n, scale, x, out)]
    !(l.gdim == grid_dim && l.bidx < grid_dim && l.bdim == block_dim && l.cdim == 1)
    || Self::contract_1(l, n, scale, x, out), #![verifier::custom_err("launch of `tile_max`: the kernel requires `n <= 1000`, and this launch does not establish it for every block")]
    forall | l: Launch | #![trigger Self::contract_2(l, n, scale, x, out)]
    !(l.gdim == grid_dim && l.bidx < grid_dim && l.bdim == block_dim && l.cdim == 1)
    || Self::contract_2(l, n, scale, x, out), #![verifier::custom_err("launch of `tile_max`: the kernel requires `n * 64 <= x.len()`, and this launch does not establish it for every block")]
    forall | l: Launch | #![trigger Self::contract_3(l, n, scale, x, out)]
    !(l.gdim == grid_dim && l.bidx < grid_dim && l.bdim == block_dim && l.cdim == 1)
    || Self::contract_3(l, n, scale, x, out), #![verifier::custom_err("launch of `tile_max`: the kernel requires `64 <= out.len()`, and this launch does not establish it for every block")]
    forall | l: Launch | #![trigger Self::contract_4(l, n, scale, x, out)]
    !(l.gdim == grid_dim && l.bidx < grid_dim && l.bdim == block_dim && l.cdim == 1)
    || Self::contract_4(l, n, scale, x, out),
        ensures forall | id: nat | #![trigger final(dev).allocated().contains(id)]
    !old(dev).allocated().contains(id) || final(dev).allocated().contains(id), forall | b__: nat, t__: nat | #![trigger Self::out_cell(b__, t__)]
    Self::out_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) ==> f32_of_bits(final(dev).mem(out.id(), (t__ as int))) == running_max(| i: int | fmul(f32_of_bits((*old(dev)).mem(x.id(), (i) as int)), scale), (((t__ as int) as nat) + 1) % 64, ((n as int) as u32) as nat), forall | i__: int | #![trigger final(dev).mem(out.id(), i__)]
    (forall | b__: nat, t__: nat | #![trigger Self::out_cell(b__, t__)]
        Self::out_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) ==> (t__ as int) != i__) ==> final(dev).mem(out.id(), i__) == old(dev).mem(out.id(), i__), forall | i__: int | #![trigger final(dev).mem(x.id(), i__)]
    final(dev).mem(x.id(), i__) == old(dev).mem(x.id(), i__), {
        let ghost mem0__ = *dev;
        let s = dev.alloc_shared(64);
        let k = tile_max {
            n, scale, x, out, s: &s,
        };
        let ghost before__ = *dev;
        let run__ = launch_grid_v(dev, &k, grid_dim, block_dim);
        proof {
            {
                assert forall | b__: nat, t__: nat | #[trigger]
                Self::out_cell(b__, t__) && b__ < grid_dim && t__ < block_dim && (true) implies f32_of_bits(dev.mem(out.id(), (t__ as int))) == running_max(| i: int | fmul(f32_of_bits(mem0__.mem(x.id(), (i) as int)), scale), (((t__ as int) as nat) + 1) % 64, ((n as int) as u32) as nat) by {
                    let l__ = block_of(run__@, grid_dim as nat, b__, block_dim as nat);
                    assert (block_ran(k, l__, mem0__, *dev));
                    k.out_holds(l__, mem0__, *dev, t__);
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
impl < 'a > Protocol for tile_max < 'a > {
    open spec fn pre(&self, l: Launch) -> bool {
        Self::contract(l, self.n, self.scale, self.x, self.out) && self.x.id() != self.out.id() && self.x.id() != self.s.id() && self.out.id() != self.s.id() && self.s.len() == 64 && self.s.shared() && !self.x.shared() && !self.out.shared()
    }
    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.wr_1(l, cp, bp, wp, tid, buf, i) || self.wr_3(l, cp, bp, wp, tid, buf, i)
    }
    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.rd_0(l, cp, bp, wp, tid, buf, i) || self.rd_2(l, cp, bp, wp, tid, buf, i)
    }
    open spec fn bsched(&self, l: Launch) -> Seq < BlockEv > {
        Seq::new((((3int * (self.n as int)) + 1int)) as nat, | k: int | self.bsched_at(l, k))
    }
    #[doc = r" The promise of every block phase: a cell holds what the stores of every thread"]
    #[doc = r" that may store to it promise (`mine`)."]
    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        forall | t__: nat, q__: nat | #![trigger self.wr(l, cp, bp, q__, t__, buf, i)]
        t__ < l.bdim && self.wr(l, cp, bp, q__, t__, buf, i) ==> self.mine(l, t__, bp, buf, i, v)
    }
    #[doc = r" The number of block barriers every thread executes."]
    open spec fn last_phase(&self, l: Launch) -> Option < nat > {
        Some(((2int * (self.n as int))) as nat)
    }
    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_1(l, cp1, bp1, wp1, t1, buf, i) && self.wr_1(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_t: int, q_t: int | #! [trigger self.wr_1_at(l, t1, p_t), self.wr_1_at(l, t2, q_t)] self.wr_1_at(l, t1, p_t) && self.wr_1_at(l, t2, q_t) && (t1 as int) == (t2 as int) && (2int * (p_t as int)) == (2int * (q_t as int)) && (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int) implies false by {
                self.race_1_1(l, t1, t2, p_t, q_t);
            }
        }
        if self.wr_1(l, cp1, bp1, wp1, t1, buf, i) && self.rd_2(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            assert forall | p_t: int, q_t: int | #! [trigger self.wr_1_at(l, t1, p_t), self.rd_2_at(l, t2, q_t)] self.wr_1_at(l, t1, p_t) && self.rd_2_at(l, t2, q_t) && (t1 as int) == (((t2 as int) + 1int) % 64int) && (2int * (p_t as int)) == ((2int * (q_t as int)) + 1int) && (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int) implies false by {
                self.race_1_2(l, t1, t2, p_t, q_t);
            }
        }
        if self.wr_3(l, cp1, bp1, wp1, t1, buf, i) && self.wr_3(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_3_3(l, t1, t2);
        }
    }
}
impl < 'a > GridProtocol for tile_max < 'a > {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_3(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_3(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_3_3(l1, t1, l2, t2);
        }
    }
}
impl < 'a > Kernel for tile_max < 'a > {
    #[verifier::loop_isolation(false)]
    #[allow(unused_variables, unused_mut, unused_parens, unused_braces, unused_assignments, non_snake_case)]
    fn body(&self, th__: &mut Thread < Self >) {
        let n = self.n;
        let scale = self.scale;
        let x = self.x;
        let out = self.out;
        let s = self.s;
        {
            let mut m: f32 = uint_as_float(0xff80_0000);
            {
                let t__lo = 0;
                let t__hi = n;
                let mut t = t__lo;
                while th__.uniform_block(t < t__hi)
                    invariant t__lo <= t && t <= t__hi, th__@ == (State {
                        bphase: ((2int * (t as int))) as nat, bpc: ((3int * (t as int))) as nat, wphase: (0int) as nat, wpc: (0int) as nat, ..old(th__)@
                    }), th__.stores() == Map::< (nat, int), u32 >::empty(), m == (running_max(| i: int | fmul(f32_of_bits(th__@.launch.run.grid().stable(self.x.id(), (i) as int)), self.scale), (((th__@.tid as int) as nat) + 1) % 64, ((t as int) as u32) as nat)),
                    decreases t__hi - t, {
                    {
                        {
                            // float: `x[..] * scale`, stored as its bits
                            let val__1 = float_as_uint(f_mul(uint_as_float({
                                    let idx__0 = t * 64 + th__.thread_idx();
                                    proof {
                                        assert (self.rd_0_at(th__@.launch, th__@.tid, t as int));
                                    }
                                    let ld__0 = x.read(idx__0, th__);
                                    proof {
                                        self.quiet__x();
                                        #[verifier::custom_err("the kernel inference uses the value loaded from `x` as one that every thread of the launch gets; that needs that no thread stores to `x`, which could not be shown")]
                                        assert (th__@.grid_quiescent(self.x.id(), idx__0 as int));
                                    }
                                    ld__0
                                }), scale));
                            let idx__1 = th__.thread_idx();
                            proof {
                                assert (self.wr_1_at(th__@.launch, th__@.tid, t as int));
                            }
                            s.write(idx__1, val__1, th__);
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
                                            self.race_free(l__, t__, 0, (((2int * (t as int))) as nat), q__, t2__, 0, (((2int * (t as int))) as nat), q2__, buf__, i__);
                                        }
                                    }
                                }
                            }
                            th__.sync_threads()
                        };
                        // float: `m.max(s[..])`
                        m = f_max(m, uint_as_float({
                                    let idx__2 = (th__.thread_idx() + 1) % 64;
                                    proof {
                                        assert (self.rd_2_at(th__@.launch, th__@.tid, t as int));
                                    }
                                    let ld__2 = s.read(idx__2, th__);
                                    th__.left_phase(Ghost(((((2int * (t as int)) + 1int)) - 1) as nat), Ghost(self.s.id()), Ghost(idx__2 as int));
                                    proof {
                                        {
                                            let l__ = th__@.launch;
                                            let p__: int = ((2int * (t as int)) + 1int);
                                            let i__: int = idx__2 as int;
                                            if (2int * (((p__ as int) - 1int) / 2int)) == p__ - 1 && 0 <= (i__ as int) && (i__ as int) < l__.bdim && self.wr_1_at(l__, ((i__ as int)) as nat, (((p__ as int) - 1int) / 2int)) && (i__ as int) == i__ {
                                                assert (self.wr_1(l__, 0, (p__ - 1) as nat, 0, ((i__ as int)) as nat, self.s.id(), i__));
                                                self.alone_1(l__, ((i__ as int)) as nat, (p__ - 1) as nat, i__);
                                            } else {
                                                assert (no_writer(*self, l__, 0, (p__ - 1) as nat, self.s.id(), i__));
                                            }
                                        }
                                    }
                                    ld__2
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
                                            self.race_free(l__, t__, 0, ((((2int * (t as int)) + 1int)) as nat), q__, t2__, 0, ((((2int * (t as int)) + 1int)) as nat), q2__, buf__, i__);
                                        }
                                    }
                                }
                            }
                            th__.sync_threads()
                        };
                    }
                    t = t + 1;
                }
            }
            {
                let val__3 = float_as_uint(m);
                let idx__3 = th__.thread_idx();
                out.write(idx__3, val__3, th__);
            };
            proof {
                let l__ = th__@.launch;
                let t__ = th__@.tid;
                assert forall | buf__: nat, i__: int, q__: nat | #[trigger]
                self.wr(l__, 0, (((2int * (self.n as int))) as nat), q__, t__, buf__, i__) implies self.next(l__, 0, (((2int * (self.n as int))) as nat), buf__, i__, th__.leaves(buf__, i__),) by {
                    assert forall | t2__: nat, q2__: nat | t2__ < l__.bdim && #[trigger]
                    self.wr(l__, 0, (((2int * (self.n as int))) as nat), q2__, t2__, buf__, i__) implies self.mine(l__, t2__, (((2int * (self.n as int))) as nat), buf__, i__, th__.leaves(buf__, i__),) by {
                        if t2__ != t__ {
                            self.race_free(l__, t__, 0, (((2int * (self.n as int))) as nat), q__, t2__, 0, (((2int * (self.n as int))) as nat), q2__, buf__, i__);
                        }
                    }
                }
            }
        }
    }
}
pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(128);
    let out = dev.alloc(64);
    dev.upload(&x, 4, float_as_uint(1.5));
    dev.upload(&x, 68, float_as_uint(0.5));
    tile_max::launch(&mut dev, 1, 64, 2, 2.0, &x, &out);
    assert(tile_max::out_cell(0, 3));  // block 0, thread 3: column 4
    proof {
        reveal_with_fuel(running_max, 3);
    }
    let r = uint_as_float(dev.download(&out, 3));
    // the device's maximum, tile after tile, of the two scaled values, starting from minus infinity
    assert(r == fmax(fmax(neg_inf(), fmul(1.5f32, 2.0f32)), fmul(0.5f32, 2.0f32)));
}

} // verus!
