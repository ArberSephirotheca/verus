// FT5  a target for the kernel syntax, written by hand (gpu/rfcs/0011, stage 2): a float
// across the lanes of a warp.
//
//   kernel fn pair_sum(x: &Buf<f32>, out: &Buf<f32>)
//       requires
//           grid_dim() == 1,
//           block_dim() == 64,
//           64 <= x.len(),
//           64 <= out.len(),
//   {
//       let mut v = x[thread_idx()];
//       v = v + shfl_xor(v, 1);
//       v = v + shfl(v, 0);
//       out[thread_idx()] = v;
//   }
//
// A shuffle moves 32 bits from one lane to another. The model's `shfl` and `shfl_xor` carry a
// `u32`, so the expansion passes the bits of the float and reads the result as a float. What
// the other lane sent is not followed, for a float as for an integer: the kernel is checked
// for races and for the participation of every lane, and its launch says nothing about `out`.
//
// This file is what the generator prints today for the same kernel over `u32` cells
// (`v = v.wrapping_add(shfl_xor(v, 1))`), with these places changed by hand (a comment "float"
// marks them): the load and the store go through the two conversions, `+` is the model's
// `f_add`, and each shuffle is `uint_as_float(th.shfl_xor(float_as_uint(v), 1))`.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

#[allow(non_camel_case_types)]
pub struct pair_sum < 'a > {
    pub x: &'a Buf, pub out: &'a Buf,
}
impl < 'a > pair_sum < 'a > {
    #[doc = r" The launch contract: what the kernel assumes of its arguments and of the launch."]
    pub open spec fn contract(launch: Launch, x: &Buf, out: &Buf) -> bool {
        true && Self::contract_0(launch, x, out) && Self::contract_1(launch, x, out) && Self::contract_2(launch, x, out) && Self::contract_3(launch, x, out)
    }
    #[doc = " The clause `grid_dim() == 1` of the launch contract."]
    pub open spec fn contract_0(launch: Launch, x: &Buf, out: &Buf) -> bool {
        (launch.gdim) == 1
    }
    #[doc = " The clause `block_dim() == 64` of the launch contract."]
    pub open spec fn contract_1(launch: Launch, x: &Buf, out: &Buf) -> bool {
        (launch.bdim) == 64
    }
    #[doc = " The clause `64 <= x.len()` of the launch contract."]
    pub open spec fn contract_2(launch: Launch, x: &Buf, out: &Buf) -> bool {
        64 <= x.len()
    }
    #[doc = " The clause `64 <= out.len()` of the launch contract."]
    pub open spec fn contract_3(launch: Launch, x: &Buf, out: &Buf) -> bool {
        64 <= out.len()
    }
    #[doc = " Load from a cell of `x` at line 13 of the kernel"]
    pub open spec fn rd_0(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_0_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.x.id() && i == (tid as int)
    }
    pub open spec fn rd_0_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Store to a cell of `out` at line 16 of the kernel"]
    pub open spec fn wr_1(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_1_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.out.id() && i == (tid as int)
    }
    pub open spec fn wr_1_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    pub proof fn race_1_1(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_1_at(l, t1), self.wr_1_at(l, t2), (t1 as int) == (t2 as int), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 16 and the store at line 16 can touch the same cell of `out` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_1_1(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_1_at(l1, t1), self.wr_1_at(l2, t2), (t1 as int) == (t2 as int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 16 and the store at line 16 can touch the same cell of `out` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    #[doc = r" The event at position `k` of the schedule of warp `warp`."]
    pub open spec fn wsched_at(&self, l: Launch, warp: nat, k: int) -> WarpEv {
        if k < 1int {
            WarpEv::ShflXor
        } else if k < 2int {
            WarpEv::Shfl
        } else {
            WarpEv::Sync
        }
    }
    #[doc = " `pair_sum<<<grid_dim, block_dim>>>(..)`: launch the kernel on a grid of `grid_dim` blocks of `block_dim` threads. Its postcondition says that a buffer argument the kernel has no store to holds what it held. It says nothing about the buffers the kernel stores to: the kernel has a store to `out` of a value the inference does not know (computed in a loop, loaded after the thread's own store, or by an operation it does not follow)."]
    #[allow(unused_variables)]
    pub fn launch(dev: &mut Device, grid_dim: u32, block_dim: u32, x: &'a Buf, out: &'a Buf)
        requires #![verifier::custom_err("launch of `pair_sum`: the grid needs at least one block")]
    0 < grid_dim, #![verifier::custom_err("launch of `pair_sum`: a block has between 1 and 1024 threads")]
    0 < block_dim <= 1024, #![verifier::custom_err("launch of `pair_sum`: the buffer `x` does not belong to this device")]
    old(dev).allocated().contains(x.id()), #![verifier::custom_err("launch of `pair_sum`: the buffer `out` does not belong to this device")]
    old(dev).allocated().contains(out.id()), #![verifier::custom_err("launch of `pair_sum`: `x` must be a global buffer (`Device::alloc`), not a shared array")]
    !x.shared(), #![verifier::custom_err("launch of `pair_sum`: `out` must be a global buffer (`Device::alloc`), not a shared array")]
    !out.shared(), #![verifier::custom_err("launch of `pair_sum`: `x` and `out` must be distinct buffers")]
    x.id() != out.id(), #![verifier::custom_err("launch of `pair_sum`: the kernel requires `grid_dim() == 1`, and this launch does not establish it for every block")]
    forall | l: Launch | #![trigger Self::contract_0(l, x, out)]
    !(l.gdim == grid_dim && l.bidx < grid_dim && l.bdim == block_dim && l.cdim == 1)
    || Self::contract_0(l, x, out), #![verifier::custom_err("launch of `pair_sum`: the kernel requires `block_dim() == 64`, and this launch does not establish it for every block")]
    forall | l: Launch | #![trigger Self::contract_1(l, x, out)]
    !(l.gdim == grid_dim && l.bidx < grid_dim && l.bdim == block_dim && l.cdim == 1)
    || Self::contract_1(l, x, out), #![verifier::custom_err("launch of `pair_sum`: the kernel requires `64 <= x.len()`, and this launch does not establish it for every block")]
    forall | l: Launch | #![trigger Self::contract_2(l, x, out)]
    !(l.gdim == grid_dim && l.bidx < grid_dim && l.bdim == block_dim && l.cdim == 1)
    || Self::contract_2(l, x, out), #![verifier::custom_err("launch of `pair_sum`: the kernel requires `64 <= out.len()`, and this launch does not establish it for every block")]
    forall | l: Launch | #![trigger Self::contract_3(l, x, out)]
    !(l.gdim == grid_dim && l.bidx < grid_dim && l.bdim == block_dim && l.cdim == 1)
    || Self::contract_3(l, x, out),
        ensures final(dev).allocated() == old(dev).allocated(), forall | i__: int | #![trigger final(dev).mem(x.id(), i__)]
    final(dev).mem(x.id(), i__) == old(dev).mem(x.id(), i__), {
        let ghost mem0__ = *dev;
        let k = pair_sum {
            x, out,
        };
        let ghost before__ = *dev;
        let run__ = launch_grid_v(dev, &k, grid_dim, block_dim);
        proof {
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
impl < 'a > Protocol for pair_sum < 'a > {
    open spec fn pre(&self, l: Launch) -> bool {
        Self::contract(l, self.x, self.out) && self.x.id() != self.out.id() && !self.x.shared() && !self.out.shared()
    }
    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.wr_1(l, cp, bp, wp, tid, buf, i)
    }
    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.rd_0(l, cp, bp, wp, tid, buf, i)
    }
    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq < WarpEv > {
        Seq::new((2int) as nat, | k: int | self.wsched_at(l, warp, k))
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
impl < 'a > GridProtocol for pair_sum < 'a > {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_1(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_1(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_1_1(l1, t1, l2, t2);
        }
    }
}
impl < 'a > Kernel for pair_sum < 'a > {
    #[verifier::loop_isolation(false)]
    #[allow(unused_variables, unused_mut, unused_parens, unused_braces, unused_assignments, non_snake_case)]
    fn body(&self, th__: &mut Thread < Self >) {
        let x = self.x;
        let out = self.out;
        {
            // float: a load from a float buffer
            let mut v = uint_as_float({
                    let idx__0 = th__.thread_idx();
                    x.read(idx__0, th__)
                });
            // float: `v + shfl_xor(v, 1)`: the shuffle carries the bits of the float
            v = f_add(v, uint_as_float(th__.shfl_xor(float_as_uint(v), 1)));
            // float: `v + shfl(v, 0)`
            v = f_add(v, uint_as_float(th__.shfl(float_as_uint(v), 0)));
            {
                let val__1 = float_as_uint(v);  // float: a store to a float buffer
                let idx__1 = th__.thread_idx();
                out.write(idx__1, val__1, th__);
            };
        }
    }
}
pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(64);
    let out = dev.alloc(64);
    pair_sum::launch(&mut dev, 1, 64, &x, &out);
}

} // verus!
