// FT4  a target for the kernel syntax, written by hand (gpu/rfcs/0011, stage 2): a barrier
// under a comparison of floats.
//
//   kernel fn gated_rotate(gain: f32, x: &Buf<f32>, out: &Buf<f32>)
//       requires
//           grid_dim() == 1,
//           block_dim() == 64,
//           64 <= x.len(),
//           64 <= out.len(),
//   {
//       let s = shared_buf::<f32>(64);
//       let mut v = x[thread_idx()];
//       if gain > 1.0 {
//           s[thread_idx()] = v * gain;
//           sync_threads();
//           v = s[(thread_idx() + 1) % 64];
//       }
//       out[thread_idx()] = v;
//   }
//
// Every thread of the block must take a branch with a barrier the same way. The condition
// compares a parameter with a literal, so it is the same in every thread, and the block
// schedule names it: `flt(1.0f32, self.gain)`.
//
// This file is what the generator prints today for the same kernel over `u32` cells (the
// condition `gain > 1`), with these places changed by hand (a comment "float" marks them in
// the body):
//   the parameter    `gain` is an `f32` field of the kernel;
//   the condition    `flt(1.0f32, self.gain)` wherever the declarations of the accesses, the
//                    block schedule and the number of barriers name it;
//   the body         the condition is the model's `f_lt`, declared to the model as the guard
//                    of a branch with a barrier (`uniform_block`); `v * gain` is `f_mul`; the
//                    loads and the stores go through the two conversions.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

#[allow(non_camel_case_types)]
pub struct gated_rotate < 'a > {
    pub gain: f32, pub x: &'a Buf, pub out: &'a Buf, pub s: &'a Buf,  // float: the parameter
}
impl < 'a > gated_rotate < 'a > {
    #[doc = r" The launch contract: what the kernel assumes of its arguments and of the launch."]
    pub open spec fn contract(launch: Launch, gain: f32, x: &Buf, out: &Buf) -> bool {
        true && Self::contract_0(launch, gain, x, out) && Self::contract_1(launch, gain, x, out) && Self::contract_2(launch, gain, x, out) && Self::contract_3(launch, gain, x, out)
    }
    #[doc = " The clause `grid_dim() == 1` of the launch contract."]
    pub open spec fn contract_0(launch: Launch, gain: f32, x: &Buf, out: &Buf) -> bool {
        (launch.gdim) == 1
    }
    #[doc = " The clause `block_dim() == 64` of the launch contract."]
    pub open spec fn contract_1(launch: Launch, gain: f32, x: &Buf, out: &Buf) -> bool {
        (launch.bdim) == 64
    }
    #[doc = " The clause `64 <= x.len()` of the launch contract."]
    pub open spec fn contract_2(launch: Launch, gain: f32, x: &Buf, out: &Buf) -> bool {
        64 <= x.len()
    }
    #[doc = " The clause `64 <= out.len()` of the launch contract."]
    pub open spec fn contract_3(launch: Launch, gain: f32, x: &Buf, out: &Buf) -> bool {
        64 <= out.len()
    }
    #[doc = " Load from a cell of `x` at line 14 of the kernel"]
    pub open spec fn rd_0(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_0_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.x.id() && i == (tid as int)
    }
    pub open spec fn rd_0_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Store to a cell of `s` at line 16 of the kernel"]
    pub open spec fn wr_1(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_1_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.s.id() && i == (tid as int)
    }
    pub open spec fn wr_1_at(&self, l: Launch, tid: nat) -> bool {
        flt(1.0f32, self.gain)
    }
    #[doc = " Load from a cell of `s` at line 18 of the kernel"]
    pub open spec fn rd_2(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_2_at(l, tid) && cp == 0 && bp == 1int && wp == 0int && buf == self.s.id() && i == (((tid as int) + 1int) % 64int)
    }
    pub open spec fn rd_2_at(&self, l: Launch, tid: nat) -> bool {
        flt(1.0f32, self.gain)
    }
    #[doc = " Store to a cell of `out` at line 20 of the kernel"]
    pub open spec fn wr_3(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_3_at(l, tid) && cp == 0 && bp == (if flt(1.0f32, self.gain) {
                1int
            } else {
                0int
            }) && wp == 0int && buf == self.out.id() && i == (tid as int)
    }
    pub open spec fn wr_3_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    pub proof fn race_1_1(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_1_at(l, t1), self.wr_1_at(l, t2), (t1 as int) == (t2 as int), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 16 and the store at line 16 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn race_1_2(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_1_at(l, t1), self.rd_2_at(l, t2), (t1 as int) == (((t2 as int) + 1int) % 64int), 0int == 1int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 16 and the load at line 18 can touch the same cell of `s` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn race_3_3(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_3_at(l, t1), self.wr_3_at(l, t2), (t1 as int) == (t2 as int), (if flt(1.0f32, self.gain) {
            1int
        } else {
            0int
        }) == (if flt(1.0f32, self.gain) {
            1int
        } else {
            0int
        }), (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 20 and the store at line 20 can touch the same cell of `out` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_3_3(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_3_at(l1, t1), self.wr_3_at(l2, t2), (t1 as int) == (t2 as int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 20 and the store at line 20 can touch the same cell of `out` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    #[doc = r" The event at position `k` of the block schedule."]
    pub open spec fn bsched_at(&self, l: Launch, k: int) -> BlockEv {
        if k < ((if flt(1.0f32, self.gain) {
                    1int
                } else {
                    0int
                }) + 1int) {
            if k == 0int {
                BlockEv::Guard(flt(1.0f32, self.gain))
            } else if flt(1.0f32, self.gain) {
                if (k - 1int) < 1int {
                    BlockEv::Sync
                } else {
                    BlockEv::Sync
                }
            } else {
                {
                    BlockEv::Sync
                }
            }
        } else {
            BlockEv::Sync
        }
    }
    #[doc = " `gated_rotate<<<grid_dim, block_dim>>>(..)`: launch the kernel on a grid of `grid_dim` blocks of `block_dim` threads. Its postcondition says that a buffer argument the kernel has no store to holds what it held. It says nothing about the buffers the kernel stores to: the kernel has a barrier or a declared-uniform condition inside a branch."]
    #[allow(unused_variables)]
    pub fn launch(dev: &mut Device, grid_dim: u32, block_dim: u32, gain: f32, x: &'a Buf, out: &'a Buf)
        requires #![verifier::custom_err("launch of `gated_rotate`: the grid needs at least one block")]
    0 < grid_dim, #![verifier::custom_err("launch of `gated_rotate`: a block has between 1 and 1024 threads")]
    0 < block_dim <= 1024, #![verifier::custom_err("launch of `gated_rotate`: the buffer `x` does not belong to this device")]
    old(dev).allocated().contains(x.id()), #![verifier::custom_err("launch of `gated_rotate`: the buffer `out` does not belong to this device")]
    old(dev).allocated().contains(out.id()), #![verifier::custom_err("launch of `gated_rotate`: `x` must be a global buffer (`Device::alloc`), not a shared array")]
    !x.shared(), #![verifier::custom_err("launch of `gated_rotate`: `out` must be a global buffer (`Device::alloc`), not a shared array")]
    !out.shared(), #![verifier::custom_err("launch of `gated_rotate`: `x` and `out` must be distinct buffers")]
    x.id() != out.id(), #![verifier::custom_err("launch of `gated_rotate`: the kernel requires `grid_dim() == 1`, and this launch does not establish it for every block")]
    forall | l: Launch | #![trigger Self::contract_0(l, gain, x, out)]
    !(l.gdim == grid_dim && l.bidx < grid_dim && l.bdim == block_dim && l.cdim == 1)
    || Self::contract_0(l, gain, x, out), #![verifier::custom_err("launch of `gated_rotate`: the kernel requires `block_dim() == 64`, and this launch does not establish it for every block")]
    forall | l: Launch | #![trigger Self::contract_1(l, gain, x, out)]
    !(l.gdim == grid_dim && l.bidx < grid_dim && l.bdim == block_dim && l.cdim == 1)
    || Self::contract_1(l, gain, x, out), #![verifier::custom_err("launch of `gated_rotate`: the kernel requires `64 <= x.len()`, and this launch does not establish it for every block")]
    forall | l: Launch | #![trigger Self::contract_2(l, gain, x, out)]
    !(l.gdim == grid_dim && l.bidx < grid_dim && l.bdim == block_dim && l.cdim == 1)
    || Self::contract_2(l, gain, x, out), #![verifier::custom_err("launch of `gated_rotate`: the kernel requires `64 <= out.len()`, and this launch does not establish it for every block")]
    forall | l: Launch | #![trigger Self::contract_3(l, gain, x, out)]
    !(l.gdim == grid_dim && l.bidx < grid_dim && l.bdim == block_dim && l.cdim == 1)
    || Self::contract_3(l, gain, x, out),
        ensures forall | id: nat | #![trigger final(dev).allocated().contains(id)]
    !old(dev).allocated().contains(id) || final(dev).allocated().contains(id), forall | i__: int | #![trigger final(dev).mem(x.id(), i__)]
    final(dev).mem(x.id(), i__) == old(dev).mem(x.id(), i__), {
        let ghost mem0__ = *dev;
        let s = dev.alloc_shared(64);
        let k = gated_rotate {
            gain, x, out, s: &s,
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
impl < 'a > Protocol for gated_rotate < 'a > {
    open spec fn pre(&self, l: Launch) -> bool {
        Self::contract(l, self.gain, self.x, self.out) && self.x.id() != self.out.id() && self.x.id() != self.s.id() && self.out.id() != self.s.id() && self.s.len() == 64 && self.s.shared() && !self.x.shared() && !self.out.shared()
    }
    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.wr_1(l, cp, bp, wp, tid, buf, i) || self.wr_3(l, cp, bp, wp, tid, buf, i)
    }
    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.rd_0(l, cp, bp, wp, tid, buf, i) || self.rd_2(l, cp, bp, wp, tid, buf, i)
    }
    open spec fn bsched(&self, l: Launch) -> Seq < BlockEv > {
        Seq::new((((if flt(1.0f32, self.gain) {
                            1int
                        } else {
                            0int
                        }) + 1int)) as nat, | k: int | self.bsched_at(l, k))
    }
    #[doc = r" The number of block barriers every thread executes."]
    open spec fn last_phase(&self, l: Launch) -> Option < nat > {
        Some(((if flt(1.0f32, self.gain) {
                        1int
                    } else {
                        0int
                    })) as nat)
    }
    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_1(l, cp1, bp1, wp1, t1, buf, i) && self.wr_1(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_1_1(l, t1, t2);
        }
        if self.wr_1(l, cp1, bp1, wp1, t1, buf, i) && self.rd_2(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_1_2(l, t1, t2);
        }
        if self.wr_3(l, cp1, bp1, wp1, t1, buf, i) && self.wr_3(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_3_3(l, t1, t2);
        }
    }
}
impl < 'a > GridProtocol for gated_rotate < 'a > {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_3(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_3(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_3_3(l1, t1, l2, t2);
        }
    }
}
impl < 'a > Kernel for gated_rotate < 'a > {
    #[verifier::loop_isolation(false)]
    #[allow(unused_variables, unused_mut, unused_parens, unused_braces, unused_assignments, non_snake_case)]
    fn body(&self, th__: &mut Thread < Self >) {
        let gain = self.gain;
        let x = self.x;
        let out = self.out;
        let s = self.s;
        {
            // float: a load from a float buffer
            let mut v = uint_as_float({
                    let idx__0 = th__.thread_idx();
                    x.read(idx__0, th__)
                });
            // float: `gain > 1.0` is `1.0 < gain`, with `gain` evaluated first as written
            if th__.uniform_block(({
                let gt_left__0 = gain;
                let gt_right__0 = 1.0;
                f_lt(gt_right__0, gt_left__0)
            })) {
                {
                    let val__1 = float_as_uint(f_mul(v, gain));  // float: `v * gain`
                    let idx__1 = th__.thread_idx();
                    s.write(idx__1, val__1, th__);
                };
                th__.sync_threads();
                v = uint_as_float({
                        let idx__2 = (th__.thread_idx() + 1) % 64;
                        s.read(idx__2, th__)
                    });
            }
            {
                let val__3 = float_as_uint(v);
                let idx__3 = th__.thread_idx();
                out.write(idx__3, val__3, th__);
            };
        }
    }
}
pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(64);
    let out = dev.alloc(64);
    gated_rotate::launch(&mut dev, 1, 64, 3.0, &x, &out);
}

} // verus!
