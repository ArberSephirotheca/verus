// CTN3 rejected. A kernel that stores to the table and, after a barrier, loads through it,
// with the clause said the same way as in ct1_expansion_target_gather.rs. The generator is to
// refuse such a clause by name. This file shows that the model does not depend on that: the
// clause is about what the cell held at the launch, a load after the store is not that
// value, and the load of `kv` is not shown to be in bounds.
//
//   kernel fn gather(pt: &Buf, kv: &Buf, out: &Buf)
//       requires
//           grid_dim() == 1,
//           block_dim() == 64,
//           pt.len() == 8,
//           kv.len() == 4 * 8,
//           out.len() == 2 * 64,
//           forall|i: int| 0 <= i < 8 ==> pt[i] < 4,
//   {
//       if thread_idx() == 0 {
//           pt[0] = 7;
//       }
//       sync_threads();
//       let r = thread_idx() / 8;
//       let c = thread_idx() % 8;
//       out[block_idx() * 64 + thread_idx()] = kv[pt[r] * 8 + c];
//   }
use crate::gpu::*;
use vstd::prelude::*;

verus! {

#[allow(non_camel_case_types)]
pub struct gather < 'a > {
    pub pt: &'a Buf, pub kv: &'a Buf, pub out: &'a Buf,
}
impl < 'a > gather < 'a > {
    #[doc = r" The launch contract: what the kernel assumes of its arguments and of the launch."]
    pub open spec fn contract(launch: Launch, pt: &Buf, kv: &Buf, out: &Buf) -> bool {
        true && Self::contract_0(launch, pt, kv, out) && Self::contract_1(launch, pt, kv, out) && Self::contract_2(launch, pt, kv, out) && Self::contract_3(launch, pt, kv, out) && Self::contract_4(launch, pt, kv, out) && Self::contract_5(launch, pt, kv, out)
    }
    #[doc = " The clause `grid_dim() == 1` of the launch contract."]
    pub open spec fn contract_0(launch: Launch, pt: &Buf, kv: &Buf, out: &Buf) -> bool {
        (launch.gdim) == 1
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
    #[doc = " Store to a cell of `pt` at line 16 of the kernel"]
    pub open spec fn wr_0(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_0_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.pt.id() && i == 0int
    }
    pub open spec fn wr_0_at(&self, l: Launch, tid: nat) -> bool {
        ((tid as int) == 0int)
    }
    #[doc = " Load from a cell of `pt` at line 21 of the kernel"]
    pub open spec fn rd_1(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_1_at(l, tid) && cp == 0 && bp == 1int && wp == 0int && buf == self.pt.id() && i == ((tid as int) / 8int)
    }
    pub open spec fn rd_1_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Load from a cell of `kv` at line 21 of the kernel"]
    pub open spec fn rd_2(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_2_at(l, tid) && cp == 0 && bp == 1int && wp == 0int && buf == self.kv.id() && 0 <= i && i < self.kv.len()
    }
    pub open spec fn rd_2_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Store to a cell of `out` at line 21 of the kernel"]
    pub open spec fn wr_3(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_3_at(l, tid) && cp == 0 && bp == 1int && wp == 0int && buf == self.out.id() && i == ((tid as int) + (64int * (l.bidx as int)))
    }
    pub open spec fn wr_3_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    pub proof fn race_0_0(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_0_at(l, t1), self.wr_0_at(l, t2), 0int == 0int, 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 16 and the store at line 16 can touch the same cell of `pt` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_0_0(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_0_at(l1, t1), self.wr_0_at(l2, t2), 0int == 0int,
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 16 and the store at line 16 can touch the same cell of `pt` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_0_1(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_0_at(l, t1), self.rd_1_at(l, t2), 0int == ((t2 as int) / 8int), 0int == 1int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 16 and the load at line 21 can touch the same cell of `pt` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_0_1(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_0_at(l1, t1), self.rd_1_at(l2, t2), 0int == ((t2 as int) / 8int),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 16 and the load at line 21 can touch the same cell of `pt` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    pub proof fn race_3_3(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_3_at(l, t1), self.wr_3_at(l, t2), ((t1 as int) + (64int * (l.bidx as int))) == ((t2 as int) + (64int * (l.bidx as int))), 1int == 1int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 21 and the store at line 21 can touch the same cell of `out` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_3_3(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_3_at(l1, t1), self.wr_3_at(l2, t2), ((t1 as int) + (64int * (l1.bidx as int))) == ((t2 as int) + (64int * (l2.bidx as int))),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 21 and the store at line 21 can touch the same cell of `out` from two blocks, and no barrier orders two blocks")]
        assert (false);
    }
    #[doc = r" The event at position `k` of the block schedule."]
    pub open spec fn bsched_at(&self, l: Launch, k: int) -> BlockEv {
        if k < 1int {
            BlockEv::Sync
        } else {
            BlockEv::Sync
        }
    }
    #[doc = " `gather<<<grid_dim, block_dim>>>(..)`: launch the kernel on a grid of `grid_dim` blocks of `block_dim` threads. Its postcondition says that a buffer argument the kernel has no store to holds what it held. It says nothing about the buffers the kernel stores to: the kernel has an access to `kv` whose place or condition depends on a value loaded from a buffer the kernel stores to."]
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
    kv.id() != out.id(), #![verifier::custom_err("launch of `gather`: the kernel requires `grid_dim() == 1`, and this launch does not establish it for every block")]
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
        ensures final(dev).allocated() == old(dev).allocated(), forall | i__: int | #![trigger final(dev).mem(kv.id(), i__)]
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
        false || self.wr_0(l, cp, bp, wp, tid, buf, i) || self.wr_3(l, cp, bp, wp, tid, buf, i)
    }
    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false || self.rd_1(l, cp, bp, wp, tid, buf, i) || self.rd_2(l, cp, bp, wp, tid, buf, i)
    }
    open spec fn bsched(&self, l: Launch) -> Seq < BlockEv > {
        Seq::new((1int) as nat, | k: int | self.bsched_at(l, k))
    }
    #[doc = r" The number of block barriers every thread executes."]
    open spec fn last_phase(&self, l: Launch) -> Option < nat > {
        Some((1int) as nat)
    }
    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_0(l, cp1, bp1, wp1, t1, buf, i) && self.wr_0(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_0_0(l, t1, t2);
        }
        if self.wr_0(l, cp1, bp1, wp1, t1, buf, i) && self.rd_1(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_0_1(l, t1, t2);
        }
        if self.wr_3(l, cp1, bp1, wp1, t1, buf, i) && self.wr_3(l, cp2, bp2, wp2, t2, buf, i) && concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2) {
            self.race_3_3(l, t1, t2);
        }
    }
}
impl < 'a > GridProtocol for gather < 'a > {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        if self.wr_0(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_0(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_0_0(l1, t1, l2, t2);
        }
        if self.wr_0(l1, cp1, bp1, wp1, t1, buf, i) && self.rd_1(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_0_1(l1, t1, l2, t2);
        }
        if self.wr_3(l1, cp1, bp1, wp1, t1, buf, i) && self.wr_3(l2, cp2, bp2, wp2, t2, buf, i) {
            self.grid_3_3(l1, t1, l2, t2);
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
            if th__.thread_idx() == 0 {
                {
                    let val__0 = 7;
                    let idx__0 = 0;
                    pt.write(idx__0, val__0, th__);
                };
            }
            th__.sync_threads();
            let r = th__.thread_idx() / 8;
            let c = th__.thread_idx() % 8;
            {
                let val__3 = ({
                        let idx__2 = ({  //~ ERROR[msg:possible arithmetic underflow/overflow]
                                let idx__1 = r;
                                pt.read(idx__1, th__)
                            }) * 8 + c;
                        kv.read(idx__2, th__)  //~ ERROR[bounds]
                    });
                let idx__3 = th__.block_idx() * 64 + th__.thread_idx();
                out.write(idx__3, val__3, th__);
            };
        }
    }
}
pub fn host() {
    let mut dev = Device::new();
    let pt = dev.alloc(8);
    let kv = dev.alloc(32);
    let out = dev.alloc(128);
    let mut r: u32 = 0;
    while r < 8
        invariant r <= 8, pt.len() == 8, !pt.shared() && !kv.shared() && !out.shared(), dev.allocated().contains(pt.id()), dev.allocated().contains(kv.id()), dev.allocated().contains(out.id()), forall | i: int | 0 <= i < r ==> dev.mem(pt.id(), i) < 4,
        decreases 8 - r, {
        dev.upload(&pt, r, (3 * r) % 4);
        r += 1;
    }
    gather::launch(&mut dev, 1, 64, &pt, &kv, &out);
}

} // verus!
