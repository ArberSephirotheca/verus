// CT1  a target for the kernel syntax, written by hand (gpu/rfcs/0013): a clause of the
// launch contract about what a buffer holds. It is checked against the model as it is.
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
// Every thread copies one cell of the page that the table names for its row. That the load
// of `kv` is in bounds is the clause about `pt`, and nothing checks a page at run time. The
// host fills the table in a loop, and the launch asks it for the clause, of what the device
// holds at that moment.
//
// The rest of the file is what the generator prints today for the same kernel with the
// cell of the clause written as the model's term. By hand, and what the generator is to
// write:
//   contract_5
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
    #[doc = " Load from a cell of `pt` at line 17 of the kernel"]
    pub open spec fn rd_0(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_0_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.pt.id() && i == ((tid as int) / 8int)
    }
    pub open spec fn rd_0_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Load from a cell of `kv` at line 17 of the kernel"]
    pub open spec fn rd_1(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.rd_1_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.kv.id() && i == ((8int * (l.run.grid().stable(self.pt.id(), ((tid as int) / 8int)) as int)) + ((tid as int) % 8int))
    }
    pub open spec fn rd_1_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    #[doc = " Store to a cell of `out` at line 17 of the kernel"]
    pub open spec fn wr_2(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        self.wr_2_at(l, tid) && cp == 0 && bp == 0int && wp == 0int && buf == self.out.id() && i == ((tid as int) + (64int * (l.bidx as int)))
    }
    pub open spec fn wr_2_at(&self, l: Launch, tid: nat) -> bool {
        true
    }
    pub proof fn race_2_2(&self, l: Launch, t1: nat, t2: nat)
        requires l.wf(), self.pre(l), t1 < l.bdim, t2 < l.bdim, t1 != t2, self.wr_2_at(l, t1), self.wr_2_at(l, t2), ((t1 as int) + (64int * (l.bidx as int))) == ((t2 as int) + (64int * (l.bidx as int))), 0int == 0int, (((t1 as int) / 32int) != ((t2 as int) / 32int) || 0int == 0int),
        ensures false, {
        #[verifier::custom_err("data race: the store at line 17 and the store at line 17 can touch the same cell of `out` from two threads in the same phase")]
        assert (false);
    }
    pub proof fn grid_2_2(&self, l1: Launch, t1: nat, l2: Launch, t2: nat)
        requires l1.wf(), l1.other_block(l2), self.pre(l1), self.pre(l2), t1 < l1.bdim, t2 < l2.bdim, self.wr_2_at(l1, t1), self.wr_2_at(l2, t2), ((t1 as int) + (64int * (l1.bidx as int))) == ((t2 as int) + (64int * (l2.bidx as int))),
        ensures false, {
        #[verifier::custom_err("data race between blocks: the store at line 17 and the store at line 17 can touch the same cell of `out` from two blocks, and no barrier orders two blocks")]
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
    let mut r: u32 = 0;
    while r < 8
        invariant r <= 8, pt.len() == 8, !pt.shared() && !kv.shared() && !out.shared(), dev.allocated().contains(pt.id()), dev.allocated().contains(kv.id()), dev.allocated().contains(out.id()), forall | i: int | 0 <= i < r ==> dev.mem(pt.id(), i) < 4,
        decreases 8 - r, {
        dev.upload(&pt, r, (3 * r) % 4);
        r += 1;
    }
    gather::launch(&mut dev, 2, 64, &pt, &kv, &out);
}

} // verus!
