// ZN10  the source ends inside the 16 bytes that a copy takes
//       -> rejected [bounds]
//
//   // x has `cells` cells, and `cells` need not be a multiple of four
//   cp_async16_zfill(&s[4 * threadIdx.x], &x[in ? 4 * threadIdx.x : 0], 4 * threadIdx.x < cells);
//
// The copy of the last group loads past the end of `x`.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct K {
    pub cells: u32,
    pub x: Buf,
    pub out: Buf,
    pub s: Buf,  // __shared__ alignas(16) unsigned s[64]
}

impl Protocol for K {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.gdim == 1
        &&& l.bdim <= 16
        &&& self.s.len() == 64 && self.s.shared()
        &&& 4 <= self.cells <= self.x.len() && !self.x.shared()
        &&& l.bdim <= self.out.len() && !self.out.shared()
        &&& self.x.id() != self.out.id()
    }

    open spec fn async_copies(&self) -> bool {
        true
    }

    // the row of `s` that the thread fetches
    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| bp == 0 && buf == self.s.id() && 4 * tid <= i < 4 * tid + 4
        ||| bp == 1 && wp == 0 && buf == self.out.id() && i == tid
    }

    // the row of `x` that its copy names: its own, or row 0 beyond `x`
    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| bp == 0 && buf == self.x.id() && (if 4 * tid < self.cells { 4 * tid <= i < 4 * tid + 4 } else { 0 <= i < 4 })
        ||| bp == 1 && wp == 0 && buf == self.s.id() && i == (4 * tid + 5) % (4 * l.bdim)
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![BlockEv::Sync]
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for K {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let n = th.block_dim();
        let take = 4 * tid < self.cells;
        let j = if take {
            4 * tid
        } else {
            0
        };
        let v = self.s.cp_async16(4 * tid, &self.x, j, take, th); //~ ERROR[bounds]
        th.cp_async_commit();
        th.cp_async_wait(0);
        assert(th.flights() =~= Map::<(nat, int), Flight>::empty());
        th.sync_threads();
        let r = self.s.read((4 * tid + 5) % (4 * n), th);
        self.out.write(tid, r, th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(6);
    let out = dev.alloc(4);
    let s = dev.alloc_shared(64);
    let k = K { cells: 6, x, out, s };
    launch(&mut dev, &k, 4);
}

} // verus!
