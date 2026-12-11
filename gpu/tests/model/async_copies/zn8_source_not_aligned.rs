// ZN8  the source of a copy of 16 bytes starts in the middle of a group of 16 bytes
//      -> rejected [async-align]
//
//   cp_async16_zfill(&s[4 * threadIdx.x], &x[4 * threadIdx.x + 2], in);
//
// PTX: an address that is not a multiple of the access size is undefined behaviour. This is
// the bug of a row offset in a page that is not a multiple of 16 bytes.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct K {
    pub rows: u32,
    pub x: Buf,
    pub out: Buf,
    pub s: Buf,  // __shared__ alignas(16) unsigned s[64]
}

impl Protocol for K {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.gdim == 1
        &&& l.bdim <= 16
        &&& self.s.len() == 64 && self.s.shared()
        &&& 1 <= self.rows && 4 * self.rows + 2 <= self.x.len() && !self.x.shared()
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
        ||| bp == 0 && buf == self.x.id() && (if tid < self.rows { 4 * tid + 2 <= i < 4 * tid + 6 } else { 2 <= i < 6 })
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
        let take = tid < self.rows;
        let j = if take {
            4 * tid + 2
        } else {
            2
        };
        let v = self.s.cp_async16(4 * tid, &self.x, j, take, th); //~ ERROR[async-align]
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
    let x = dev.alloc(10);
    let out = dev.alloc(4);
    let s = dev.alloc_shared(64);
    let k = K { rows: 2, x, out, s };
    launch(&mut dev, &k, 4);
}

} // verus!
