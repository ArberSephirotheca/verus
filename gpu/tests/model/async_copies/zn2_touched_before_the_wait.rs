// ZN2  the thread loads from, and stores to, the destination of its copy before it has
//      waited for it, also where the copy carries zero
//      -> rejected [async-in-flight]
//
//   cp_async_zfill(&s[threadIdx.x], &x[in ? threadIdx.x : 0], in);
//   cp_async_commit();
//   unsigned r = s[threadIdx.x];          // the zero may not have landed
//   s[threadIdx.x] = 7;                   // and may land after this store
//   cp_async_wait<0>();
//
// A copy that fills with zero is in flight like any other.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct K {
    pub n: u32,
    pub x: Buf,
    pub out: Buf,
    pub s: Buf,  // __shared__ unsigned s[64]
}

impl Protocol for K {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.gdim == 1
        &&& l.bdim <= 64
        &&& self.s.len() == 64 && self.s.shared()
        &&& 1 <= self.n <= self.x.len() && !self.x.shared()
        &&& l.bdim <= self.out.len() && !self.out.shared()
        &&& self.x.id() != self.out.id()
    }

    open spec fn async_copies(&self) -> bool {
        true
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| bp == 0 && buf == self.s.id() && i == tid
        ||| bp == 1 && wp == 0 && buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| bp == 0 && buf == self.x.id() && i == (if tid < self.n { tid as int } else { 0 })
        ||| bp == 1 && wp == 0 && buf == self.s.id() && i == (tid + 1) % l.bdim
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
        let take = tid < self.n;
        let j = if take {
            tid
        } else {
            0
        };
        let v = self.s.cp_async_zfill(tid, &self.x, j, take, th);
        th.cp_async_commit();
        let r0 = self.s.read(tid, th); //~ ERROR[async-in-flight]
        self.s.write(tid, 7, th); //~ ERROR[async-in-flight]
        th.cp_async_wait(0);
        assert(th.flights() =~= Map::<(nat, int), Flight>::empty());
        th.sync_threads();
        let r = self.s.read((tid + 1) % n, th);
        self.out.write(tid, r, th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(2);
    let out = dev.alloc(4);
    let s = dev.alloc_shared(64);
    let k = K { n: 2, x, out, s };
    launch(&mut dev, &k, 4);
}

} // verus!
