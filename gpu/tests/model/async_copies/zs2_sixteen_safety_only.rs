// ZS2  one copy of 16 bytes per thread, checked for safety only: the kernel that the
//      rejected items ZN8 to ZN12 change in one place each.
//
//   __global__ void rows(unsigned rows, const unsigned *x, unsigned *out) {   // one block of <= 16 threads
//     __shared__ alignas(16) unsigned s[64];
//     bool in = threadIdx.x < rows;                       // x has `rows` rows of four cells
//     // cp.async.cg.shared.global [s + 4t], [x + (in ? 4t : 0)], 16, (in ? 16 : 0)
//     cp_async16_zfill(&s[4 * threadIdx.x], &x[in ? 4 * threadIdx.x : 0], in);
//     cp_async_commit();
//     cp_async_wait<0>();
//     __syncthreads();
//     out[threadIdx.x] = s[(4 * threadIdx.x + 5) % (4 * blockDim.x)];
//   }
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
        &&& 1 <= self.rows && 4 * self.rows <= self.x.len() && !self.x.shared()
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
        ||| bp == 0 && buf == self.x.id() && (if tid < self.rows { 4 * tid <= i < 4 * tid + 4 } else { 0 <= i < 4 })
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
            4 * tid
        } else {
            0
        };
        let v = self.s.cp_async16(4 * tid, &self.x, j, take, th);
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
    let x = dev.alloc(8);
    let out = dev.alloc(4);
    let s = dev.alloc_shared(64);
    let k = K { rows: 2, x, out, s };
    launch(&mut dev, &k, 4);
}

} // verus!
