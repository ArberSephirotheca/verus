// V5n  the launch-wide value claimed for a cell of a `__shared__` array  -> rejected
//
//   __global__ void k(int *out) {                              // launched <<<3, 64>>>
//     __shared__ int s[1];
//     int base = s[0];                                         // never written
//     if (base < 1000) out[base + blockIdx.x * blockDim.x + threadIdx.x] = 1;
//   }
//
// V4 with the cell in shared memory. Every block has its own s, so the bases of two blocks
// are unrelated and two blocks can store to one cell of `out`: an inter-block race. The
// contract below hides it by phrasing the base as the launch-wide value
// `run.grid().stable(s, 0)`, with which the two-block obligation verifies. A load is given
// that value only for a GLOBAL location (`grid_quiescent`), so the store cannot be shown to
// lie in the footprint.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct SharedBase {
    pub s: Buf,
    pub out: Buf,
}

impl SharedBase {
    pub open spec fn base(&self, l: Launch) -> int {
        l.run.grid().stable(self.s.id(), 0) as int
    }
}

impl Protocol for SharedBase {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& self.s.shared()  // __shared__ int s[1]
        &&& self.s.id() != self.out.id()
        &&& 1 <= self.s.len()
        &&& 1000 + l.gdim * l.bdim <= self.out.len()
        &&& 1000 + l.gdim * l.bdim <= 0xffff_ffff
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.out.id() && self.base(l) < 1000 && i == self.base(l) + l.bidx * l.bdim + tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.s.id() && i == 0
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl GridProtocol for SharedBase {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        lemma_block_offset(l1.bidx, t1, l2.bidx, t2, l1.bdim);
    }
}

impl Kernel for SharedBase {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let base = self.s.read(0, th);
        if base < 1000 {
            proof {
                assert(th@.launch.bidx * th@.launch.bdim + th@.launch.bdim <= th@.launch.gdim * th@.launch.bdim)
                    by (nonlinear_arith)
                    requires
                        th@.launch.bidx < th@.launch.gdim,
                ;
            }
            let i = base + th.block_idx() * th.block_dim() + tid;
            self.out.write(i, 1, th); //~ ERROR[conformance]
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let s = dev.alloc_shared(1);
    let out = dev.alloc(4096);
    let k = SharedBase { s, out };
    launch_grid(&mut dev, &k, 3, 64);
}

} // verus!
