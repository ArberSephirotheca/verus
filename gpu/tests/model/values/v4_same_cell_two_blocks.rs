// V4  two blocks load one global cell and get one value  -> verifies
//
//   __global__ void k(const int *hdr, int *out) {             // launched <<<3, 64>>>
//     int base = hdr[0];
//     if (base < 1000) out[base + blockIdx.x * blockDim.x + threadIdx.x] = 1;
//   }
//
// A DATA-DEPENDENT footprint on a grid. hdr[0] is global and nobody writes it, so every
// thread of every block loads the value the cell has for the whole launch,
// `run.grid().stable(hdr, 0)`. Two blocks of one launch have the same `run.grid()`
// (`Launch::other_block`), so in the two-block obligation both bases are the same number and
// the indices differ by the block offset.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Based {
    pub hdr: Buf,
    pub out: Buf,
}

impl Based {
    /// The value every thread loads from hdr[0].
    pub open spec fn base(&self, l: Launch) -> int {
        l.run.grid().stable(self.hdr.id(), 0) as int
    }
}

impl Protocol for Based {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& self.hdr.id() != self.out.id()
        &&& !self.hdr.shared()
        &&& 1 <= self.hdr.len()
        &&& 1000 + l.gdim * l.bdim <= self.out.len()
        &&& 1000 + l.gdim * l.bdim <= 0xffff_ffff
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.out.id() && self.base(l) < 1000 && i == self.base(l) + l.bidx * l.bdim + tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.hdr.id() && i == 0
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl GridProtocol for Based {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        lemma_block_offset(l1.bidx, t1, l2.bidx, t2, l1.bdim);
    }
}

impl Kernel for Based {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let base = self.hdr.read(0, th);
        assert(th@.grid_quiescent(self.hdr.id(), 0));
        if base < 1000 {
            proof {
                // the block's cells lie below the end of the grid's
                assert(th@.launch.bidx * th@.launch.bdim + th@.launch.bdim <= th@.launch.gdim * th@.launch.bdim)
                    by (nonlinear_arith)
                    requires
                        th@.launch.bidx < th@.launch.gdim,
                ;
            }
            let i = base + th.block_idx() * th.block_dim() + tid;
            self.out.write(i, 1, th);
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let hdr = dev.alloc(1);
    let out = dev.alloc(4096);
    let k = Based { hdr, out };
    launch_grid(&mut dev, &k, 3, 64);
}

} // verus!
