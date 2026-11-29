// RT14  vacuity probe: B1 (drf-saxpy) with `assert(false)` planted in the kernel body and in
//       the host after the launch  -> both must be rejected
//
// If the kernel's entry state (the hypotheses under which every body is verified) or the
// host's launch were contradictory, these assertions would verify. They do not.
// (race_free is not probed this way: its hypotheses describe a conflict, so for a kernel
// whose footprints never conflict they ARE contradictory. That is the proof, not vacuity.)
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Saxpy {
    pub n: u32,
    pub a: u32,
    pub x: Buf,
    pub y: Buf,
}

impl Protocol for Saxpy {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bidx * l.bdim + l.bdim <= 0xffff_ffff
        &&& self.n <= self.x.len()
        &&& self.n <= self.y.len()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        buf == self.y.id() && i == l.bidx * l.bdim + tid && i < self.n
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        (buf == self.x.id() || buf == self.y.id()) && i == l.bidx * l.bdim + tid && i < self.n
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl GridProtocol for Saxpy {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        lemma_block_offset(l1.bidx, t1, l2.bidx, t2, l1.bdim);
    }
}

impl Kernel for Saxpy {
    fn body(&self, th: &mut Thread<Self>) {
        let i = th.block_idx() * th.block_dim() + th.thread_idx();
        if i < self.n {
            let v = self.a.wrapping_mul(self.x.read(i, th)).wrapping_add(self.y.read(i, th));
            self.y.write(i, v, th);
            assert(false); //~ ERROR[msg:assertion failed]
        }
    }
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(1000);
    let y = dev.alloc(1000);
    let k = Saxpy { n: 1000, a: 3, x, y };
    launch_grid(&mut dev, &k, 4, 256);
    assert(false); //~ ERROR[msg:assertion failed]
}

} // verus!
