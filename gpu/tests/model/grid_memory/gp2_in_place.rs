// GP2  a buffer that the kernel loads and stores to, on a grid.
//
//   __global__ void add(const unsigned *x, unsigned *y) {           // launched <<<2, 2>>>
//     unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
//     y[i] = y[i] + x[i];
//   }
//
// The promise speaks about what y[i] held at the start, and a block's view starts from the
// device's contents in every global cell, also in the cells the block stores to. `x` is
// stored to by nobody, so the device holds in it what it held.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Add {
    pub x: Buf,
    pub y: Buf,
}

pub open spec fn base(l: Launch) -> int {
    (l.bidx * l.bdim) as int
}

pub open spec fn wadd(a: u32, b: u32) -> u32 {
    a.wrapping_add(b)
}

impl Protocol for Add {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.gdim * l.bdim <= self.x.len() && !self.x.shared()
        &&& l.gdim * l.bdim <= self.y.len() && !self.y.shared()
        &&& l.gdim * l.bdim <= 0xffff_ffff
        &&& self.x.id() != self.y.id()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && bp == 0 && wp == 0 && buf == self.y.id() && i == base(l) + tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && bp == 0 && wp == 0 && buf == self.x.id() && i == base(l) + tid
    }

    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        bp == 0 && buf == self.y.id() ==> v == wadd(l.run.at(self.y.id(), i, 0, 0), l.run.at(self.x.id(), i, 0, 0))
    }

    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        Some(0)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl GridProtocol for Add {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        lemma_block_offset(l1.bidx, t1, l2.bidx, t2, l1.bdim);
    }
}

impl Kernel for Add {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        proof {
            assert(th@.launch.bidx * th@.launch.bdim + th@.launch.bdim <= th@.launch.gdim * th@.launch.bdim)
                by (nonlinear_arith)
                requires
                    th@.launch.bidx < th@.launch.gdim,
            ;
        }
        let i = th.block_idx() * th.block_dim() + tid;
        let a = self.y.read(i, th);
        let b = self.x.read(i, th);
        self.y.write(i, a.wrapping_add(b), th);
    }
}

/// y[base + t] after the launch, on the device.
pub proof fn add_cell(k: Add, l: Launch, before: Device, after: Device, t: int)
    requires
        l.wf(),
        k.pre(l),
        0 <= t < l.bdim,
        block_ran(k, l, before, after),
        before.allocated().contains(k.x.id()),
        before.allocated().contains(k.y.id()),
        after.allocated().contains(k.y.id()),
    ensures
        after.mem(k.y.id(), base(l) + t) == wadd(before.mem(k.y.id(), base(l) + t), before.mem(k.x.id(), base(l) + t)),
{
    let i = base(l) + t;
    assert(k.wr(l, 0, 0, 0, t as nat, k.y.id(), i));
    assert(sole_writer(k, l, 0, 0, t as nat, k.y.id(), i));
    assert(step(k, l, 0, 0, k.y.id(), i));
    lemma_owner_alone(k, l, 0, 0, 0, t as nat, k.y.id(), i);
    assert(l.run.at(k.y.id(), i, 0, 0) == before.mem(k.y.id(), i));
    assert(l.run.at(k.x.id(), i, 0, 0) == before.mem(k.x.id(), i));
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(4);
    let y = dev.alloc(4);
    dev.upload(&x, 0, 1);
    dev.upload(&x, 1, 2);
    dev.upload(&x, 2, 3);
    dev.upload(&x, 3, 4);
    dev.upload(&y, 0, 10);
    dev.upload(&y, 1, 20);
    dev.upload(&y, 2, 30);
    dev.upload(&y, 3, 40);
    let k = Add { x, y };
    let ghost before = dev;
    let run = launch_grid_v(&mut dev, &k, 2, 2);
    proof {
        let l0 = block_of(run@, 2, 0, 2);
        let l1 = block_of(run@, 2, 1, 2);
        add_cell(k, l0, before, dev, 1);  // y[1]
        add_cell(k, l1, before, dev, 0);  // y[2]
        // nobody stores to x
        assert(never_writes(k, l0, k.x.id(), 3));
        assert(never_writes(k, l1, k.x.id(), 3));
    }
    let a = dev.download(&k.y, 1);
    let b = dev.download(&k.y, 2);
    let c = dev.download(&k.x, 3);
    assert(a == 22);
    assert(b == 33);
    assert(c == 4);
}

} // verus!
