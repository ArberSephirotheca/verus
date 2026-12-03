// GP1  every block rotates its own slice; the host knows all of `out`.
//
//   __global__ void rotate(const unsigned *x, unsigned *out) {      // launched <<<2, 2>>>
//     __shared__ unsigned s[64];
//     unsigned base = blockIdx.x * blockDim.x;
//     s[threadIdx.x] = x[base + threadIdx.x];
//     __syncthreads();
//     out[base + threadIdx.x] = s[(threadIdx.x + 1) % blockDim.x];
//   }
//
// The kernel's contract is that of the one-block kernel (p1_staged.rs) with the block's
// offset in the indices. What is new is on the host's side: the launch tells it, block by
// block, what the block's own view of memory ends with, and that the device holds that in
// every cell that no other block may store to. That a block is alone with the cells it
// stores to is Condition 1 between blocks (`lemma_owner_alone`).
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Rotate {
    pub x: Buf,
    pub out: Buf,
    pub s: Buf,  // __shared__ unsigned s[64]
}

/// The index of the block's first cell.
pub open spec fn base(l: Launch) -> int {
    (l.bidx * l.bdim) as int
}

impl Rotate {
    /// What `x[i]` held when the launch started.
    pub open spec fn x0(&self, l: Launch, i: int) -> u32 {
        l.run.at(self.x.id(), i, 0, 0)
    }
}

impl Protocol for Rotate {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim <= 64
        &&& self.s.len() == 64 && self.s.shared()
        &&& l.gdim * l.bdim <= self.x.len() && !self.x.shared()
        &&& l.gdim * l.bdim <= self.out.len() && !self.out.shared()
        &&& l.gdim * l.bdim <= 0xffff_ffff
        &&& self.x.id() != self.out.id()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp == 0 && bp == 0 && wp == 0 && buf == self.s.id() && i == tid
        ||| cp == 0 && bp == 1 && wp == 0 && buf == self.out.id() && i == base(l) + tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp == 0 && bp == 0 && wp == 0 && buf == self.x.id() && i == base(l) + tid
        ||| cp == 0 && bp == 1 && wp == 0 && buf == self.s.id() && i == (tid + 1) % l.bdim
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![BlockEv::Sync]
    }

    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        &&& bp == 0 && buf == self.s.id() ==> v == self.x0(l, base(l) + i)
        &&& bp == 1 && buf == self.out.id() ==> v == self.x0(l, base(l) + (i - base(l) + 1) % (l.bdim as int))
    }

    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        Some(1)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl GridProtocol for Rotate {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        lemma_block_offset(l1.bidx, t1, l2.bidx, t2, l1.bdim);
    }
}

impl Kernel for Rotate {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let n = th.block_dim();
        proof {
            // the block's cells lie below the end of the grid's
            assert(th@.launch.bidx * th@.launch.bdim + th@.launch.bdim <= th@.launch.gdim * th@.launch.bdim)
                by (nonlinear_arith)
                requires
                    th@.launch.bidx < th@.launch.gdim,
            ;
        }
        let b0 = th.block_idx() * n;
        let v = self.x.read(b0 + tid, th);
        self.s.write(tid, v, th);
        th.sync_threads();

        let j = (tid + 1) % n;
        proof {
            let l = th@.launch;
            assert(self.wr(l, 0, 0, 0, j as nat, self.s.id(), j as int));
            assert(sole_writer(*self, l, 0, 0, j as nat, self.s.id(), j as int));
        }
        th.left_phase(Ghost(0), Ghost(self.s.id()), Ghost(j as int));
        let w = self.s.read(j, th);
        self.out.write(b0 + tid, w, th);
    }
}

/// What block `l` leaves in its cell `t` of `out`, in its own view.
pub proof fn rotate_view(k: Rotate, l: Launch, t: int)
    requires
        l.wf(),
        k.pre(l),
        0 <= t < l.bdim,
        step(k, l, 0, 1, k.out.id(), base(l) + t),
    ensures
        l.run.at(k.out.id(), base(l) + t, 0, 2) == k.x0(l, base(l) + (t + 1) % (l.bdim as int)),
{
    assert(k.wr(l, 0, 1, 0, t as nat, k.out.id(), base(l) + t));
    assert(sole_writer(k, l, 0, 1, t as nat, k.out.id(), base(l) + t));
}

/// The same for the device: the block is alone with the cell.
pub proof fn rotate_cell(k: Rotate, l: Launch, before: Device, after: Device, t: int)
    requires
        l.wf(),
        k.pre(l),
        0 <= t < l.bdim,
        block_ran(k, l, before, after),
        before.allocated().contains(k.x.id()),
        after.allocated().contains(k.out.id()),
    ensures
        after.mem(k.out.id(), base(l) + t) == before.mem(k.x.id(), base(l) + (t + 1) % (l.bdim as int)),
{
    rotate_view(k, l, t);
    assert(k.wr(l, 0, 1, 0, t as nat, k.out.id(), base(l) + t));
    lemma_owner_alone(k, l, 0, 1, 0, t as nat, k.out.id(), base(l) + t);
    assert(k.x0(l, base(l) + (t + 1) % (l.bdim as int)) == before.mem(k.x.id(), base(l) + (t + 1) % (l.bdim as int)));
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(4);
    let out = dev.alloc(4);
    let s = dev.alloc_shared(64);
    dev.upload(&x, 0, 10);
    dev.upload(&x, 1, 11);
    dev.upload(&x, 2, 12);
    dev.upload(&x, 3, 13);
    let k = Rotate { x, out, s };
    let ghost before = dev;
    let run = launch_grid_v(&mut dev, &k, 2, 2);
    proof {
        let l0 = block_of(run@, 2, 0, 2);
        let l1 = block_of(run@, 2, 1, 2);
        rotate_cell(k, l0, before, dev, 0);  // out[0] == x[1]
        rotate_cell(k, l1, before, dev, 1);  // out[3] == x[2]
    }
    let a = dev.download(&k.out, 0);
    let b = dev.download(&k.out, 3);
    assert(a == 11);
    assert(b == 12);
}

} // verus!
