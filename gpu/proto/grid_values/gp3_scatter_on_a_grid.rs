// GP3  indices loaded from memory, on a grid: a precondition about contents that two blocks
// rely on.
//
//   __global__ void scatter(const unsigned *idx, unsigned *out) {   // launched <<<2, 2>>>
//     unsigned g = blockIdx.x * blockDim.x + threadIdx.x;
//     out[idx[g]] = g;
//   }
//
// That two blocks store to different cells holds because the entries of `idx` differ. The
// contract says so about the value every block loads from `idx` (`run.grid().stable`), so
// that the two-block obligation speaks about one array; the host establishes it from what it
// uploaded, because that value is what the cell held at the start (`starts_from`).
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Scatter {
    pub idx: Buf,
    pub out: Buf,
}

pub open spec fn base(l: Launch) -> int {
    (l.bidx * l.bdim) as int
}

impl Scatter {
    /// The value every thread of the launch loads from idx[i].
    pub open spec fn at_idx(&self, l: Launch, i: int) -> int {
        l.run.grid().stable(self.idx.id(), i) as int
    }
}

impl Protocol for Scatter {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.gdim * l.bdim <= self.idx.len() && !self.idx.shared()
        &&& !self.out.shared()
        &&& l.gdim * l.bdim <= 0xffff_ffff
        &&& self.idx.id() != self.out.id()
        &&& forall|i: int| 0 <= i < l.gdim * l.bdim ==> #[trigger] self.at_idx(l, i) < self.out.len()
        &&& forall|i: int, j: int|
            0 <= i < l.gdim * l.bdim && 0 <= j < l.gdim * l.bdim && i != j ==> #[trigger] self.at_idx(l, i)
                != #[trigger] self.at_idx(l, j)
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && bp == 0 && wp == 0 && buf == self.out.id() && i == self.at_idx(l, base(l) + tid)
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && bp == 0 && wp == 0 && buf == self.idx.id() && i == base(l) + tid
    }

    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        bp == 0 && buf == self.out.id() ==> forall|t: nat|
            t < l.bdim && i == #[trigger] self.at_idx(l, base(l) + t) ==> v == base(l) + t
    }

    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        Some(0)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        lemma_in_grid(l, t1);
        lemma_in_grid(l, t2);
    }
}

/// The cell of thread `t` of block `l` lies inside the grid's.
pub proof fn lemma_in_grid(l: Launch, t: nat)
    requires
        l.wf(),
        t < l.bdim,
    ensures
        0 <= base(l) + t < l.gdim * l.bdim,
{
    assert(l.bidx * l.bdim + l.bdim <= l.gdim * l.bdim) by (nonlinear_arith)
        requires
            l.bidx < l.gdim,
    ;
}

impl GridProtocol for Scatter {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        lemma_in_grid(l1, t1);
        lemma_in_grid(l2, t2);
        lemma_block_offset(l1.bidx, t1, l2.bidx, t2, l1.bdim);
        // both blocks load the same array
        assert(self.at_idx(l2, base(l2) + t2) == self.at_idx(l1, base(l2) + t2));
    }
}

impl Kernel for Scatter {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        proof {
            lemma_in_grid(th@.launch, tid as nat);
        }
        let g = th.block_idx() * th.block_dim() + tid;
        let r = self.idx.read(g, th);
        assert(th@.grid_quiescent(self.idx.id(), g as int));
        assert(r as int == self.at_idx(th@.launch, g as int));
        self.out.write(r, g, th);
        proof {
            // the promise for the cell: no other thread of the block has the same entry
            let l = th@.launch;
            assert forall|t: nat| t < l.bdim && r as int == #[trigger] self.at_idx(l, base(l) + t) implies g == base(l) + t by {
                lemma_in_grid(l, t);
            }
        }
    }
}

/// The cell that thread `t` of block `l` stores to, on the device.
pub proof fn scatter_cell(k: Scatter, l: Launch, before: Device, after: Device, t: nat)
    requires
        l.wf(),
        k.pre(l),
        t < l.bdim,
        block_ran(k, l, before, after),
        after.allocated().contains(k.out.id()),
    ensures
        after.mem(k.out.id(), k.at_idx(l, base(l) + t)) == base(l) + t,
{
    let i = k.at_idx(l, base(l) + t);
    lemma_in_grid(l, t);
    assert(k.wr(l, 0, 0, 0, t, k.out.id(), i));
    assert forall|t2: nat, q2: nat| t2 < l.bdim && t2 != t implies !#[trigger] k.wr(l, 0, 0, q2, t2, k.out.id(), i) by {
        lemma_in_grid(l, t2);
    }
    assert(sole_writer(k, l, 0, 0, t, k.out.id(), i));
    assert(step(k, l, 0, 0, k.out.id(), i));
    lemma_owner_alone(k, l, 0, 0, 0, t, k.out.id(), i);
}

pub fn host() {
    let mut dev = Device::new();
    let idx = dev.alloc(4);
    let out = dev.alloc(4);
    dev.upload(&idx, 0, 2);
    dev.upload(&idx, 1, 0);
    dev.upload(&idx, 2, 3);
    dev.upload(&idx, 3, 1);
    let k = Scatter { idx, out };
    let ghost before = dev;
    assert forall|l: Launch| l.gdim == 2 && l.bidx < 2 && l.bdim == 2 && l.cdim == 1 && starts_from(l, dev) implies #[trigger] k.pre(
        l,
    ) by {
        assert(k.at_idx(l, 0) == 2 && k.at_idx(l, 1) == 0 && k.at_idx(l, 2) == 3 && k.at_idx(l, 3) == 1);
    }
    let run = launch_grid_v(&mut dev, &k, 2, 2);
    proof {
        let l0 = block_of(run@, 2, 0, 2);
        let l1 = block_of(run@, 2, 1, 2);
        assert(k.at_idx(l0, 0) == 2);
        assert(k.at_idx(l1, 3) == 1);
        scatter_cell(k, l0, before, dev, 0);  // out[idx[0]] == 0
        scatter_cell(k, l1, before, dev, 1);  // out[idx[3]] == 3
    }
    let a = dev.download(&k.out, 2);
    let b = dev.download(&k.out, 1);
    assert(a == 0);
    assert(b == 3);
}

} // verus!
