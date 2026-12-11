// ZP2  a tile fetch: each thread copies rows of 16 bytes in a loop, with zero fill beyond the
//      rows that the source holds, and the host learns what the tile holds.
//
//   __global__ void fetch(unsigned rows, const unsigned *x, unsigned *out) {   // one block of <= 8 threads
//     __shared__ alignas(16) unsigned s[64];                // a tile of 16 rows of four cells
//     for (unsigned r = 0; r < 2; ++r) {                    // two rows per thread
//       unsigned g = 2 * threadIdx.x + r;                   // the row of the tile
//       bool in = g < rows;                                 // x has `rows` >= 1 rows
//       // cp.async.cg.shared.global [s + 4g], [x + (in ? 4g : 0)], 16, (in ? 16 : 0)
//       cp_async16_zfill(&s[4 * g], &x[in ? 4 * g : 0], in);
//     }
//     cp_async_commit();
//     cp_async_wait<0>();
//     __syncthreads();
//     out[threadIdx.x] = s[(8 * threadIdx.x + 9) % (8 * blockDim.x)];   // a cell that another thread fetched
//   }
//
// The shape of the fetch of a key/value tile in the attention kernel this port aims at
// first: every thread issues several copies of 16 bytes without a barrier in between, one
// group, one wait. What the thread has in flight after `r` rounds is a family of copies, and
// the invariant of the loop says which (`fetching`). A row beyond the sequence is filled with
// zeros, and its copy names row 0 of the source.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Fetch {
    pub rows: u32,
    pub x: Buf,
    pub out: Buf,
    pub s: Buf,  // __shared__ alignas(16) unsigned s[64]
}

impl Fetch {
    /// What `x[i]` held when the launch started.
    pub open spec fn x0(&self, l: Launch, i: int) -> u32 {
        l.run.at(self.x.id(), i, 0, 0)
    }

    /// The cell of `x` that the copy to cell `c` of the tile names: the same cell, or the
    /// cell of row 0 in the same column beyond the rows of `x`.
    pub open spec fn named(&self, c: int) -> int {
        if c / 4 < self.rows {
            c
        } else {
            c % 4
        }
    }

    /// What cell `c` of the tile holds after the fetch: the cell of `x`, or zero beyond its rows.
    pub open spec fn staged(&self, l: Launch, c: int) -> u32 {
        if c / 4 < self.rows {
            self.x0(l, c)
        } else {
            0
        }
    }

    /// The cell of the tile that thread `tid` loads from after the barrier.
    pub open spec fn seen(l: Launch, tid: int) -> int {
        (8 * tid + 9) % (8 * l.bdim as int)
    }

    /// The copies that thread `tid` has in flight after `r` rounds of its loop: one to each
    /// cell of its first `r` rows, in the open group (`group`: `None`) or in the group that
    /// the commit made of them.
    pub open spec fn fetching(&self, f: Map<(nat, int), Flight>, l: Launch, tid: int, r: int, group: Option<nat>) -> bool {
        &&& forall|d: (nat, int)| #[trigger] f.contains_key(d) <==> d.0 == self.s.id() && 8 * tid <= d.1 < 8 * tid + 4 * r
        &&& forall|d: (nat, int)| #[trigger]
            f.contains_key(d) ==> f[d] == Flight { src: self.x.id(), at: self.named(d.1), value: self.staged(l, d.1), group: group }
    }
}

impl Protocol for Fetch {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.gdim == 1
        &&& 1 <= l.bdim <= 8
        &&& self.s.len() == 64 && self.s.shared()
        &&& 1 <= self.rows && 4 * self.rows <= self.x.len() && !self.x.shared()
        &&& l.bdim <= self.out.len() && !self.out.shared()
        &&& self.x.id() != self.out.id()
    }

    open spec fn async_copies(&self) -> bool {
        true
    }

    // the two rows of the tile that the thread fetches, in every warp phase of the block phase
    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp == 0 && bp == 0 && buf == self.s.id() && 8 * tid <= i < 8 * tid + 8
        ||| cp == 0 && bp == 1 && wp == 0 && buf == self.out.id() && i == tid
    }

    // and the cells of `x` that its copies name
    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp == 0 && bp == 0 && buf == self.x.id() && exists|c: int| 8 * tid <= c < 8 * tid + 8 && i == #[trigger] self.named(c)
        ||| cp == 0 && bp == 1 && wp == 0 && buf == self.s.id() && i == Self::seen(l, tid as int)
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![BlockEv::Sync]
    }

    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        &&& bp == 0 && buf == self.s.id() ==> v == self.staged(l, i)
        &&& bp == 1 && buf == self.out.id() ==> v == self.staged(l, Self::seen(l, i))
    }

    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        Some(1)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Fetch {
    #[verifier::loop_isolation(false)]
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let n = th.block_dim();
        // phase 0: two copies of 16 bytes, one group
        let mut r: u32 = 0;
        while r < 2
            invariant
                r <= 2,
                th@ == old(th)@,
                th.stores() == old(th).stores(),
                self.fetching(th.flights(), th@.launch, tid as int, r as int, None),
            decreases 2 - r,
        {
            let g = 2 * tid + r;
            let take = g < self.rows;
            let j = if take {
                4 * g
            } else {
                0
            };
            proof {
                // the four cells of `x` that the copy names are in the read footprint
                assert forall|c: int| 4 * g <= c < 4 * g + 4 implies #[trigger] self.rd(th@.launch, 0, 0, th@.wphase, tid as nat, self.x.id(), self.named(c)) by {
                    assert(8 * tid <= c < 8 * tid + 8);
                }
                assert(self.named(4 * g) == j && self.named(4 * g + 1) == j + 1 && self.named(4 * g + 2) == j + 2 && self.named(4 * g + 3) == j + 3);
            }
            let v = self.s.cp_async16(4 * g, &self.x, j, take, th);
            r += 1;
        }
        th.cp_async_commit();
        assert(self.fetching(th.flights(), th@.launch, tid as int, 2, Some(0nat)));
        th.cp_async_wait(0);
        assert(th.flights() =~= Map::<(nat, int), Flight>::empty());
        th.sync_threads();

        // phase 1: s[p] was stored by a copy of thread p / 8 alone, which promised its value
        let p = (8 * tid + 9) % (8 * n);
        proof {
            let l = th@.launch;
            assert(self.wr(l, 0, 0, 0, (p / 8) as nat, self.s.id(), p as int));
            assert(sole_writer(*self, l, 0, 0, (p / 8) as nat, self.s.id(), p as int));
        }
        th.left_phase(Ghost(0), Ghost(self.s.id()), Ghost(p as int));
        let w = self.s.read(p, th);
        assert(w == self.staged(th@.launch, p as int));
        self.out.write(tid, w, th);
    }
}

/// What the launch leaves in `out`, from the facts `launch_v` gives about the run.
pub proof fn fetch_post(k: Fetch, l: Launch, i: int)
    requires
        l.wf(),
        k.pre(l),
        0 <= i < l.bdim,
        step(k, l, 0, 1, k.out.id(), i),
    ensures
        l.run.at(k.out.id(), i, 0, 2) == k.staged(l, Fetch::seen(l, i)),
{
    assert(k.wr(l, 0, 1, 0, i as nat, k.out.id(), i));
    assert(sole_writer(k, l, 0, 1, i as nat, k.out.id(), i));
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(12);  // three rows
    let out = dev.alloc(4);
    let s = dev.alloc_shared(64);
    dev.upload(&x, 1, 10);
    dev.upload(&x, 9, 90);
    dev.upload(&out, 1, 99);
    let k = Fetch { rows: 3, x, out, s };
    let run = launch_v(&mut dev, &k, 4);  // four threads: a tile of eight rows, five of them beyond `x`
    proof {
        let l = Launch { gdim: 1, bidx: 0, bdim: 4, cdim: 1, run: run@ };
        fetch_post(k, l, 0);
        fetch_post(k, l, 1);
        fetch_post(k, l, 3);
        // the cells that threads 0, 1 and 3 load from (a remainder by `8 * l.bdim` has to be worked out)
        assert(9int % (8 * l.bdim as int) == 9 && 17int % (8 * l.bdim as int) == 17 && 33int % (8 * l.bdim as int) == 1) by (nonlinear_arith)
            requires
                l.bdim == 4,
        ;
        assert(Fetch::seen(l, 0) == 9 && Fetch::seen(l, 1) == 17 && Fetch::seen(l, 3) == 1);
    }
    let a = dev.download(&k.out, 0);
    let b = dev.download(&k.out, 1);
    let c = dev.download(&k.out, 3);
    assert(a == 90);  // out[0] == s[9] == x[9], which thread 1 fetched (row 2)
    assert(b == 0);  // out[1] == s[17]: row 4, which thread 2 filled with zeros
    assert(c == 10);  // out[3] == s[1] == x[1], which thread 0 fetched (row 0)
}

} // verus!
