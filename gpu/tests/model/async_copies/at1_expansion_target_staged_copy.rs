// AT1  a target for the kernel syntax, written by hand: what the expansion is to write for a
// kernel that stages its input through shared memory with an asynchronous copy.
//
// The author writes the kernel, with the copy as in CUDA, and nothing else:
//
//   kernel fn rotate(x: &Buf, out: &Buf)
//       requires
//           block_dim() <= 64,
//           grid_dim() * block_dim() <= x.len(),
//           grid_dim() * block_dim() <= out.len(),
//           grid_dim() * block_dim() <= u32::MAX,
//   {
//       let s = shared_buf(64);
//       let base = block_idx() * block_dim();
//       cp_async(&s[thread_idx()], &x[base + thread_idx()]);
//       cp_async_commit();
//       cp_async_wait(0);
//       sync_threads();
//       out[base + thread_idx()] = s[(thread_idx() + 1) % block_dim()];
//   }
//
// and a host that calls `rotate::launch(&mut dev, 2, 2, &x, &out)` knows afterwards what it
// knows of the kernel with a load and a store in place of the copy (GT1 of
// gpu/tests/model/grid_memory):
//
//   out[b * block_dim + t] == x[b * block_dim + (t + 1) % block_dim]      (x as it was before)
//
// What differs from GT1, all of it marked "copy":
//   async_copies   the kernel says that it issues copies;
//   store_s, load_x   the two cells of the copy are declared from the block phase of the issue
//                  to the block phase of the wait (here one phase), in every warp phase: the
//                  specification functions do not mention `wp`;
//   the body       the three calls. The store of the copy is the thread's at the wait, with
//                  the value the copy took at the issue, so the promise of the phase is
//                  proved before the barrier as for a store.
// Everything else is GT1's text.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

#[allow(non_camel_case_types)]
pub struct rotate<'a> {
    pub x: &'a Buf,
    pub out: &'a Buf,
    pub s: &'a Buf,
}

/// The index of the block's first cell.
pub open spec fn base(l: Launch) -> int {
    (l.bidx * l.bdim) as int
}

/// The index of cell `t` of block `b` (a name, so that it can be a trigger).
pub open spec fn cell(b: nat, t: nat, bdim: nat) -> int {
    (b * bdim + t) as int
}

impl<'a> rotate<'a> {
    // ---- as today: the launch contract
    pub open spec fn contract(launch: Launch, x: &Buf, out: &Buf) -> bool {
        &&& launch.bdim <= 64
        &&& launch.gdim * launch.bdim <= x.len()
        &&& launch.gdim * launch.bdim <= out.len()
        &&& launch.gdim * launch.bdim <= 0xffff_ffff
    }

    // ---- as today: one specification function per access
    // copy: the source, from the phase of the issue to the phase of the wait, in every warp phase
    pub open spec fn load_x(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && 0 <= bp <= 0 && buf == self.x.id() && i == base(l) + tid
    }

    // copy: the destination, likewise
    pub open spec fn store_s(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && 0 <= bp <= 0 && buf == self.s.id() && i == tid
    }

    pub open spec fn load_s(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && bp == 1 && wp == 0 && buf == self.s.id() && i == (tid + 1) % l.bdim
    }

    pub open spec fn store_out(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && bp == 1 && wp == 0 && buf == self.out.id() && i == base(l) + tid
    }

    // ---- new: the value each store leaves, as a function of the storing thread
    pub open spec fn value_s(&self, l: Launch, tid: nat) -> u32 {
        l.run.grid().stable(self.x.id(), base(l) + tid)
    }

    pub open spec fn value_out(&self, l: Launch, tid: nat) -> u32 {
        l.run.at(self.s.id(), ((tid + 1) % l.bdim) as int, 0, 1)
    }

    // ---- new: a store is the only one to its cell in its block phase
    pub proof fn alone_s(&self, l: Launch, t: nat)
        requires
            l.wf(),
            self.pre(l),
            t < l.bdim,
        ensures
            sole_writer(*self, l, 0, 0, t, self.s.id(), t as int),
    {
        let (buf, i) = (self.s.id(), t as int);
        assert(self.wr(l, 0, 0, 0, t, buf, i));
        assert forall|t2: nat, q2: nat| t2 < l.bdim && t2 != t implies !#[trigger] self.wr(l, 0, 0, q2, t2, buf, i) by {
            if self.wr(l, 0, 0, q2, t2, buf, i) {
                self.race_free(l, t, 0, 0, 0, t2, 0, 0, q2, buf, i);
            }
        }
    }

    pub proof fn alone_out(&self, l: Launch, t: nat)
        requires
            l.wf(),
            self.pre(l),
            t < l.bdim,
        ensures
            sole_writer(*self, l, 0, 1, t, self.out.id(), base(l) + t),
    {
        let (buf, i) = (self.out.id(), base(l) + t);
        assert(self.wr(l, 0, 1, 0, t, buf, i));
        assert forall|t2: nat, q2: nat| t2 < l.bdim && t2 != t implies !#[trigger] self.wr(l, 0, 1, q2, t2, buf, i) by {
            if self.wr(l, 0, 1, q2, t2, buf, i) {
                self.race_free(l, t, 0, 1, 0, t2, 0, 1, q2, buf, i);
            }
        }
    }

    // ---- new: a cell of `out` on the device after the launch, in terms of the device before
    pub proof fn cell_out(&self, l: Launch, before: Device, after: Device, t: nat)
        requires
            l.wf(),
            self.pre(l),
            t < l.bdim,
            block_ran(*self, l, before, after),
            before.allocated().contains(self.x.id()),
            after.allocated().contains(self.out.id()),
        ensures
            after.mem(self.out.id(), base(l) + t) == before.mem(self.x.id(), base(l) + (t + 1) % l.bdim),
    {
        // the store to `out` of thread t, in the last phase
        self.alone_out(l, t);
        assert(self.store_out(l, 0, 1, 0, t, self.out.id(), base(l) + t));
        assert(step(*self, l, 0, 1, self.out.id(), base(l) + t));
        // its value is a load from `s`, in a cell that thread j stored to in the phase before
        let j = ((t + 1) % l.bdim) as nat;
        self.alone_s(l, j);
        assert(self.store_s(l, 0, 0, 0, j, self.s.id(), j as int));
        assert(step(*self, l, 0, 0, self.s.id(), j as int));
        // the block is alone with the cell of `out`
        lemma_owner_alone(*self, l, 0, 1, 0, t, self.out.id(), base(l) + t);
    }

    // ---- as today, with a postcondition: the launch
    pub fn launch(dev: &mut Device, grid_dim: u32, block_dim: u32, x: &'a Buf, out: &'a Buf)
        requires
            0 < grid_dim,
            0 < block_dim <= 1024,
            old(dev).allocated().contains(x.id()),
            old(dev).allocated().contains(out.id()),
            !x.shared(),
            !out.shared(),
            x.id() != out.id(),
            forall|l: Launch|
                l.gdim == grid_dim && l.bidx < grid_dim && l.bdim == block_dim && l.cdim == 1 ==> #[trigger] Self::contract(
                    l,
                    x,
                    out,
                ),
        ensures
            forall|id: nat| old(dev).allocated().contains(id) ==> #[trigger] final(dev).allocated().contains(id),
            forall|b: nat, t: nat|
                b < grid_dim && t < block_dim ==> final(dev).mem(out.id(), #[trigger] cell(b, t, block_dim as nat)) == old(
                    dev,
                ).mem(x.id(), b * block_dim + (t + 1) % (block_dim as nat)),
    {
        let ghost at_call = *dev;
        let s = dev.alloc_shared(64);
        let k = rotate { x, out, s: &s };
        let ghost before = *dev;
        let run = launch_grid_v(dev, &k, grid_dim, block_dim);
        proof {
            assert forall|b: nat, t: nat| b < grid_dim && t < block_dim implies dev.mem(
                out.id(),
                #[trigger] cell(b, t, block_dim as nat),
            ) == at_call.mem(x.id(), b * block_dim + (t + 1) % (block_dim as nat)) by {
                let l = block_of(run@, grid_dim as nat, b, block_dim as nat);
                k.cell_out(l, before, *dev, t);
            }
        }
    }
}

impl<'a> Protocol for rotate<'a> {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& Self::contract(l, self.x, self.out)
        &&& self.x.id() != self.out.id()
        &&& self.s.len() == 64 && self.s.shared()
        &&& !self.x.shared() && !self.out.shared()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| self.store_s(l, cp, bp, wp, tid, buf, i)
        ||| self.store_out(l, cp, bp, wp, tid, buf, i)
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| self.load_x(l, cp, bp, wp, tid, buf, i)
        ||| self.load_s(l, cp, bp, wp, tid, buf, i)
    }

    // copy
    open spec fn async_copies(&self) -> bool {
        true
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![BlockEv::Sync]
    }

    // ---- new: per store, "a cell this store may write holds the store's value"
    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        &&& forall|t: nat, q: nat| t < l.bdim && #[trigger] self.store_s(l, cp, bp, q, t, buf, i) ==> v == self.value_s(l, t)
        &&& forall|t: nat, q: nat|
            t < l.bdim && #[trigger] self.store_out(l, cp, bp, q, t, buf, i) ==> v == self.value_out(l, t)
    }

    // ---- new: the number of barriers
    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        Some(1)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl<'a> GridProtocol for rotate<'a> {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        lemma_block_offset(l1.bidx, t1, l2.bidx, t2, l1.bdim);
    }
}

impl<'a> Kernel for rotate<'a> {
    fn body(&self, th: &mut Thread<Self>) {
        let x = self.x;
        let out = self.out;
        let s = self.s;
        let tid = th.thread_idx();
        proof {
            assert(th@.launch.bidx * th@.launch.bdim + th@.launch.bdim <= th@.launch.gdim * th@.launch.bdim)
                by (nonlinear_arith)
                requires
                    th@.launch.bidx < th@.launch.gdim,
            ;
        }
        let b0 = th.block_idx() * th.block_dim();
        // copy: the issue. The copy carries what a load of the source returns here.
        proof {
            // as today for a load: a buffer nobody stores to has one value for the launch
            assert(th@.grid_quiescent(x.id(), (b0 + tid) as int));
        }
        let v = s.cp_async(tid, x, b0 + tid, th);
        th.cp_async_commit();
        // copy: the wait. The copy is now the thread's store of that value to s[tid].
        th.cp_async_wait(0);
        proof {
            assert(th.flights() =~= Map::<(nat, int), Flight>::empty());
        }
        proof {
            // new, before every barrier: the thread keeps the promise of the phase. A cell
            // it may write is written by no other thread in this phase (the race proof), so
            // the promise for the cell is the promise of this thread's own store.
            let l = th@.launch;
            assert forall|buf: nat, i: int, q: nat| #[trigger] self.wr(l, 0, 0, q, tid as nat, buf, i) implies self.next(
                l,
                0,
                0,
                buf,
                i,
                th.leaves(buf, i),
            ) by {
                assert forall|t2: nat, q2: nat| t2 < l.bdim && t2 != tid && #[trigger] self.wr(l, 0, 0, q2, t2, buf, i) implies false by {
                    self.race_free(l, tid as nat, 0, 0, q, t2, 0, 0, q2, buf, i);
                }
            }
        }
        th.sync_threads();

        let j = (tid + 1) % th.block_dim();
        proof {
            // new, before a load from a cell stored to in the phase before: who stored to it
            self.alone_s(th@.launch, j as nat);
        }
        th.left_phase(Ghost(0), Ghost(s.id()), Ghost(j as int));
        let w = s.read(j, th);
        out.write(b0 + tid, w, th);
        proof {
            // new, at the end: the promise of the last phase
            let l = th@.launch;
            assert forall|buf: nat, i: int, q: nat| #[trigger] self.wr(l, 0, 1, q, tid as nat, buf, i) implies self.next(
                l,
                0,
                1,
                buf,
                i,
                th.leaves(buf, i),
            ) by {
                assert forall|t2: nat, q2: nat| t2 < l.bdim && t2 != tid && #[trigger] self.wr(l, 0, 1, q2, t2, buf, i) implies false by {
                    self.race_free(l, tid as nat, 0, 1, q, t2, 0, 1, q2, buf, i);
                }
            }
        }
    }
}

// ---- a host: all it writes about the kernel is the call
pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(4);
    let out = dev.alloc(4);
    dev.upload(&x, 0, 10);
    dev.upload(&x, 1, 11);
    dev.upload(&x, 2, 12);
    dev.upload(&x, 3, 13);
    rotate::launch(&mut dev, 2, 2, &x, &out);
    proof {
        assert(cell(0, 0, 2) == 0 && cell(1, 1, 2) == 3);
    }
    let a = dev.download(&out, 0);
    let b = dev.download(&out, 3);
    assert(a == 11);  // out[0] == x[1]
    assert(b == 12);  // out[3] == x[2]
}

} // verus!
