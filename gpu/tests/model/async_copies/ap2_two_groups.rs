// AP2  two groups of copies, one of them in flight across a barrier: the shape of a loop
// that fetches one tile ahead.
//
//   __global__ void two_tiles(const unsigned *x, const unsigned *y, unsigned *out) {
//     __shared__ unsigned s[64], s2[64];
//     cp_async(&s[threadIdx.x], &x[threadIdx.x]);   cp_async_commit();    // group A
//     cp_async(&s2[threadIdx.x], &y[threadIdx.x]);  cp_async_commit();    // group B
//     cp_async_wait<1>();                  // A is complete; B may still be in flight
//     __syncthreads();
//     unsigned a = s[(threadIdx.x + 1) % blockDim.x];
//     cp_async_wait<0>();                  // B is complete
//     __syncthreads();
//     out[threadIdx.x] = a + s2[(threadIdx.x + 1) % blockDim.x];
//   }
//
// The copy to `s2[tid]` is in flight in block phases 0 and 1, so the footprints declare it
// in both (`wr` of `s2[tid]`, `rd` of `y[tid]`, in every warp phase), and nobody else touches
// `s2[tid]` before phase 2. Its store is the thread's in phase 1, where the wait is: phase 0
// promises nothing of `s2`, phase 1 promises the value.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct TwoTiles {
    pub x: Buf,
    pub y: Buf,
    pub out: Buf,
    pub s: Buf,
    pub s2: Buf,
}

impl TwoTiles {
    pub open spec fn x0(&self, l: Launch, i: int) -> u32 {
        l.run.at(self.x.id(), i, 0, 0)
    }

    pub open spec fn y0(&self, l: Launch, i: int) -> u32 {
        l.run.at(self.y.id(), i, 0, 0)
    }

    pub open spec fn nb(l: Launch, i: int) -> int {
        (i + 1) % (l.bdim as int)
    }
}

impl Protocol for TwoTiles {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.gdim == 1
        &&& l.bdim <= 64
        &&& self.s.len() == 64 && self.s.shared()
        &&& self.s2.len() == 64 && self.s2.shared()
        &&& self.s.id() != self.s2.id()
        &&& l.bdim <= self.x.len() && !self.x.shared()
        &&& l.bdim <= self.y.len() && !self.y.shared()
        &&& l.bdim <= self.out.len() && !self.out.shared()
        &&& self.x.id() != self.out.id()
        &&& self.y.id() != self.out.id()
    }

    open spec fn async_copies(&self) -> bool {
        true
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp == 0 && bp == 0 && buf == self.s.id() && i == tid
        ||| cp == 0 && (bp == 0 || bp == 1) && buf == self.s2.id() && i == tid
        ||| cp == 0 && bp == 2 && wp == 0 && buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp == 0 && bp == 0 && buf == self.x.id() && i == tid
        ||| cp == 0 && (bp == 0 || bp == 1) && buf == self.y.id() && i == tid
        ||| cp == 0 && bp == 1 && wp == 0 && buf == self.s.id() && i == (tid + 1) % l.bdim
        ||| cp == 0 && bp == 2 && wp == 0 && buf == self.s2.id() && i == (tid + 1) % l.bdim
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![BlockEv::Sync, BlockEv::Sync]
    }

    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        &&& bp == 0 && buf == self.s.id() ==> v == self.x0(l, i)
        &&& bp == 1 && buf == self.s2.id() ==> v == self.y0(l, i)
        &&& bp == 2 && buf == self.out.id() ==> v == self.x0(l, Self::nb(l, i)).wrapping_add(self.y0(l, Self::nb(l, i)))
    }

    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        Some(2)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for TwoTiles {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let n = th.block_dim();
        let ghost l = th@.launch;
        let va = self.s.cp_async(tid, &self.x, tid, th);
        th.cp_async_commit();
        let vb = self.s2.cp_async(tid, &self.y, tid, th);
        assert(vb@ == self.y0(l, tid as int));  // what the copy carries is known at its issue
        th.cp_async_commit();
        th.cp_async_wait(1);
        // the copy of group B is the one in flight
        assert(th.flights().dom() =~= set![(self.s2.id(), tid as int)]);
        th.sync_threads();

        // phase 1: s[j] was stored by the copy of thread j alone
        let j = (tid + 1) % n;
        proof {
            assert(self.wr(l, 0, 0, 0, j as nat, self.s.id(), j as int));
            assert(sole_writer(*self, l, 0, 0, j as nat, self.s.id(), j as int));
        }
        th.left_phase(Ghost(0), Ghost(self.s.id()), Ghost(j as int));
        let a = self.s.read(j, th);
        assert(a == self.x0(l, j as int));
        th.cp_async_wait(0);
        assert(th.flights() =~= Map::<(nat, int), Flight>::empty());
        // the wait is where the copy to s2[tid] becomes this thread's store, in phase 1
        assert(th.leaves(self.s2.id(), tid as int) == vb@);
        th.sync_threads();

        // phase 2: s2[j] is everybody's
        proof {
            assert(self.wr(l, 0, 1, 0, j as nat, self.s2.id(), j as int));
            assert(sole_writer(*self, l, 0, 1, j as nat, self.s2.id(), j as int));
        }
        th.left_phase(Ghost(1), Ghost(self.s2.id()), Ghost(j as int));
        let b = self.s2.read(j, th);
        assert(b == self.y0(l, j as int));
        self.out.write(tid, a.wrapping_add(b), th);
    }
}

pub proof fn two_tiles_post(k: TwoTiles, l: Launch, i: int)
    requires
        l.wf(),
        k.pre(l),
        0 <= i < l.bdim,
        step(k, l, 0, 2, k.out.id(), i),
    ensures
        l.run.at(k.out.id(), i, 0, 3) == k.x0(l, TwoTiles::nb(l, i)).wrapping_add(k.y0(l, TwoTiles::nb(l, i))),
{
    assert(k.wr(l, 0, 2, 0, i as nat, k.out.id(), i));
    assert(sole_writer(k, l, 0, 2, i as nat, k.out.id(), i));
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(4);
    let y = dev.alloc(4);
    let out = dev.alloc(4);
    let s = dev.alloc_shared(64);
    let s2 = dev.alloc_shared(64);
    dev.upload(&x, 0, 10);
    dev.upload(&x, 1, 11);
    dev.upload(&y, 0, 100);
    dev.upload(&y, 1, 200);
    let k = TwoTiles { x, y, out, s, s2 };
    let run = launch_v(&mut dev, &k, 4);
    proof {
        let l = Launch { gdim: 1, bidx: 0, bdim: 4, cdim: 1, run: run@ };
        two_tiles_post(k, l, 0);
        two_tiles_post(k, l, 3);
    }
    let a = dev.download(&k.out, 0);
    let b = dev.download(&k.out, 3);
    assert(a == 211);  // out[0] == x[1] + y[1]
    assert(b == 110);  // out[3] == x[0] + y[0]
}

} // verus!
