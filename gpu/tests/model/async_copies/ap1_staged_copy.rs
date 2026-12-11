// AP1  an asynchronous copy staged through shared memory, and what the host learns.
//
//   __global__ void rotate(const unsigned *x, unsigned *out) {      // one block of n threads
//     __shared__ unsigned s[64];
//     cp_async(&s[threadIdx.x], &x[threadIdx.x]);     // cp.async.ca.shared.global
//     cp_async_commit();                              // cp.async.commit_group
//     cp_async_wait<0>();                             // cp.async.wait_group 0
//     __syncthreads();
//     out[threadIdx.x] = s[(threadIdx.x + 1) % blockDim.x];
//   }
//
// P1 of gpu/tests/model/phase_memory with the load and the store of the first phase replaced
// by a copy. The wait records the copy as the thread's store to `s[tid]`, in the first
// phase, so the promise for that phase, the barrier and the second phase are as in P1: the
// wait makes the copy the thread's own, the barrier makes it everybody's.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Rotate {
    pub x: Buf,
    pub out: Buf,
    pub s: Buf,  // __shared__ unsigned s[64]
}

impl Rotate {
    /// What `x[i]` held when the launch started.
    pub open spec fn x0(&self, l: Launch, i: int) -> u32 {
        l.run.at(self.x.id(), i, 0, 0)
    }
}

impl Protocol for Rotate {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.gdim == 1
        &&& l.bdim <= 64
        &&& self.s.len() == 64 && self.s.shared()
        &&& l.bdim <= self.x.len() && !self.x.shared()
        &&& l.bdim <= self.out.len() && !self.out.shared()
        &&& self.x.id() != self.out.id()
    }

    open spec fn async_copies(&self) -> bool {
        true
    }

    // the copy is declared in every warp phase of the block phase it is in flight in
    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp == 0 && bp == 0 && buf == self.s.id() && i == tid
        ||| cp == 0 && bp == 1 && wp == 0 && buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp == 0 && bp == 0 && buf == self.x.id() && i == tid
        ||| cp == 0 && bp == 1 && wp == 0 && buf == self.s.id() && i == (tid + 1) % l.bdim
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![BlockEv::Sync]
    }

    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        &&& bp == 0 && buf == self.s.id() ==> v == self.x0(l, i)
        &&& bp == 1 && buf == self.out.id() ==> v == self.x0(l, (i + 1) % (l.bdim as int))
    }

    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        Some(1)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Rotate {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let n = th.block_dim();
        // phase 0: the copy carries what x[tid] held at the start
        let v = self.s.cp_async(tid, &self.x, tid, th);
        assert(v@ == self.x0(th@.launch, tid as int));
        th.cp_async_commit();
        th.cp_async_wait(0);
        assert(th.flights() =~= Map::<(nat, int), Flight>::empty());
        th.sync_threads();

        // phase 1: s[j] was stored by the copy of thread j alone, which promised its value
        let j = (tid + 1) % n;
        proof {
            let l = th@.launch;
            assert(self.wr(l, 0, 0, 0, j as nat, self.s.id(), j as int));
            assert(sole_writer(*self, l, 0, 0, j as nat, self.s.id(), j as int));
        }
        th.left_phase(Ghost(0), Ghost(self.s.id()), Ghost(j as int));
        let w = self.s.read(j, th);
        assert(w == self.x0(th@.launch, j as int));
        self.out.write(tid, w, th);
    }
}

/// What the launch leaves in `out`, from the facts `launch_v` gives about the run.
pub proof fn rotate_post(k: Rotate, l: Launch, i: int)
    requires
        l.wf(),
        k.pre(l),
        0 <= i < l.bdim,
        step(k, l, 0, 1, k.out.id(), i),
    ensures
        l.run.at(k.out.id(), i, 0, 2) == k.x0(l, (i + 1) % (l.bdim as int)),
{
    assert(k.wr(l, 0, 1, 0, i as nat, k.out.id(), i));
    assert(sole_writer(k, l, 0, 1, i as nat, k.out.id(), i));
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
    let run = launch_v(&mut dev, &k, 4);
    proof {
        let l = Launch { gdim: 1, bidx: 0, bdim: 4, cdim: 1, run: run@ };
        rotate_post(k, l, 0);
        rotate_post(k, l, 3);
    }
    let a = dev.download(&k.out, 0);
    let b = dev.download(&k.out, 3);
    assert(a == 11);  // out[0] == x[1]
    assert(b == 10);  // out[3] == x[0]
}

} // verus!
