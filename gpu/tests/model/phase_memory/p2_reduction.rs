// P2  a tree reduction in a barrier loop, and what the host learns.
//
//   __global__ void sum8(const unsigned *x, unsigned *out) {        // one block of 8 threads
//     __shared__ unsigned s[8];
//     s[threadIdx.x] = x[threadIdx.x];
//     __syncthreads();
//     for (unsigned stride = 4; stride > 0; stride /= 2) {
//       if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
//       __syncthreads();
//     }
//     if (threadIdx.x == 0) out[0] = s[0];
//   }
//
// The promise of a round is pointwise and speaks about the memory at the START of the round:
// s[i] becomes s[i] + s[i + stride]. A thread proves it for its own cell from the two values
// it loads; it needs to know nothing about earlier rounds. What the rounds add up to is a
// lemma about the five memories of the run, proved once, without threads (`sum8_post`): the
// result is the sum of x in the order the tree adds it.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Sum8 {
    pub x: Buf,
    pub out: Buf,
    pub s: Buf,  // __shared__ unsigned s[8]
}

/// The stride of the round that is block phase `bp` (1, 2, 3).
pub open spec fn stride(bp: nat) -> int {
    if bp == 1 {
        4
    } else if bp == 2 {
        2
    } else {
        1
    }
}

pub open spec fn wadd(a: u32, b: u32) -> u32 {
    a.wrapping_add(b)
}

impl Sum8 {
    /// s[i] when the block enters block phase `bp`.
    pub open spec fn s_at(&self, l: Launch, i: int, bp: nat) -> u32 {
        l.run.at(self.s.id(), i, 0, bp)
    }

    pub open spec fn x0(&self, l: Launch, i: int) -> u32 {
        l.run.at(self.x.id(), i, 0, 0)
    }
}

impl Protocol for Sum8 {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.gdim == 1
        &&& l.bdim == 8
        &&& self.s.len() == 8 && self.s.shared()
        &&& self.x.len() == 8 && !self.x.shared()
        &&& self.out.len() >= 1 && !self.out.shared()
        &&& self.x.id() != self.out.id()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp == 0 && wp == 0 && bp == 0 && buf == self.s.id() && i == tid
        ||| cp == 0 && wp == 0 && 1 <= bp <= 3 && buf == self.s.id() && i == tid && tid < stride(bp)
        ||| cp == 0 && wp == 0 && bp == 4 && buf == self.out.id() && i == 0 && tid == 0
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp == 0 && wp == 0 && bp == 0 && buf == self.x.id() && i == tid
        ||| cp == 0 && wp == 0 && 1 <= bp <= 3 && buf == self.s.id() && (i == tid || i == tid + stride(bp)) && tid
            < stride(bp)
        ||| cp == 0 && wp == 0 && bp == 4 && buf == self.s.id() && i == 0 && tid == 0
    }

    // the barrier after the first phase, then three rounds (guard, barrier), then the guard
    // that ends the loop
    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![
            BlockEv::Sync,
            BlockEv::Guard(true),
            BlockEv::Sync,
            BlockEv::Guard(true),
            BlockEv::Sync,
            BlockEv::Guard(true),
            BlockEv::Sync,
            BlockEv::Guard(false),
        ]
    }

    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        &&& bp == 0 && buf == self.s.id() ==> v == self.x0(l, i)
        &&& 1 <= bp <= 3 && buf == self.s.id() && 0 <= i < stride(bp) ==> v == wadd(
            self.s_at(l, i, bp),
            self.s_at(l, i + stride(bp), bp),
        )
        &&& bp == 4 && buf == self.out.id() && i == 0 ==> v == self.s_at(l, 0, 4)
    }

    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        Some(4)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Sum8 {
    #[verifier::loop_isolation(false)]
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let v = self.x.read(tid, th);
        self.s.write(tid, v, th);
        th.sync_threads();

        let mut step_: u32 = 4;
        let mut round: u32 = 0;
        while th.uniform_block(round < 3)
            invariant
                round <= 3,
                step_ as int == (if round == 0 { 4int } else if round == 1 { 2 } else if round == 2 { 1 } else { 0 }),
                th@ == (State { bphase: (1 + round) as nat, bpc: (1 + 2 * round) as nat, ..old(th)@ }),
                th.stores() == Map::<(nat, int), u32>::empty(),
            decreases 3 - round,
        {
            if tid < step_ {
                let a = self.s.read(tid, th);
                let b = self.s.read(tid + step_, th);
                self.s.write(tid, a.wrapping_add(b), th);
            }
            th.sync_threads();
            step_ = step_ / 2;
            round += 1;
        }
        if tid == 0 {
            let total = self.s.read(0, th);
            self.out.write(0, total, th);
        }
    }
}

/// x summed as the tree sums it.
pub open spec fn tree8(x: spec_fn(int) -> u32) -> u32 {
    wadd(wadd(wadd(x(0), x(4)), wadd(x(2), x(6))), wadd(wadd(x(1), x(5)), wadd(x(3), x(7))))
}

/// The five steps of the run, put together. No thread appears here.
pub proof fn sum8_post(k: Sum8, l: Launch)
    requires
        l.wf(),
        k.pre(l),
        forall|bp: nat, buf: nat, i: int| bp <= 4 ==> #[trigger] step(k, l, 0, bp, buf, i),
    ensures
        l.run.at(k.out.id(), 0, 0, 5) == tree8(|i: int| k.x0(l, i)),
{
    let s = k.s.id();
    // phase 0: thread i alone stores x[i] to s[i]
    assert forall|i: int| 0 <= i < 8 implies k.s_at(l, i, 1) == k.x0(l, i) by {
        assert(k.wr(l, 0, 0, 0, i as nat, s, i));
        assert(sole_writer(k, l, 0, 0, i as nat, s, i));
        assert(step(k, l, 0, 0, s, i));
    }
    // round 1 (stride 4)
    assert forall|i: int| 0 <= i < 4 implies k.s_at(l, i, 2) == wadd(k.s_at(l, i, 1), k.s_at(l, i + 4, 1)) by {
        assert(k.wr(l, 0, 1, 0, i as nat, s, i));
        assert(sole_writer(k, l, 0, 1, i as nat, s, i));
        assert(step(k, l, 0, 1, s, i));
    }
    // round 2 (stride 2)
    assert forall|i: int| 0 <= i < 2 implies k.s_at(l, i, 3) == wadd(k.s_at(l, i, 2), k.s_at(l, i + 2, 2)) by {
        assert(k.wr(l, 0, 2, 0, i as nat, s, i));
        assert(sole_writer(k, l, 0, 2, i as nat, s, i));
        assert(step(k, l, 0, 2, s, i));
    }
    // round 3 (stride 1)
    assert(k.s_at(l, 0, 4) == wadd(k.s_at(l, 0, 3), k.s_at(l, 1, 3))) by {
        assert(k.wr(l, 0, 3, 0, 0, s, 0));
        assert(sole_writer(k, l, 0, 3, 0, s, 0));
        assert(step(k, l, 0, 3, s, 0));
    }
    // thread 0 stores s[0] to out[0]
    assert(l.run.at(k.out.id(), 0, 0, 5) == k.s_at(l, 0, 4)) by {
        assert(k.wr(l, 0, 4, 0, 0, k.out.id(), 0));
        assert(sole_writer(k, l, 0, 4, 0, k.out.id(), 0));
        assert(step(k, l, 0, 4, k.out.id(), 0));
    }
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(8);
    let out = dev.alloc(1);
    let s = dev.alloc_shared(8);
    dev.upload(&x, 0, 1);
    dev.upload(&x, 1, 2);
    dev.upload(&x, 2, 3);
    dev.upload(&x, 3, 4);
    dev.upload(&x, 4, 5);
    dev.upload(&x, 5, 6);
    dev.upload(&x, 6, 7);
    dev.upload(&x, 7, 8);
    let k = Sum8 { x, out, s };
    let run = launch_v(&mut dev, &k, 8);
    proof {
        let l = Launch { gdim: 1, bidx: 0, bdim: 8, cdim: 1, run: run@ };
        sum8_post(k, l);
    }
    let total = dev.download(&k.out, 0);
    assert(total == 36);
}

} // verus!
