// GP4  the number of barriers of a block is loaded from memory, and differs between blocks.
//
//   __global__ void bump(const unsigned *cnt, const unsigned *x, unsigned *out) {   // <<<2, 2>>>
//     __shared__ unsigned s[64];
//     unsigned base = blockIdx.x * blockDim.x;
//     unsigned n = cnt[blockIdx.x];
//     s[threadIdx.x] = x[base + threadIdx.x];
//     __syncthreads();
//     for (unsigned r = 0; r < n; r++) {
//       s[threadIdx.x] = s[threadIdx.x] + 1;
//       __syncthreads();
//     }
//     out[base + threadIdx.x] = s[threadIdx.x];
//   }
//
// Every block has its own last block phase (`last_phase` depends on what the block loads from
// `cnt`), and the launch tells the host about each block up to its own. What the rounds add
// up to is an induction over the rounds, in a lemma without threads.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Bump {
    pub cnt: Buf,
    pub x: Buf,
    pub out: Buf,
    pub s: Buf,  // __shared__ unsigned s[64]
}

pub open spec fn base(l: Launch) -> int {
    (l.bidx * l.bdim) as int
}

pub open spec fn wadd(a: u32, b: u32) -> u32 {
    a.wrapping_add(b)
}

/// `v` after `r` rounds.
pub open spec fn bumped(v: u32, r: nat) -> u32
    decreases r,
{
    if r == 0 {
        v
    } else {
        wadd(bumped(v, (r - 1) as nat), 1)
    }
}

impl Bump {
    /// The number of rounds of block `l`: what every thread of it loads from cnt[blockIdx].
    pub open spec fn rounds(&self, l: Launch) -> nat {
        l.run.grid().stable(self.cnt.id(), l.bidx as int) as nat
    }

    pub open spec fn s_at(&self, l: Launch, i: int, bp: nat) -> u32 {
        l.run.at(self.s.id(), i, 0, bp)
    }

    pub open spec fn x0(&self, l: Launch, i: int) -> u32 {
        l.run.at(self.x.id(), i, 0, 0)
    }
}

impl Protocol for Bump {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.bdim <= 64
        &&& self.s.len() == 64 && self.s.shared()
        &&& l.gdim <= self.cnt.len() && !self.cnt.shared()
        &&& l.gdim * l.bdim <= self.x.len() && !self.x.shared()
        &&& l.gdim * l.bdim <= self.out.len() && !self.out.shared()
        &&& l.gdim * l.bdim <= 0xffff_ffff
        &&& self.x.id() != self.out.id() && self.cnt.id() != self.out.id() && self.cnt.id() != self.x.id()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp == 0 && wp == 0 && bp <= self.rounds(l) && buf == self.s.id() && i == tid
        ||| cp == 0 && wp == 0 && bp == self.rounds(l) + 1 && buf == self.out.id() && i == base(l) + tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp == 0 && wp == 0 && bp == 0 && buf == self.cnt.id() && i == l.bidx
        ||| cp == 0 && wp == 0 && bp == 0 && buf == self.x.id() && i == base(l) + tid
        ||| cp == 0 && wp == 0 && bp == self.rounds(l) + 1 && buf == self.s.id() && i == tid
    }

    // the barrier after the first phase, then (guard, barrier) for every round, then the
    // guard that ends the loop
    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        Seq::new(
            (2 + 2 * self.rounds(l)) as nat,
            |k: int|
                if k == 0 {
                    BlockEv::Sync
                } else if k == 1 + 2 * self.rounds(l) {
                    BlockEv::Guard(false)
                } else if k % 2 == 1 {
                    BlockEv::Guard(true)
                } else {
                    BlockEv::Sync
                },
        )
    }

    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        &&& bp == 0 && buf == self.s.id() ==> v == self.x0(l, base(l) + i)
        &&& 1 <= bp <= self.rounds(l) && buf == self.s.id() ==> v == wadd(self.s_at(l, i, bp), 1)
        &&& bp == self.rounds(l) + 1 && buf == self.out.id() ==> v == self.s_at(l, i - base(l), bp)
    }

    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        Some(self.rounds(l) + 1)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl GridProtocol for Bump {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
        lemma_block_offset(l1.bidx, t1, l2.bidx, t2, l1.bdim);
    }
}

impl Kernel for Bump {
    #[verifier::loop_isolation(false)]
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let n = th.block_dim();
        proof {
            assert(th@.launch.bidx * th@.launch.bdim + th@.launch.bdim <= th@.launch.gdim * th@.launch.bdim)
                by (nonlinear_arith)
                requires
                    th@.launch.bidx < th@.launch.gdim,
            ;
        }
        let b0 = th.block_idx() * n;
        let rounds = self.cnt.read(th.block_idx(), th);
        assert(th@.grid_quiescent(self.cnt.id(), th@.launch.bidx as int));
        let v = self.x.read(b0 + tid, th);
        self.s.write(tid, v, th);
        th.sync_threads();

        let mut r: u32 = 0;
        while th.uniform_block(r < rounds)
            invariant
                r <= rounds,
                th@ == (State { bphase: (1 + r) as nat, bpc: (1 + 2 * r) as nat, ..old(th)@ }),
                th.stores() == Map::<(nat, int), u32>::empty(),
            decreases rounds - r,
        {
            let a = self.s.read(tid, th);
            self.s.write(tid, a.wrapping_add(1), th);
            th.sync_threads();
            r += 1;
        }
        let w = self.s.read(tid, th);
        self.out.write(b0 + tid, w, th);
    }
}

/// s[t] of block `l` when it enters the phase after `r` rounds: an induction over the rounds.
pub proof fn after_rounds(k: Bump, l: Launch, t: int, r: nat)
    requires
        l.wf(),
        k.pre(l),
        0 <= t < l.bdim,
        r <= k.rounds(l),
        forall|bp: nat, buf: nat, i: int| bp <= k.rounds(l) + 1 ==> #[trigger] step(k, l, 0, bp, buf, i),
    ensures
        k.s_at(l, t, (1 + r) as nat) == bumped(k.x0(l, base(l) + t), r),
    decreases r,
{
    let s = k.s.id();
    if r == 0 {
        assert(k.wr(l, 0, 0, 0, t as nat, s, t));
        assert(sole_writer(k, l, 0, 0, t as nat, s, t));
        assert(step(k, l, 0, 0, s, t));
    } else {
        after_rounds(k, l, t, (r - 1) as nat);
        assert(k.wr(l, 0, r, 0, t as nat, s, t));
        assert(sole_writer(k, l, 0, r, t as nat, s, t));
        assert(step(k, l, 0, r, s, t));
    }
}

/// out[base + t] on the device.
pub proof fn bump_cell(k: Bump, l: Launch, before: Device, after: Device, t: int)
    requires
        l.wf(),
        k.pre(l),
        0 <= t < l.bdim,
        block_ran(k, l, before, after),
        before.allocated().contains(k.x.id()),
        after.allocated().contains(k.out.id()),
    ensures
        after.mem(k.out.id(), base(l) + t) == bumped(before.mem(k.x.id(), base(l) + t), k.rounds(l)),
{
    let last = (k.rounds(l) + 1) as nat;
    let i = base(l) + t;
    after_rounds(k, l, t, k.rounds(l));
    assert(k.wr(l, 0, last, 0, t as nat, k.out.id(), i));
    assert(sole_writer(k, l, 0, last, t as nat, k.out.id(), i));
    assert(step(k, l, 0, last, k.out.id(), i));
    lemma_owner_alone(k, l, 0, last, 0, t as nat, k.out.id(), i);
    assert(k.x0(l, i) == before.mem(k.x.id(), i));
}

pub fn host() {
    let mut dev = Device::new();
    let cnt = dev.alloc(2);
    let x = dev.alloc(4);
    let out = dev.alloc(4);
    let s = dev.alloc_shared(64);
    dev.upload(&cnt, 0, 2);
    dev.upload(&cnt, 1, 3);
    dev.upload(&x, 0, 10);
    dev.upload(&x, 1, 20);
    dev.upload(&x, 2, 30);
    dev.upload(&x, 3, 40);
    let k = Bump { cnt, x, out, s };
    let ghost before = dev;
    let run = launch_grid_v(&mut dev, &k, 2, 2);
    proof {
        let l0 = block_of(run@, 2, 0, 2);
        let l1 = block_of(run@, 2, 1, 2);
        assert(k.rounds(l0) == 2);
        assert(k.rounds(l1) == 3);
        bump_cell(k, l0, before, dev, 1);  // out[1]: two rounds
        bump_cell(k, l1, before, dev, 0);  // out[2]: three rounds
        reveal_with_fuel(bumped, 5);
    }
    let a = dev.download(&k.out, 1);
    let b = dev.download(&k.out, 2);
    assert(a == 22);
    assert(b == 33);
}

} // verus!
