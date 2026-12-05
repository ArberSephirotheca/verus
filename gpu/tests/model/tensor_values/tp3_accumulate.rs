// TP3  a float kept in memory and taken out again is the same float; two operations in a row.
//
//   __global__ void twice(const float *x, float *y) {                // one block
//     __shared__ float s[64];
//     s[threadIdx.x] = x[threadIdx.x] + x[threadIdx.x];
//     __syncthreads();
//     y[threadIdx.x] = s[(threadIdx.x + 1) % blockDim.x] * s[threadIdx.x];
//   }
//
// What thread t stores to y is a product of two sums that it did not both compute: one of
// them was stored by another thread, as bits, and loaded after the barrier. The promise of
// the first phase is about bits; that the float loaded is the float stored is
// `lemma_f32_of_its_bits`.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Twice {
    pub x: Buf,
    pub y: Buf,
    pub s: Buf,  // __shared__ float s[64]
}

impl Twice {
    pub open spec fn x0(&self, l: Launch, i: int) -> f32 {
        f32_of_bits(l.run.at(self.x.id(), i, 0, 0))
    }

    /// The sum that thread i stores to s[i].
    pub open spec fn sum(&self, l: Launch, i: int) -> f32 {
        fadd(self.x0(l, i), self.x0(l, i))
    }
}

impl Protocol for Twice {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.gdim == 1
        &&& l.bdim <= 64
        &&& self.s.len() == 64 && self.s.shared()
        &&& l.bdim <= self.x.len() && !self.x.shared()
        &&& l.bdim <= self.y.len() && !self.y.shared()
        &&& self.x.id() != self.y.id()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp == 0 && bp == 0 && wp == 0 && buf == self.s.id() && i == tid
        ||| cp == 0 && bp == 1 && wp == 0 && buf == self.y.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        ||| cp == 0 && bp == 0 && wp == 0 && buf == self.x.id() && i == tid
        ||| cp == 0 && bp == 1 && wp == 0 && buf == self.s.id() && (i == tid || i == (tid + 1) % l.bdim)
    }

    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        seq![BlockEv::Sync]
    }

    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        &&& bp == 0 && buf == self.s.id() ==> v == f32_to_bits(self.sum(l, i))
        &&& bp == 1 && buf == self.y.id() ==> v == f32_to_bits(
            fmul(self.sum(l, (i + 1) % (l.bdim as int)), self.sum(l, i)),
        )
    }

    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        Some(1)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Twice {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let n = th.block_dim();
        let xv = uint_as_float(self.x.read(tid, th));
        self.s.write(tid, float_as_uint(f_add(xv, xv)), th);
        th.sync_threads();

        let j = (tid + 1) % n;
        proof {
            let l = th@.launch;
            assert(self.wr(l, 0, 0, 0, j as nat, self.s.id(), j as int));
            assert(sole_writer(*self, l, 0, 0, j as nat, self.s.id(), j as int));
            assert(self.wr(l, 0, 0, 0, tid as nat, self.s.id(), tid as int));
            assert(sole_writer(*self, l, 0, 0, tid as nat, self.s.id(), tid as int));
        }
        th.left_phase(Ghost(0), Ghost(self.s.id()), Ghost(j as int));
        th.left_phase(Ghost(0), Ghost(self.s.id()), Ghost(tid as int));
        let other = uint_as_float(self.s.read(j, th));
        let mine = uint_as_float(self.s.read(tid, th));
        proof {
            // the floats loaded are the floats whose bits were stored
            lemma_f32_of_its_bits(self.sum(th@.launch, j as int));
            lemma_f32_of_its_bits(self.sum(th@.launch, tid as int));
        }
        self.y.write(tid, float_as_uint(f_mul(other, mine)), th);
    }
}

pub proof fn twice_post(k: Twice, l: Launch, i: int)
    requires
        l.wf(),
        k.pre(l),
        0 <= i < l.bdim,
        step(k, l, 0, 1, k.y.id(), i),
    ensures
        l.run.at(k.y.id(), i, 0, 2) == f32_to_bits(fmul(k.sum(l, (i + 1) % (l.bdim as int)), k.sum(l, i))),
{
    assert(k.wr(l, 0, 1, 0, i as nat, k.y.id(), i));
    assert(sole_writer(k, l, 0, 1, i as nat, k.y.id(), i));
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(2);
    let y = dev.alloc(2);
    let s = dev.alloc_shared(64);
    dev.upload(&x, 0, 0x3f80_0000);  // 1.0f
    dev.upload(&x, 1, 0x4000_0000);  // 2.0f
    let k = Twice { x, y, s };
    let run = launch_v(&mut dev, &k, 2);
    proof {
        let l = Launch { gdim: 1, bidx: 0, bdim: 2, cdim: 1, run: run@ };
        twice_post(k, l, 0);
        assert(k.x0(l, 0) == f32_of_bits(0x3f80_0000));
        assert(k.x0(l, 1) == f32_of_bits(0x4000_0000));
    }
    let r = dev.download(&k.y, 0);
    let ghost one = f32_of_bits(0x3f80_0000);
    let ghost two = f32_of_bits(0x4000_0000);
    // y[0] == (x[1] + x[1]) * (x[0] + x[0])
    assert(r == f32_to_bits(fmul(fadd(two, two), fadd(one, one))));
}

} // verus!
