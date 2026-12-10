// BP2  16-bit input: a buffer of BF16 values, two to a cell, read as floats.
//
//   __global__ void widen(float a, const __nv_bfloat162 *x, float *y) {      // one block
//     unsigned i = threadIdx.x;
//     __nv_bfloat162 w = x[i / 2];
//     y[i] = a * __bfloat162float(i % 2 ? w.y : w.x);
//   }
//
// `bf16_to_f` is the device's `cvt.f32.bf16`: it takes one half of the register, a pattern
// of 16 bits, and its result is named (`f32_of_bf16`). The host learns that y[3] holds
// fmul(a, f32_of_bf16(the upper half of x[1])) for the x it uploaded.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Widen {
    pub a: f32,
    pub x: Buf,
    pub y: Buf,
}

impl Widen {
    /// Element j of x at the start of the launch, as the float the device reads it as.
    pub open spec fn x0(&self, l: Launch, j: int) -> f32 {
        f32_of_bf16(half(l.run.at(self.x.id(), j / 2, 0, 0), (j % 2) as nat))
    }
}

impl Protocol for Widen {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.gdim == 1
        &&& l.bdim <= 2 * self.x.len() && !self.x.shared()
        &&& l.bdim <= self.y.len() && !self.y.shared()
        &&& self.x.id() != self.y.id()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && bp == 0 && wp == 0 && buf == self.y.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && bp == 0 && wp == 0 && buf == self.x.id() && i == tid / 2
    }

    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        bp == 0 && buf == self.y.id() ==> v == f32_to_bits(fmul(self.a, self.x0(l, i)))
    }

    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        Some(0)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Widen {
    fn body(&self, th: &mut Thread<Self>) {
        let i = th.thread_idx();
        let w = self.x.read(i / 2, th);
        let h = if i % 2 == 0 {
            w & 0xffff
        } else {
            w >> 16
        };
        proof {
            lemma_half_is_16_bits(w, (i % 2) as nat);
        }
        let v = bf16_to_f(h);
        self.y.write(i, float_as_uint(f_mul(self.a, v)), th);
    }
}

/// y[i] after the launch, in the block's view.
pub proof fn widen_post(k: Widen, l: Launch, i: int)
    requires
        l.wf(),
        k.pre(l),
        0 <= i < l.bdim,
        step(k, l, 0, 0, k.y.id(), i),
    ensures
        l.run.at(k.y.id(), i, 0, 1) == f32_to_bits(fmul(k.a, k.x0(l, i))),
{
    assert(k.wr(l, 0, 0, 0, i as nat, k.y.id(), i));
    assert(sole_writer(k, l, 0, 0, i as nat, k.y.id(), i));
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(2);
    let y = dev.alloc(4);
    dev.upload(&x, 1, 0x4000_3f80);  // two BF16 patterns in one cell
    let k = Widen { a: 2.0, x, y };
    let run = launch_v(&mut dev, &k, 4);
    let r = uint_as_float(dev.download(&k.y, 3));
    proof {
        let l = Launch { gdim: 1, bidx: 0, bdim: 4, cdim: 1, run: run@ };
        widen_post(k, l, 3);
        assert(half(0x4000_3f80u32, 1) == 0x4000) by (compute);
        lemma_f32_of_its_bits(fmul(2.0f32, f32_of_bf16(0x4000)));
    }
    // y[3] holds 2.0f times the float that the upper half of x[1] stands for
    assert(r == fmul(2.0f32, f32_of_bf16(0x4000)));
}

} // verus!
