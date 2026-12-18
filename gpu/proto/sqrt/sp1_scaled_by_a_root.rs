// SP1  The last step of a norm: every number of a row divided by the root of a mean square.
//
//   __global__ void scale(float m, const float *x, float *y) {              // one block
//     y[threadIdx.x] = x[threadIdx.x] / sqrtf(m + 1e-6f);
//   }
//
// `f_sqrt` is the device's `sqrt.rn.f32`; its result is named (`fsqrt`), like that of every
// other operation on floats. The host learns that y[3] holds fdiv(x[3], fsqrt(fadd(m, eps)))
// for the x it uploaded.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Scale {
    pub m: f32,
    pub x: Buf,
    pub y: Buf,
}

impl Scale {
    /// Cell i of x at the start of the launch, as a float.
    pub open spec fn x0(&self, l: Launch, i: int) -> f32 {
        f32_of_bits(l.run.at(self.x.id(), i, 0, 0))
    }
}

impl Protocol for Scale {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.gdim == 1
        &&& l.bdim <= self.x.len() && !self.x.shared()
        &&& l.bdim <= self.y.len() && !self.y.shared()
        &&& self.x.id() != self.y.id()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && bp == 0 && wp == 0 && buf == self.y.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && bp == 0 && wp == 0 && buf == self.x.id() && i == tid
    }

    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        bp == 0 && buf == self.y.id() ==> v == f32_to_bits(fdiv(self.x0(l, i), fsqrt(fadd(self.m, 0.000001f32))))
    }

    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        Some(0)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Scale {
    fn body(&self, th: &mut Thread<Self>) {
        let i = th.thread_idx();
        let v = uint_as_float(self.x.read(i, th));
        let r = f_sqrt(f_add(self.m, 0.000001));
        self.y.write(i, float_as_uint(f_div(v, r)), th);
    }
}

/// y[i] after the launch, in the block's view.
pub proof fn scale_post(k: Scale, l: Launch, i: int)
    requires
        l.wf(),
        k.pre(l),
        0 <= i < l.bdim,
        step(k, l, 0, 0, k.y.id(), i),
    ensures
        l.run.at(k.y.id(), i, 0, 1) == f32_to_bits(fdiv(k.x0(l, i), fsqrt(fadd(k.m, 0.000001f32)))),
{
    assert(k.wr(l, 0, 0, 0, i as nat, k.y.id(), i));
    assert(sole_writer(k, l, 0, 0, i as nat, k.y.id(), i));
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(4);
    let y = dev.alloc(4);
    dev.upload(&x, 3, float_as_uint(6.0));
    let k = Scale { m: 4.0, x, y };
    let run = launch_v(&mut dev, &k, 4);
    let r = uint_as_float(dev.download(&k.y, 3));
    proof {
        let l = Launch { gdim: 1, bidx: 0, bdim: 4, cdim: 1, run: run@ };
        scale_post(k, l, 3);
        lemma_f32_of_its_bits(6.0f32);
        lemma_f32_of_its_bits(fdiv(6.0f32, fsqrt(fadd(4.0f32, 0.000001f32))));
    }
    // y[3] holds 6 divided by the device's root of 4 + eps
    assert(r == fdiv(6.0f32, fsqrt(fadd(4.0f32, 0.000001f32))));
}

} // verus!
