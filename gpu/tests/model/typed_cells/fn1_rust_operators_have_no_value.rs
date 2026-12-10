// FN1  rejected: a float kernel whose body computes with Rust's own operators.
//
//   __global__ void saxpy(float a, const float *x, float *y) {       // one block
//     y[threadIdx.x] = a * x[threadIdx.x] + y[threadIdx.x];
//   }
//
// It is TP1 of ../tensor_values with one line of the body changed: `self.a * xv + yv` in
// place of `f_add(f_mul(self.a, xv), yv)`. Verus accepts `*` and `+` on `f32` and says nothing
// about their results, not even that the same operands give the same result twice. So the
// thread cannot show that it stores what the kernel promises for the cell, and the promise of
// the phase fails. This is why the expansion of the kernel syntax has to write the model's
// operations where the author writes an operator (gpu/rfcs/0011, FT1 next to this file).
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Saxpy {
    pub a: f32,
    pub x: Buf,
    pub y: Buf,
}

impl Saxpy {
    /// x[i] and y[i] at the start of the launch, as floats.
    pub open spec fn x0(&self, l: Launch, i: int) -> f32 {
        f32_of_bits(l.run.at(self.x.id(), i, 0, 0))
    }

    pub open spec fn y0(&self, l: Launch, i: int) -> f32 {
        f32_of_bits(l.run.at(self.y.id(), i, 0, 0))
    }
}

impl Protocol for Saxpy {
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
        bp == 0 && buf == self.y.id() ==> v == f32_to_bits(fadd(fmul(self.a, self.x0(l, i)), self.y0(l, i)))
    }

    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        Some(0)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Saxpy {
    fn body(&self, th: &mut Thread<Self>) //~ ERROR[values]
    {
        let tid = th.thread_idx();
        let xv = uint_as_float(self.x.read(tid, th));
        let yv = uint_as_float(self.y.read(tid, th));
        let r = self.a * xv + yv;  // Rust's operators, not the model's `f_mul` and `f_add`
        self.y.write(tid, float_as_uint(r), th);
    }
}

} // verus!
