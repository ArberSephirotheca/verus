// TP1  floats: the host knows which operations the kernel applied, to which values.
//
//   __global__ void saxpy(float a, const float *x, float *y) {       // one block
//     y[threadIdx.x] = a * x[threadIdx.x] + y[threadIdx.x];
//   }
//
// A cell holds 32 bits; a float is kept as its bits. `f_mul` and `f_add` are the device's
// `mul.f32` and `add.f32`: their results are named (`fmul`, `fadd`), not computed. So the
// host learns that y[i] holds the bits of fadd(fmul(a, x[i]), y[i]) for the x and y it
// uploaded, and nothing about which number that is (tn1_float_not_a_number.rs).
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
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let xv = uint_as_float(self.x.read(tid, th));
        let yv = uint_as_float(self.y.read(tid, th));
        let r = f_add(f_mul(self.a, xv), yv);
        self.y.write(tid, float_as_uint(r), th);
    }
}

/// y[i] after the launch, in the block's view.
pub proof fn saxpy_post(k: Saxpy, l: Launch, i: int)
    requires
        l.wf(),
        k.pre(l),
        0 <= i < l.bdim,
        step(k, l, 0, 0, k.y.id(), i),
    ensures
        l.run.at(k.y.id(), i, 0, 1) == f32_to_bits(fadd(fmul(k.a, k.x0(l, i)), k.y0(l, i))),
{
    assert(k.wr(l, 0, 0, 0, i as nat, k.y.id(), i));
    assert(sole_writer(k, l, 0, 0, i as nat, k.y.id(), i));
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(2);
    let y = dev.alloc(2);
    dev.upload(&x, 0, 0x3f80_0000);  // the bits of 1.0f
    dev.upload(&x, 1, 0x4000_0000);  // 2.0f
    dev.upload(&y, 0, 0x4040_0000);  // 3.0f
    dev.upload(&y, 1, 0x4080_0000);  // 4.0f
    let k = Saxpy { a: 2.0, x, y };
    let run = launch_v(&mut dev, &k, 2);
    proof {
        let l = Launch { gdim: 1, bidx: 0, bdim: 2, cdim: 1, run: run@ };
        saxpy_post(k, l, 1);
        assert(k.x0(l, 1) == f32_of_bits(0x4000_0000));
        assert(k.y0(l, 1) == f32_of_bits(0x4080_0000));
    }
    let r = dev.download(&k.y, 1);
    // y[1] holds the bits of 2.0f * x[1] + y[1], for the x and the y that were uploaded
    assert(r == f32_to_bits(fadd(fmul(k.a, f32_of_bits(0x4000_0000)), f32_of_bits(0x4080_0000))));
}

} // verus!
