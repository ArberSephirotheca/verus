// BN1 rejected. Nothing relates the two conversions. A kernel that takes a float to 16 bits
// and back stores `f32_of_bf16(bf16_of_f32(x))`; the host cannot conclude that it reads the
// float it uploaded (it would not: most floats have no BF16 value, and the proposal does not
// say which ones have).
//
//   __global__ void through16(const float *x, float *y) {                  // one block
//     y[threadIdx.x] = __bfloat162float(__float2bfloat16(x[threadIdx.x]));
//   }
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Through16 {
    pub x: Buf,
    pub y: Buf,
}

impl Protocol for Through16 {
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
        bp == 0 && buf == self.y.id() ==> v == f32_to_bits(f32_of_bf16(bf16_of_f32(f32_of_bits(l.run.at(self.x.id(), i, 0, 0)))))
    }

    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        Some(0)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Through16 {
    fn body(&self, th: &mut Thread<Self>) {
        let i = th.thread_idx();
        let v = uint_as_float(self.x.read(i, th));
        let back = bf16_to_f(f_to_bf16(v));
        self.y.write(i, float_as_uint(back), th);
    }
}

pub proof fn through16_post(k: Through16, l: Launch, i: int)
    requires
        l.wf(),
        k.pre(l),
        0 <= i < l.bdim,
        step(k, l, 0, 0, k.y.id(), i),
    ensures
        l.run.at(k.y.id(), i, 0, 1) == f32_to_bits(f32_of_bf16(bf16_of_f32(f32_of_bits(l.run.at(k.x.id(), i, 0, 0))))),
{
    assert(k.wr(l, 0, 0, 0, i as nat, k.y.id(), i));
    assert(sole_writer(k, l, 0, 0, i as nat, k.y.id(), i));
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(2);
    let y = dev.alloc(2);
    dev.upload(&x, 1, float_as_uint(2.0));
    let k = Through16 { x, y };
    let run = launch_v(&mut dev, &k, 2);
    let r = uint_as_float(dev.download(&k.y, 1));
    proof {
        let l = Launch { gdim: 1, bidx: 0, bdim: 2, cdim: 1, run: run@ };
        through16_post(k, l, 1);
        lemma_f32_of_its_bits(f32_of_bf16(bf16_of_f32(2.0f32)));
    }
    assert(r == f32_of_bf16(bf16_of_f32(2.0f32)));  // holds
    assert(r == 2.0f32);  //~ ERROR[msg:assertion failed]
}

} // verus!
