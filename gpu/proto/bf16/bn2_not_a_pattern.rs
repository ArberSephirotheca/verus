// BN2 rejected. A conversion is named, not computed: the host of bp1_packed_output.rs cannot
// conclude which pattern the upper half of out[1] is (2.0f * 2.0f + 4.0f is 8.0f, whose BF16
// pattern is 0x4100, and the proposal does not say so).
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Saxpy16 {
    pub a: f32,
    pub x: Buf,
    pub y: Buf,
    pub out: Buf,
}

pub fn pack_exec(lo: u32, hi: u32) -> (r: u32)
    ensures
        r == pack16(lo, hi),
    opens_invariants none
{
    (lo & 0xffff) | ((hi & 0xffff) << 16)
}

impl Saxpy16 {
    /// a * x[j] + y[j] for the x and y of the start of the launch, as the device computes it.
    pub open spec fn r(&self, l: Launch, j: int) -> f32 {
        fadd(fmul(self.a, f32_of_bits(l.run.at(self.x.id(), j, 0, 0))), f32_of_bits(l.run.at(self.y.id(), j, 0, 0)))
    }
}

impl Protocol for Saxpy16 {
    open spec fn pre(&self, l: Launch) -> bool {
        &&& l.gdim == 1
        &&& 2 * l.bdim <= self.x.len() && !self.x.shared()
        &&& 2 * l.bdim <= self.y.len() && !self.y.shared()
        &&& l.bdim <= self.out.len() && !self.out.shared()
        &&& self.x.id() != self.y.id() && self.x.id() != self.out.id() && self.y.id() != self.out.id()
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && bp == 0 && wp == 0 && buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && bp == 0 && wp == 0 && (buf == self.x.id() || buf == self.y.id()) && (i == 2 * tid || i == 2 * tid + 1)
    }

    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        bp == 0 && buf == self.out.id() ==> v == pack16(bf16_of_f32(self.r(l, 2 * i)), bf16_of_f32(self.r(l, 2 * i + 1)))
    }

    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        Some(0)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Saxpy16 {
    fn body(&self, th: &mut Thread<Self>) {
        let i = th.thread_idx();
        let x0 = uint_as_float(self.x.read(2 * i, th));
        let y0 = uint_as_float(self.y.read(2 * i, th));
        let x1 = uint_as_float(self.x.read(2 * i + 1, th));
        let y1 = uint_as_float(self.y.read(2 * i + 1, th));
        let lo = f_to_bf16(f_add(f_mul(self.a, x0), y0));
        let hi = f_to_bf16(f_add(f_mul(self.a, x1), y1));
        self.out.write(i, pack_exec(lo, hi), th);
    }
}

/// out[i] after the launch, in the block's view.
pub proof fn saxpy16_post(k: Saxpy16, l: Launch, i: int)
    requires
        l.wf(),
        k.pre(l),
        0 <= i < l.bdim,
        step(k, l, 0, 0, k.out.id(), i),
    ensures
        l.run.at(k.out.id(), i, 0, 1) == pack16(bf16_of_f32(k.r(l, 2 * i)), bf16_of_f32(k.r(l, 2 * i + 1))),
{
    assert(k.wr(l, 0, 0, 0, i as nat, k.out.id(), i));
    assert(sole_writer(k, l, 0, 0, i as nat, k.out.id(), i));
}

pub fn host() {
    let mut dev = Device::new();
    let x = dev.alloc(4);
    let y = dev.alloc(4);
    let out = dev.alloc(2);
    dev.upload(&x, 3, float_as_uint(2.0));
    dev.upload(&y, 3, float_as_uint(4.0));
    let k = Saxpy16 { a: 2.0, x, y, out };
    let run = launch_v(&mut dev, &k, 2);
    let w = dev.download(&k.out, 1);
    proof {
        let l = Launch { gdim: 1, bidx: 0, bdim: 2, cdim: 1, run: run@ };
        saxpy16_post(k, l, 1);
        assert(k.r(l, 3) == fadd(fmul(2.0f32, 2.0f32), 4.0f32));
        lemma_bf16_is_16_bits(k.r(l, 3));
        lemma_half_of_pack16(bf16_of_f32(k.r(l, 2)), bf16_of_f32(k.r(l, 3)));
    }
    assert(half(w, 1) == 0x4100);  //~ ERROR[msg:assertion failed]
}

} // verus!
