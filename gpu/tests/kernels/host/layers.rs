// Launches behind host functions: a layer as a function with a contract of its own, and a
// loop over layers.
// CUDA:
//   __global__ void scale(unsigned *w, unsigned *x, unsigned *y) {
//     y[threadIdx.x] = w[threadIdx.x] * x[threadIdx.x];
//   }
// `layer` launches the kernel and says what it leaves: the products in `y`, and every other
// buffer of the device as it was. It can say the second because the launch says it of the
// buffers that are not its arguments. `forward` runs layers in a loop, from `a` to `b` and
// back, and its invariant keeps the weights and whatever else the device holds. The host
// uploads a weight, an input and a value in a buffer that no layer has, runs two rounds, and
// reads all three back: the input times the weight four times, and the two others unchanged.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub open spec fn wmul(a: u32, b: u32) -> u32 {
    a.wrapping_mul(b)
}

/// `x` multiplied `n` times by `w`.
pub open spec fn scaled(w: u32, x: u32, n: nat) -> u32
    decreases n,
{
    if n == 0 {
        x
    } else {
        wmul(w, scaled(w, x, (n - 1) as nat))
    }
}

kernel fn scale(w: &Buf, x: &Buf, y: &Buf)
    requires
        grid_dim() == 1,
        block_dim() == 4,
        4 <= w.len(),
        4 <= x.len(),
        4 <= y.len(),
{
    y[thread_idx()] = w[thread_idx()].wrapping_mul(x[thread_idx()]);
}

/// The buffers of a layer: of this device, global, distinct, of four cells.
pub open spec fn layer_ok(dev: Device, w: &Buf, x: &Buf, y: &Buf) -> bool {
    &&& dev.allocated().contains(w.id())
    &&& dev.allocated().contains(x.id())
    &&& dev.allocated().contains(y.id())
    &&& !w.shared() && !x.shared() && !y.shared()
    &&& w.id() != x.id() && w.id() != y.id() && x.id() != y.id()
    &&& w.len() == 4 && x.len() == 4 && y.len() == 4
}

/// One layer: `y[i] = w[i] * x[i]`, and every other buffer holds what it held.
pub fn layer(dev: &mut Device, w: &Buf, x: &Buf, y: &Buf)
    requires
        layer_ok(*old(dev), w, x, y),
    ensures
        final(dev).allocated() == old(dev).allocated(),
        forall|i: int|
            0 <= i < 4 ==> #[trigger] final(dev).mem(y.id(), i) == wmul(old(dev).mem(w.id(), i), old(dev).mem(x.id(), i)),
        forall|buf: nat, i: int|
            old(dev).allocated().contains(buf) && !is_shared(buf) && buf != y.id() ==> #[trigger] final(dev).mem(buf, i)
                == old(dev).mem(buf, i),
{
    scale::launch(dev, 1, 4, w, x, y);
    proof {
        assert forall|i: int| 0 <= i < 4 implies #[trigger] dev.mem(y.id(), i) == wmul(
            old(dev).mem(w.id(), i),
            old(dev).mem(x.id(), i),
        ) by {
            assert(scale::y_cell(0, i as nat));
        }
    }
}

/// `rounds` times a layer from `a` to `b` and one from `b` back to `a`. Whatever the number
/// of rounds, only `a` and `b` changed.
pub fn forward(dev: &mut Device, w: &Buf, a: &Buf, b: &Buf, rounds: u32)
    requires
        layer_ok(*old(dev), w, a, b),
        rounds <= 1000,
    ensures
        final(dev).allocated() == old(dev).allocated(),
        forall|i: int|
            0 <= i < 4 ==> #[trigger] final(dev).mem(a.id(), i) == scaled(
                old(dev).mem(w.id(), i),
                old(dev).mem(a.id(), i),
                (2 * rounds) as nat,
            ),
        forall|buf: nat, i: int|
            old(dev).allocated().contains(buf) && !is_shared(buf) && buf != a.id() && buf != b.id()
                ==> #[trigger] final(dev).mem(buf, i) == old(dev).mem(buf, i),
{
    let ghost d0 = *dev;
    let mut r: u32 = 0;
    while r < rounds
        invariant
            r <= rounds <= 1000,
            layer_ok(*dev, w, a, b),
            dev.allocated() == d0.allocated(),
            forall|i: int|
                0 <= i < 4 ==> #[trigger] dev.mem(a.id(), i) == scaled(d0.mem(w.id(), i), d0.mem(a.id(), i), (2 * r) as nat),
            forall|buf: nat, i: int|
                d0.allocated().contains(buf) && !is_shared(buf) && buf != a.id() && buf != b.id() ==> #[trigger] dev.mem(buf, i)
                    == d0.mem(buf, i),
        decreases rounds - r,
    {
        layer(dev, w, a, b);
        layer(dev, w, b, a);
        proof {
            // two more factors
            assert forall|i: int| 0 <= i < 4 implies #[trigger] dev.mem(a.id(), i) == scaled(
                d0.mem(w.id(), i),
                d0.mem(a.id(), i),
                (2 * (r + 1)) as nat,
            ) by {
                reveal_with_fuel(scaled, 3);
            }
        }
        r = r + 1;
    }
}

pub fn host() {
    let mut dev = Device::new();
    let w = dev.alloc(4);
    let a = dev.alloc(4);
    let b = dev.alloc(4);
    let other = dev.alloc(4);
    dev.upload(&w, 1, 2);
    dev.upload(&a, 1, 3);
    dev.upload(&other, 0, 11);
    forward(&mut dev, &w, &a, &b, 2);
    let out = dev.download(&a, 1);
    proof {
        reveal_with_fuel(scaled, 5);
        assert(out == scaled(2, 3, 4));
    }
    assert(out == 48);  // 3 * 2 * 2 * 2 * 2
    let weight = dev.download(&w, 1);
    assert(weight == 2);
    let kept = dev.download(&other, 0);
    assert(kept == 11);
}

} // verus!
