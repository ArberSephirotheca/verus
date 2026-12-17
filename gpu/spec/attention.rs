//! SPECIFICATION. One head of attention: sixteen queries over a cache of `tiles` tiles, sixteen
//! keys and their values to a tile, eight numbers for each query in the result.
//!
//! The result of a query is the sum of the values, each times its weight 2^(score - maximum),
//! divided by the sum of the weights. The tiles are taken one after the other. The maximum is
//! the one of the scores so far, and what was summed up before is rescaled to the new one.
//!
//! The operations of the device on floats are names here, not numbers. Sums and maxima may be
//! taken in any order (`sum_of`, `max_of`): an implementation orders them as it likes, and where
//! the maximum is named twice, the two may come from different orders. What is fixed is what
//! goes into them, the tile size, the tensor cores for the scores and for the weighted values,
//! and that the weights are rounded to BF16 for the values and not for their own sum.
//! Nothing is said of the distance from the result in real numbers.
use crate::gpu::*;
use crate::host::*;
use vstd::prelude::*;

verus! {

/// An order in which numbers are combined, two at a time: number `i` as it is, or what one
/// order gives with what another gives.
pub enum Order {
    Number(int),
    Both(Box<Order>, Box<Order>),
}

impl Order {
    /// How often the order takes number `i`.
    pub open spec fn times(self, i: int) -> nat
        decreases self,
    {
        match self {
            Order::Number(j) => if i == j { 1 } else { 0 },
            Order::Both(a, b) => a.times(i) + b.times(i),
        }
    }

    /// What comes out when the device adds the numbers `x` in this order.
    pub open spec fn sum(self, x: spec_fn(int) -> f32) -> f32
        decreases self,
    {
        match self {
            Order::Number(i) => x(i),
            Order::Both(a, b) => fadd(a.sum(x), b.sum(x)),
        }
    }

    /// And when it takes their maximum.
    pub open spec fn max(self, x: spec_fn(int) -> f32) -> f32
        decreases self,
    {
        match self {
            Order::Number(i) => x(i),
            Order::Both(a, b) => fmax(a.max(x), b.max(x)),
        }
    }

    /// The order takes each number of `over` once, and no other.
    pub open spec fn takes(self, over: Set<int>) -> bool {
        forall|i: int| #[trigger] self.times(i) == if over.contains(i) { 1nat } else { 0 }
    }
}

/// `r` is the sum of the numbers `x(i)`, for `i` in `over`, taken in some order.
pub open spec fn sum_of(over: Set<int>, x: spec_fn(int) -> f32, r: f32) -> bool {
    exists|o: Order| o.takes(over) && r == #[trigger] o.sum(x)
}

/// `r` is the maximum of the numbers `x(i)`, for `i` in `over`, taken in some order.
pub open spec fn max_of(over: Set<int>, x: spec_fn(int) -> f32, r: f32) -> bool {
    exists|o: Order| o.takes(over) && r == #[trigger] o.max(x)
}

/// Row `r` of a matrix of sixteen BF16 columns that `m` holds from cell `at` on, two elements
/// to a cell and eight cells to a row.
pub open spec fn row(m: spec_fn(int) -> u32, at: int, r: int) -> Seq<u32> {
    Seq::new(16, |k: int| half(m(at + r * 8 + k / 2), (k % 2) as nat))
}

/// What the three buffers hold. `q`: query `r` is row `r`. `k`: key `k` is row `k % 8` of the
/// 64 cells from `64 * (k / 8)` on; tile `n` has the keys from `16 * n` on. `v`: number `c`
/// of the values of tile `n` is row `c` of the 64 cells from `128 * n` on, one column to a key.
pub struct Head {
    pub q: spec_fn(int) -> u32,
    pub k: spec_fn(int) -> u32,
    pub v: spec_fn(int) -> u32,
}

impl Head {
    /// The score of query `r` against key `k`, as the tensor cores compute it.
    pub open spec fn score(self, r: int, k: int) -> f32 {
        mma_bf16_elem(r, k % 8, row(self.q, 0, r), row(self.k, 64 * (k / 8), k % 8), 0.0f32)
    }

    /// The scores of query `r`, and minus infinity as number -1.
    pub open spec fn scores(self, r: int) -> spec_fn(int) -> f32 {
        |k: int| if k < 0 { f32_of_bits(0xff80_0000) } else { self.score(r, k) }
    }

    /// `m` is the maximum of the scores of query `r` on the first `n` tiles.
    pub open spec fn maximum(self, r: int, n: nat, m: f32) -> bool {
        max_of(Set::range(-1, 16 * n as int), self.scores(r), m)
    }

    /// `w` is the weight of key `k` for query `r`, relative to the maximum after `n` tiles.
    pub open spec fn weight(self, r: int, n: nat, k: int, w: f32) -> bool {
        exists|m: f32| #[trigger] self.maximum(r, n, m) && w == fexp2(fsub(self.score(r, k), m))
    }

    /// `w` are the weights of the sixteen keys of the last of `n` tiles.
    pub open spec fn weights(self, r: int, n: nat, w: Seq<f32>) -> bool {
        w.len() == 16 && forall|j: int| 0 <= j < 16 ==> self.weight(r, n, 16 * (n - 1) + j, #[trigger] w[j])
    }

    /// `f` takes a weight relative to the maximum after `n - 1` tiles to one relative to the
    /// maximum after `n`.
    pub open spec fn rescales(self, r: int, n: nat, f: f32) -> bool {
        exists|before: f32, m: f32| #[trigger]
            self.maximum(r, (n - 1) as nat, before) && #[trigger] self.maximum(r, n, m) && f == fexp2(fsub(before, m))
    }

    /// `d` is the sum of the weights of query `r` over `n` tiles: number -1 is what the tiles
    /// before left, rescaled.
    pub open spec fn weight_sum(self, r: int, n: nat, d: f32) -> bool
        decreases n,
    {
        if n == 0 {
            d == 0.0f32
        } else {
            exists|before: f32, f: f32, w: Seq<f32>|
                #![trigger fmul(before, f), self.weights(r, n, w)]
                self.weight_sum(r, (n - 1) as nat, before) && self.rescales(r, n, f) && self.weights(r, n, w) && sum_of(
                    Set::range(-1, 16),
                    |j: int| if j < 0 { fmul(before, f) } else { w[j] },
                    d,
                )
        }
    }

    /// `x` is the sum of the weighted values, number `c` of query `r`, over `n` tiles: a step of the
    /// tensor cores on what the tiles before left, rescaled.
    pub open spec fn weighted_sum(self, r: int, c: int, n: nat, x: f32) -> bool
        decreases n,
    {
        if n == 0 {
            x == 0.0f32
        } else {
            exists|before: f32, f: f32, w: Seq<f32>|
                #![trigger fmul(before, f), self.weights(r, n, w)]
                self.weighted_sum(r, c, (n - 1) as nat, before) && self.rescales(r, n, f) && self.weights(r, n, w) && x
                    == mma_bf16_elem(
                    r,
                    c,
                    Seq::new(16, |j: int| bf16_of_f32(w[j])),
                    row(self.v, 128 * (n - 1), c),
                    fmul(before, f),
                )
        }
    }

    /// `y` is number `c` of the result of query `r`.
    pub open spec fn result(self, r: int, c: int, tiles: nat, y: f32) -> bool {
        exists|x: f32, d: f32| #[trigger]
            self.weighted_sum(r, c, tiles, x) && #[trigger] self.weight_sum(r, tiles, d) && y == fdiv(x, d)
    }
}

/// What the operator is given: four distinct global buffers of this device.
pub open spec fn fits(dev: Device, q: &Buf, k: &Buf, v: &Buf, o: &Buf, tiles: u32) -> bool {
    &&& dev.allocated().contains(q.id()) && dev.allocated().contains(k.id())
    &&& dev.allocated().contains(v.id()) && dev.allocated().contains(o.id())
    &&& !q.shared() && !k.shared() && !v.shared() && !o.shared()
    &&& q.id() != k.id() && q.id() != v.id() && q.id() != o.id()
    &&& k.id() != v.id() && k.id() != o.id() && v.id() != o.id()
    &&& 1 <= tiles <= 4096
    &&& 128 * tiles <= k.len() && 128 * tiles <= v.len()
    &&& q.len() == 128 && o.len() == 128
}

/// What the buffers of the operator hold.
pub open spec fn held(dev: Device, q: &Buf, k: &Buf, v: &Buf) -> Head {
    Head { q: |i: int| dev.mem(q.id(), i), k: |i: int| dev.mem(k.id(), i), v: |i: int| dev.mem(v.id(), i) }
}

pub trait Attention {
    fn run(dev: &mut Device, q: &Buf, k: &Buf, v: &Buf, o: &Buf, tiles: u32)
        requires
            fits(*old(dev), q, k, v, o, tiles),
        ensures
            // every number of the result
            forall|i: int|
                0 <= i < 128 ==> held(*old(dev), q, k, v).result(
                    i / 8,
                    i % 8,
                    tiles as nat,
                    f32_of_bits(#[trigger] final(dev).mem(o.id(), i)),
                ),
            only_changed(*old(dev), *final(dev), set![o.id()]),
    ;
}

/// The client. A host that knows the operator by this specification alone runs it on two
/// tiles; it reads back a cell of the keys, a cell of a buffer that the operator was not
/// given, and number 3 of query 9.
pub fn client<T: Attention>() {
    let mut dev = Device::new();
    let q = dev.alloc(128);
    let k = dev.alloc(256);
    let v = dev.alloc(256);
    let o = dev.alloc(128);
    let other = dev.alloc(4);
    dev.upload(&k, 7, 5);
    dev.upload(&other, 0, 11);
    let ghost before = dev;
    T::run(&mut dev, &q, &k, &v, &o, 2);
    let key = dev.download(&k, 7);
    assert(key == 5);
    let kept = dev.download(&other, 0);
    assert(kept == 11);
    let y = uint_as_float(dev.download(&o, 9 * 8 + 3));
    assert(held(before, &q, &k, &v).result(9, 3, 2, y));
}

} // verus!
