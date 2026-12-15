//! SPECIFICATION. The scores of one tile of sixteen queries against eight keys, accumulated
//! over `tiles` tiles of the queries: the matrix of sixteen rows and eight columns that `o`
//! defines, element (i, j) in cell `i * 8 + j` of `s`.
//!
//! A round is the product of the tensor cores on a tile, on top of what the rounds before
//! left; then the maximum of every row is taken, a running maximum is kept, and the row is
//! multiplied by 2^(old maximum - new maximum). The operations of the device on floats are
//! names here, not numbers: the specification fixes which operations are applied to which
//! values in which order, and an implementation that orders them otherwise does not meet it.
//! The maximum of a row is taken as the four lanes of a warp that hold the row take it.
use crate::gpu::*;
use crate::host::*;
use vstd::prelude::*;

verus! {

/// Row `r` of a matrix of sixteen BF16 columns that `m` holds from cell `at` on, two elements
/// to a cell and eight cells to a row.
pub open spec fn row(m: spec_fn(int) -> u32, at: int, r: int) -> Seq<u32> {
    Seq::new(16, |k: int| half(m(at + r * 8 + k / 2), (k % 2) as nat))
}

pub open spec fn neg_inf() -> f32 {
    f32_of_bits(0xff80_0000)
}

/// Element (i, j) of the accumulator (sixteen rows, eight columns) before tile `n`: what the
/// host supplied, then what the product on the tile before left there, multiplied by the
/// factor of its row. The factor is the one of the lane that holds the element, lane j / 2
/// of the four lanes of the row.
pub open spec fn o(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, i: int, j: int) -> f32
    decreases n, 1int,
{
    if n == 0 {
        f32_of_bits(cm(i * 8 + j))
    } else {
        fmul(
            d(qm, km, cm, (n - 1) as nat, i, j),
            fexp2(fsub(mx(qm, km, cm, (n - 1) as nat, i, j / 2), mx(qm, km, cm, n, i, j / 2))),
        )
    }
}

/// Element (i, j) of what the product on tile `n` leaves: a step of the device's function,
/// on row i of the sixteen rows of that tile.
pub open spec fn d(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, i: int, j: int) -> f32
    decreases n, 2int,
{
    mma_bf16_elem(i, j, row(qm, 128 * (n as int), i), row(km, 0, j), o(qm, km, cm, n, i, j))
}

/// The maximum of row i of that product, as lane t of the four lanes of the row takes it.
/// The device's maximum is not assumed to commute or to associate, so the four lanes do not
/// take the same expression: a lane takes its own two elements (columns 2t and 2t + 1),
/// then the pair of its neighbour, then what the other two lanes have at that point.
pub open spec fn pair(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, i: int, t: int) -> f32
    decreases n, 3int,
{
    fmax(d(qm, km, cm, n, i, 2 * t), d(qm, km, cm, n, i, 2 * t + 1))
}

pub open spec fn quad(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, i: int, t: int) -> f32
    decreases n, 4int,
{
    fmax(pair(qm, km, cm, n, i, t), pair(qm, km, cm, n, i, if t % 2 == 0 { t + 1 } else { t - 1 }))
}

pub open spec fn row_max(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, i: int, t: int) -> f32
    decreases n, 5int,
{
    fmax(quad(qm, km, cm, n, i, t), quad(qm, km, cm, n, i, (t + 2) % 4))
}

/// The running maximum of row i before tile `n`, as that lane keeps it.
pub open spec fn mx(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, n: nat, i: int, t: int) -> f32
    decreases n, 0int,
{
    if n == 0 {
        neg_inf()
    } else {
        fmax(mx(qm, km, cm, (n - 1) as nat, i, t), row_max(qm, km, cm, (n - 1) as nat, i, t))
    }
}

/// What the operator is given: four distinct global buffers of this device. `q` holds the
/// tiles of the queries, 128 cells each, and one tile more (an implementation may fetch a
/// tile before it knows that it is the last); `k` the keys, `c` what the accumulation starts
/// from, `s` the result.
pub open spec fn fits(dev: Device, q: &Buf, k: &Buf, c: &Buf, s: &Buf, tiles: u32) -> bool {
    &&& dev.allocated().contains(q.id()) && dev.allocated().contains(k.id())
    &&& dev.allocated().contains(c.id()) && dev.allocated().contains(s.id())
    &&& !q.shared() && !k.shared() && !c.shared() && !s.shared()
    &&& q.id() != k.id() && q.id() != c.id() && q.id() != s.id()
    &&& k.id() != c.id() && k.id() != s.id() && c.id() != s.id()
    &&& 1 <= tiles <= 4096
    &&& 128 * (tiles + 1) <= q.len()
    &&& k.len() == 64 && c.len() == 128 && s.len() == 128
}

pub trait TileScores {
    fn run(dev: &mut Device, q: &Buf, k: &Buf, c: &Buf, s: &Buf, tiles: u32)
        requires
            fits(*old(dev), q, k, c, s, tiles),
        ensures
            // every element of the result
            forall|i: int|
                0 <= i < 128 ==> f32_of_bits(#[trigger] final(dev).mem(s.id(), i)) == o(
                    |a: int| old(dev).mem(q.id(), a),
                    |a: int| old(dev).mem(k.id(), a),
                    |a: int| old(dev).mem(c.id(), a),
                    tiles as nat,
                    i / 8,
                    i % 8,
                ),
            only_changed(*old(dev), *final(dev), set![s.id()]),
    ;
}

/// The client. A host that knows the operator by this specification alone runs it on two
/// tiles and reads back a cell of the keys and a cell of a buffer the operator was not
/// given; of the result it knows the matrix.
pub fn client<T: TileScores>() {
    let mut dev = Device::new();
    let q = dev.alloc(384);
    let k = dev.alloc(64);
    let c = dev.alloc(128);
    let s = dev.alloc(128);
    let other = dev.alloc(4);
    dev.upload(&k, 7, 5);
    dev.upload(&other, 0, 11);
    let ghost before = dev;
    T::run(&mut dev, &q, &k, &c, &s, 2);
    let key = dev.download(&k, 7);
    assert(key == 5);
    let kept = dev.download(&other, 0);
    assert(kept == 11);
    let r = uint_as_float(dev.download(&s, 9 * 8 + 3));
    assert(r == o(
        |a: int| before.mem(q.id(), a),
        |a: int| before.mem(k.id(), a),
        |a: int| before.mem(c.id(), a),
        2,
        9,
        3,
    ));
}

} // verus!
