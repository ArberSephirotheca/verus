// Two accumulators in one loop: every iteration multiplies a tile of `q` by two tiles of
// keys, eight keys to an instruction, and adds each product to a register of its own. Each
// register is its own function of the iteration (`mma_0_acc`, `mma_1_acc`); the two
// instructions are at two places of the schedule of the warp in every iteration. The host
// launches two iterations and learns an element of each register: (1, 2) of the first
// eight keys, and (1, 2) of the second eight, which is column 10 of the sixteen.
// PTX: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32, twice in a loop. No twin, as
// tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn pair(q: &Buf, kt: &Buf, s: &Buf<f32>, n: u32)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        n <= 4,
        q.len() == 128 * 4,
        kt.len() == 128 * 4,
        s.len() == 256,
{
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let mut d0 = [0.0; 4];
    let mut d1 = [0.0; 4];
    for i in 0..n {
        let a = [
            q[i * 128 + g * 8 + t],
            q[i * 128 + (g + 8) * 8 + t],
            q[i * 128 + g * 8 + t + 4],
            q[i * 128 + (g + 8) * 8 + t + 4],
        ];
        let b0 = [kt[i * 128 + g * 8 + t], kt[i * 128 + g * 8 + t + 4]];
        let b1 = [kt[i * 128 + (g + 8) * 8 + t], kt[i * 128 + (g + 8) * 8 + t + 4]];
        d0 = mma_bf16(d0, a, b0);
        d1 = mma_bf16(d1, a, b1);
    }
    s[g * 16 + 2 * t] = d0[0];
    s[g * 16 + 2 * t + 8] = d1[0];
}

/// Row `r` of a matrix of sixteen BF16 columns that `m` holds from cell `at` on, two elements
/// to a cell and eight cells to a row.
pub open spec fn row(m: spec_fn(int) -> u32, at: int, r: int) -> Seq<u32> {
    Seq::new(16, |k: int| half(m(at + r * 8 + k / 2), (k % 2) as nat))
}

/// Row 1 of tile `i` of `q` times key `key` of tile `i` of `kt`, added to `c`.
pub open spec fn product(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, i: int, key: int, c: f32) -> f32 {
    mma_bf16_elem(1, 2, row(qm, i * 128, 1), row(km, i * 128, key), c)
}

/// Lane 5 holds element (1, 2) in the first element of each register. One iteration of the
/// first register: key 2 of the tile.
proof fn first_eight(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, i: int)
    requires
        0 <= i,
    ensures
        pair::mma_0_acc(qm, km, i + 1, 5, 0) == product(qm, km, i, 2, pair::mma_0_acc(qm, km, i, 5, 0)),
{
    reveal(pair::mma_0_d);
    assert(Seq::new(16, |k: int| pair::mma_0_a(qm, km, i, 0, 1, k)) =~= row(qm, i * 128, 1));
    assert(Seq::new(16, |k: int| pair::mma_0_b(qm, km, i, 0, k, 2)) =~= row(km, i * 128, 2));
}

/// One iteration of the second register: key 10 of the tile.
proof fn second_eight(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, i: int)
    requires
        0 <= i,
    ensures
        pair::mma_1_acc(qm, km, i + 1, 5, 0) == product(qm, km, i, 10, pair::mma_1_acc(qm, km, i, 5, 0)),
{
    reveal(pair::mma_1_d);
    assert(Seq::new(16, |k: int| pair::mma_1_a(qm, km, i, 0, 1, k)) =~= row(qm, i * 128, 1));
    assert(Seq::new(16, |k: int| pair::mma_1_b(qm, km, i, 0, k, 2)) =~= row(km, i * 128, 10));
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(128 * 4);
    let kt = dev.alloc(128 * 4);
    let s = dev.alloc(256);
    let ghost before = dev;
    pair::launch(&mut dev, 1, 32, &q, &kt, &s, 2);
    assert(pair::s_cell(0, 5));
    let r0 = uint_as_float(dev.download(&s, 1 * 16 + 2));
    let r1 = uint_as_float(dev.download(&s, 1 * 16 + 10));
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost km = |i: int| before.mem(kt.id(), i);
    proof {
        first_eight(qm, km, 0);
        first_eight(qm, km, 1);
        second_eight(qm, km, 0);
        second_eight(qm, km, 1);
    }
    assert(r0 == product(qm, km, 1, 2, product(qm, km, 0, 2, 0.0f32)));
    assert(r1 == product(qm, km, 1, 10, product(qm, km, 0, 10, 0.0f32)));
}

} // verus!
