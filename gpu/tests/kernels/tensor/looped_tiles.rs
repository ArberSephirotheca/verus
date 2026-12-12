// An accumulator over the tiles of two buffers: iteration `i` loads its registers of A from
// tile `i` of `q` and of B from tile `i` of `kt`, and adds their product to the register.
// What a lane supplies as A and B then depends on the iteration, and the functions of the
// instruction take the value of the loop variable. The number of tiles is a parameter, and
// the loop is under a condition that the whole block takes alike. The host launches it for
// two tiles and learns element (1, 3): the device's function of row 1 of the second tile of
// `q`, row 3 of the second tile of `kt`, and the same of the first tiles and zero.
// PTX: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 in a loop. No twin, as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn tiles(q: &Buf, kt: &Buf, s: &Buf<f32>, n: u32, on: bool)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        n <= 8,
        q.len() == 128 * 8,
        kt.len() == 64 * 8,
        s.len() == 128,
{
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let mut d = [0.0; 4];
    if on {
        for i in 0..n {
            let a = [
                q[i * 128 + g * 8 + t],
                q[i * 128 + (g + 8) * 8 + t],
                q[i * 128 + g * 8 + t + 4],
                q[i * 128 + (g + 8) * 8 + t + 4],
            ];
            let b = [kt[i * 64 + g * 8 + t], kt[i * 64 + g * 8 + t + 4]];
            d = mma_bf16(d, a, b);
        }
    }
    s[g * 8 + 2 * t] = d[0];
    s[g * 8 + 2 * t + 1] = d[1];
}

/// Row `r` of a matrix of sixteen BF16 columns that `m` holds from cell `at` on, two elements
/// to a cell and eight cells to a row.
pub open spec fn row(m: spec_fn(int) -> u32, at: int, r: int) -> Seq<u32> {
    Seq::new(16, |k: int| half(m(at + r * 8 + k / 2), (k % 2) as nat))
}

/// Element (1, 3) of the product of tile `i`, added to `c`.
pub open spec fn tile_1_3(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, i: int, c: f32) -> f32 {
    mma_bf16_elem(1, 3, row(qm, i * 128, 1), row(km, i * 64, 3), c)
}

/// Lane 5 holds element (1, 3) in the second element of its register. One iteration: tile
/// `i` is added to what the register held.
proof fn one_tile(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, i: int)
    requires
        0 <= i,
    ensures
        tiles::mma_0_acc(qm, km, i + 1, 5, 1) == tile_1_3(qm, km, i, tiles::mma_0_acc(qm, km, i, 5, 1)),
{
    reveal(tiles::mma_0_d);
    assert(Seq::new(16, |k: int| tiles::mma_0_a(qm, km, i, 0, 1, k)) =~= row(qm, i * 128, 1));
    assert(Seq::new(16, |k: int| tiles::mma_0_b(qm, km, i, 0, k, 3)) =~= row(km, i * 64, 3));
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(128 * 8);
    let kt = dev.alloc(64 * 8);
    let s = dev.alloc(128);
    let ghost before = dev;
    tiles::launch(&mut dev, 1, 32, &q, &kt, &s, 2, true);
    assert(tiles::s_cell(0, 5));
    let r = uint_as_float(dev.download(&s, 1 * 8 + 3));
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost km = |i: int| before.mem(kt.id(), i);
    proof {
        one_tile(qm, km, 0);
        one_tile(qm, km, 1);
    }
    assert(r == tile_1_3(qm, km, 1, tile_1_3(qm, km, 0, 0.0f32)));
}

} // verus!
