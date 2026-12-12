// `s += q * kt`: the tile of C is loaded from the buffer that the result is stored to. Every
// lane loads and stores its own four cells, so there is no race. What a lane loaded from `s`
// is a cell as it is when the block starts, which every lane can state of every other lane;
// for the host that is the cell of the device before the launch. So the host learns the
// element as for tensor/tile.rs, with `s` before the launch where that kernel has `c`.
// PTX: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32. No twin, as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn accumulate(q: &Buf, kt: &Buf, s: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        q.len() == 128,
        kt.len() == 64,
        s.len() == 128,
{
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let a = [q[g * 8 + t], q[(g + 8) * 8 + t], q[g * 8 + t + 4], q[(g + 8) * 8 + t + 4]];
    let b = [kt[g * 8 + t], kt[g * 8 + t + 4]];
    let acc = [s[g * 8 + 2 * t], s[g * 8 + 2 * t + 1], s[(g + 8) * 8 + 2 * t], s[(g + 8) * 8 + 2 * t + 1]];
    let d = mma_bf16(acc, a, b);
    s[g * 8 + 2 * t] = d[0];
    s[g * 8 + 2 * t + 1] = d[1];
    s[(g + 8) * 8 + 2 * t] = d[2];
    s[(g + 8) * 8 + 2 * t + 1] = d[3];
}

/// Row `r` of a matrix of sixteen BF16 columns that `m` holds from cell `at` on, two elements
/// to a cell and eight cells to a row.
pub open spec fn row(m: spec_fn(int) -> u32, at: int, r: int) -> Seq<u32> {
    Seq::new(16, |k: int| half(m(at + r * 8 + k / 2), (k % 2) as nat))
}

/// Element (9, 3) of what the kernel computes: the device's function of row 9 of `q`, of row
/// 3 of `kt` and of cell (9, 3) of `s` before the launch.
proof fn element_9_3(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, sm: spec_fn(int) -> u32)
    ensures
        accumulate::mma_0_d(qm, km, sm, 0, 9, 3) == mma_bf16_elem(
            9,
            3,
            row(qm, 0, 9),
            row(km, 0, 3),
            f32_of_bits(sm((9 * 8 + 3) as int)),
        ),
{
    reveal(accumulate::mma_0_d);
    assert(Seq::new(16, |k: int| accumulate::mma_0_a(qm, km, sm, 0, 9, k)) =~= row(qm, 0, 9));
    assert(Seq::new(16, |k: int| accumulate::mma_0_b(qm, km, sm, 0, k, 3)) =~= row(km, 0, 3));
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(128);
    let kt = dev.alloc(64);
    let s = dev.alloc(128);
    dev.upload(&s, 9 * 8 + 3, float_as_uint(3.0));
    let ghost before = dev;
    accumulate::launch(&mut dev, 1, 32, &q, &kt, &s);
    assert(accumulate::s_cell(0, 5));
    let r = uint_as_float(dev.download(&s, 9 * 8 + 3));
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost km = |i: int| before.mem(kt.id(), i);
    proof {
        element_9_3(qm, km, |i: int| before.mem(s.id(), i));
        lemma_f32_of_its_bits(3.0f32);
    }
    assert(r == mma_bf16_elem(9, 3, row(qm, 0, 9), row(km, 0, 3), 3.0f32));
}

} // verus!
