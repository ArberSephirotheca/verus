// A register that another thread staged in shared memory. Before the barrier thread `31 - L`
// stores into `sq` what lane `L` needs as its first register of A; after the barrier lane
// `L` loads it from there. What a lane finds in `sq` is not something another lane could
// state from the launch alone. But the cell has its value from one store of the block phase
// before, by the thread whose index is the cell, so the kernel states the word as what that
// thread stored: a cell of `q`. The body shows it of the lane's own word: that phase is
// over, the thread executes the store and is the only one that may store to the cell. The
// host then learns the element as for tensor/tile.rs, in terms of `q`.
// PTX: st.shared, bar.sync, ld.shared, mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32.
// No twin, as tensor/tile.rs.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn staged(q: &Buf, kt: &Buf, c: &Buf<f32>, s: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        q.len() == 128,
        kt.len() == 64,
        c.len() == 128,
        s.len() == 128,
{
    let sq = shared_buf(32);
    let m = 31 - thread_idx();
    sq[thread_idx()] = q[(m / 4) * 8 + m % 4];
    sync_threads();
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let a = [sq[31 - thread_idx()], q[(g + 8) * 8 + t], q[g * 8 + t + 4], q[(g + 8) * 8 + t + 4]];
    let b = [kt[g * 8 + t], kt[g * 8 + t + 4]];
    let acc = [c[g * 8 + 2 * t], c[g * 8 + 2 * t + 1], c[(g + 8) * 8 + 2 * t], c[(g + 8) * 8 + 2 * t + 1]];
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

/// Element (1, 3): row 1 of A is in the first and the third register of lanes 4 to 7, and
/// the first is the staged one.
proof fn element_1_3(qm: spec_fn(int) -> u32, km: spec_fn(int) -> u32, cm: spec_fn(int) -> u32)
    ensures
        staged::mma_0_d(qm, km, cm, 0, 1, 3) == mma_bf16_elem(
            1,
            3,
            row(qm, 0, 1),
            row(km, 0, 3),
            f32_of_bits(cm((1 * 8 + 3) as int)),
        ),
{
    reveal(staged::mma_0_d);
    assert(Seq::new(16, |k: int| staged::mma_0_a(qm, km, cm, 0, 1, k)) =~= row(qm, 0, 1));
    assert(Seq::new(16, |k: int| staged::mma_0_b(qm, km, cm, 0, k, 3)) =~= row(km, 0, 3));
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(128);
    let kt = dev.alloc(64);
    let c = dev.alloc(128);
    let s = dev.alloc(128);
    dev.upload(&c, 1 * 8 + 3, float_as_uint(3.0));
    let ghost before = dev;
    staged::launch(&mut dev, 1, 32, &q, &kt, &c, &s);
    assert(staged::s_cell(0, 5));
    let r = uint_as_float(dev.download(&s, 1 * 8 + 3));
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost km = |i: int| before.mem(kt.id(), i);
    proof {
        element_1_3(qm, km, |i: int| before.mem(c.id(), i));
        lemma_f32_of_its_bits(3.0f32);
    }
    assert(r == mma_bf16_elem(1, 3, row(qm, 0, 1), row(km, 0, 3), 3.0f32));
}

} // verus!
