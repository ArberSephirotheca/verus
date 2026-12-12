// The keys of a product on the tensor cores, read through a page table (RFC 0013): one
// warp scores 16 queries against 8 keys (RFC 0012), and key j is in page `pt[j]` of
// `kv`. That the loads of `kv` are in bounds is the last clause of the contract, a fact about
// what `pt` holds. The host puts key j in page 3 * j mod 4 and learns a score as the device's
// function of a row of `q` and of the key in the page that the table names: key 3 is in
// page 1.
// PTX: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32.
// No twin: the reference reads `mma_sync` on `wmma` fragments, not registers that a kernel
// fills itself.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn scores(q: &Buf, pt: &Buf, kv: &Buf, s: &Buf<f32>)
    requires
        grid_dim() == 1,
        block_dim() == 32,
        q.len() == 128,       // 16 queries of 16 elements of 16 bits, two to a cell
        pt.len() == 8,        // key j is in page pt[j]
        kv.len() == 4 * 8,    // four pages of one key: 16 elements, two to a cell
        s.len() == 128,       // 16 x 8 scores
        forall|j: int| 0 <= j < 8 ==> pt[j] < 4,
{
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let a = [q[g * 8 + t], q[(g + 8) * 8 + t], q[g * 8 + t + 4], q[(g + 8) * 8 + t + 4]];
    // column g of B is the key in the page that the table names
    let page = pt[g];
    let b = [kv[page * 8 + t], kv[page * 8 + t + 4]];
    let d = mma_bf16([0.0; 4], a, b);
    s[g * 8 + 2 * t] = d[0];
    s[g * 8 + 2 * t + 1] = d[1];
    s[(g + 8) * 8 + 2 * t] = d[2];
    s[(g + 8) * 8 + 2 * t + 1] = d[3];
}

/// Row `r` of a matrix of sixteen BF16 columns that `m` holds, two elements to a cell and
/// eight cells to a row.
pub open spec fn row(m: spec_fn(int) -> u32, r: int) -> Seq<u32> {
    Seq::new(16, |k: int| half(m(r * 8 + k / 2), (k % 2) as nat))
}

/// Element (9, 3) of what the kernel computes, in the host's terms: the device's function of
/// query 9 and of the key in the page that entry 3 of the table names.
proof fn element_9_3(qm: spec_fn(int) -> u32, pm: spec_fn(int) -> u32, km: spec_fn(int) -> u32)
    ensures
        scores::mma_0_d(qm, pm, km, 0, 9, 3) == mma_bf16_elem(9, 3, row(qm, 9), row(km, pm(3) as int), 0.0f32),
{
    reveal(scores::mma_0_d);
    lemma_f32_of_its_bits(0.0f32);
    assert(Seq::new(16, |k: int| scores::mma_0_a(qm, pm, km, 0, 9, k)) =~= row(qm, 9));
    assert(Seq::new(16, |k: int| scores::mma_0_b(qm, pm, km, 0, k, 3)) =~= row(km, pm(3) as int));
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(128);
    let pt = dev.alloc(8);
    let kv = dev.alloc(32);
    let s = dev.alloc(128);
    // key j is in page 3 * j mod 4
    let mut j: u32 = 0;
    while j < 8
        invariant
            j <= 8,
            pt.len() == 8,
            !q.shared() && !pt.shared() && !kv.shared() && !s.shared(),
            dev.allocated().contains(q.id()),
            dev.allocated().contains(pt.id()),
            dev.allocated().contains(kv.id()),
            dev.allocated().contains(s.id()),
            forall|i: int| 0 <= i < j ==> dev.mem(pt.id(), i) == (3 * i) % 4,
        decreases 8 - j,
    {
        dev.upload(&pt, j, (3 * j) % 4);
        j += 1;
    }
    let ghost before = dev;
    scores::launch(&mut dev, 1, 32, &q, &pt, &kv, &s);
    // element (9, 3) of the result is element 3 of the fragment of lane 5
    assert(scores::s_cell(0, 5));
    let r = uint_as_float(dev.download(&s, 9 * 8 + 3));
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost km = |i: int| before.mem(kv.id(), i);
    proof {
        element_9_3(qm, |i: int| before.mem(pt.id(), i), km);
    }
    // key 3 is in page 1
    assert(r == mma_bf16_elem(9, 3, row(qm, 9), row(km, 1), 0.0f32));
}

} // verus!
