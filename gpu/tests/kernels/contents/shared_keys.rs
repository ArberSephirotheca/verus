// The keys of a product on the tensor cores, in a page of a cache that the kernel also stores
// to (RFC 0012, RFC 0013): two sequences continue one prompt. Block b, one warp, scores 16
// queries against the 8 keys in the page that `prompt[b]` names, and stores the 128 scores,
// as their bits, into the page that `own[b]` names, of the same cache. The contract says that
// no page is stored to by two blocks and that no page with keys is stored to.
// The launch tells the host a score as the device's function of a row of `q` and of a key as
// the cache held it before the launch, in the page that the table names. The host: both
// blocks have their keys in page 7, and block 1 stores into page 9.
// PTX: mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32.
// No twin: the reference reads `mma_sync` on `wmma` fragments, not registers that a kernel
// fills itself.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

kernel fn scores(q: &Buf, prompt: &Buf, own: &Buf, cache: &Buf)
    requires
        block_dim() == 32,
        grid_dim() <= prompt.len(),
        prompt.len() == own.len(),
        q.len() == 128,              // 16 queries of 16 elements of 16 bits, two to a cell
        256 * 128 <= cache.len(),    // pages of 128 cells: 8 keys, or 16 x 8 scores
        forall|i: int| 0 <= i < prompt.len() ==> prompt[i] < 256,
        forall|i: int| 0 <= i < own.len() ==> own[i] < 256,
        forall|i: int, j: int| 0 <= i < j < own.len() ==> own[i] != own[j],
        forall|i: int, j: int| 0 <= i < prompt.len() && 0 <= j < own.len() ==> prompt[i] != own[j],
{
    let from = prompt[block_idx()] * 128;
    let to = own[block_idx()] * 128;
    let g = thread_idx() / 4;
    let t = thread_idx() % 4;
    let a = [q[g * 8 + t], q[(g + 8) * 8 + t], q[g * 8 + t + 4], q[(g + 8) * 8 + t + 4]];
    let b = [cache[from + g * 8 + t], cache[from + g * 8 + t + 4]];
    let d = mma_bf16([0.0; 4], a, b);
    cache[to + g * 8 + 2 * t] = float_as_uint(d[0]);
    cache[to + g * 8 + 2 * t + 1] = float_as_uint(d[1]);
    cache[to + (g + 8) * 8 + 2 * t] = float_as_uint(d[2]);
    cache[to + (g + 8) * 8 + 2 * t + 1] = float_as_uint(d[3]);
}

/// Row `r` of a matrix of sixteen BF16 columns that `m` holds from cell `at` on, two elements
/// to a cell and eight cells to a row.
pub open spec fn row(m: spec_fn(int) -> u32, at: int, r: int) -> Seq<u32> {
    Seq::new(16, |k: int| half(m(at + r * 8 + k / 2), (k % 2) as nat))
}

/// Element (9, 3) of what block `b` computes, in the host's terms: the device's function of
/// query 9 and of key 3 of the page that entry `b` of the table names.
proof fn element_9_3(qm: spec_fn(int) -> u32, pm: spec_fn(int) -> u32, cm: spec_fn(int) -> u32, b: nat)
    ensures
        scores::mma_0_d(qm, pm, cm, b, 0, 9, 3) == mma_bf16_elem(9, 3, row(qm, 0, 9), row(cm, 128 * pm(b as int), 3), 0.0f32),
{
    reveal(scores::mma_0_d);
    lemma_f32_of_its_bits(0.0f32);
    assert(Seq::new(16, |k: int| scores::mma_0_a(qm, pm, cm, b, 0, 9, k)) =~= row(qm, 0, 9));
    assert(Seq::new(16, |k: int| scores::mma_0_b(qm, pm, cm, b, 0, k, 3)) =~= row(cm, 128 * pm(b as int), 3));
}

pub fn host() {
    let mut dev = Device::new();
    let q = dev.alloc(128);
    let prompt = dev.alloc(2);
    let own = dev.alloc(2);
    let cache = dev.alloc(256 * 128);
    dev.upload(&prompt, 0, 7);
    dev.upload(&prompt, 1, 7);
    dev.upload(&own, 0, 3);
    dev.upload(&own, 1, 9);
    let ghost before = dev;
    scores::launch(&mut dev, 2, 32, &q, &prompt, &own, &cache);
    // element (9, 3) of the result is element 3 of the fragment of lane 5
    assert(scores::cache_cell(1, 5));
    let r = uint_as_float(dev.download(&cache, 9 * 128 + 9 * 8 + 3));
    let ghost qm = |i: int| before.mem(q.id(), i);
    let ghost cm = |i: int| before.mem(cache.id(), i);
    proof {
        element_9_3(qm, |i: int| before.mem(prompt.id(), i), cm, 1);
    }
    // the keys of block 1 are in page 7, as the cache held it before the launch
    assert(r == mma_bf16_elem(9, 3, row(qm, 0, 9), row(cm, (128 * 7) as int, 3), 0.0f32));
}

} // verus!
