// The kernels of the decoder of `decoder_cached.rs`, and what their loops compute. A sequence
// is a block: every kernel is launched on a grid of as many blocks as there are sequences. A
// row of a sequence is 64 cells of a buffer, of which a kernel uses the first 32, or all.
// The model is one buffer, laid out as `gpu/spec/decoder.rs` says.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

// ---- what a loop computes: a number, and each next one added to it or compared with it. A
// row is given by the numbers of a buffer and the cell where it starts --------------------
/// The `n` numbers from `x(lo)` on, added one after the other.
pub open spec fn added(x: spec_fn(int) -> f32, lo: int, n: nat) -> f32
    decreases n,
{
    if n <= 1 {
        x(lo)
    } else {
        fadd(added(x, lo, (n - 1) as nat), x(lo + n - 1))
    }
}

/// The largest of the `n` numbers from `x(lo)` on, as a walk over them finds it.
pub open spec fn largest(x: spec_fn(int) -> f32, lo: int, n: nat) -> f32
    decreases n,
{
    if n <= 1 {
        x(lo)
    } else {
        fmax(largest(x, lo, (n - 1) as nat), x(lo + n - 1))
    }
}

/// Where a walk over the `n` numbers from `x(at)` on finds the largest: it moves on when the
/// one it has is less than the next.
pub open spec fn walked(x: spec_fn(int) -> f32, at: int, n: nat) -> int
    decreases n,
{
    if n <= 1 {
        0
    } else if flt(x(at + walked(x, at, (n - 1) as nat)), x(at + n - 1)) {
        n - 1
    } else {
        walked(x, at, (n - 1) as nat)
    }
}

/// The sum of the squares of the `n` numbers from `x(at)` on.
pub open spec fn squares(x: spec_fn(int) -> f32, at: int, n: nat) -> f32 {
    added(|c: int| fmul(x(at + c), x(at + c)), 0, n)
}

/// The sum of the products of the `n` numbers from `w(wa)` on with those from `x(xa)` on.
pub open spec fn dot(w: spec_fn(int) -> f32, x: spec_fn(int) -> f32, wa: int, xa: int, n: nat) -> f32 {
    added(|c: int| fmul(w(wa + c), x(xa + c)), 0, n)
}

/// The same with the bias `b` before the first product.
pub open spec fn dot_b(w: spec_fn(int) -> f32, x: spec_fn(int) -> f32, wa: int, xa: int, b: f32, n: nat) -> f32 {
    added(
        |c: int|
            if c < 0 {
                b
            } else {
                fmul(w(wa + c), x(xa + c))
            },
        -1,
        n + 1,
    )
}

/// The score of the query of 8 numbers from `q(qa)` on against key `j`: a key every 16 cells
/// from `k(ka)` on.
pub open spec fn score(q: spec_fn(int) -> f32, k: spec_fn(int) -> f32, qa: int, ka: int, j: int) -> f32 {
    fmul(dot(q, k, qa, ka + j * 16, 8), 0.51006973f32)
}

/// The largest score against the first `n` keys.
pub open spec fn top(q: spec_fn(int) -> f32, k: spec_fn(int) -> f32, qa: int, ka: int, n: nat) -> f32 {
    largest(|j: int| score(q, k, qa, ka, j), 0, n)
}

/// The weight of key `j` when the largest score is `m`.
pub open spec fn weight(q: spec_fn(int) -> f32, k: spec_fn(int) -> f32, qa: int, ka: int, m: f32, j: int) -> f32 {
    fexp2(fsub(score(q, k, qa, ka, j), m))
}

/// The sum of the weights of the first `n` keys.
pub open spec fn weights(q: spec_fn(int) -> f32, k: spec_fn(int) -> f32, qa: int, ka: int, m: f32, n: nat) -> f32 {
    added(|j: int| weight(q, k, qa, ka, m, j), 0, n)
}

/// The sum of the first `n` values, each times the weight of its key: a value every 16 cells
/// from `v(va)` on.
pub open spec fn weighted(
    q: spec_fn(int) -> f32,
    k: spec_fn(int) -> f32,
    v: spec_fn(int) -> f32,
    qa: int,
    ka: int,
    va: int,
    m: f32,
    n: nat,
) -> f32 {
    added(|j: int| fmul(weight(q, k, qa, ka, m, j), v(va + j * 16)), 0, n)
}

// ---- the kernels ---------------------------------------------------------------------------
/// The row of each sequence's token.
kernel fn embed(tok: &Buf, w: &Buf<f32>, x: &Buf<f32>)
    requires
        block_dim() == 32,
        grid_dim() <= 16,
        grid_dim() <= tok.len(),
        1024 <= x.len(),
        2048 <= w.len(),
        forall|i: int| 0 <= i < tok.len() ==> tok[i] < 64,
{
    let t = tok[block_idx()];
    x[block_idx() * 64 + thread_idx()] = w[t * 32 + thread_idx()];
}

/// The norm, with the weights from cell `at` of the model on.
kernel fn norm(w: &Buf<f32>, at: u32, x: &Buf<f32>, y: &Buf<f32>)
    requires
        block_dim() == 32,
        grid_dim() <= 16,
        1024 <= x.len(),
        1024 <= y.len(),
        at + 32 <= 21280,
        21280 <= w.len(),
{
    let s = shared_buf::<f32>(32);
    let v = x[block_idx() * 64 + thread_idx()];
    s[thread_idx()] = v * v;
    sync_threads();
    let first = x[block_idx() * 64];
    let mut acc: f32 = first * first;
    for j in 1..32u32
        invariant
            acc == squares(|i: int| old(x)[i], (block_idx() * 64) as int, j as nat),
    {
        acc = acc + s[j];
    }
    let r = (acc / 32.0 + 0.000001).sqrt();
    y[block_idx() * 64 + thread_idx()] = v / r * w[at + thread_idx()];
}

/// A projection of a row of 32 numbers with a bias: thread `r` has row `r` of the weights.
kernel fn linear_b(w: &Buf<f32>, wa: u32, ba: u32, x: &Buf<f32>, y: &Buf<f32>)
    requires
        block_dim() <= 32,
        grid_dim() <= 16,
        1024 <= x.len(),
        1024 <= y.len(),
        wa + 1024 <= 21280,
        ba + 32 <= 21280,
        21280 <= w.len(),
{
    let mut acc: f32 = w[ba + thread_idx()];
    for j in 0..32u32
        invariant
            acc == dot_b(
                |i: int| old(w)[i],
                |i: int| old(x)[i],
                (wa + thread_idx() * 32) as int,
                (block_idx() * 64) as int,
                old(w)[(ba + thread_idx()) as int],
                j as nat,
            ),
    {
        acc = acc + w[wa + thread_idx() * 32 + j] * x[block_idx() * 64 + j];
    }
    y[block_idx() * 64 + thread_idx()] = acc;
}

/// A projection of a row of 32 numbers without a bias.
kernel fn linear(w: &Buf<f32>, wa: u32, x: &Buf<f32>, y: &Buf<f32>)
    requires
        block_dim() <= 64,
        grid_dim() <= 16,
        1024 <= x.len(),
        1024 <= y.len(),
        wa + 2048 <= 21280,
        21280 <= w.len(),
{
    let mut acc: f32 = w[wa + thread_idx() * 32] * x[block_idx() * 64];
    for j in 1..32u32
        invariant
            acc == dot(|i: int| old(w)[i], |i: int| old(x)[i], (wa + thread_idx() * 32) as int, (block_idx() * 64) as int, j as nat),
    {
        acc = acc + w[wa + thread_idx() * 32 + j] * x[block_idx() * 64 + j];
    }
    y[block_idx() * 64 + thread_idx()] = acc;
}

/// A projection of a row of 64 numbers to one of 32, without a bias.
kernel fn linear_down(w: &Buf<f32>, wa: u32, x: &Buf<f32>, y: &Buf<f32>)
    requires
        block_dim() == 32,
        grid_dim() <= 16,
        1024 <= x.len(),
        1024 <= y.len(),
        wa + 2048 <= 21280,
        21280 <= w.len(),
{
    let mut acc: f32 = w[wa + thread_idx() * 64] * x[block_idx() * 64];
    for j in 1..64u32
        invariant
            acc == dot(|i: int| old(w)[i], |i: int| old(x)[i], (wa + thread_idx() * 64) as int, (block_idx() * 64) as int, j as nat),
    {
        acc = acc + w[wa + thread_idx() * 64 + j] * x[block_idx() * 64 + j];
    }
    y[block_idx() * 64 + thread_idx()] = acc;
}

/// The sum of two rows.
kernel fn add(a: &Buf<f32>, b: &Buf<f32>, y: &Buf<f32>)
    requires
        block_dim() == 32,
        grid_dim() <= 16,
        1024 <= a.len(),
        1024 <= b.len(),
        1024 <= y.len(),
{
    let i = block_idx() * 64 + thread_idx();
    y[i] = a[i] + b[i];
}

/// The gate of the MLP.
kernel fn gate(g: &Buf<f32>, u: &Buf<f32>, y: &Buf<f32>)
    requires
        block_dim() == 64,
        grid_dim() <= 16,
        1024 <= g.len(),
        1024 <= u.len(),
        1024 <= y.len(),
{
    let i = block_idx() * 64 + thread_idx();
    let a = g[i];
    y[i] = a / (1.0 + (0.0 - a * 1.442695).exp2()) * u[i];
}

/// The rotary turn of four heads of queries by the angles of position `p`: of the 8 numbers
/// of a head, number `e` and number `e + 4` are a pair.
kernel fn turn(w: &Buf<f32>, p: u32, q: &Buf<f32>, y: &Buf<f32>)
    requires
        block_dim() == 32,
        grid_dim() <= 16,
        p < 64,
        2560 <= w.len(),
        1024 <= q.len(),
        1024 <= y.len(),
{
    let e = thread_idx() % 8;
    let at = block_idx() * 64 + thread_idx();
    let c = w[2048 + p * 8 + e % 4];
    let s = w[2048 + p * 8 + 4 + e % 4];
    let a = q[at] * c;
    y[at] = if e < 4 {
        a - q[at + 4] * s
    } else {
        a + q[at - 4] * s
    };
}

/// The key and the value of position `p` go into the caches of layer `l`, the key turned. A
/// sequence has 1024 cells of a layer's keys: 16 for each of 64 positions.
kernel fn keep(w: &Buf<f32>, l: u32, p: u32, k: &Buf<f32>, v: &Buf<f32>, kc: &Buf<f32>, vc: &Buf<f32>)
    requires
        block_dim() == 16,
        grid_dim() <= 16,
        l < 2,
        p < 64,
        2560 <= w.len(),
        1024 <= k.len(),
        1024 <= v.len(),
        32768 <= kc.len(),
        32768 <= vc.len(),
{
    let e = thread_idx() % 8;
    let from = block_idx() * 64 + thread_idx();
    let to = (l * 16 + block_idx()) * 1024 + p * 16 + thread_idx();
    let c = w[2048 + p * 8 + e % 4];
    let s = w[2048 + p * 8 + 4 + e % 4];
    let a = k[from] * c;
    kc[to] = if e < 4 {
        a - k[from + 4] * s
    } else {
        a + k[from - 4] * s
    };
    vc[to] = v[from];
}

/// Attention of the four query heads at position `p` over the keys and values of the
/// positions up to `p`: thread `t` has number `t % 8` of head `t / 8`, and head `t / 8` reads
/// the keys and values of head `t / 16`.
kernel fn attend(l: u32, p: u32, q: &Buf<f32>, kc: &Buf<f32>, vc: &Buf<f32>, y: &Buf<f32>)
    requires
        block_dim() == 32,
        grid_dim() <= 16,
        l < 2,
        p < 64,
        1024 <= q.len(),
        1024 <= y.len(),
        32768 <= kc.len(),
        32768 <= vc.len(),
{
    let qa = block_idx() * 64 + (thread_idx() / 8) * 8;
    let ka = (l * 16 + block_idx()) * 1024 + (thread_idx() / 16) * 8;
    let va = ka + thread_idx() % 8;
    // the largest score
    let mut d: f32 = q[qa] * kc[ka];
    for e in 1..8u32
        invariant
            d == dot(
                |i: int| old(q)[i],
                |i: int| old(kc)[i],
                (block_idx() * 64 + (thread_idx() / 8) * 8) as int,
                ((l * 16 + block_idx()) * 1024 + (thread_idx() / 16) * 8) as int,
                e as nat,
            ),
    {
        d = d + q[qa + e] * kc[ka + e];
    }
    let mut m: f32 = d * 0.51006973;
    for j in 1..p + 1
        invariant
            m == top(
                |i: int| old(q)[i],
                |i: int| old(kc)[i],
                (block_idx() * 64 + (thread_idx() / 8) * 8) as int,
                ((l * 16 + block_idx()) * 1024 + (thread_idx() / 16) * 8) as int,
                j as nat,
            ),
    {
        let mut d: f32 = q[qa] * kc[ka + j * 16];
        for e in 1..8u32
            invariant
                d == dot(
                    |i: int| old(q)[i],
                    |i: int| old(kc)[i],
                    (block_idx() * 64 + (thread_idx() / 8) * 8) as int,
                    ((l * 16 + block_idx()) * 1024 + (thread_idx() / 16) * 8 + j * 16) as int,
                    e as nat,
                ),
        {
            d = d + q[qa + e] * kc[ka + j * 16 + e];
        }
        m = m.max(d * 0.51006973);
    }
    // the weights, their sum, and the sum of the weighted values
    let mut d: f32 = q[qa] * kc[ka];
    for e in 1..8u32
        invariant
            d == dot(
                |i: int| old(q)[i],
                |i: int| old(kc)[i],
                (block_idx() * 64 + (thread_idx() / 8) * 8) as int,
                ((l * 16 + block_idx()) * 1024 + (thread_idx() / 16) * 8) as int,
                e as nat,
            ),
    {
        d = d + q[qa + e] * kc[ka + e];
    }
    let g = (d * 0.51006973 - m).exp2();
    let mut den: f32 = g;
    let mut num: f32 = g * vc[va];
    for j in 1..p + 1
        invariant
            den == weights(
                |i: int| old(q)[i],
                |i: int| old(kc)[i],
                (block_idx() * 64 + (thread_idx() / 8) * 8) as int,
                ((l * 16 + block_idx()) * 1024 + (thread_idx() / 16) * 8) as int,
                top(
                    |i: int| old(q)[i],
                    |i: int| old(kc)[i],
                    (block_idx() * 64 + (thread_idx() / 8) * 8) as int,
                    ((l * 16 + block_idx()) * 1024 + (thread_idx() / 16) * 8) as int,
                    (p + 1) as nat,
                ),
                j as nat,
            ),
            num == weighted(
                |i: int| old(q)[i],
                |i: int| old(kc)[i],
                |i: int| old(vc)[i],
                (block_idx() * 64 + (thread_idx() / 8) * 8) as int,
                ((l * 16 + block_idx()) * 1024 + (thread_idx() / 16) * 8) as int,
                ((l * 16 + block_idx()) * 1024 + (thread_idx() / 16) * 8 + thread_idx() % 8) as int,
                top(
                    |i: int| old(q)[i],
                    |i: int| old(kc)[i],
                    (block_idx() * 64 + (thread_idx() / 8) * 8) as int,
                    ((l * 16 + block_idx()) * 1024 + (thread_idx() / 16) * 8) as int,
                    (p + 1) as nat,
                ),
                j as nat,
            ),
    {
        let mut d: f32 = q[qa] * kc[ka + j * 16];
        for e in 1..8u32
            invariant
                d == dot(
                    |i: int| old(q)[i],
                    |i: int| old(kc)[i],
                    (block_idx() * 64 + (thread_idx() / 8) * 8) as int,
                    ((l * 16 + block_idx()) * 1024 + (thread_idx() / 16) * 8 + j * 16) as int,
                    e as nat,
                ),
        {
            d = d + q[qa + e] * kc[ka + j * 16 + e];
        }
        let g = (d * 0.51006973 - m).exp2();
        den = den + g;
        num = num + g * vc[va + j * 16];
    }
    y[block_idx() * 64 + thread_idx()] = num / den;
}

/// The token of each sequence: one thread walks over the 64 logits.
kernel fn pick(z: &Buf<f32>, out: &Buf)
    requires
        block_dim() == 1,
        grid_dim() <= 16,
        1024 <= z.len(),
        16 <= out.len(),
{
    let mut best: f32 = z[block_idx() * 64];
    let mut ix: u32 = 0;
    for j in 1..64u32
        invariant
            ix < 64,
            best == old(z)[block_idx() * 64 + ix],
            ix == walked(|i: int| old(z)[i], (block_idx() * 64) as int, j as nat),
    {
        let c = z[block_idx() * 64 + j];
        if best < c {
            best = c;
            ix = j;
        }
    }
    out[block_idx()] = ix;
}

} // verus!
