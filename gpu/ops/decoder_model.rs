// What the kernels of `decoder_cached.rs` compute, as functions of the model and of the
// tokens, and why that is a run of the decoder as `gpu/spec/decoder.rs` defines one. Nothing
// here is about a device.
use super::kernels::*;
use super::walks::*;
use crate::gpu::*;
use crate::spec::attention::*;
use crate::spec::decoder::*;
use crate::spec::decoder::Run;
use vstd::prelude::*;

verus! {

// ---- the pieces of a layer, each a row from rows ------------------------------------------
pub open spec fn norm_of(m: Model, at: int, x: Seq<f32>) -> Seq<f32> {
    Seq::new(
        32,
        |i: int| fmul(fdiv(x[i], fsqrt(fadd(fdiv(squares(|c: int| x[c], 0, 32), 32.0f32), 0.000001f32))), m.at(at + i)),
    )
}

/// `rows` rows of 32 weights from cell `wa` on, their biases from cell `ba` on.
pub open spec fn lin_b(m: Model, wa: int, ba: int, x: Seq<f32>, rows: nat) -> Seq<f32> {
    Seq::new(rows, |r: int| dot_b(|i: int| m.at(i), |c: int| x[c], wa + r * 32, 0, m.at(ba + r), 32))
}

pub open spec fn lin(m: Model, wa: int, x: Seq<f32>, rows: nat) -> Seq<f32> {
    Seq::new(rows, |r: int| dot(|i: int| m.at(i), |c: int| x[c], wa + r * 32, 0, 32))
}

/// 32 rows of 64 weights.
pub open spec fn lin_down(m: Model, wa: int, x: Seq<f32>) -> Seq<f32> {
    Seq::new(32, |r: int| dot(|i: int| m.at(i), |c: int| x[c], wa + r * 64, 0, 64))
}

/// The heads of 8 numbers of the first `n` numbers of `x`, turned by the angles of position `p`.
pub open spec fn turn_of(m: Model, p: int, x: Seq<f32>, n: nat) -> Seq<f32> {
    Seq::new(n, |r: int| m.turned(p, x, (r / 8) * 8, r % 8))
}

/// Number `r` of what the query heads `q` (turned) give over the keys `ks` and values `vs` of
/// the positions up to `p`: 16 numbers for each position.
pub open spec fn attn_at(q: Seq<f32>, ks: spec_fn(int) -> f32, vs: spec_fn(int) -> f32, p: int, r: int) -> f32 {
    let qa = (r / 8) * 8;
    let ka = (r / 16) * 8;
    let m = top(|i: int| q[i], ks, qa, ka, (p + 1) as nat);
    fdiv(weighted(|i: int| q[i], ks, vs, qa, ka, ka + r % 8, m, (p + 1) as nat), weights(|i: int| q[i], ks, qa, ka, m, (p + 1) as nat))
}

pub open spec fn attn_of(q: Seq<f32>, ks: spec_fn(int) -> f32, vs: spec_fn(int) -> f32, p: int) -> Seq<f32> {
    Seq::new(32, |r: int| attn_at(q, ks, vs, p, r))
}

pub open spec fn add_of(a: Seq<f32>, b: Seq<f32>) -> Seq<f32> {
    Seq::new(32, |r: int| fadd(a[r], b[r]))
}

pub open spec fn gate_of(g: Seq<f32>, u: Seq<f32>) -> Seq<f32> {
    Seq::new(64, |r: int| gated(g[r], u[r]))
}

// ---- a layer -------------------------------------------------------------------------------
/// Where layer `l` starts in the model.
pub open spec fn base(l: int) -> int {
    2592 + l * 9344
}

/// The key, turned, and the value that layer `l` has for position `p`, where `x` enters it.
pub open spec fn key_of(m: Model, l: int, p: int, x: Seq<f32>) -> Seq<f32> {
    turn_of(m, p, lin_b(m, base(l) + 1088, base(l) + 1600, norm_of(m, base(l), x), 16), 16)
}

pub open spec fn val_of(m: Model, l: int, x: Seq<f32>) -> Seq<f32> {
    lin_b(m, base(l) + 1616, base(l) + 2128, norm_of(m, base(l), x), 16)
}

/// The queries of position `p`, turned.
pub open spec fn query_of(m: Model, l: int, p: int, x: Seq<f32>) -> Seq<f32> {
    turn_of(m, p, lin_b(m, base(l) + 32, base(l) + 1056, norm_of(m, base(l), x), 32), 32)
}

/// The row after attention.
pub open spec fn mid_of(m: Model, l: int, p: int, x: Seq<f32>, ks: spec_fn(int) -> f32, vs: spec_fn(int) -> f32) -> Seq<f32> {
    add_of(x, lin(m, base(l) + 2144, attn_of(query_of(m, l, p, x), ks, vs, p), 32))
}

/// And after the MLP.
pub open spec fn out_of(m: Model, l: int, h: Seq<f32>) -> Seq<f32> {
    let b = norm_of(m, base(l) + 3168, h);
    add_of(h, lin_down(m, base(l) + 7296, gate_of(lin(m, base(l) + 3200, b, 64), lin(m, base(l) + 5248, b, 64))))
}

// ---- the tokens `s`: the row of their last position ---------------------------------------
/// The row that enters layer `l` at the last position of `s` (for `l == 2`: that leaves the
/// last layer).
pub open spec fn x_of(m: Model, s: Seq<u32>, l: nat) -> Seq<f32>
    decreases l, 0nat,
{
    if l == 0 {
        m.embedded(s.last() as int)
    } else {
        out_of(
            m,
            l - 1,
            mid_of(m, l - 1, s.len() - 1, x_of(m, s, (l - 1) as nat), keys_of(m, s, (l - 1) as nat), vals_of(m, s, (l - 1) as nat)),
        )
    }
}

/// The keys of layer `l` for all positions of `s`, 16 numbers each, and the values.
pub open spec fn keys_of(m: Model, s: Seq<u32>, l: nat) -> spec_fn(int) -> f32
    decreases l, 1nat,
{
    |i: int| key_of(m, l as int, i / 16, x_of(m, s.take(i / 16 + 1), l))[i % 16]
}

pub open spec fn vals_of(m: Model, s: Seq<u32>, l: nat) -> spec_fn(int) -> f32
    decreases l, 1nat,
{
    |i: int| val_of(m, l as int, x_of(m, s.take(i / 16 + 1), l))[i % 16]
}

/// The logits after the tokens `s`, and the token that the walk over them picks.
pub open spec fn logits_of(m: Model, s: Seq<u32>) -> Seq<f32> {
    lin(m, 0, norm_of(m, 2560, x_of(m, s, 2)), 64)
}

pub open spec fn token_of(m: Model, s: Seq<u32>) -> int {
    walked(|i: int| logits_of(m, s)[i], 0, 64)
}

/// The run of the decoder on the tokens `toks`.
pub open spec fn run_of(m: Model, toks: Seq<u32>) -> Run {
    Run {
        x: |p: int, l: int| x_of(m, toks.take(p + 1), l as nat),
        k: |p: int, l: int| key_of(m, l, p, x_of(m, toks.take(p + 1), l as nat)),
        v: |p: int, l: int| val_of(m, l, x_of(m, toks.take(p + 1), l as nat)),
    }
}

// ---- each piece is what the specification says of it --------------------------------------
pub proof fn norm_is(m: Model, at: int, x: Seq<f32>)
    ensures
        m.norm(at, x, norm_of(m, at, x)),
        norm_of(m, at, x).len() == 32,
{
    let f = |i: int| fmul(x[i], x[i]);
    let xc = |c: int| x[c];
    let g = |c: int| fmul(xc(0 + c), xc(0 + c));
    added_is_a_sum(f, 0, 32);
    assert(same(f, g, 0, 32));
    added_same(f, g, 0, 32);
    assert(m.squares(x, squares(xc, 0, 32)));
}

pub proof fn lin_b_is(m: Model, wa: int, ba: int, x: Seq<f32>, rows: nat, r: int)
    requires
        0 <= r < rows,
    ensures
        dot_of(32, |c: int| m.at(wa + r * 32 + c), |c: int| x[c], Some(m.at(ba + r)), lin_b(m, wa, ba, x, rows)[r]),
        lin_b(m, wa, ba, x, rows).len() == rows,
{
    dot_b_is(32, |c: int| m.at(wa + r * 32 + c), |c: int| x[c], m.at(ba + r), |i: int| m.at(i), |c: int| x[c], wa + r * 32, 0);
}

pub proof fn lin_is(m: Model, wa: int, x: Seq<f32>, rows: nat, r: int)
    requires
        0 <= r < rows,
    ensures
        dot_of(32, |c: int| m.at(wa + r * 32 + c), |c: int| x[c], None, lin(m, wa, x, rows)[r]),
        lin(m, wa, x, rows).len() == rows,
{
    dot_is(32, |c: int| m.at(wa + r * 32 + c), |c: int| x[c], |i: int| m.at(i), |c: int| x[c], wa + r * 32, 0);
}

pub proof fn lin_down_is(m: Model, wa: int, g: Seq<f32>, u: Seq<f32>, r: int)
    requires
        0 <= r < 32,
    ensures
        dot_of(64, |c: int| m.at(wa + r * 64 + c), |c: int| gated(g[c], u[c]), None, lin_down(m, wa, gate_of(g, u))[r]),
        lin_down(m, wa, gate_of(g, u)).len() == 32,
{
    let x = gate_of(g, u);
    dot_is(64, |c: int| m.at(wa + r * 64 + c), |c: int| gated(g[c], u[c]), |i: int| m.at(i), |c: int| x[c], wa + r * 64, 0);
}

pub proof fn turn_is(m: Model, p: int, x: Seq<f32>, n: nat, r: int)
    requires
        0 <= r < n,
    ensures
        turn_of(m, p, x, n)[r] == m.turned(p, x, (r / 8) * 8, r % 8),
        turn_of(m, p, x, n).len() == n,
{
}

/// Number `c` of the key, and of the value, of position `j` in layer `l` of a run.
pub open spec fn key_at(run: Run, l: int, j: int, c: int) -> f32 {
    (run.k)(j, l)[c]
}

pub open spec fn val_at(run: Run, l: int, j: int, c: int) -> f32 {
    (run.v)(j, l)[c]
}

/// Attention over keys and values that are those of a run is the attention of that run.
pub proof fn attn_is(m: Model, run: Run, l: int, p: int, q: Seq<f32>, ks: spec_fn(int) -> f32, vs: spec_fn(int) -> f32, r: int)
    requires
        0 <= r < 32,
        0 <= p,
        forall|j: int, c: int| 0 <= j <= p && 0 <= c < 16 ==> #[trigger] key_at(run, l, j, c) == ks(j * 16 + c),
        forall|j: int, c: int| 0 <= j <= p && 0 <= c < 16 ==> #[trigger] val_at(run, l, j, c) == vs(j * 16 + c),
    ensures
        m.attends(run, l, p, r / 8, |e: int| m.turned(p, q, (r / 8) * 8, e), r % 8, attn_of(turn_of(m, p, q, 32), ks, vs, p)[r]),
        attn_of(turn_of(m, p, q, 32), ks, vs, p).len() == 32,
{
    let head = r / 8;
    let c = r % 8;
    let qcl = |e: int| m.turned(p, q, (r / 8) * 8, e);
    let qt = turn_of(m, p, q, 32);
    let qf = |i: int| qt[i];
    let qa = (r / 8) * 8;
    let ka = (r / 16) * 8;
    assert(ka == (head / 2) * 8);
    let n = (p + 1) as nat;
    let sc = |j: int| score(qf, ks, qa, ka, j);
    let t = Seq::new(n, sc);
    let mx = top(qf, ks, qa, ka, n);
    let den = weights(qf, ks, qa, ka, mx, n);
    let num = weighted(qf, ks, vs, qa, ka, ka + r % 8, mx, n);
    assert forall|j: int| 0 <= j <= p implies m.score(run, l, head, qcl, j, #[trigger] t[j]) by {
        let kcl = |e: int| (run.k)(j, l)[(head / 2) * 8 + e];
        assert forall|e: int| 0 <= e < 8 implies #[trigger] qcl(e) == qf(qa + e) by {}
        assert forall|e: int| 0 <= e < 8 implies #[trigger] kcl(e) == ks(ka + j * 16 + e) by {
            assert(key_at(run, l, j, ka + e) == ks(j * 16 + (ka + e)));
        }
        dot_is(8, qcl, kcl, qf, ks, qa, ka + j * 16);
        assert(m.key_product(run, l, head, qcl, j, dot(qf, ks, qa, ka + j * 16, 8)));
    }
    let tf = |j: int| t[j];
    largest_is_a_maximum(tf, 0, n);
    assert(same(tf, sc, 0, n as int));
    largest_same(tf, sc, 0, n);
    let wf = |j: int| fexp2(fsub(t[j], mx));
    let wg = |j: int| weight(qf, ks, qa, ka, mx, j);
    added_is_a_sum(wf, 0, n);
    assert(same(wf, wg, 0, n as int));
    added_same(wf, wg, 0, n);
    let vf = |j: int| fmul(fexp2(fsub(t[j], mx)), (run.v)(j, l)[(head / 2) * 8 + c]);
    let vg = |j: int| fmul(weight(qf, ks, qa, ka, mx, j), vs(ka + r % 8 + j * 16));
    added_is_a_sum(vf, 0, n);
    assert(same(vf, vg, 0, n as int)) by {
        assert forall|j: int| 0 <= j < n implies #[trigger] vf(j) == vg(j) by {
            assert(val_at(run, l, j, ka + c) == vs(j * 16 + (ka + c)));
        }
    }
    added_same(vf, vg, 0, n);
    assert(m.attended(run, l, p, head, qcl, c, t, mx, den, num, fdiv(num, den)));
}

// ---- the run ------------------------------------------------------------------------------
pub proof fn layer_holds(m: Model, toks: Seq<u32>, p: int, l: int)
    requires
        0 <= p < toks.len(),
        0 <= l < 2,
    ensures
        m.layer(run_of(m, toks), p, l),
{
    // what the pieces are is in the lemmas above: here they are names
    hide(norm_of);
    hide(lin_b);
    hide(lin);
    hide(lin_down);
    hide(turn_of);
    hide(attn_of);
    hide(gate_of);
    let run = run_of(m, toks);
    let s = toks.take(p + 1);
    let at = 2592 + l * 9344;
    let x = x_of(m, s, l as nat);
    let (ks, vs) = (keys_of(m, s, l as nat), vals_of(m, s, l as nat));
    let a = norm_of(m, at, x);
    let q = lin_b(m, at + 32, at + 1056, a, 32);
    let k = lin_b(m, at + 1088, at + 1600, a, 16);
    let v = lin_b(m, at + 1616, at + 2128, a, 16);
    let o = attn_of(turn_of(m, p, q, 32), ks, vs, p);
    let r = lin(m, at + 2144, o, 32);
    let h = add_of(x, r);
    let b = norm_of(m, at + 3168, h);
    let g = lin(m, at + 3200, b, 64);
    let u = lin(m, at + 5248, b, 64);
    let d = lin_down(m, at + 7296, gate_of(g, u));
    let i = Inside { a, q, k, o, r, h, b, g, u, d };
    assert((run.x)(p, l) == x);
    assert((run.k)(p, l) == turn_of(m, p, k, 16));
    assert((run.v)(p, l) == v);
    assert((run.x)(p, l + 1) == add_of(h, d)) by {
        assert(s.len() - 1 == p);
        assert(x_of(m, s, (l + 1) as nat) == out_of(m, l, mid_of(m, l, p, x, ks, vs)));
    }
    norm_is(m, at, x);
    norm_is(m, at + 3168, h);
    assert forall|j: int, c: int| 0 <= j <= p && 0 <= c < 16 implies #[trigger] key_at(run, l, j, c) == ks(j * 16 + c) by {
        assert(s.take(j + 1) =~= toks.take(j + 1));
    }
    assert forall|j: int, c: int| 0 <= j <= p && 0 <= c < 16 implies #[trigger] val_at(run, l, j, c) == vs(j * 16 + c) by {
        assert(s.take(j + 1) =~= toks.take(j + 1));
    }
    assert forall|rr: int| 0 <= rr < 32 implies dot_of(
        32,
        |c: int| m.at(at + 32 + rr * 32 + c),
        |c: int| i.a[c],
        Some(m.at(at + 1056 + rr)),
        #[trigger] i.q[rr],
    ) by {
        lin_b_is(m, at + 32, at + 1056, a, 32, rr);
    }
    assert forall|rr: int| 0 <= rr < 16 implies dot_of(
        32,
        |c: int| m.at(at + 1088 + rr * 32 + c),
        |c: int| i.a[c],
        Some(m.at(at + 1600 + rr)),
        #[trigger] i.k[rr],
    ) by {
        lin_b_is(m, at + 1088, at + 1600, a, 16, rr);
    }
    assert forall|rr: int| 0 <= rr < 16 implies dot_of(
        32,
        |c: int| m.at(at + 1616 + rr * 32 + c),
        |c: int| i.a[c],
        Some(m.at(at + 2128 + rr)),
        #[trigger] (run.v)(p, l)[rr],
    ) by {
        lin_b_is(m, at + 1616, at + 2128, a, 16, rr);
    }
    assert forall|rr: int| 0 <= rr < 16 implies #[trigger] (run.k)(p, l)[rr] == m.turned(p, i.k, (rr / 8) * 8, rr % 8) by {
        turn_is(m, p, k, 16, rr);
    }
    assert forall|rr: int| 0 <= rr < 32 implies m.attends(
        run,
        l,
        p,
        rr / 8,
        |e: int| m.turned(p, i.q, (rr / 8) * 8, e),
        rr % 8,
        #[trigger] i.o[rr],
    ) by {
        attn_is(m, run, l, p, q, ks, vs, rr);
    }
    assert forall|rr: int| 0 <= rr < 32 implies dot_of(32, |c: int| m.at(at + 2144 + rr * 32 + c), |c: int| i.o[c], None, #[trigger] i.r[rr]) by {
        lin_is(m, at + 2144, o, 32, rr);
    }
    assert forall|rr: int| 0 <= rr < 64 implies dot_of(32, |c: int| m.at(at + 3200 + rr * 32 + c), |c: int| i.b[c], None, #[trigger] i.g[rr]) by {
        lin_is(m, at + 3200, b, 64, rr);
    }
    assert forall|rr: int| 0 <= rr < 64 implies dot_of(32, |c: int| m.at(at + 5248 + rr * 32 + c), |c: int| i.b[c], None, #[trigger] i.u[rr]) by {
        lin_is(m, at + 5248, b, 64, rr);
    }
    assert forall|rr: int| 0 <= rr < 32 implies dot_of(
        64,
        |c: int| m.at(at + 7296 + rr * 64 + c),
        |c: int| gated(i.g[c], i.u[c]),
        None,
        #[trigger] i.d[rr],
    ) by {
        lin_down_is(m, at + 7296, g, u, rr);
    }
    assert(i.q.len() == 32 && i.k.len() == 16 && i.o.len() == 32 && i.r.len() == 32 && i.g.len() == 64 && i.u.len() == 64 && i.d.len() == 32) by {
        lin_b_is(m, at + 32, at + 1056, a, 32, 0);
        lin_b_is(m, at + 1088, at + 1600, a, 16, 0);
        attn_is(m, run, l, p, q, ks, vs, 0);
        lin_is(m, at + 2144, o, 32, 0);
        lin_is(m, at + 3200, b, 64, 0);
        lin_is(m, at + 5248, b, 64, 0);
        lin_down_is(m, at + 7296, g, u, 0);
    }
    assert((run.k)(p, l).len() == 16 && (run.v)(p, l).len() == 16) by {
        turn_is(m, p, k, 16, 0);
        lin_b_is(m, at + 1616, at + 2128, a, 16, 0);
    }
    assert(m.layer_with(run, p, l, i));
}

/// The token that the walk picks continues the tokens `s`.
pub proof fn continues_holds(m: Model, s: Seq<u32>)
    requires
        s.len() >= 1,
    ensures
        0 <= token_of(m, s) < 64,
        m.continues(s, token_of(m, s) as u32),
{
    let run = run_of(m, s);
    let f = norm_of(m, 2560, x_of(m, s, 2));
    let z = logits_of(m, s);
    assert forall|p: int| 0 <= p < s.len() implies #[trigger] (run.x)(p, 0) == m.embedded(s[p] as int) by {
        assert(s.take(p + 1).last() == s[p]);
    }
    assert forall|p: int, l: int| 0 <= p < s.len() && 0 <= l < 2 implies #[trigger] m.layer(run, p, l) by {
        layer_holds(m, s, p, l);
    }
    assert(m.runs(s, run));
    assert(s.take(s.len() as int) =~= s);
    norm_is(m, 2560, x_of(m, s, 2));
    assert forall|t: int| 0 <= t < 64 implies dot_of(32, |c: int| m.at(t * 32 + c), |c: int| f[c], None, #[trigger] z[t]) by {
        lin_is(m, 0, f, 64, t);
    }
    walked_is_a_pick(|i: int| z[i], 0, |t: int| z[t], 64);
    assert(m.continued(s, run, f, z, token_of(m, s) as u32));
}

/// Attention depends on the keys and values of the positions up to `p` only.
pub proof fn attn_of_alike(
    q: Seq<f32>,
    ks1: spec_fn(int) -> f32,
    vs1: spec_fn(int) -> f32,
    ks2: spec_fn(int) -> f32,
    vs2: spec_fn(int) -> f32,
    p: int,
)
    requires
        0 <= p,
        alike(ks1, 0, ks2, 0, (p + 1) * 16),
        alike(vs1, 0, vs2, 0, (p + 1) * 16),
    ensures
        attn_of(q, ks1, vs1, p) == attn_of(q, ks2, vs2, p),
{
    assert forall|r: int| 0 <= r < 32 implies #[trigger] attn_at(q, ks1, vs1, p, r) == attn_at(q, ks2, vs2, p, r) by {
        let qc = |i: int| q[i];
        let (qa, ka) = ((r / 8) * 8, (r / 16) * 8);
        let va = ka + r % 8;
        let n = (p + 1) as nat;
        assert forall|c: int| 0 <= c < (n - 1) * 16 + 8 implies #[trigger] nth(ks1, ka, c) == nth(ks2, ka, c) by {
            assert(nth(ks1, 0, ka + c) == nth(ks2, 0, ka + c));
        }
        assert forall|c: int| 0 <= c < (n - 1) * 16 + 1 implies #[trigger] nth(vs1, va, c) == nth(vs2, va, c) by {
            assert(nth(vs1, 0, va + c) == nth(vs2, 0, va + c));
        }
        attn_alike(qc, ks1, vs1, qa, ka, va, qc, ks2, vs2, qa, ka, va, top(qc, ks1, qa, ka, n), n);
    }
    assert(attn_of(q, ks1, vs1, p) =~= attn_of(q, ks2, vs2, p));
}

} // verus!
