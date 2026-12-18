// Every kernel of `decoder_cached.rs` behind a host function that launches it for the first
// `n` sequences and says what it leaves in the words of `decoder_model.rs`: rows from rows.
use super::kernels::*;
use super::model::*;
use super::walks::*;
use crate::gpu::*;
use crate::host::*;
use crate::spec::decoder::*;
use vstd::prelude::*;

verus! {

/// The first `n` numbers of the row of sequence `b` in a buffer of rows: 64 cells a row.
pub open spec fn row(dev: Device, buf: nat, b: int, n: nat) -> Seq<f32> {
    Seq::new(n, |i: int| f32_of_bits(dev.mem(buf, b * 64 + i)))
}

/// The buffer is one of this device, global, and of at least `len` cells.
pub open spec fn ready(dev: Device, buf: &Buf, len: nat) -> bool {
    dev.allocated().contains(buf.id()) && !buf.shared() && len <= buf.len()
}

/// The buffer `w` holds the model `m`.
pub open spec fn holds(dev: Device, w: nat, m: Model) -> bool {
    forall|i: int| (m.w)(i) == #[trigger] dev.mem(w, i)
}

/// From `d0` to `d1` no buffer is gone, and no global buffer but `y` and `z` has changed.
pub open spec fn wrote(d0: Device, d1: Device, y: nat, z: nat) -> bool {
    &&& forall|id: nat| d0.allocated().contains(id) ==> #[trigger] d1.allocated().contains(id)
    &&& forall|id: nat, i: int|
        d0.allocated().contains(id) && !is_shared(id) && id != y && id != z ==> #[trigger] d1.mem(id, i) == d0.mem(id, i)
    &&& forall|id: nat, b: int, n: nat|
        d0.allocated().contains(id) && !is_shared(id) && id != y && id != z ==> #[trigger] row(d1, id, b, n) == row(d0, id, b, n)
}

pub proof fn wrote_rows(d0: Device, d1: Device, y: nat, z: nat)
    requires
        forall|id: nat| d0.allocated().contains(id) ==> #[trigger] d1.allocated().contains(id),
        forall|id: nat, i: int|
            d0.allocated().contains(id) && !is_shared(id) && id != y && id != z ==> #[trigger] d1.mem(id, i) == d0.mem(id, i),
    ensures
        wrote(d0, d1, y, z),
{
    assert forall|id: nat, b: int, n: nat| d0.allocated().contains(id) && !is_shared(id) && id != y && id != z implies #[trigger] row(
        d1,
        id,
        b,
        n,
    ) == row(d0, id, b, n) by {
        assert(row(d1, id, b, n) =~= row(d0, id, b, n));
    }
}

/// The row of each sequence's token.
pub fn embed_rows(dev: &mut Device, n: u32, tok: &Buf, w: &Buf, x: &Buf, Ghost(m): Ghost<Model>)
    requires
        1 <= n <= 16,
        ready(*old(dev), tok, n as nat),
        ready(*old(dev), w, 21280),
        ready(*old(dev), x, 1024),
        tok.id() != w.id(),
        tok.id() != x.id(),
        w.id() != x.id(),
        holds(*old(dev), w.id(), m),
        forall|i: int| 0 <= i < tok.len() ==> old(dev).mem(tok.id(), i) < 64,
    ensures
        wrote(*old(dev), *final(dev), x.id(), x.id()),
        forall|b: int| 0 <= b < n ==> #[trigger] row(*final(dev), x.id(), b, 32) == m.embedded(old(dev).mem(tok.id(), b) as int),
{
    let ghost d0 = *dev;
    embed::launch(dev, n, 32, tok, w, x);
    proof {
        assert forall|b: int| 0 <= b < n implies #[trigger] row(*dev, x.id(), b, 32) == m.embedded(d0.mem(tok.id(), b) as int) by {
            assert forall|t: int| 0 <= t < 32 implies row(*dev, x.id(), b, 32)[t] == #[trigger] m.embedded(d0.mem(tok.id(), b) as int)[t] by {
                assert(embed::x_cell(b as nat, t as nat));
            }
            assert(row(*dev, x.id(), b, 32) =~= m.embedded(d0.mem(tok.id(), b) as int));
        }
        wrote_rows(d0, *dev, x.id(), x.id());
    }
}

/// The norm with the weights from cell `at` of the model on.
pub fn norm_rows(dev: &mut Device, n: u32, w: &Buf, at: u32, x: &Buf, y: &Buf, Ghost(m): Ghost<Model>)
    requires
        1 <= n <= 16,
        at + 32 <= 21280,
        ready(*old(dev), w, 21280),
        ready(*old(dev), x, 1024),
        ready(*old(dev), y, 1024),
        w.id() != x.id(),
        w.id() != y.id(),
        x.id() != y.id(),
        holds(*old(dev), w.id(), m),
    ensures
        wrote(*old(dev), *final(dev), y.id(), y.id()),
        forall|b: int| 0 <= b < n ==> #[trigger] row(*final(dev), y.id(), b, 32) == norm_of(m, at as int, row(*old(dev), x.id(), b, 32)),
{
    let ghost d0 = *dev;
    norm::launch(dev, n, 32, w, at, x, y);
    proof {
        assert forall|b: int| 0 <= b < n implies #[trigger] row(*dev, y.id(), b, 32) == norm_of(m, at as int, row(d0, x.id(), b, 32)) by {
            let xr = row(d0, x.id(), b, 32);
            let xd = |i: int| f32_of_bits(d0.mem(x.id(), i));
            let xc = |c: int| xr[c];
            let f = |c: int| fmul(xd(b * 64 + c), xd(b * 64 + c));
            let g = |c: int| fmul(xc(0 + c), xc(0 + c));
            assert(same(f, g, 0, 32));
            added_same(f, g, 0, 32);
            assert forall|t: int| 0 <= t < 32 implies row(*dev, y.id(), b, 32)[t] == #[trigger] norm_of(m, at as int, xr)[t] by {
                assert(norm::y_cell(b as nat, t as nat));
            }
            assert(row(*dev, y.id(), b, 32) =~= norm_of(m, at as int, xr));
        }
        wrote_rows(d0, *dev, y.id(), y.id());
    }
}

/// The numbers that a buffer holds, by cell.
pub open spec fn cells(dev: Device, w: nat) -> spec_fn(int) -> f32 {
    |i: int| f32_of_bits(dev.mem(w, i))
}

/// `rows` rows of 32 weights from cell `wa` of the model on, with the biases from cell `ba` on.
pub fn lin_b_rows(dev: &mut Device, n: u32, rows: u32, w: &Buf, wa: u32, ba: u32, x: &Buf, y: &Buf, Ghost(m): Ghost<Model>)
    requires
        1 <= n <= 16,
        1 <= rows <= 32,
        wa + 1024 <= 21280,
        ba + 32 <= 21280,
        ready(*old(dev), w, 21280),
        ready(*old(dev), x, 1024),
        ready(*old(dev), y, 1024),
        w.id() != x.id(),
        w.id() != y.id(),
        x.id() != y.id(),
        holds(*old(dev), w.id(), m),
    ensures
        wrote(*old(dev), *final(dev), y.id(), y.id()),
        forall|b: int|
            0 <= b < n ==> #[trigger] row(*final(dev), y.id(), b, rows as nat) == lin_b(
                m,
                wa as int,
                ba as int,
                row(*old(dev), x.id(), b, 32),
                rows as nat,
            ),
{
    let ghost d0 = *dev;
    linear_b::launch(dev, n, rows, w, wa, ba, x, y);
    proof {
        assert forall|b: int| 0 <= b < n implies #[trigger] row(*dev, y.id(), b, rows as nat) == lin_b(
            m,
            wa as int,
            ba as int,
            row(d0, x.id(), b, 32),
            rows as nat,
        ) by {
            let xr = row(d0, x.id(), b, 32);
            let (wd, xd) = (cells(d0, w.id()), cells(d0, x.id()));
            let (wm, xc) = (|i: int| m.at(i), |c: int| xr[c]);
            assert forall|t: int| 0 <= t < rows implies row(*dev, y.id(), b, rows as nat)[t] == #[trigger] lin_b(
                m,
                wa as int,
                ba as int,
                xr,
                rows as nat,
            )[t] by {
                assert(linear_b::y_cell(b as nat, t as nat));
                let bias = m.at(ba + t);
                let f = |c: int|
                    if c < 0 {
                        bias
                    } else {
                        fmul(wd(wa + t * 32 + c), xd(b * 64 + c))
                    };
                let g = |c: int|
                    if c < 0 {
                        bias
                    } else {
                        fmul(wm(wa + t * 32 + c), xc(0 + c))
                    };
                assert(same(f, g, -1, 32));
                added_same(f, g, -1, 33);
            }
            assert(row(*dev, y.id(), b, rows as nat) =~= lin_b(m, wa as int, ba as int, xr, rows as nat));
        }
        wrote_rows(d0, *dev, y.id(), y.id());
    }
}

/// `rows` rows of 32 weights, without a bias.
pub fn lin_rows(dev: &mut Device, n: u32, rows: u32, w: &Buf, wa: u32, x: &Buf, y: &Buf, Ghost(m): Ghost<Model>)
    requires
        1 <= n <= 16,
        1 <= rows <= 64,
        wa + 2048 <= 21280,
        ready(*old(dev), w, 21280),
        ready(*old(dev), x, 1024),
        ready(*old(dev), y, 1024),
        w.id() != x.id(),
        w.id() != y.id(),
        x.id() != y.id(),
        holds(*old(dev), w.id(), m),
    ensures
        wrote(*old(dev), *final(dev), y.id(), y.id()),
        forall|b: int|
            0 <= b < n ==> #[trigger] row(*final(dev), y.id(), b, rows as nat) == lin(m, wa as int, row(*old(dev), x.id(), b, 32), rows as nat),
{
    let ghost d0 = *dev;
    linear::launch(dev, n, rows, w, wa, x, y);
    proof {
        assert forall|b: int| 0 <= b < n implies #[trigger] row(*dev, y.id(), b, rows as nat) == lin(
            m,
            wa as int,
            row(d0, x.id(), b, 32),
            rows as nat,
        ) by {
            let xr = row(d0, x.id(), b, 32);
            let (wd, xd) = (cells(d0, w.id()), cells(d0, x.id()));
            let (wm, xc) = (|i: int| m.at(i), |c: int| xr[c]);
            assert forall|t: int| 0 <= t < rows implies row(*dev, y.id(), b, rows as nat)[t] == #[trigger] lin(m, wa as int, xr, rows as nat)[t] by {
                assert(linear::y_cell(b as nat, t as nat));
                let f = |c: int| fmul(wd(wa + t * 32 + c), xd(b * 64 + c));
                let g = |c: int| fmul(wm(wa + t * 32 + c), xc(0 + c));
                assert(same(f, g, 0, 32));
                added_same(f, g, 0, 32);
            }
            assert(row(*dev, y.id(), b, rows as nat) =~= lin(m, wa as int, xr, rows as nat));
        }
        wrote_rows(d0, *dev, y.id(), y.id());
    }
}

/// 32 rows of 64 weights.
pub fn lin_down_rows(dev: &mut Device, n: u32, w: &Buf, wa: u32, x: &Buf, y: &Buf, Ghost(m): Ghost<Model>)
    requires
        1 <= n <= 16,
        wa + 2048 <= 21280,
        ready(*old(dev), w, 21280),
        ready(*old(dev), x, 1024),
        ready(*old(dev), y, 1024),
        w.id() != x.id(),
        w.id() != y.id(),
        x.id() != y.id(),
        holds(*old(dev), w.id(), m),
    ensures
        wrote(*old(dev), *final(dev), y.id(), y.id()),
        forall|b: int| 0 <= b < n ==> #[trigger] row(*final(dev), y.id(), b, 32) == lin_down(m, wa as int, row(*old(dev), x.id(), b, 64)),
{
    let ghost d0 = *dev;
    linear_down::launch(dev, n, 32, w, wa, x, y);
    proof {
        assert forall|b: int| 0 <= b < n implies #[trigger] row(*dev, y.id(), b, 32) == lin_down(m, wa as int, row(d0, x.id(), b, 64)) by {
            let xr = row(d0, x.id(), b, 64);
            let (wd, xd) = (cells(d0, w.id()), cells(d0, x.id()));
            let (wm, xc) = (|i: int| m.at(i), |c: int| xr[c]);
            assert forall|t: int| 0 <= t < 32 implies row(*dev, y.id(), b, 32)[t] == #[trigger] lin_down(m, wa as int, xr)[t] by {
                assert(linear_down::y_cell(b as nat, t as nat));
                let f = |c: int| fmul(wd(wa + t * 64 + c), xd(b * 64 + c));
                let g = |c: int| fmul(wm(wa + t * 64 + c), xc(0 + c));
                assert(same(f, g, 0, 64));
                added_same(f, g, 0, 64);
            }
            assert(row(*dev, y.id(), b, 32) =~= lin_down(m, wa as int, xr));
        }
        wrote_rows(d0, *dev, y.id(), y.id());
    }
}

/// The sum of two rows.
pub fn add_rows(dev: &mut Device, n: u32, a: &Buf, c: &Buf, y: &Buf)
    requires
        1 <= n <= 16,
        ready(*old(dev), a, 1024),
        ready(*old(dev), c, 1024),
        ready(*old(dev), y, 1024),
        a.id() != c.id(),
        a.id() != y.id(),
        c.id() != y.id(),
    ensures
        wrote(*old(dev), *final(dev), y.id(), y.id()),
        forall|b: int|
            0 <= b < n ==> #[trigger] row(*final(dev), y.id(), b, 32) == add_of(row(*old(dev), a.id(), b, 32), row(*old(dev), c.id(), b, 32)),
{
    let ghost d0 = *dev;
    add::launch(dev, n, 32, a, c, y);
    proof {
        assert forall|b: int| 0 <= b < n implies #[trigger] row(*dev, y.id(), b, 32) == add_of(row(d0, a.id(), b, 32), row(d0, c.id(), b, 32)) by {
            assert forall|t: int| 0 <= t < 32 implies row(*dev, y.id(), b, 32)[t] == #[trigger] add_of(
                row(d0, a.id(), b, 32),
                row(d0, c.id(), b, 32),
            )[t] by {
                assert(add::y_cell(b as nat, t as nat));
            }
            assert(row(*dev, y.id(), b, 32) =~= add_of(row(d0, a.id(), b, 32), row(d0, c.id(), b, 32)));
        }
        wrote_rows(d0, *dev, y.id(), y.id());
    }
}

/// The gate of the MLP.
pub fn gate_rows(dev: &mut Device, n: u32, g: &Buf, u: &Buf, y: &Buf)
    requires
        1 <= n <= 16,
        ready(*old(dev), g, 1024),
        ready(*old(dev), u, 1024),
        ready(*old(dev), y, 1024),
        g.id() != u.id(),
        g.id() != y.id(),
        u.id() != y.id(),
    ensures
        wrote(*old(dev), *final(dev), y.id(), y.id()),
        forall|b: int|
            0 <= b < n ==> #[trigger] row(*final(dev), y.id(), b, 64) == gate_of(row(*old(dev), g.id(), b, 64), row(*old(dev), u.id(), b, 64)),
{
    let ghost d0 = *dev;
    gate::launch(dev, n, 64, g, u, y);
    proof {
        assert forall|b: int| 0 <= b < n implies #[trigger] row(*dev, y.id(), b, 64) == gate_of(row(d0, g.id(), b, 64), row(d0, u.id(), b, 64)) by {
            assert forall|t: int| 0 <= t < 64 implies row(*dev, y.id(), b, 64)[t] == #[trigger] gate_of(
                row(d0, g.id(), b, 64),
                row(d0, u.id(), b, 64),
            )[t] by {
                assert(gate::y_cell(b as nat, t as nat));
            }
            assert(row(*dev, y.id(), b, 64) =~= gate_of(row(d0, g.id(), b, 64), row(d0, u.id(), b, 64)));
        }
        wrote_rows(d0, *dev, y.id(), y.id());
    }
}

/// The rotary turn of the four heads of queries.
pub fn turn_rows(dev: &mut Device, n: u32, w: &Buf, p: u32, q: &Buf, y: &Buf, Ghost(m): Ghost<Model>)
    requires
        1 <= n <= 16,
        p < 64,
        ready(*old(dev), w, 21280),
        ready(*old(dev), q, 1024),
        ready(*old(dev), y, 1024),
        w.id() != q.id(),
        w.id() != y.id(),
        q.id() != y.id(),
        holds(*old(dev), w.id(), m),
    ensures
        wrote(*old(dev), *final(dev), y.id(), y.id()),
        forall|b: int| 0 <= b < n ==> #[trigger] row(*final(dev), y.id(), b, 32) == turn_of(m, p as int, row(*old(dev), q.id(), b, 32), 32),
{
    let ghost d0 = *dev;
    turn::launch(dev, n, 32, w, p, q, y);
    proof {
        assert forall|b: int| 0 <= b < n implies #[trigger] row(*dev, y.id(), b, 32) == turn_of(m, p as int, row(d0, q.id(), b, 32), 32) by {
            let qr = row(d0, q.id(), b, 32);
            assert forall|t: int| 0 <= t < 32 implies row(*dev, y.id(), b, 32)[t] == #[trigger] turn_of(m, p as int, qr, 32)[t] by {
                assert(turn::y_cell(b as nat, t as nat));
                assert((t / 8) * 8 + t % 8 == t);
            }
            assert(row(*dev, y.id(), b, 32) =~= turn_of(m, p as int, qr, 32));
        }
        wrote_rows(d0, *dev, y.id(), y.id());
    }
}

/// The cell of number `e` of position `j` of sequence `b` in a cache of layer `l`, and the
/// number that a cache holds there.
pub open spec fn slot(l: int, b: int, j: int, e: int) -> int {
    (l * 16 + b) * 1024 + j * 16 + e
}

pub open spec fn cached(dev: Device, id: nat, l: int, b: int, j: int, e: int) -> f32 {
    f32_of_bits(dev.mem(id, slot(l, b, j, e)))
}

/// The numbers that a cache holds for sequence `b` in layer `l`: 16 for each position.
pub open spec fn cache_of(dev: Device, id: nat, l: int, b: int) -> spec_fn(int) -> f32 {
    |i: int| f32_of_bits(dev.mem(id, (l * 16 + b) * 1024 + i))
}

/// The key, turned, and the value of position `p` go into the caches of layer `l`.
pub fn keep_rows(dev: &mut Device, n: u32, w: &Buf, l: u32, p: u32, k: &Buf, v: &Buf, kc: &Buf, vc: &Buf, Ghost(m): Ghost<Model>)
    requires
        1 <= n <= 16,
        l < 2,
        p < 64,
        ready(*old(dev), w, 21280),
        ready(*old(dev), k, 1024),
        ready(*old(dev), v, 1024),
        ready(*old(dev), kc, 32768),
        ready(*old(dev), vc, 32768),
        w.id() != k.id(),
        w.id() != v.id(),
        w.id() != kc.id(),
        w.id() != vc.id(),
        k.id() != v.id(),
        k.id() != kc.id(),
        k.id() != vc.id(),
        v.id() != kc.id(),
        v.id() != vc.id(),
        kc.id() != vc.id(),
        holds(*old(dev), w.id(), m),
    ensures
        wrote(*old(dev), *final(dev), kc.id(), vc.id()),
        forall|b: int, e: int|
            0 <= b < n && 0 <= e < 16 ==> #[trigger] cached(*final(dev), kc.id(), l as int, b, p as int, e) == turn_of(
                m,
                p as int,
                row(*old(dev), k.id(), b, 16),
                16,
            )[e],
        forall|b: int, e: int|
            0 <= b < n && 0 <= e < 16 ==> #[trigger] cached(*final(dev), vc.id(), l as int, b, p as int, e) == row(*old(dev), v.id(), b, 16)[e],
        forall|l2: int, b2: int, j2: int, e2: int|
            0 <= l2 < 2 && 0 <= b2 < 16 && 0 <= j2 < 64 && 0 <= e2 < 16 && (l2 != l || j2 != p) ==> #[trigger] cached(
                *final(dev),
                kc.id(),
                l2,
                b2,
                j2,
                e2,
            ) == cached(*old(dev), kc.id(), l2, b2, j2, e2),
        forall|l2: int, b2: int, j2: int, e2: int|
            0 <= l2 < 2 && 0 <= b2 < 16 && 0 <= j2 < 64 && 0 <= e2 < 16 && (l2 != l || j2 != p) ==> #[trigger] cached(
                *final(dev),
                vc.id(),
                l2,
                b2,
                j2,
                e2,
            ) == cached(*old(dev), vc.id(), l2, b2, j2, e2),
{
    let ghost d0 = *dev;
    keep::launch(dev, n, 16, w, l, p, k, v, kc, vc);
    proof {
        assert forall|b: int, e: int| 0 <= b < n && 0 <= e < 16 implies #[trigger] cached(*dev, kc.id(), l as int, b, p as int, e) == turn_of(
            m,
            p as int,
            row(d0, k.id(), b, 16),
            16,
        )[e] by {
            assert(keep::kc_cell(b as nat, e as nat));
            assert((e / 8) * 8 + e % 8 == e);
        }
        assert forall|b: int, e: int| 0 <= b < n && 0 <= e < 16 implies #[trigger] cached(*dev, vc.id(), l as int, b, p as int, e) == row(
            d0,
            v.id(),
            b,
            16,
        )[e] by {
            assert(keep::vc_cell(b as nat, e as nat));
        }
        // a cell of another layer or position is none of those that a thread stores to
        assert forall|l2: int, b2: int, j2: int, e2: int|
            0 <= l2 < 2 && 0 <= b2 < 16 && 0 <= j2 < 64 && 0 <= e2 < 16 && (l2 != l || j2 != p) implies #[trigger] cached(
            *dev,
            kc.id(),
            l2,
            b2,
            j2,
            e2,
        ) == cached(d0, kc.id(), l2, b2, j2, e2) by {
            assert forall|b: nat, t: nat| #[trigger] keep::kc_other__(b, t) && b < n && t < 16 implies slot(l as int, b as int, p as int, t as int)
                != slot(l2, b2, j2, e2) by {
                slots_apart(l as int, b as int, p as int, t as int, l2, b2, j2, e2);
            }
        }
        assert forall|l2: int, b2: int, j2: int, e2: int|
            0 <= l2 < 2 && 0 <= b2 < 16 && 0 <= j2 < 64 && 0 <= e2 < 16 && (l2 != l || j2 != p) implies #[trigger] cached(
            *dev,
            vc.id(),
            l2,
            b2,
            j2,
            e2,
        ) == cached(d0, vc.id(), l2, b2, j2, e2) by {
            assert forall|b: nat, t: nat| #[trigger] keep::vc_other__(b, t) && b < n && t < 16 implies slot(l as int, b as int, p as int, t as int)
                != slot(l2, b2, j2, e2) by {
                slots_apart(l as int, b as int, p as int, t as int, l2, b2, j2, e2);
            }
        }
        wrote_rows(d0, *dev, kc.id(), vc.id());
    }
}

/// Two cells of a cache are the same only for the same layer, sequence, position and number.
pub proof fn slots_apart(l: int, b: int, j: int, e: int, l2: int, b2: int, j2: int, e2: int)
    requires
        0 <= l < 2 && 0 <= b < 16 && 0 <= j < 64 && 0 <= e < 16,
        0 <= l2 < 2 && 0 <= b2 < 16 && 0 <= j2 < 64 && 0 <= e2 < 16,
        l != l2 || b != b2 || j != j2 || e != e2,
    ensures
        slot(l, b, j, e) != slot(l2, b2, j2, e2),
{
}

/// Attention of the four query heads over the positions up to `p`.
pub fn attend_rows(dev: &mut Device, n: u32, l: u32, p: u32, q: &Buf, kc: &Buf, vc: &Buf, y: &Buf)
    requires
        1 <= n <= 16,
        l < 2,
        p < 64,
        ready(*old(dev), q, 1024),
        ready(*old(dev), kc, 32768),
        ready(*old(dev), vc, 32768),
        ready(*old(dev), y, 1024),
        q.id() != kc.id(),
        q.id() != vc.id(),
        q.id() != y.id(),
        kc.id() != vc.id(),
        kc.id() != y.id(),
        vc.id() != y.id(),
    ensures
        wrote(*old(dev), *final(dev), y.id(), y.id()),
        forall|b: int|
            0 <= b < n ==> #[trigger] row(*final(dev), y.id(), b, 32) == attn_of(
                row(*old(dev), q.id(), b, 32),
                cache_of(*old(dev), kc.id(), l as int, b),
                cache_of(*old(dev), vc.id(), l as int, b),
                p as int,
            ),
{
    let ghost d0 = *dev;
    attend::launch(dev, n, 32, l, p, q, kc, vc, y);
    proof {
        assert forall|b: int| 0 <= b < n implies #[trigger] row(*dev, y.id(), b, 32) == attn_of(
            row(d0, q.id(), b, 32),
            cache_of(d0, kc.id(), l as int, b),
            cache_of(d0, vc.id(), l as int, b),
            p as int,
        ) by {
            let qr = row(d0, q.id(), b, 32);
            let (ks, vs) = (cache_of(d0, kc.id(), l as int, b), cache_of(d0, vc.id(), l as int, b));
            let (qd, kd, vd) = (cells(d0, q.id()), cells(d0, kc.id()), cells(d0, vc.id()));
            let qc = |i: int| qr[i];
            assert forall|t: int| 0 <= t < 32 implies row(*dev, y.id(), b, 32)[t] == #[trigger] attn_of(qr, ks, vs, p as int)[t] by {
                assert(attend::y_cell(b as nat, t as nat));
                let (qa, ka) = ((t / 8) * 8, (t / 16) * 8);
                let (qa0, ka0) = (b * 64 + qa, (l * 16 + b) * 1024 + ka);
                let nn = (p + 1) as nat;
                assert forall|c: int| 0 <= c < 8 implies #[trigger] nth(qd, qa0, c) == nth(qc, qa, c) by {}
                assert forall|c: int| 0 <= c < (nn - 1) * 16 + 8 implies #[trigger] nth(kd, ka0, c) == nth(ks, ka, c) by {}
                assert forall|c: int| 0 <= c < (nn - 1) * 16 + 1 implies #[trigger] nth(vd, ka0 + t % 8, c) == nth(vs, ka + t % 8, c) by {}
                attn_alike(qd, kd, vd, qa0, ka0, ka0 + t % 8, qc, ks, vs, qa, ka, ka + t % 8, top(qc, ks, qa, ka, nn), nn);
            }
            assert(row(*dev, y.id(), b, 32) =~= attn_of(qr, ks, vs, p as int));
        }
        wrote_rows(d0, *dev, y.id(), y.id());
    }
}

/// The token of each sequence: where a walk over its 64 logits finds the largest.
pub fn pick_rows(dev: &mut Device, n: u32, z: &Buf, out: &Buf)
    requires
        1 <= n <= 16,
        ready(*old(dev), z, 1024),
        ready(*old(dev), out, 16),
        z.id() != out.id(),
    ensures
        wrote(*old(dev), *final(dev), out.id(), out.id()),
        forall|b: int|
            0 <= b < n ==> (#[trigger] final(dev).mem(out.id(), b)) < 64 && final(dev).mem(out.id(), b) as int == walked(
                |i: int| row(*old(dev), z.id(), b, 64)[i],
                0,
                64,
            ),
{
    let ghost d0 = *dev;
    pick::launch(dev, n, 1, z, out);
    proof {
        assert forall|b: int| 0 <= b < n implies (#[trigger] dev.mem(out.id(), b)) < 64 && dev.mem(out.id(), b) as int == walked(
            |i: int| row(d0, z.id(), b, 64)[i],
            0,
            64,
        ) by {
            assert(pick::out_cell(b as nat, 0));
            let zr = row(d0, z.id(), b, 64);
            let zc = |i: int| zr[i];
            walk_wins(cells(d0, z.id()), b * 64, zc, 64);
            walk_wins(zc, 0, zc, 64);
        }
        wrote_rows(d0, *dev, out.id(), out.id());
    }
}

} // verus!
