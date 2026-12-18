// An implementation of `gpu/spec/decoder.rs`: the prompts are a batch, one block of every
// launch for each, and all of them move on by one position at a time. A layer keeps the key
// and the value of every position it has seen (two buffers, `kc` and `vc`), so a new position
// computes its own rows only, and its attention reads the earlier keys and values there. A
// sequence whose prompt is shorter than the longest gets its first new token earlier and is
// fed its own tokens from then on; the tokens it has beyond `steps` are not returned.
//
//   decoder_kernels.rs    the kernels, and what their loops compute
//   decoder_launches.rs   a host function for each kernel: what its launch leaves, as rows
//   decoder_model.rs      the same computation as functions of the model and the tokens, and
//                         the proof that it is a run of the decoder of the specification
//   decoder_orders.rs     why a loop that adds, or compares, one number after the other gives
//                         a sum, a maximum or a pick "in some order"
use crate::gpu::*;
use crate::host::*;
use crate::spec::decoder::*;
use vstd::prelude::*;

#[path = "decoder_kernels.rs"]
mod kernels;
#[path = "decoder_launches.rs"]
mod launches;
#[path = "decoder_model.rs"]
mod model;
#[path = "attention_orders.rs"]
mod orders;
#[path = "decoder_orders.rs"]
mod walks;
use launches::*;
use model::*;
use walks::*;

verus! {

/// The buffers of the decoder on a device: rows of 64 cells for each of 16 sequences, the
/// caches of keys and values, the tokens that go in and the tokens that come out.
pub struct Work {
    pub tok: Buf,
    pub picked: Buf,
    pub x: Buf,
    pub a: Buf,
    pub q: Buf,
    pub k: Buf,
    pub v: Buf,
    pub qt: Buf,
    pub o: Buf,
    pub r: Buf,
    pub h: Buf,
    pub g: Buf,
    pub u: Buf,
    pub gu: Buf,
    pub d: Buf,
    pub z: Buf,
    pub kc: Buf,
    pub vc: Buf,
    /// A number for each of them, from 1 on, and 0 for the buffer of the model: two buffers
    /// with different numbers are different buffers.
    pub num: Ghost<spec_fn(nat) -> int>,
}

impl Work {
    pub open spec fn wf(&self, dev: Device, w: &Buf, n: nat) -> bool {
        &&& ready(dev, w, 21280) && (self.num@)(w.id()) == 0
        &&& ready(dev, &self.tok, n) && self.tok.len() == n && (self.num@)(self.tok.id()) == 1
        &&& ready(dev, &self.picked, 16) && (self.num@)(self.picked.id()) == 2
        &&& ready(dev, &self.x, 1024) && (self.num@)(self.x.id()) == 3
        &&& ready(dev, &self.a, 1024) && (self.num@)(self.a.id()) == 4
        &&& ready(dev, &self.q, 1024) && (self.num@)(self.q.id()) == 5
        &&& ready(dev, &self.k, 1024) && (self.num@)(self.k.id()) == 6
        &&& ready(dev, &self.v, 1024) && (self.num@)(self.v.id()) == 7
        &&& ready(dev, &self.qt, 1024) && (self.num@)(self.qt.id()) == 8
        &&& ready(dev, &self.o, 1024) && (self.num@)(self.o.id()) == 9
        &&& ready(dev, &self.r, 1024) && (self.num@)(self.r.id()) == 10
        &&& ready(dev, &self.h, 1024) && (self.num@)(self.h.id()) == 11
        &&& ready(dev, &self.g, 1024) && (self.num@)(self.g.id()) == 12
        &&& ready(dev, &self.u, 1024) && (self.num@)(self.u.id()) == 13
        &&& ready(dev, &self.gu, 1024) && (self.num@)(self.gu.id()) == 14
        &&& ready(dev, &self.d, 1024) && (self.num@)(self.d.id()) == 15
        &&& ready(dev, &self.z, 1024) && (self.num@)(self.z.id()) == 16
        &&& ready(dev, &self.kc, 32768) && (self.num@)(self.kc.id()) == 17
        &&& ready(dev, &self.vc, 32768) && (self.num@)(self.vc.id()) == 18
    }

    fn new(dev: &mut Device, w: &Buf, n: u32) -> (wk: Work)
        requires
            ready(*old(dev), w, 21280),
            1 <= n <= 16,
        ensures
            wk.wf(*final(dev), w, n as nat),
            forall|id: nat| #[trigger] old(dev).allocated().contains(id) ==> final(dev).allocated().contains(id) && (wk.num@)(id) <= 0,
            forall|id: nat, i: int| old(dev).allocated().contains(id) ==> #[trigger] final(dev).mem(id, i) == old(dev).mem(id, i),
    {
        let tok = dev.alloc(n);
        let picked = dev.alloc(16);
        let x = dev.alloc(1024);
        let a = dev.alloc(1024);
        let q = dev.alloc(1024);
        let k = dev.alloc(1024);
        let v = dev.alloc(1024);
        let qt = dev.alloc(1024);
        let o = dev.alloc(1024);
        let r = dev.alloc(1024);
        let h = dev.alloc(1024);
        let g = dev.alloc(1024);
        let u = dev.alloc(1024);
        let gu = dev.alloc(1024);
        let d = dev.alloc(1024);
        let z = dev.alloc(1024);
        let kc = dev.alloc(32768);
        let vc = dev.alloc(32768);
        let ghost ids = seq![
            w.id(),
            tok.id(),
            picked.id(),
            x.id(),
            a.id(),
            q.id(),
            k.id(),
            v.id(),
            qt.id(),
            o.id(),
            r.id(),
            h.id(),
            g.id(),
            u.id(),
            gu.id(),
            d.id(),
            z.id(),
            kc.id(),
            vc.id(),
        ];
        let ghost num = |id: nat| if ids.contains(id) { ids.index_of(id) } else { -1 };
        proof {
            assert forall|i: int, j: int| 0 <= i < j < 19 implies ids[i] != ids[j] by {}
            assert forall|i: int| 0 <= i < 19 implies num(#[trigger] ids[i]) == i by {
                assert(ids.contains(ids[i]));
            }
        }
        Work { tok, picked, x, a, q, k, v, qt, o, r, h, g, u, gu, d, z, kc, vc, num: Ghost(num) }
    }
}

/// The buffer holds what it held.
pub open spec fn still(d0: Device, d1: Device, id: nat) -> bool {
    forall|i: int| #[trigger] d1.mem(id, i) == d0.mem(id, i)
}

/// From `d0` to `d1` no buffer is gone, and a global buffer that is none of the decoder's (no
/// number from 1 on) holds what it held.
pub open spec fn aside(d0: Device, d1: Device, num: spec_fn(nat) -> int) -> bool {
    &&& forall|id: nat| d0.allocated().contains(id) ==> #[trigger] d1.allocated().contains(id)
    &&& forall|id: nat, i: int| d0.allocated().contains(id) && !is_shared(id) && num(id) <= 0 ==> #[trigger] d1.mem(id, i) == d0.mem(id, i)
}

/// The first half of layer `l` at position `p`: the key and the value of the position go into
/// the caches, and the row after attention into `h`. What attention gives is said for all
/// keys `ks` and values `vs` that are those of the caches up to position `p`.
fn attention(dev: &mut Device, wk: &Work, w: &Buf, n: u32, l: u32, p: u32, Ghost(m): Ghost<Model>)
    requires
        wk.wf(*old(dev), w, n as nat),
        holds(*old(dev), w.id(), m),
        1 <= n <= 16,
        l < 2,
        p < 64,
    ensures
        wk.wf(*final(dev), w, n as nat),
        holds(*final(dev), w.id(), m),
        aside(*old(dev), *final(dev), wk.num@),
        forall|b: int, ks: spec_fn(int) -> f32, vs: spec_fn(int) -> f32|
            0 <= b < n && alike(cache_of(*final(dev), wk.kc.id(), l as int, b), 0, ks, 0, (p + 1) * 16) && alike(
                cache_of(*final(dev), wk.vc.id(), l as int, b),
                0,
                vs,
                0,
                (p + 1) * 16,
            ) ==> row(*final(dev), wk.h.id(), b, 32) == #[trigger] mid_of(m, l as int, p as int, row(*old(dev), wk.x.id(), b, 32), ks, vs),
        forall|b: int, e: int|
            0 <= b < n && 0 <= e < 16 ==> #[trigger] cached(*final(dev), wk.kc.id(), l as int, b, p as int, e) == key_of(
                m,
                l as int,
                p as int,
                row(*old(dev), wk.x.id(), b, 32),
            )[e],
        forall|b: int, e: int|
            0 <= b < n && 0 <= e < 16 ==> #[trigger] cached(*final(dev), wk.vc.id(), l as int, b, p as int, e) == val_of(
                m,
                l as int,
                row(*old(dev), wk.x.id(), b, 32),
            )[e],
        forall|l2: int, b2: int, j2: int, e2: int|
            0 <= l2 < 2 && 0 <= b2 < 16 && 0 <= j2 < 64 && 0 <= e2 < 16 && (l2 != l || j2 != p) ==> #[trigger] cached(
                *final(dev),
                wk.kc.id(),
                l2,
                b2,
                j2,
                e2,
            ) == cached(*old(dev), wk.kc.id(), l2, b2, j2, e2),
        forall|l2: int, b2: int, j2: int, e2: int|
            0 <= l2 < 2 && 0 <= b2 < 16 && 0 <= j2 < 64 && 0 <= e2 < 16 && (l2 != l || j2 != p) ==> #[trigger] cached(
                *final(dev),
                wk.vc.id(),
                l2,
                b2,
                j2,
                e2,
            ) == cached(*old(dev), wk.vc.id(), l2, b2, j2, e2),
        still(*old(dev), *final(dev), wk.x.id()),
{
    let ghost d0 = *dev;
    let at = 2592 + l * 9344;
    norm_rows(dev, n, w, at, &wk.x, &wk.a, Ghost(m));
    lin_b_rows(dev, n, 32, w, at + 32, at + 1056, &wk.a, &wk.q, Ghost(m));
    lin_b_rows(dev, n, 16, w, at + 1088, at + 1600, &wk.a, &wk.k, Ghost(m));
    lin_b_rows(dev, n, 16, w, at + 1616, at + 2128, &wk.a, &wk.v, Ghost(m));
    turn_rows(dev, n, w, p, &wk.q, &wk.qt, Ghost(m));
    keep_rows(dev, n, w, l, p, &wk.k, &wk.v, &wk.kc, &wk.vc, Ghost(m));
    let ghost d6 = *dev;
    attend_rows(dev, n, l, p, &wk.qt, &wk.kc, &wk.vc, &wk.o);
    lin_rows(dev, n, 32, w, at + 2144, &wk.o, &wk.r, Ghost(m));
    add_rows(dev, n, &wk.x, &wk.r, &wk.h);
    proof {
        let (kc, vc) = (wk.kc.id(), wk.vc.id());
        assert forall|b: int, ks: spec_fn(int) -> f32, vs: spec_fn(int) -> f32|
            0 <= b < n && alike(cache_of(*dev, kc, l as int, b), 0, ks, 0, (p + 1) * 16) && alike(
                cache_of(*dev, vc, l as int, b),
                0,
                vs,
                0,
                (p + 1) * 16,
            ) implies row(*dev, wk.h.id(), b, 32) == #[trigger] mid_of(m, l as int, p as int, row(d0, wk.x.id(), b, 32), ks, vs) by {
            let (k6, v6) = (cache_of(d6, kc, l as int, b), cache_of(d6, vc, l as int, b));
            assert forall|c: int| 0 <= c < (p + 1) * 16 implies #[trigger] nth(k6, 0, c) == nth(ks, 0, c) by {
                assert(nth(cache_of(*dev, kc, l as int, b), 0, c) == nth(ks, 0, c));
            }
            assert forall|c: int| 0 <= c < (p + 1) * 16 implies #[trigger] nth(v6, 0, c) == nth(vs, 0, c) by {
                assert(nth(cache_of(*dev, vc, l as int, b), 0, c) == nth(vs, 0, c));
            }
            attn_of_alike(row(d6, wk.qt.id(), b, 32), k6, v6, ks, vs, p as int);
        }
        // the caches are as the launch of `keep` left them
        assert forall|l2: int, b2: int, j2: int, e2: int| #![trigger cached(*dev, kc, l2, b2, j2, e2)] #![trigger cached(*dev, vc, l2, b2, j2, e2)]
            cached(*dev, kc, l2, b2, j2, e2) == cached(d6, kc, l2, b2, j2, e2) && cached(*dev, vc, l2, b2, j2, e2) == cached(
                d6,
                vc,
                l2,
                b2,
                j2,
                e2,
            ) by {}
    }
}

/// The second half of layer `l`: from the row after attention in `h` to the row that leaves
/// the layer, in `x`.
fn mlp(dev: &mut Device, wk: &Work, w: &Buf, n: u32, l: u32, Ghost(m): Ghost<Model>)
    requires
        wk.wf(*old(dev), w, n as nat),
        holds(*old(dev), w.id(), m),
        1 <= n <= 16,
        l < 2,
    ensures
        wk.wf(*final(dev), w, n as nat),
        holds(*final(dev), w.id(), m),
        aside(*old(dev), *final(dev), wk.num@),
        forall|b: int| 0 <= b < n ==> #[trigger] row(*final(dev), wk.x.id(), b, 32) == out_of(m, l as int, row(*old(dev), wk.h.id(), b, 32)),
        still(*old(dev), *final(dev), wk.kc.id()),
        still(*old(dev), *final(dev), wk.vc.id()),
{
    let at = 2592 + l * 9344;
    norm_rows(dev, n, w, at + 3168, &wk.h, &wk.a, Ghost(m));
    lin_rows(dev, n, 64, w, at + 3200, &wk.a, &wk.g, Ghost(m));
    lin_rows(dev, n, 64, w, at + 5248, &wk.a, &wk.u, Ghost(m));
    gate_rows(dev, n, &wk.g, &wk.u, &wk.gu);
    lin_down_rows(dev, n, w, at + 7296, &wk.gu, &wk.d, Ghost(m));
    add_rows(dev, n, &wk.h, &wk.d, &wk.x);
}

/// The caches of layer `l` hold the keys and the values of the first `cnt` positions of the
/// tokens `s[b]` of every sequence `b`.
pub open spec fn cache_ok(dev: Device, wk: &Work, m: Model, s: Seq<Seq<u32>>, n: nat, l: int, cnt: int) -> bool {
    &&& forall|b: int, j: int, e: int|
        0 <= b < n && 0 <= j < cnt && 0 <= e < 16 ==> #[trigger] cached(dev, wk.kc.id(), l, b, j, e) == key_of(
            m,
            l,
            j,
            x_of(m, s[b].take(j + 1), l as nat),
        )[e]
    &&& forall|b: int, j: int, e: int|
        0 <= b < n && 0 <= j < cnt && 0 <= e < 16 ==> #[trigger] cached(dev, wk.vc.id(), l, b, j, e) == val_of(
            m,
            l,
            x_of(m, s[b].take(j + 1), l as nat),
        )[e]
}

/// The caches of layer `l` hold in `d1` what they held in `d0`.
pub open spec fn cache_still(d0: Device, d1: Device, wk: &Work, l: int) -> bool {
    &&& forall|b: int, j: int, e: int|
        0 <= b < 16 && 0 <= j < 64 && 0 <= e < 16 ==> #[trigger] cached(d1, wk.kc.id(), l, b, j, e) == cached(d0, wk.kc.id(), l, b, j, e)
    &&& forall|b: int, j: int, e: int|
        0 <= b < 16 && 0 <= j < 64 && 0 <= e < 16 ==> #[trigger] cached(d1, wk.vc.id(), l, b, j, e) == cached(d0, wk.vc.id(), l, b, j, e)
}

proof fn cache_kept(d0: Device, d1: Device, wk: &Work, m: Model, s: Seq<Seq<u32>>, n: nat, l: int, cnt: int)
    requires
        cache_ok(d0, wk, m, s, n, l, cnt),
        cache_still(d0, d1, wk, l),
        n <= 16,
        cnt <= 64,
    ensures
        cache_ok(d1, wk, m, s, n, l, cnt),
{
    assert forall|b: int, j: int, e: int| 0 <= b < n && 0 <= j < cnt && 0 <= e < 16 implies #[trigger] cached(d1, wk.kc.id(), l, b, j, e) == key_of(
        m,
        l,
        j,
        x_of(m, s[b].take(j + 1), l as nat),
    )[e] by {
        assert(cached(d1, wk.kc.id(), l, b, j, e) == cached(d0, wk.kc.id(), l, b, j, e));
    }
    assert forall|b: int, j: int, e: int| 0 <= b < n && 0 <= j < cnt && 0 <= e < 16 implies #[trigger] cached(d1, wk.vc.id(), l, b, j, e) == val_of(
        m,
        l,
        x_of(m, s[b].take(j + 1), l as nat),
    )[e] by {
        assert(cached(d1, wk.vc.id(), l, b, j, e) == cached(d0, wk.vc.id(), l, b, j, e));
    }
}

/// Layer `l` at position `p`, for the tokens `s[b]` of every sequence up to that position:
/// from the row that enters the layer to the row that leaves it, both in `x`.
fn layer(dev: &mut Device, wk: &Work, w: &Buf, n: u32, l: u32, p: u32, Ghost(m): Ghost<Model>, Ghost(s): Ghost<Seq<Seq<u32>>>)
    requires
        wk.wf(*old(dev), w, n as nat),
        holds(*old(dev), w.id(), m),
        1 <= n <= 16,
        l < 2,
        p < 64,
        s.len() == n,
        forall|b: int| 0 <= b < n ==> (#[trigger] s[b]).len() == p + 1,
        forall|b: int| 0 <= b < n ==> #[trigger] row(*old(dev), wk.x.id(), b, 32) == x_of(m, s[b], l as nat),
        cache_ok(*old(dev), wk, m, s, n as nat, l as int, p as int),
    ensures
        wk.wf(*final(dev), w, n as nat),
        holds(*final(dev), w.id(), m),
        aside(*old(dev), *final(dev), wk.num@),
        forall|b: int| 0 <= b < n ==> #[trigger] row(*final(dev), wk.x.id(), b, 32) == x_of(m, s[b], (l + 1) as nat),
        cache_ok(*final(dev), wk, m, s, n as nat, l as int, p + 1),
        cache_still(*old(dev), *final(dev), wk, 1 - l),
{
    let ghost d0 = *dev;
    let ghost (kc, vc) = (wk.kc.id(), wk.vc.id());
    attention(dev, wk, w, n, l, p, Ghost(m));
    let ghost d1 = *dev;
    proof {
        // the caches have the position `p` now
        assert forall|b: int, j: int, e: int| 0 <= b < n && 0 <= j < p + 1 && 0 <= e < 16 implies #[trigger] cached(d1, kc, l as int, b, j, e) == key_of(
            m,
            l as int,
            j,
            x_of(m, s[b].take(j + 1), l as nat),
        )[e] by {
            if j == p {
                assert(s[b].take(p + 1) =~= s[b]);
            } else {
                assert(cached(d1, kc, l as int, b, j, e) == cached(d0, kc, l as int, b, j, e));
            }
        }
        assert forall|b: int, j: int, e: int| 0 <= b < n && 0 <= j < p + 1 && 0 <= e < 16 implies #[trigger] cached(d1, vc, l as int, b, j, e) == val_of(
            m,
            l as int,
            x_of(m, s[b].take(j + 1), l as nat),
        )[e] by {
            if j == p {
                assert(s[b].take(p + 1) =~= s[b]);
            } else {
                assert(cached(d1, vc, l as int, b, j, e) == cached(d0, vc, l as int, b, j, e));
            }
        }
        // so attention was over the keys and the values of the model
        assert forall|b: int| 0 <= b < n implies #[trigger] row(d1, wk.h.id(), b, 32) == mid_of(
            m,
            l as int,
            p as int,
            x_of(m, s[b], l as nat),
            keys_of(m, s[b], l as nat),
            vals_of(m, s[b], l as nat),
        ) by {
            let (ks, vs) = (keys_of(m, s[b], l as nat), vals_of(m, s[b], l as nat));
            assert forall|c: int| 0 <= c < (p + 1) * 16 implies #[trigger] nth(cache_of(d1, kc, l as int, b), 0, c) == nth(ks, 0, c) by {
                assert(cached(d1, kc, l as int, b, c / 16, c % 16) == ks(c));
            }
            assert forall|c: int| 0 <= c < (p + 1) * 16 implies #[trigger] nth(cache_of(d1, vc, l as int, b), 0, c) == nth(vs, 0, c) by {
                assert(cached(d1, vc, l as int, b, c / 16, c % 16) == vs(c));
            }
            assert(row(d1, wk.h.id(), b, 32) == mid_of(m, l as int, p as int, row(d0, wk.x.id(), b, 32), ks, vs));
        }
    }
    mlp(dev, wk, w, n, l, Ghost(m));
    proof {
        assert forall|b: int| 0 <= b < n implies #[trigger] row(*dev, wk.x.id(), b, 32) == x_of(m, s[b], (l + 1) as nat) by {
            assert(s[b].len() - 1 == p);
            assert(row(*dev, wk.x.id(), b, 32) == out_of(m, l as int, row(d1, wk.h.id(), b, 32)));
        }
        assert forall|l2: int, b2: int, j2: int, e2: int| #![trigger cached(*dev, kc, l2, b2, j2, e2)] #![trigger cached(*dev, vc, l2, b2, j2, e2)]
            cached(*dev, kc, l2, b2, j2, e2) == cached(d1, kc, l2, b2, j2, e2) && cached(*dev, vc, l2, b2, j2, e2) == cached(
                d1,
                vc,
                l2,
                b2,
                j2,
                e2,
            ) by {}
    }
}

/// Position `p` of every sequence: from the tokens in `tok` to the tokens that the decoder
/// picks after them, in `picked`.
fn forward(dev: &mut Device, wk: &Work, w: &Buf, n: u32, p: u32, Ghost(m): Ghost<Model>, Ghost(s): Ghost<Seq<Seq<u32>>>)
    requires
        wk.wf(*old(dev), w, n as nat),
        holds(*old(dev), w.id(), m),
        1 <= n <= 16,
        p < 64,
        s.len() == n,
        forall|b: int| 0 <= b < n ==> (#[trigger] s[b]).len() == p + 1,
        forall|b: int| 0 <= b < n ==> #[trigger] old(dev).mem(wk.tok.id(), b) == s[b][p as int] && s[b][p as int] < 64,
        cache_ok(*old(dev), wk, m, s, n as nat, 0, p as int),
        cache_ok(*old(dev), wk, m, s, n as nat, 1, p as int),
    ensures
        wk.wf(*final(dev), w, n as nat),
        holds(*final(dev), w.id(), m),
        aside(*old(dev), *final(dev), wk.num@),
        cache_ok(*final(dev), wk, m, s, n as nat, 0, p + 1),
        cache_ok(*final(dev), wk, m, s, n as nat, 1, p + 1),
        forall|b: int| 0 <= b < n ==> (#[trigger] final(dev).mem(wk.picked.id(), b)) < 64 && final(dev).mem(wk.picked.id(), b) as int == token_of(m, s[b]),
{
    let ghost d0 = *dev;
    embed_rows(dev, n, &wk.tok, w, &wk.x, Ghost(m));
    let ghost d1 = *dev;
    proof {
        assert forall|b: int| 0 <= b < n implies #[trigger] row(d1, wk.x.id(), b, 32) == x_of(m, s[b], 0) by {
            assert(d0.mem(wk.tok.id(), b) == s[b][p as int]);
        }
        cache_kept(d0, d1, wk, m, s, n as nat, 0, p as int);
        cache_kept(d0, d1, wk, m, s, n as nat, 1, p as int);
    }
    layer(dev, wk, w, n, 0, p, Ghost(m), Ghost(s));
    let ghost d2 = *dev;
    proof {
        cache_kept(d1, d2, wk, m, s, n as nat, 1, p as int);
    }
    layer(dev, wk, w, n, 1, p, Ghost(m), Ghost(s));
    let ghost d3 = *dev;
    proof {
        cache_kept(d2, d3, wk, m, s, n as nat, 0, p + 1);
    }
    norm_rows(dev, n, w, 2560, &wk.x, &wk.a, Ghost(m));
    lin_rows(dev, n, 64, w, 0, &wk.a, &wk.z, Ghost(m));
    let ghost d5 = *dev;
    pick_rows(dev, n, &wk.z, &wk.picked);
    proof {
        cache_kept(d3, *dev, wk, m, s, n as nat, 0, p + 1);
        cache_kept(d3, *dev, wk, m, s, n as nat, 1, p + 1);
        assert forall|b: int| 0 <= b < n implies (#[trigger] dev.mem(wk.picked.id(), b)) < 64 && dev.mem(wk.picked.id(), b) as int == token_of(
            m,
            s[b],
        ) by {
            assert(row(d5, wk.z.id(), b, 64) == logits_of(m, s[b]));
        }
    }
}

/// The first `len` tokens of sequence `b`: its prompt, and after it what was picked, where
/// `picks[j][b]` is the token picked after position `j`.
pub open spec fn fed(prompt: Seq<u32>, picks: Seq<Vec<u32>>, b: int, len: int) -> Seq<u32> {
    Seq::new(
        len as nat,
        |j: int|
            if j < prompt.len() {
                prompt[j]
            } else {
                picks[j - 1][b]
            },
    )
}

pub open spec fn feds(prompts: Seq<Vec<u32>>, picks: Seq<Vec<u32>>, n: nat, len: int) -> Seq<Seq<u32>> {
    Seq::new(n, |b: int| fed(prompts[b]@, picks, b, len))
}

/// What the loop over the positions keeps: `picks` has the tokens picked after each of the
/// first `p` positions, and the caches the keys and values of those positions.
pub open spec fn upto(dev: Device, wk: &Work, m: Model, prompts: Seq<Vec<u32>>, picks: Seq<Vec<u32>>, n: nat, p: int) -> bool {
    &&& picks.len() == p
    &&& forall|j: int| 0 <= j < p ==> (#[trigger] picks[j]).len() == n
    &&& forall|j: int, b: int|
        0 <= j < p && 0 <= b < n ==> (#[trigger] picks[j][b]) < 64 && picks[j][b] as int == token_of(m, fed(prompts[b]@, picks, b, j + 1))
    &&& cache_ok(dev, wk, m, feds(prompts, picks, n, p), n, 0, p)
    &&& cache_ok(dev, wk, m, feds(prompts, picks, n, p), n, 1, p)
}

/// The caches say the same of tokens that are the same up to the positions they hold.
proof fn cache_of_same_tokens(dev: Device, wk: &Work, m: Model, s: Seq<Seq<u32>>, t: Seq<Seq<u32>>, n: nat, l: int, cnt: int)
    requires
        cache_ok(dev, wk, m, s, n, l, cnt),
        forall|b: int, len: int| 0 <= b < n && 1 <= len <= cnt ==> #[trigger] s[b].take(len) == t[b].take(len),
    ensures
        cache_ok(dev, wk, m, t, n, l, cnt),
{
    assert forall|b: int, j: int, e: int| 0 <= b < n && 0 <= j < cnt && 0 <= e < 16 implies #[trigger] cached(dev, wk.kc.id(), l, b, j, e) == key_of(
        m,
        l,
        j,
        x_of(m, t[b].take(j + 1), l as nat),
    )[e] by {
        assert(s[b].take(j + 1) == t[b].take(j + 1));
    }
    assert forall|b: int, j: int, e: int| 0 <= b < n && 0 <= j < cnt && 0 <= e < 16 implies #[trigger] cached(dev, wk.vc.id(), l, b, j, e) == val_of(
        m,
        l,
        x_of(m, t[b].take(j + 1), l as nat),
    )[e] by {
        assert(s[b].take(j + 1) == t[b].take(j + 1));
    }
}

/// The tokens of position `p` go to the device.
fn send(dev: &mut Device, wk: &Work, w: &Buf, prompts: &Vec<Vec<u32>>, picks: &Vec<Vec<u32>>, n: u32, p: usize)
    requires
        wk.wf(*old(dev), w, n as nat),
        prompts.len() == n,
        1 <= n <= 16,
        forall|b: int| 0 <= b < n ==> 1 <= (#[trigger] prompts[b]).len(),
        picks.len() == p,
        forall|j: int| 0 <= j < p ==> (#[trigger] picks[j]).len() == n,
    ensures
        final(dev).allocated() == old(dev).allocated(),
        forall|id: nat, i: int| id != wk.tok.id() ==> #[trigger] final(dev).mem(id, i) == old(dev).mem(id, i),
        forall|b: int| 0 <= b < n ==> #[trigger] final(dev).mem(wk.tok.id(), b) == fed(prompts[b]@, picks@, b, p + 1)[p as int],
{
    let ghost d0 = *dev;
    let mut b: u32 = 0;
    while b < n
        invariant
            b <= n,
            wk.wf(*dev, w, n as nat),
            prompts.len() == n,
            forall|c: int| 0 <= c < n ==> 1 <= (#[trigger] prompts[c]).len(),
            picks.len() == p,
            forall|j: int| 0 <= j < p ==> (#[trigger] picks[j]).len() == n,
            dev.allocated() == d0.allocated(),
            forall|id: nat, i: int| id != wk.tok.id() ==> #[trigger] dev.mem(id, i) == d0.mem(id, i),
            forall|c: int| 0 <= c < b ==> #[trigger] dev.mem(wk.tok.id(), c) == fed(prompts[c]@, picks@, c, p + 1)[p as int],
        decreases n - b,
    {
        let prompt = &prompts[b as usize];
        let t = if p < prompt.len() {
            prompt[p]
        } else {
            picks[p - 1][b as usize]
        };
        dev.upload(&wk.tok, b, t);
        b += 1;
    }
}

/// And the tokens that the device picked come back.
fn receive(dev: &Device, wk: &Work, w: &Buf, n: u32) -> (row: Vec<u32>)
    requires
        wk.wf(*dev, w, n as nat),
        1 <= n <= 16,
    ensures
        row.len() == n,
        forall|b: int| 0 <= b < n ==> #[trigger] row[b] == dev.mem(wk.picked.id(), b),
{
    let mut row: Vec<u32> = Vec::new();
    let mut b: u32 = 0;
    while b < n
        invariant
            b <= n,
            n <= 16,
            wk.wf(*dev, w, n as nat),
            row.len() == b,
            forall|c: int| 0 <= c < b ==> #[trigger] row[c] == dev.mem(wk.picked.id(), c),
        decreases n - b,
    {
        row.push(dev.download(&wk.picked, b));
        b += 1;
    }
    row
}

/// The tokens of the answer: sequence `b` has a prompt of `len` tokens, so its `k`-th new
/// token is the one picked after position `len - 1 + k`.
fn answer(prompts: &Vec<Vec<u32>>, picks: &Vec<Vec<u32>>, steps: usize) -> (out: Vec<Vec<u32>>)
    requires
        forall|b: int| 0 <= b < prompts.len() ==> 1 <= (#[trigger] prompts[b]).len() && (steps == 0 || prompts[b].len() + steps <= picks.len() + 1),
        forall|j: int| 0 <= j < picks.len() ==> (#[trigger] picks[j]).len() == prompts.len(),
    ensures
        out.len() == prompts.len(),
        forall|b: int| 0 <= b < out.len() ==> (#[trigger] out[b]).len() == steps,
        forall|b: int, k: int| 0 <= b < out.len() && 0 <= k < steps ==> #[trigger] out[b][k] == picks[prompts[b].len() - 1 + k][b],
{
    let mut out: Vec<Vec<u32>> = Vec::new();
    let mut b: usize = 0;
    while b < prompts.len()
        invariant
            b <= prompts.len(),
            forall|c: int| 0 <= c < prompts.len() ==> 1 <= (#[trigger] prompts[c]).len() && (steps == 0 || prompts[c].len() + steps <= picks.len() + 1),
            forall|j: int| 0 <= j < picks.len() ==> (#[trigger] picks[j]).len() == prompts.len(),
            out.len() == b,
            forall|c: int| 0 <= c < b ==> (#[trigger] out[c]).len() == steps,
            forall|c: int, k: int| 0 <= c < b && 0 <= k < steps ==> #[trigger] out[c][k] == picks[prompts[c].len() - 1 + k][c],
        decreases prompts.len() - b,
    {
        let len = prompts[b].len();
        let mut new: Vec<u32> = Vec::new();
        let mut k: usize = 0;
        while k < steps
            invariant
                k <= steps,
                b < prompts.len(),
                1 <= len,
                steps == 0 || len + steps <= picks.len() + 1,
                forall|j: int| 0 <= j < picks.len() ==> (#[trigger] picks[j]).len() == prompts.len(),
                new.len() == k,
                forall|i: int| 0 <= i < k ==> #[trigger] new[i] == picks[len - 1 + i][b as int],
            decreases steps - k,
        {
            new.push(picks[len - 1 + k][b]);
            k += 1;
        }
        out.push(new);
        b += 1;
    }
    out
}

pub struct Impl;

impl Decoder for Impl {
    fn generate(dev: &mut Device, w: &Buf, prompts: &Vec<Vec<u32>>, steps: usize) -> (out: Vec<Vec<u32>>) {
        let ghost before = *dev;
        let ghost m = held(before, w);
        let n = prompts.len() as u32;
        if steps == 0 {
            let none: Vec<Vec<u32>> = Vec::new();
            return answer(prompts, &none, 0);
        }
        // the longest prompt says how many positions there are
        let mut longest: usize = 0;
        let mut c: usize = 0;
        assert(prompts[0].len() + steps <= 64);
        while c < prompts.len()
            invariant
                c <= prompts.len(),
                fits(before, w, prompts@, steps as nat),
                longest + steps <= 64,
                forall|b: int| 0 <= b < c ==> (#[trigger] prompts[b]).len() <= longest,
            decreases prompts.len() - c,
        {
            if prompts[c].len() > longest {
                longest = prompts[c].len();
            }
            c += 1;
        }
        assert(1 <= prompts[0].len() <= longest);
        let total = longest + steps - 1;
        let wk = Work::new(dev, w, n);
        let ghost d1 = *dev;
        // `picks[p][b]`: the token that sequence `b` continues its first `p + 1` tokens with
        let mut picks: Vec<Vec<u32>> = Vec::new();
        let mut p: usize = 0;
        while p < total
            invariant
                p <= total,
                total == longest + steps - 1,
                total <= 63,
                n == prompts.len(),
                fits(before, w, prompts@, steps as nat),
                forall|b: int| 0 <= b < n ==> (#[trigger] prompts[b]).len() <= longest,
                wk.wf(*dev, w, n as nat),
                holds(*dev, w.id(), m),
                aside(d1, *dev, wk.num@),
                upto(*dev, &wk, m, prompts@, picks@, n as nat, p as int),
            decreases total - p,
        {
            let ghost da = *dev;
            let ghost s0 = feds(prompts@, picks@, n as nat, p as int);
            send(dev, &wk, w, prompts, &picks, n, p);
            let ghost db = *dev;
            let ghost s = feds(prompts@, picks@, n as nat, p + 1);
            proof {
                assert(cache_still(da, db, &wk, 0));
                assert(cache_still(da, db, &wk, 1));
                cache_kept(da, db, &wk, m, s0, n as nat, 0, p as int);
                cache_kept(da, db, &wk, m, s0, n as nat, 1, p as int);
                assert forall|b: int, len: int| 0 <= b < n && 1 <= len <= p implies #[trigger] s0[b].take(len) == s[b].take(len) by {
                    assert(s0[b].take(len) =~= s[b].take(len));
                }
                cache_of_same_tokens(db, &wk, m, s0, s, n as nat, 0, p as int);
                cache_of_same_tokens(db, &wk, m, s0, s, n as nat, 1, p as int);
                assert forall|b: int| 0 <= b < n implies #[trigger] db.mem(wk.tok.id(), b) == s[b][p as int] && s[b][p as int] < 64 by {
                    if p < prompts[b].len() {
                        assert(prompts[b][p as int] < 64);
                    } else {
                        assert(picks[p - 1][b] < 64);
                    }
                }
            }
            forward(dev, &wk, w, n, p as u32, Ghost(m), Ghost(s));
            let row = receive(dev, &wk, w, n);
            let ghost was = picks@;
            picks.push(row);
            proof {
                let now = picks@;
                assert forall|b: int, len: int| 0 <= b < n && 0 <= len <= p + 1 implies #[trigger] fed(prompts[b]@, now, b, len) == fed(
                    prompts[b]@,
                    was,
                    b,
                    len,
                ) by {
                    assert(fed(prompts[b]@, now, b, len) =~= fed(prompts[b]@, was, b, len));
                }
                assert(feds(prompts@, now, n as nat, p + 1) =~= s);
                assert forall|j: int, b: int| 0 <= j < p + 1 && 0 <= b < n implies (#[trigger] now[j][b]) < 64 && now[j][b] as int == token_of(
                    m,
                    fed(prompts[b]@, now, b, j + 1),
                ) by {
                    assert(fed(prompts[b]@, now, b, j + 1) == fed(prompts[b]@, was, b, j + 1));
                    if j < p {
                        assert(now[j] == was[j]);
                        assert(was[j][b] < 64);
                    } else {
                        assert(now[j][b] == dev.mem(wk.picked.id(), b));
                        assert(s[b] == fed(prompts[b]@, was, b, p + 1));
                    }
                }
            }
            p += 1;
        }
        let out = answer(prompts, &picks, steps);
        proof {
            assert forall|b: int, k: int| 0 <= b < out.len() && 0 <= k < steps implies #[trigger] out[b][k] < 64 && m.continues(
                prompts[b]@ + out[b]@.take(k),
                out[b][k],
            ) by {
                let len = prompts[b].len() as int;
                let j = len - 1 + k;
                let toks = prompts[b]@ + out[b]@.take(k);
                assert(out[b][k] == picks[j][b]);
                assert(picks[j][b] < 64);
                assert(fed(prompts[b]@, picks@, b, j + 1) =~= toks) by {
                    assert forall|i: int| 0 <= i < j + 1 implies fed(prompts[b]@, picks@, b, j + 1)[i] == toks[i] by {
                        if i >= len {
                            assert(out[b][i - len] == picks[len - 1 + (i - len)][b]);
                        }
                    }
                }
                continues_holds(m, toks);
            }
        }
        out
    }
}

} // verus!
