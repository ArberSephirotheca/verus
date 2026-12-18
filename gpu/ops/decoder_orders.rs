// How a proof shows the sums, maxima and picks of `gpu/spec/decoder.rs` for a kernel that takes
// its numbers one after the other in a loop (`decoder_kernels.rs`): such a walk is one of the
// orders that the specification allows. The order is written down only for the pick.
use super::kernels::*;
use super::orders::*;
use crate::gpu::*;
use crate::spec::attention::*;
use crate::spec::decoder::*;
use vstd::prelude::*;

verus! {

/// `x` and `y` are the same numbers from `lo` up to `hi`.
pub open spec fn same(x: spec_fn(int) -> f32, y: spec_fn(int) -> f32, lo: int, hi: int) -> bool {
    forall|c: int| lo <= c < hi ==> #[trigger] x(c) == y(c)
}

pub proof fn added_same(x: spec_fn(int) -> f32, y: spec_fn(int) -> f32, lo: int, n: nat)
    requires
        n >= 1,
        same(x, y, lo, lo + n),
    ensures
        added(x, lo, n) == added(y, lo, n),
    decreases n,
{
    assert(x(lo + n - 1) == y(lo + n - 1));
    if n > 1 {
        added_same(x, y, lo, (n - 1) as nat);
    }
}

pub proof fn largest_same(x: spec_fn(int) -> f32, y: spec_fn(int) -> f32, lo: int, n: nat)
    requires
        n >= 1,
        same(x, y, lo, lo + n),
    ensures
        largest(x, lo, n) == largest(y, lo, n),
    decreases n,
{
    assert(x(lo + n - 1) == y(lo + n - 1));
    if n > 1 {
        largest_same(x, y, lo, (n - 1) as nat);
    }
}

pub proof fn added_is_a_sum(x: spec_fn(int) -> f32, lo: int, n: nat)
    requires
        n >= 1,
    ensures
        sum_of(Set::range(lo, lo + n), x, added(x, lo, n)),
    decreases n,
{
    if n == 1 {
        sum_one(x, lo);
        assert(set![lo] =~= Set::range(lo, lo + 1));
    } else {
        added_is_a_sum(x, lo, (n - 1) as nat);
        sum_one(x, lo + n - 1);
        let (a, b) = (Set::range(lo, lo + n - 1), set![lo + n - 1]);
        sum_both(a, b, x, added(x, lo, (n - 1) as nat), x(lo + n - 1));
        assert(a.union(b) =~= Set::range(lo, lo + n));
    }
}

pub proof fn largest_is_a_maximum(x: spec_fn(int) -> f32, lo: int, n: nat)
    requires
        n >= 1,
    ensures
        max_of(Set::range(lo, lo + n), x, largest(x, lo, n)),
    decreases n,
{
    if n == 1 {
        max_one(x, lo);
        assert(set![lo] =~= Set::range(lo, lo + 1));
    } else {
        largest_is_a_maximum(x, lo, (n - 1) as nat);
        max_one(x, lo + n - 1);
        let (a, b) = (Set::range(lo, lo + n - 1), set![lo + n - 1]);
        max_both(a, b, x, largest(x, lo, (n - 1) as nat), x(lo + n - 1));
        assert(a.union(b) =~= Set::range(lo, lo + n));
    }
}

/// The sum of products that a kernel has is the product that the specification names:
/// `a` and `x` are the numbers of `w` from `wa` on and of `v` from `va` on.
pub proof fn dot_is(n: nat, a: spec_fn(int) -> f32, x: spec_fn(int) -> f32, w: spec_fn(int) -> f32, v: spec_fn(int) -> f32, wa: int, va: int)
    requires
        n >= 1,
        forall|c: int| 0 <= c < n ==> #[trigger] a(c) == w(wa + c),
        forall|c: int| 0 <= c < n ==> #[trigger] x(c) == v(va + c),
    ensures
        dot_of(n as int, a, x, None, dot(w, v, wa, va, n)),
{
    let f = |c: int| fmul(a(c), x(c));
    let g = |c: int| fmul(w(wa + c), v(va + c));
    added_is_a_sum(f, 0, n);
    assert(same(f, g, 0, n as int)) by {
        assert forall|c: int| 0 <= c < n implies #[trigger] f(c) == g(c) by {
            assert(a(c) == w(wa + c) && x(c) == v(va + c));
        }
    }
    added_same(f, g, 0, n);
}

pub proof fn dot_b_is(
    n: nat,
    a: spec_fn(int) -> f32,
    x: spec_fn(int) -> f32,
    b: f32,
    w: spec_fn(int) -> f32,
    v: spec_fn(int) -> f32,
    wa: int,
    va: int,
)
    requires
        forall|c: int| 0 <= c < n ==> #[trigger] a(c) == w(wa + c),
        forall|c: int| 0 <= c < n ==> #[trigger] x(c) == v(va + c),
    ensures
        dot_of(n as int, a, x, Some(b), dot_b(w, v, wa, va, b, n)),
{
    let f = |c: int|
        if c < 0 {
            b
        } else {
            fmul(a(c), x(c))
        };
    let g = |c: int|
        if c < 0 {
            b
        } else {
            fmul(w(wa + c), v(va + c))
        };
    added_is_a_sum(f, -1, n + 1);
    assert(same(f, g, -1, n as int)) by {
        assert forall|c: int| -1 <= c < n implies #[trigger] f(c) == g(c) by {
            if c >= 0 {
                assert(a(c) == w(wa + c) && x(c) == v(va + c));
            }
        }
    }
    added_same(f, g, -1, n + 1);
}

/// The order of a walk over the first `n` numbers.
pub open spec fn walk(n: nat) -> Order
    decreases n,
{
    if n <= 1 {
        Order::Number(0)
    } else {
        Order::Both(Box::new(walk((n - 1) as nat)), Box::new(Order::Number(n - 1)))
    }
}

pub proof fn walk_takes(n: nat)
    requires
        n >= 1,
    ensures
        walk(n).takes(Set::range(0, n as int)),
    decreases n,
{
    if n > 1 {
        walk_takes((n - 1) as nat);
        assert forall|i: int| #[trigger] walk(n).times(i) == if Set::range(0, n as int).contains(i) { 1nat } else { 0 } by {
            assert(walk(n).times(i) == walk((n - 1) as nat).times(i) + Order::Number(n - 1).times(i));
        }
    }
}

pub proof fn walk_wins(x: spec_fn(int) -> f32, at: int, y: spec_fn(int) -> f32, n: nat)
    requires
        n >= 1,
        forall|c: int| 0 <= c < n ==> #[trigger] y(c) == x(at + c),
    ensures
        winner(walk(n), y) == walked(x, at, n),
        0 <= walked(x, at, n) < n,
    decreases n,
{
    if n > 1 {
        walk_wins(x, at, y, (n - 1) as nat);
        let (a, b) = (walk((n - 1) as nat), Order::Number(n - 1));
        assert(walk(n) == Order::Both(Box::new(a), Box::new(b)));
        assert(winner(b, y) == n - 1);
        assert(winner(walk(n), y) == if flt(y(winner(a, y)), y(winner(b, y))) { winner(b, y) } else { winner(a, y) });
        assert(y(walked(x, at, (n - 1) as nat)) == x(at + walked(x, at, (n - 1) as nat)));
        assert(y(n - 1) == x(at + (n - 1)));
    } else {
        assert(walk(n) == Order::Number(0));
    }
}

/// Where the walk of a kernel ends is a pick of the specification.
pub proof fn walked_is_a_pick(x: spec_fn(int) -> f32, at: int, y: spec_fn(int) -> f32, n: nat)
    requires
        n >= 1,
        forall|c: int| 0 <= c < n ==> #[trigger] y(c) == x(at + c),
    ensures
        pick_of(Set::range(0, n as int), y, walked(x, at, n)),
        0 <= walked(x, at, n) < n,
{
    walk_takes(n);
    walk_wins(x, at, y, n);
}

/// Number `c` from `x(at)` on; and the `n` numbers from `x(xa)` on are those from `y(ya)` on.
pub open spec fn nth(x: spec_fn(int) -> f32, at: int, c: int) -> f32 {
    x(at + c)
}

pub open spec fn alike(x: spec_fn(int) -> f32, xa: int, y: spec_fn(int) -> f32, ya: int, n: int) -> bool {
    forall|c: int| 0 <= c < n ==> #[trigger] nth(x, xa, c) == nth(y, ya, c)
}

/// Attention over the same queries, keys and values found in other places is the same: the
/// largest score `m`, the sum of the weights and the sum of the weighted values.
pub proof fn attn_alike(
    q1: spec_fn(int) -> f32,
    k1: spec_fn(int) -> f32,
    v1: spec_fn(int) -> f32,
    qa1: int,
    ka1: int,
    va1: int,
    q2: spec_fn(int) -> f32,
    k2: spec_fn(int) -> f32,
    v2: spec_fn(int) -> f32,
    qa2: int,
    ka2: int,
    va2: int,
    m: f32,
    n: nat,
)
    requires
        n >= 1,
        alike(q1, qa1, q2, qa2, 8),
        alike(k1, ka1, k2, ka2, (n - 1) * 16 + 8),
        alike(v1, va1, v2, va2, (n - 1) * 16 + 1),
    ensures
        top(q1, k1, qa1, ka1, n) == top(q2, k2, qa2, ka2, n),
        weights(q1, k1, qa1, ka1, m, n) == weights(q2, k2, qa2, ka2, m, n),
        weighted(q1, k1, v1, qa1, ka1, va1, m, n) == weighted(q2, k2, v2, qa2, ka2, va2, m, n),
{
    let s1 = |j: int| score(q1, k1, qa1, ka1, j);
    let s2 = |j: int| score(q2, k2, qa2, ka2, j);
    assert forall|j: int| 0 <= j < n implies #[trigger] s1(j) == s2(j) by {
        let f = |c: int| fmul(q1(qa1 + c), k1(ka1 + j * 16 + c));
        let g = |c: int| fmul(q2(qa2 + c), k2(ka2 + j * 16 + c));
        assert forall|c: int| 0 <= c < 8 implies #[trigger] f(c) == g(c) by {
            assert(nth(q1, qa1, c) == nth(q2, qa2, c));
            assert(nth(k1, ka1, j * 16 + c) == nth(k2, ka2, j * 16 + c));
        }
        assert(same(f, g, 0, 8));
        added_same(f, g, 0, 8);
    }
    assert(same(s1, s2, 0, n as int));
    largest_same(s1, s2, 0, n);
    let w1 = |j: int| weight(q1, k1, qa1, ka1, m, j);
    let w2 = |j: int| weight(q2, k2, qa2, ka2, m, j);
    assert forall|j: int| 0 <= j < n implies #[trigger] w1(j) == w2(j) by {
        assert(s1(j) == s2(j));
    }
    assert(same(w1, w2, 0, n as int));
    added_same(w1, w2, 0, n);
    let x1 = |j: int| fmul(weight(q1, k1, qa1, ka1, m, j), v1(va1 + j * 16));
    let x2 = |j: int| fmul(weight(q2, k2, qa2, ka2, m, j), v2(va2 + j * 16));
    assert forall|j: int| 0 <= j < n implies #[trigger] x1(j) == x2(j) by {
        assert(w1(j) == w2(j));
        assert(nth(v1, va1, j * 16) == nth(v2, va2, j * 16));
    }
    assert(same(x1, x2, 0, n as int));
    added_same(x1, x2, 0, n);
}

} // verus!
