// How a proof shows `sum_of` and `max_of` of `gpu/spec/attention.rs`: along the operations of the
// kernel. A number is the sum of itself; what the device adds is the sum of two sets that have
// no number in common. The order itself is never written down.
use crate::gpu::*;
use crate::spec::attention::*;
use vstd::prelude::*;

verus! {

pub proof fn max_one(x: spec_fn(int) -> f32, i: int)
    ensures
        max_of(set![i], x, x(i)),
{
    let o = Order::Number(i);
    assert(o.takes(set![i]));
    assert(o.max(x) == x(i));
}

pub proof fn max_both(a: Set<int>, b: Set<int>, x: spec_fn(int) -> f32, p: f32, q: f32)
    requires
        max_of(a, x, p),
        max_of(b, x, q),
        a.disjoint(b),
    ensures
        max_of(a.union(b), x, fmax(p, q)),
{
    let s = choose|o: Order| o.takes(a) && p == #[trigger] o.max(x);
    let t = choose|o: Order| o.takes(b) && q == #[trigger] o.max(x);
    let o = Order::Both(Box::new(s), Box::new(t));
    assert forall|i: int| #[trigger] o.times(i) == if a.union(b).contains(i) { 1nat } else { 0 } by {
        assert(o.times(i) == s.times(i) + t.times(i));
    }
    assert(o.max(x) == fmax(p, q));
}

pub proof fn sum_one(x: spec_fn(int) -> f32, i: int)
    ensures
        sum_of(set![i], x, x(i)),
{
    let o = Order::Number(i);
    assert(o.takes(set![i]));
    assert(o.sum(x) == x(i));
}

pub proof fn sum_both(a: Set<int>, b: Set<int>, x: spec_fn(int) -> f32, p: f32, q: f32)
    requires
        sum_of(a, x, p),
        sum_of(b, x, q),
        a.disjoint(b),
    ensures
        sum_of(a.union(b), x, fadd(p, q)),
{
    let s = choose|o: Order| o.takes(a) && p == #[trigger] o.sum(x);
    let t = choose|o: Order| o.takes(b) && q == #[trigger] o.sum(x);
    let o = Order::Both(Box::new(s), Box::new(t));
    assert forall|i: int| #[trigger] o.times(i) == if a.union(b).contains(i) { 1nat } else { 0 } by {
        assert(o.times(i) == s.times(i) + t.times(i));
    }
    assert(o.sum(x) == fadd(p, q));
}

} // verus!
