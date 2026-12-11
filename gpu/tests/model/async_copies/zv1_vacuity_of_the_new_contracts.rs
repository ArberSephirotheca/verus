// ZV1  PROBES: is a contract of the rule for zero fill or for copies of 16 bytes
//      contradictory, or does it prove too much?
//      -> rejected
//
// Each function calls the new operations under their preconditions, for an arbitrary kernel.
// Every assertion marked below must FAIL; the ones marked "holds" must not.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

// a copy that does not take its source: it carries zero, it is in flight from the cell it
// names, and nothing is contradictory
pub fn p_zero<K: Protocol>(th: &mut Thread<K>, s: &Buf, x: &Buf)
    requires
        old(th)@.kernel.async_copies(),
        old(th)@.block_phases_only(),
        s.shared(),
        !x.shared(),
        0 < s.len(),
        0 < x.len(),
        old(th).declares(old(th)@.bphase, s.id(), 0, x.id(), 0),
        old(th).flights() == Map::<(nat, int), Flight>::empty(),
    opens_invariants none
{
    let v = s.cp_async_zfill(0, x, 0, false, th);
    assert(v@ == 0);  // holds
    assert(th.lands_in(s.id(), 0));  // holds
    assert(th.feeds(x.id(), 0)) by {
        assert(th.flights().contains_key((s.id(), 0int)));
    }  // holds
    assert(false); //~ ERROR[msg:assertion failed]
}

// a copy that takes its source is `cp_async`: without a fact about the source, its value is
// not known, and it is not zero
pub fn p_taken_unknown<K: Protocol>(th: &mut Thread<K>, s: &Buf, x: &Buf)
    requires
        old(th)@.kernel.async_copies(),
        old(th)@.block_phases_only(),
        s.shared(),
        !x.shared(),
        0 < s.len(),
        0 < x.len(),
        old(th).declares(old(th)@.bphase, s.id(), 0, x.id(), 0),
        old(th).flights() == Map::<(nat, int), Flight>::empty(),
    opens_invariants none
{
    let v = s.cp_async_zfill(0, x, 0, true, th);
    assert(v@ == 0); //~ ERROR[msg:assertion failed]
}

// whether the copy takes its source is the kernel's to say, per thread: with a condition
// that is not known, neither value is
pub fn p_condition_unknown<K: Protocol>(th: &mut Thread<K>, s: &Buf, x: &Buf, take: bool)
    requires
        old(th)@.kernel.async_copies(),
        old(th)@.block_phases_only(),
        s.shared(),
        !x.shared(),
        0 < s.len(),
        0 < x.len(),
        old(th).declares(old(th)@.bphase, s.id(), 0, x.id(), 0),
        old(th).flights() == Map::<(nat, int), Flight>::empty(),
        old(th)@.undisturbed(x.id(), 0),
        old(th).stores() == Map::<(nat, int), u32>::empty(),
    opens_invariants none
{
    let v = s.cp_async_zfill(0, x, 0, take, th);
    assert(take ==> v@ == th@.launch.run.at(x.id(), 0, th@.cphase, th@.bphase));  // holds
    assert(!take ==> v@ == 0);  // holds
    assert(v@ == 0); //~ ERROR[msg:assertion failed]
}

// the zero is the thread's store at the wait, and not before
pub fn p_zero_at_the_wait<K: Protocol>(th: &mut Thread<K>, s: &Buf, x: &Buf)
    requires
        old(th)@.kernel.async_copies(),
        old(th)@.block_phases_only(),
        s.shared(),
        !x.shared(),
        0 < s.len(),
        0 < x.len(),
        old(th).declares(old(th)@.bphase, s.id(), 0, x.id(), 0),
        old(th).flights() == Map::<(nat, int), Flight>::empty(),
        old(th).stores() == Map::<(nat, int), u32>::empty(),
        old(th)@.may_read(s.id(), 0),
        old(th)@.undisturbed(s.id(), 0),
    opens_invariants none
{
    let v = s.cp_async_zfill(0, x, 0, false, th);
    th.cp_async_commit();
    assert(!th.stores().contains_key((s.id(), 0int)));  // holds
    th.cp_async_wait(0);
    assert(!th.lands_in(s.id(), 0));  // holds
    let r = s.read(0, th);
    assert(r == 0);  // holds
    assert(false); //~ ERROR[msg:assertion failed]
}

// before its wait the zero is not there: the thread leaves the destination as it found it
pub fn p_zero_not_before_the_wait<K: Protocol>(th: &mut Thread<K>, s: &Buf, x: &Buf)
    requires
        old(th)@.kernel.async_copies(),
        old(th)@.block_phases_only(),
        s.shared(),
        !x.shared(),
        0 < s.len(),
        0 < x.len(),
        old(th).declares(old(th)@.bphase, s.id(), 0, x.id(), 0),
        old(th).flights() == Map::<(nat, int), Flight>::empty(),
        old(th).stores() == Map::<(nat, int), u32>::empty(),
    opens_invariants none
{
    let v = s.cp_async_zfill(0, x, 0, false, th);
    th.cp_async_commit();
    assert(th.leaves(s.id(), 0) == 0); //~ ERROR[msg:assertion failed]
}

// a copy of 16 bytes: four copies in flight, to four cells and no other, and nothing is
// contradictory
pub fn p_sixteen<K: Protocol>(th: &mut Thread<K>, s: &Buf, x: &Buf)
    requires
        old(th)@.kernel.async_copies(),
        old(th)@.block_phases_only(),
        s.shared(),
        !x.shared(),
        8 <= s.len(),
        8 <= x.len(),
        old(th).declares(old(th)@.bphase, s.id(), 4, x.id(), 0),
        old(th).declares(old(th)@.bphase, s.id(), 5, x.id(), 1),
        old(th).declares(old(th)@.bphase, s.id(), 6, x.id(), 2),
        old(th).declares(old(th)@.bphase, s.id(), 7, x.id(), 3),
        old(th).flights() == Map::<(nat, int), Flight>::empty(),
    opens_invariants none
{
    assert(forall|d: (nat, int)| !old(th).flights().contains_key(d));
    let v = s.cp_async16(4, x, 0, true, th);
    assert(th.lands_in(s.id(), 4) && th.lands_in(s.id(), 5) && th.lands_in(s.id(), 6) && th.lands_in(s.id(), 7));  // holds
    assert(!th.lands_in(s.id(), 3) && !th.lands_in(s.id(), 8));  // holds
    assert(th.flights()[(s.id(), 6int)].at == 2);  // holds
    assert(th.flights()[(s.id(), 6int)].value == v@[2]);  // holds
    assert(false); //~ ERROR[msg:assertion failed]
}

// what the four cells carry is not known without facts about the source, and they are four
// values
pub fn p_sixteen_unknown<K: Protocol>(th: &mut Thread<K>, s: &Buf, x: &Buf)
    requires
        old(th)@.kernel.async_copies(),
        old(th)@.block_phases_only(),
        s.shared(),
        !x.shared(),
        8 <= s.len(),
        8 <= x.len(),
        old(th).declares(old(th)@.bphase, s.id(), 4, x.id(), 0),
        old(th).declares(old(th)@.bphase, s.id(), 5, x.id(), 1),
        old(th).declares(old(th)@.bphase, s.id(), 6, x.id(), 2),
        old(th).declares(old(th)@.bphase, s.id(), 7, x.id(), 3),
        old(th).flights() == Map::<(nat, int), Flight>::empty(),
    opens_invariants none
{
    assert(forall|d: (nat, int)| !old(th).flights().contains_key(d));
    let v = s.cp_async16(4, x, 0, true, th);
    assert(v@[0] == v@[1]); //~ ERROR[msg:assertion failed]
}

// 16 bytes of zeros, stored at the wait: the thread loads them, and nothing is contradictory
pub fn p_sixteen_zeros<K: Protocol>(th: &mut Thread<K>, s: &Buf, x: &Buf)
    requires
        old(th)@.kernel.async_copies(),
        old(th)@.block_phases_only(),
        s.shared(),
        !x.shared(),
        8 <= s.len(),
        8 <= x.len(),
        old(th).declares(old(th)@.bphase, s.id(), 4, x.id(), 0),
        old(th).declares(old(th)@.bphase, s.id(), 5, x.id(), 1),
        old(th).declares(old(th)@.bphase, s.id(), 6, x.id(), 2),
        old(th).declares(old(th)@.bphase, s.id(), 7, x.id(), 3),
        old(th).flights() == Map::<(nat, int), Flight>::empty(),
        old(th).stores() == Map::<(nat, int), u32>::empty(),
        old(th)@.may_read(s.id(), 6),
        old(th)@.undisturbed(s.id(), 6),
    opens_invariants none
{
    assert(forall|d: (nat, int)| !old(th).flights().contains_key(d));
    let v = s.cp_async16(4, x, 0, false, th);
    assert(v@[0] == 0 && v@[1] == 0 && v@[2] == 0 && v@[3] == 0);  // holds
    th.cp_async_commit();
    th.cp_async_wait(0);
    assert(!th.lands_in(s.id(), 6));  // holds
    let r = s.read(6, th);
    assert(r == 0);  // holds
    assert(false); //~ ERROR[msg:assertion failed]
}

} // verus!
