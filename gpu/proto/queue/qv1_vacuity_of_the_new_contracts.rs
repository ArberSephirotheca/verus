// QV1  PROBES: is a contract of the queued copies contradictory, or does it prove too much?
//      Every assertion marked below must FAIL; the ones marked "holds" must not.
//      -> rejected
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub fn round_trip(dev: &mut Device) {
    let b = dev.alloc(8);
    let ghost before = *dev;
    let mut h = dev.alloc_host(4);
    h.set(1, 11);
    let q = dev.copy_in(h, &b, 2);
    assert(dev.mem(b.id(), 3) == 11);  // holds
    assert(dev.mem(b.id(), 1) == before.mem(b.id(), 1));  // holds: before the copy's cells
    assert(dev.mem(b.id(), 6) == before.mem(b.id(), 6));  // holds: after them
    let h = q.wait();
    let q = dev.copy_out(&b, 3, h);
    let h = q.wait();
    assert(h@.len() == 4 && h@[0] == 11);  // holds
    assert(false); //~ ERROR[msg:assertion failed]
}

pub fn fresh_contents(dev: &Device) {
    let h = dev.alloc_host(1);
    assert(h@[0] == 0); //~ ERROR[msg:assertion failed]
}

pub fn cells_of_the_copy(dev: &mut Device) {
    let b = dev.alloc(8);
    let ghost before = *dev;
    let h = dev.alloc_host(4);
    let q = dev.copy_in(h, &b, 2);
    assert(dev.mem(b.id(), 2) == before.mem(b.id(), 2)); //~ ERROR[msg:assertion failed]
}

pub fn one_ticket_says_nothing_of_another(a: Queued, b: Queued) {
    let one = a.wait();
    let other = b.wait();
    assert(one@ == other@); //~ ERROR[msg:assertion failed]
}

} // verus!
