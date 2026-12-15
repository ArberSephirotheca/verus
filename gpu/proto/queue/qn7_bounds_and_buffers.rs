// QN7  copies that do not fit: past the end of the buffer, in both directions; a shared array; a
//      buffer of another device; an index beyond the end of a host buffer.
//      -> rejected: each at its call.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub fn past_the_end(dev: &mut Device) {
    let b = dev.alloc(32);
    let h = dev.alloc_host(4);
    let q = dev.copy_in(h, &b, 29); //~ ERROR[copy-bounds]
    let q = dev.copy_out(&b, 29, q.wait()); //~ ERROR[copy-bounds]
}

pub fn shared_array(dev: &mut Device) {
    let b = dev.alloc_shared(32);
    let h = dev.alloc_host(4);
    let q = dev.copy_in(h, &b, 0); //~ ERROR[copy-buffer]
    let q = dev.copy_out(&b, 0, q.wait()); //~ ERROR[copy-buffer]
}

pub fn another_device(one: &mut Device, other: &mut Device) {
    let b = one.alloc(32);
    let h = other.alloc_host(4);
    let q = other.copy_in(h, &b, 0); //~ ERROR[copy-buffer]
    let q = other.copy_out(&b, 0, q.wait()); //~ ERROR[copy-buffer]
}

pub fn index(dev: &mut Device) {
    let mut h = dev.alloc_host(4);
    h.set(4, 1); //~ ERROR[host-buffer]
    let v = h.get(4); //~ ERROR[host-buffer]
}

} // verus!
