// QN9  a host that clones a host buffer and a ticket, and would own a buffer twice.
//      -> rejected: neither has a `clone`.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub fn cloned(h: HostBuf, q: Queued) {
    let other = h.clone(); //~ ERROR[msg:no method named `clone` found for struct]
    let again = q.clone(); //~ ERROR[msg:no method named `clone` found for struct]
}

} // verus!
