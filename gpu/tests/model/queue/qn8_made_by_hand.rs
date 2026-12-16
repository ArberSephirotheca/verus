// QN8  a host that makes a host buffer and a ticket by hand, out of the inside of others, and
//      would own a buffer that the queue holds.
//      -> rejected: the types have no public parts.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub fn by_hand(h: HostBuf, q: Queued) -> (HostBuf, Queued) {
    (
        HostBuf { rt: h.rt },  //~ ERROR[msg:field `rt` of struct `gpu::HostBuf` is private]
        Queued { rt: q.rt },  //~ ERROR[msg:field `rt` of struct `gpu::Queued` is private]
    )
}

} // verus!
