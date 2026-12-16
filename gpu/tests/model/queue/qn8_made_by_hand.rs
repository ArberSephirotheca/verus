// QN8  a host that makes a host buffer and a ticket by hand, and would own a buffer that the queue
//      holds.
//      -> rejected: the types have no public parts.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub fn by_hand() {
    let h = HostBuf { _private: () }; //~ ERROR[msg:constructor for an opaque datatype]
    let q = Queued { _private: () }; //~ ERROR?[msg:constructor for an opaque datatype]
}

} // verus!
