// QN8 of gpu/tests/model with the names of this copy: a host that makes a host buffer out of the
// inside of another one, and would own one buffer twice. -> rejected: the types have no public
// parts.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub fn by_hand(h: HostBuf) -> HostBuf {
    HostBuf { rt: h.rt }
}

pub fn host() {
}

} // verus!
