//! Definitions for host code and for specifications. This file is verified like a kernel
//! file: nothing in it is trusted, and Verus refuses an `assume` here as it does there.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

/// What a host function leaves alone. From `before` to `after` every buffer of the device is
/// still there, and a global buffer that is not in `bufs` holds what it held.
pub open spec fn only_changed(before: Device, after: Device, bufs: Set<nat>) -> bool {
    &&& forall|buf: nat| before.allocated().contains(buf) ==> #[trigger] after.allocated().contains(buf)
    &&& forall|buf: nat, i: int|
        before.allocated().contains(buf) && !is_shared(buf) && !bufs.contains(buf) ==> #[trigger] after.mem(buf, i)
            == before.mem(buf, i)
}

} // verus!
