use vstd::prelude::*;
use cratea::*;

verus! {

#[verifier::block(convergent)]
pub fn k() {
    helper(tid());
    // only lanes 16..31 get here
    sync_warp();
}

} // verus!
