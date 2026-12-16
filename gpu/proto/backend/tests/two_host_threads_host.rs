// Two threads of the host that read the device at the same time: in the model a `Device` may be
// shared between them, so the runtime has to allow it. This host needs `std`.
use crate::gpu::*;
use crate::kernel::*;
use std::sync::Arc;
use vstd::prelude::*;
use vstd::thread::spawn;

verus! {

pub fn host() {
    let mut dev = Device::new();
    let o = dev.alloc(32);
    fill::launch(&mut dev, 1, 32, &o);
    assert(fill::o_cell(0, 3));
    assert(fill::o_cell(0, 4));
    let dev = Arc::new(dev);
    let o = Arc::new(o);
    let (dev2, o2) = (dev.clone(), o.clone());
    let other = spawn(move || -> (v: u32)
        requires
            dev2.allocated().contains(o2.id()),
            !o2.shared(),
            o2.len() == 32,
        ensures
            v == dev2.mem(o2.id(), 4),
        { dev2.download(&o2, 4) });
    let mine = dev.download(&o, 3);
    assert(mine == 10);
    if let Ok(v) = other.join() {
        assert(v == 11);
        let both = dev.alloc_host(v);
        assert(both@.len() == 11);
    }
}

} // verus!
