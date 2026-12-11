// O1  launches with an illegal block size, grid size or cluster size, one for every clause of
//     the five launch rules that asks for a legal one
//     -> rejected [launch]
//
//   idle<<<1, 0>>>();  idle<<<1, 1025>>>();  idle<<<0, 32>>>();  ...
//
// The kernel does nothing, so that nothing else can be wrong with a launch of it.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Idle {}

impl Protocol for Idle {
    open spec fn pre(&self, l: Launch) -> bool {
        true
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        Some(0)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl GridProtocol for Idle {
    proof fn grid_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl ClusterProtocol for Idle {
    open spec fn rd_remote(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, rank: nat, buf: nat, i: int) -> bool {
        false
    }

    proof fn cluster_free(&self, l1: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, l2: Launch, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }

    proof fn remote_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl Kernel for Idle {
    fn body(&self, th: &mut Thread<Self>) {
    }
}

// the legal launches: nothing else is wrong
pub fn legal() {
    let mut dev = Device::new();
    let k = Idle {  };
    launch(&mut dev, &k, 1024);
    launch_grid(&mut dev, &k, 3, 32);
    launch_cluster(&mut dev, &k, 4, 2, 32);
    let r1 = launch_v(&mut dev, &k, 1);
    let r2 = launch_grid_v(&mut dev, &k, 1, 32);
}

pub fn block_of_no_thread() {
    let mut dev = Device::new();
    let k = Idle {  };
    launch(&mut dev, &k, 0); //~ ERROR[launch]
}

pub fn block_too_large_with_values() {
    let mut dev = Device::new();
    let k = Idle {  };
    let r = launch_v(&mut dev, &k, 1025); //~ ERROR[launch]
}

pub fn grid_of_no_block() {
    let mut dev = Device::new();
    let k = Idle {  };
    launch_grid(&mut dev, &k, 0, 32); //~ ERROR[launch]
}

pub fn grid_block_too_large() {
    let mut dev = Device::new();
    let k = Idle {  };
    launch_grid(&mut dev, &k, 2, 1025); //~ ERROR[launch]
}

pub fn grid_of_no_block_with_values() {
    let mut dev = Device::new();
    let k = Idle {  };
    let r = launch_grid_v(&mut dev, &k, 0, 32); //~ ERROR[launch]
}

pub fn grid_block_of_no_thread_with_values() {
    let mut dev = Device::new();
    let k = Idle {  };
    let r = launch_grid_v(&mut dev, &k, 2, 0); //~ ERROR[launch]
}

pub fn clusters_of_no_block() {
    let mut dev = Device::new();
    let k = Idle {  };
    launch_cluster(&mut dev, &k, 0, 2, 32); //~ ERROR[launch]
}

pub fn grid_not_a_multiple_of_the_cluster() {
    let mut dev = Device::new();
    let k = Idle {  };
    launch_cluster(&mut dev, &k, 3, 2, 32); //~ ERROR[launch]
}

pub fn cluster_block_too_large() {
    let mut dev = Device::new();
    let k = Idle {  };
    launch_cluster(&mut dev, &k, 4, 2, 1025); //~ ERROR[launch]
}

} // verus!
