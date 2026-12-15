// QN10 a kernel object, written by hand, that refers to a host buffer and reads it on the device.
//      -> rejected: kernel code cannot call an operation of the host.
use crate::gpu::*;
use vstd::prelude::*;

verus! {

pub struct Say<'a> {
    pub out: Buf,
    pub r: &'a HostBuf,
}

impl<'a> Protocol for Say<'a> {
    open spec fn pre(&self, l: Launch) -> bool {
        l.gdim == 1 && l.bdim <= self.out.len() && !self.out.shared() && self.r@.len() > 0
    }

    open spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        cp == 0 && bp == 0 && wp == 0 && buf == self.out.id() && i == tid
    }

    open spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool {
        false
    }

    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        bp == 0 && buf == self.out.id() ==> v == self.r@[0]
    }

    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        Some(0)
    }

    proof fn race_free(&self, l: Launch, t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat, buf: nat, i: int) {
    }
}

impl<'a> Kernel for Say<'a> {
    fn body(&self, th: &mut Thread<Self>) {
        let tid = th.thread_idx();
        let v = self.r.get(0); //~ ERROR[device-code]
        self.out.write(tid, v, th);
    }
}

pub fn host() {
    let mut dev = Device::new();
    let out = dev.alloc(4);
    let h = dev.alloc_host(1);
    let k = Say { out, r: &h };
    let run = launch_v(&mut dev, &k, 4);
}

} // verus!
