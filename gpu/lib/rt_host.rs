// TRUSTED. The host half of the runtime: a `Device` is one stream of the CUDA driver,
// and the launches and copies of the model are queued on it in the order of the calls.
// `rt_device.rs` is the other half.
//
// Every call of the driver is checked. An error ends the program (`panic!`): what the contracts
// of `wait` and `download` promise rests on everything queued before them.
use std::any::type_name;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::mem::ManuallyDrop;
use std::ptr::null_mut;
use std::sync::OnceLock;

type Handle = *mut c_void;

#[link(name = "cuda")]
extern "C" {
    fn cuInit(flags: c_uint) -> c_int;
    fn cuGetErrorString(e: c_int, s: *mut *const c_char) -> c_int;
    fn cuDeviceGet(d: *mut c_int, ordinal: c_int) -> c_int;
    fn cuDevicePrimaryCtxRetain(c: *mut Handle, d: c_int) -> c_int;
    fn cuCtxSetCurrent(c: Handle) -> c_int;
    fn cuStreamCreate(s: *mut Handle, flags: c_uint) -> c_int;
    fn cuStreamSynchronize(s: Handle) -> c_int;
    fn cuModuleLoadData(m: *mut Handle, image: *const c_void) -> c_int;
    fn cuModuleGetFunction(f: *mut Handle, m: Handle, name: *const c_char) -> c_int;
    fn cuMemAlloc_v2(p: *mut u64, bytes: usize) -> c_int;
    fn cuMemsetD32Async(p: u64, v: c_uint, n: usize, s: Handle) -> c_int;
    fn cuMemcpyHtoDAsync_v2(to: u64, from: *const c_void, bytes: usize, s: Handle) -> c_int;
    fn cuMemcpyDtoHAsync_v2(to: *mut c_void, from: u64, bytes: usize, s: Handle) -> c_int;
    fn cuMemHostAlloc(p: *mut *mut c_void, bytes: usize, flags: c_uint) -> c_int;
    fn cuMemFreeHost(p: *mut c_void) -> c_int;
    fn cuEventCreate(e: *mut Handle, flags: c_uint) -> c_int;
    fn cuEventRecord(e: Handle, s: Handle) -> c_int;
    fn cuEventSynchronize(e: Handle) -> c_int;
    fn cuEventDestroy_v2(e: Handle) -> c_int;
    fn cuLaunchKernel(f: Handle, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint,
        shared: c_uint, s: Handle, params: *mut Handle, extra: *mut Handle) -> c_int;
}

fn trace() -> bool {
    std::env::var_os("GPU_TRACE").is_some()
}

fn check(what: &str, e: c_int) {
    if e != 0 {
        let mut s = std::ptr::null();
        let text = unsafe {
            cuGetErrorString(e, &mut s);
            if s.is_null() { "unknown error".into() } else { CStr::from_ptr(s).to_string_lossy().into_owned() }
        };
        panic!("device: {what}: {text}");
    }
}

// ---- the device code of the program: `tools/device.py` installs it before the host runs
pub struct Entry {
    pub kernel: fn() -> &'static str, // the type of the kernel object
    pub symbol: &'static str,         // its entry in the PTX
    pub pack: unsafe fn(*const (), &mut Args),
}
static PROGRAM: OnceLock<(&'static [u8], &'static [Entry])> = OnceLock::new();

/// `image` is PTX that ends with a zero byte, or the machine code made from it.
pub fn install(image: &'static [u8], kernels: &'static [Entry]) {
    let _ = PROGRAM.set((image, kernels));
}

/// The arguments of one launch, copied out of the kernel object at the call.
pub struct Args {
    words: Vec<u64>,
    globals: Vec<(u64, usize)>,
    shared: Vec<(usize, u32)>, // the shared arrays seen so far and where each begins
    bytes: u32,
}
impl Args {
    pub fn global(&mut self, b: &super::Buf) {
        assert!(!b.shared, "launch: a shared array where the kernel has a global buffer");
        self.words.push(b.ptr as u64);
        self.globals.push((b.ptr as u64, b.len));
    }
    pub fn shared(&mut self, b: &super::Buf) {
        assert!(b.shared, "launch: a global buffer where the kernel has a shared array");
        let tag = b.ptr as usize;
        let at = match self.shared.iter().find(|(t, _)| *t == tag) {
            Some((_, at)) => *at,
            None => {
                // every array begins at a multiple of 16 bytes, as copies of 16 bytes need
                let at = self.bytes.next_multiple_of(16);
                self.bytes = at + 4 * b.len as u32;
                self.shared.push((tag, at));
                at
            }
        };
        self.words.push(at as u64);
    }
    pub fn word(&mut self, v: u32) {
        self.words.push(v as u64);
    }
    pub fn float(&mut self, v: f32) {
        self.words.push(v.to_bits() as u64);
    }
}

pub struct State {
    context: Handle,
    stream: Handle,
    module: Handle,
    arrays: usize,
}
// In the model a `Device`, a `HostBuf` and a `Queued` may go to another host thread and be shared
// with one, like any struct of plain data. It is true of these: the driver may be called from
// several threads, each call sets the context of its thread, and what is changed needs `&mut`.
unsafe impl Send for State {}
unsafe impl Sync for State {}
unsafe impl Send for Host {}
unsafe impl Sync for Host {}
unsafe impl Send for Ticket {}
unsafe impl Sync for Ticket {}
impl State {
    fn enter(&self) {
        check("set the context", unsafe { cuCtxSetCurrent(self.context) });
    }
    /// Waits until everything queued has run, and looks for an error of any of it.
    fn finish(&self) {
        check("run what was queued", unsafe { cuStreamSynchronize(self.stream) });
    }
}

pub fn device_new() -> State {
    let mut s = State { context: null_mut(), stream: null_mut(), module: null_mut(), arrays: 0 };
    unsafe {
        let mut d = 0;
        check("start the driver", cuInit(0));
        check("find a device", cuDeviceGet(&mut d, 0));
        check("make a context", cuDevicePrimaryCtxRetain(&mut s.context, d));
        s.enter();
        check("make a stream", cuStreamCreate(&mut s.stream, 0));
    }
    s
}

pub fn alloc(d: &mut State, len: u32) -> super::Buf {
    d.enter();
    let mut p = 0;
    check("allocate", unsafe { cuMemAlloc_v2(&mut p, (4 * len as usize).max(4)) });
    if trace() {
        // contents that are arbitrary and the same in every run: floats from 1 to 2
        d.arrays += 1;
        let cells: Vec<u32> = (0..len).map(|i| {
            let x = (i ^ (d.arrays as u32) << 16).wrapping_mul(0x9e37_79b1);
            0x3f80_0000 | ((x ^ x >> 15).wrapping_mul(0x85eb_ca77) >> 9)
        }).collect();
        if len > 0 {
            check("fill", unsafe {
                cuMemcpyHtoDAsync_v2(p, cells.as_ptr() as *const c_void, 4 * cells.len(), d.stream)
            });
            d.finish();
        }
    }
    super::Buf { ptr: p as *mut u32, len: len as usize, shared: false }
}

/// Memory for it is taken at a launch, one instance for each block. The pointer is only a name.
pub fn alloc_shared(d: &mut State, len: u32) -> super::Buf {
    d.arrays += 1;
    super::Buf { ptr: d.arrays as *mut u32, len: len as usize, shared: true }
}

/// The value is an argument of the call, so it is taken here and not when the queue gets to it.
pub fn upload(d: &mut State, b: &super::Buf, i: u32, v: u32) {
    d.enter();
    check("upload", unsafe { cuMemsetD32Async(b.ptr as u64 + 4 * i as u64, v, 1, d.stream) });
}

pub fn download(d: &State, b: &super::Buf, i: u32) -> u32 {
    d.enter();
    let mut v = 0u32;
    check("download", unsafe {
        cuMemcpyDtoHAsync_v2(&mut v as *mut u32 as *mut c_void, b.ptr as u64 + 4 * i as u64, 4, d.stream)
    });
    d.finish();
    if trace() {
        println!("download [{i}] = {v}");
    }
    v
}

// ---- queued copies (RFC 0017)
pub struct Host {
    ptr: *mut u32,
    len: u32,
    context: Handle,
}
impl Drop for Host {
    fn drop(&mut self) {
        unsafe {
            cuCtxSetCurrent(self.context);
            cuMemFreeHost(self.ptr as *mut c_void);
        }
    }
}
/// A buffer in the queue. If the ticket is dropped or forgotten the buffer is never freed, so the
/// copy still finds its memory.
pub struct Ticket {
    host: ManuallyDrop<Host>,
    event: Handle,
}

pub fn alloc_host(d: &State, len: u32) -> Host {
    d.enter();
    let mut p = null_mut();
    check("allocate host memory", unsafe { cuMemHostAlloc(&mut p, (4 * len as usize).max(4), 0) });
    unsafe { std::ptr::write_bytes(p as *mut u32, 0, len as usize) };
    Host { ptr: p as *mut u32, len, context: d.context }
}
pub fn host_len(h: &Host) -> u32 {
    h.len
}
pub fn host_get(h: &Host, i: u32) -> u32 {
    let v = unsafe { h.ptr.add(i as usize).read() };
    if trace() {
        println!("get [{i}] = {v}");
    }
    v
}
pub fn host_set(h: &mut Host, i: u32, v: u32) {
    unsafe { h.ptr.add(i as usize).write(v) }
}
fn ticket(d: &State, h: Host) -> Ticket {
    let mut event = null_mut();
    check("make an event", unsafe { cuEventCreate(&mut event, 0) });
    check("record an event", unsafe { cuEventRecord(event, d.stream) });
    Ticket { host: ManuallyDrop::new(h), event }
}
pub fn copy_in(d: &mut State, h: Host, b: &super::Buf, at: u32) -> Ticket {
    d.enter();
    if h.len > 0 {
        check("copy to the device", unsafe {
            cuMemcpyHtoDAsync_v2(b.ptr as u64 + 4 * at as u64, h.ptr as *const c_void, 4 * h.len as usize, d.stream)
        });
    }
    ticket(d, h)
}
pub fn copy_out(d: &State, b: &super::Buf, at: u32, h: Host) -> Ticket {
    d.enter();
    if h.len > 0 {
        check("copy from the device", unsafe {
            cuMemcpyDtoHAsync_v2(h.ptr as *mut c_void, b.ptr as u64 + 4 * at as u64, 4 * h.len as usize, d.stream)
        });
    }
    ticket(d, h)
}
pub fn queued_wait(q: Ticket) -> Host {
    let h = ManuallyDrop::into_inner(q.host);
    unsafe {
        check("set the context", cuCtxSetCurrent(h.context));
        check("wait for a copy", cuEventSynchronize(q.event));
        check("free an event", cuEventDestroy_v2(q.event));
    }
    h
}

pub fn launch<K>(d: &mut State, k: &K, gdim: u32, bdim: u32) {
    let name = type_name::<K>();
    let (image, kernels) = PROGRAM.get().expect("launch: this program was built without device code");
    let entry = kernels.iter().find(|e| (e.kernel)() == name)
        .unwrap_or_else(|| panic!("launch: no device code for the kernel object `{name}`"));
    d.enter();
    if d.module.is_null() {
        let mut m = null_mut();
        check("load the kernels", unsafe { cuModuleLoadData(&mut m, image.as_ptr() as *const c_void) });
        d.module = m;
    }
    let symbol = CString::new(entry.symbol).unwrap();
    let mut f = null_mut();
    check("find a kernel", unsafe { cuModuleGetFunction(&mut f, d.module, symbol.as_ptr()) });
    let mut args = Args { words: Vec::new(), globals: Vec::new(), shared: Vec::new(), bytes: 0 };
    unsafe { (entry.pack)(k as *const K as *const (), &mut args) };
    // the driver copies the arguments before it returns
    let mut params: Vec<Handle> = args.words.iter_mut().map(|w| w as *mut u64 as Handle).collect();
    check("launch", unsafe {
        cuLaunchKernel(f, gdim, 1, 1, bdim, 1, 1, args.bytes, d.stream, params.as_mut_ptr(), null_mut())
    });
    if trace() {
        for (n, (at, len)) in args.globals.iter().enumerate() {
            let mut cells = vec![0u32; *len];
            check("trace", unsafe {
                cuMemcpyDtoHAsync_v2(cells.as_mut_ptr() as *mut c_void, *at, 4 * len, d.stream)
            });
            d.finish();
            let hash = cells.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, c| (h ^ *c as u64).wrapping_mul(0x100_0000_01b3));
            println!("after {} {gdim} {bdim}: buffer {n} of {len} cells {hash:016x}", entry.symbol);
        }
    }
}

// ---- the device half has no code here: no host function can call it (`opens_invariants`), and
// Verus creates no `Thread` outside a launch
macro_rules! device_only { ($($name:ident($($a:ident: $t:ty),*) $(-> $r:ty)?;)*) => { $(
    pub fn $name($(_: $t),*) $(-> $r)? { panic!("host: `{}` is an operation of the device", stringify!($name)) }
)* } }
device_only! {
    thread_idx() -> u32; block_dim() -> u32; block_idx() -> u32; grid_dim() -> u32; cluster() -> !;
    sync_threads(); sync_warp(); shfl(v: u32, src: u32) -> u32; shfl_xor(v: u32, mask: u32) -> u32;
    reduce_sum(v: u32) -> u32; mma_bf16(c: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4];
    // a float operation of the device is not the processor's: another NaN, another approximation
    f_add(a: f32, b: f32) -> f32; f_sub(a: f32, b: f32) -> f32; f_mul(a: f32, b: f32) -> f32;
    f_div(a: f32, b: f32) -> f32; f_max(a: f32, b: f32) -> f32; f_exp2(a: f32) -> f32; f_log2(a: f32) -> f32;
    f_sqrt(a: f32) -> f32;
    f_to_bf16(x: f32) -> u32; bf16_to_f(h: u32) -> f32;
    read(p: *mut u32, i: u32) -> u32; write(p: *mut u32, i: u32, v: u32);
    cp_async(s: *mut u32, i: u32, g: *const u32, j: u32, take: bool);
    cp_async16(s: *mut u32, i: u32, g: *const u32, j: u32, take: bool);
    cp_async_commit(); cp_async_wait(n: u32);
}
