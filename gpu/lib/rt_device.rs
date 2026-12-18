// TRUSTED. The device half of the runtime: what each operation of the model is on a
// GPU. `gpu.rs` states the contract of an operation and calls the function of the same name here.
// Compiled for nvptx64 only. `rt_host.rs` is the other half.
//
// An operation that a warp, a block or a cluster performs TOGETHER goes through an intrinsic of
// the compiler and never through `asm!`: rustc does not tell LLVM that an `asm!` must not be
// duplicated or moved into a branch, and a shuffle written so was split into one for each arm of
// a branch. `ptx.py` checks the result for all of them, because LLVM does not mark the
// multiply-accumulate either.
use core::arch::{asm, nvptx};

extern "C" {
    #[link_name = "llvm.nvvm.bar.warp.sync"]
    fn bar_warp_sync(mask: u32);
    #[link_name = "llvm.nvvm.shfl.sync.idx.i32"]
    fn shfl_idx(mask: u32, v: u32, lane: u32, limit: u32) -> u32;
    #[link_name = "llvm.nvvm.shfl.sync.bfly.i32"]
    fn shfl_bfly(mask: u32, v: u32, xor: u32, limit: u32) -> u32;
    #[link_name = "llvm.nvvm.mma.m16n8k16.row.col.bf16"]
    fn mma(a0: u32, a1: u32, a2: u32, a3: u32, b0: u32, b1: u32, c0: f32, c1: f32, c2: f32, c3: f32) -> D;
    // Not defined anywhere: a kernel that reaches one is refused by `ptx.py`, by this name.
    fn no_device_code_for_clusters() -> !;
    fn no_device_code_for_host_calls() -> !;
}

#[repr(C)]
struct D(f32, f32, f32, f32);

const WARP: u32 = 0xffff_ffff;

// ---- launch queries
pub fn thread_idx() -> u32 {
    unsafe { nvptx::_thread_idx_x() }
}
pub fn block_dim() -> u32 {
    unsafe { nvptx::_block_dim_x() }
}
pub fn block_idx() -> u32 {
    unsafe { nvptx::_block_idx_x() }
}
pub fn grid_dim() -> u32 {
    unsafe { nvptx::_grid_dim_x() }
}
pub fn cluster() -> ! {
    unsafe { no_device_code_for_clusters() }
}

// ---- barriers and warp operations
#[inline(always)]
pub fn sync_threads() {
    unsafe { nvptx::_syncthreads() }
}
#[inline(always)]
pub fn sync_warp() {
    unsafe { bar_warp_sync(WARP) }
}
#[inline(always)]
pub fn shfl(v: u32, src: u32) -> u32 {
    unsafe { shfl_idx(WARP, v, src, 31) }
}
#[inline(always)]
pub fn shfl_xor(v: u32, mask: u32) -> u32 {
    unsafe { shfl_bfly(WARP, v, mask, 31) }
}
/// The wrapping sum over a complete warp: after the step with mask `m` a lane has the sum over
/// the lanes that differ from it in the bits below `2 * m`.
#[inline(always)]
pub fn reduce_sum(v: u32) -> u32 {
    let v = v.wrapping_add(shfl_xor(v, 1));
    let v = v.wrapping_add(shfl_xor(v, 2));
    let v = v.wrapping_add(shfl_xor(v, 4));
    let v = v.wrapping_add(shfl_xor(v, 8));
    v.wrapping_add(shfl_xor(v, 16))
}
/// `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
///
/// LLVM does not mark the intrinsic as convergent, and copies it into the arms of a branch on the
/// lane (`tests/product_between_branches.rs`). It does not copy code that has a warp barrier in it.
#[inline(always)]
pub fn mma_bf16(c: [f32; 4], a: [u32; 4], b: [u32; 2]) -> [f32; 4] {
    sync_warp();
    let d = unsafe { mma(a[0], a[1], a[2], a[3], b[0], b[1], c[0], c[1], c[2], c[3]) };
    [d.0, d.1, d.2, d.3]
}

// ---- floats
// Each operation is the instruction that the model names, and stays one: `asm!` keeps LLVM from
// evaluating it. LLVM's `inf - inf` is 7fc00000 and the device's 7fffffff, and the model says that
// one operation on the same operands has one result, bit by bit (`tests/not_a_number.rs`).
macro_rules! float_operations { ($($name:ident($($a:ident),*) = $text:literal;)*) => { $(
    #[inline(always)]
    pub fn $name($($a: f32),*) -> f32 {
        let r: f32;
        unsafe { asm!($text, $($a = in(reg32) $a,)* r = out(reg32) r, options(pure, nomem, nostack)) }
        r
    }
)* } }
float_operations! {
    f_add(a, b) = "add.rn.f32 {r}, {a}, {b};";
    f_sub(a, b) = "sub.rn.f32 {r}, {a}, {b};";
    f_mul(a, b) = "mul.rn.f32 {r}, {a}, {b};";
    f_div(a, b) = "div.rn.f32 {r}, {a}, {b};";
    f_max(a, b) = "max.f32 {r}, {a}, {b};";
    f_exp2(a) = "ex2.approx.f32 {r}, {a};";
    f_log2(a) = "lg2.approx.f32 {r}, {a};";
    f_sqrt(a) = "sqrt.rn.f32 {r}, {a};";
}
#[inline(always)]
pub fn f_to_bf16(x: f32) -> u32 {
    let h: u16;
    unsafe { asm!("cvt.rn.bf16.f32 {}, {};", out(reg16) h, in(reg32) x, options(pure, nomem, nostack)) }
    h as u32
}
#[inline(always)]
pub fn bf16_to_f(h: u32) -> f32 {
    let x: f32;
    unsafe { asm!("cvt.f32.bf16 {}, {};", out(reg32) x, in(reg16) h as u16, options(pure, nomem, nostack)) }
    x
}

// ---- memory
// Plain loads and stores: an accepted kernel has no data race (Condition 1), and a barrier is an
// access to all of memory for the compiler.
#[inline(always)]
pub fn read(p: *mut u32, i: u32) -> u32 {
    unsafe { p.add(i as usize).read() }
}
#[inline(always)]
pub fn write(p: *mut u32, i: u32, v: u32) {
    unsafe { p.add(i as usize).write(v) }
}

// ---- asynchronous copies
// Each thread issues its own, so a copy that the compiler duplicates into two arms of a branch is
// still issued once. `asm!` without options reads and writes all of memory for the compiler, which
// keeps the copies, the commits, the waits and the accesses in their order.
/// `cp.async.ca.shared.global [s + i], [g + j], 4, take ? 4 : 0`
#[inline(always)]
pub fn cp_async(s: *mut u32, i: u32, g: *const u32, j: u32, take: bool) {
    unsafe {
        let (s, g) = (s.add(i as usize), g.add(j as usize));
        if take {
            asm!("cvta.to.shared.u64 {t}, {s};", "cp.async.ca.shared.global [{t}], [{g}], 4;",
                t = out(reg64) _, s = in(reg64) s, g = in(reg64) g);
        } else {
            asm!("cvta.to.shared.u64 {t}, {s};", "cp.async.ca.shared.global [{t}], [{g}], 4, 0;",
                t = out(reg64) _, s = in(reg64) s, g = in(reg64) g);
        }
    }
}
/// `cp.async.cg.shared.global [s + i], [g + j], 16, take ? 16 : 0`
#[inline(always)]
pub fn cp_async16(s: *mut u32, i: u32, g: *const u32, j: u32, take: bool) {
    unsafe {
        let (s, g) = (s.add(i as usize), g.add(j as usize));
        if take {
            asm!("cvta.to.shared.u64 {t}, {s};", "cp.async.cg.shared.global [{t}], [{g}], 16;",
                t = out(reg64) _, s = in(reg64) s, g = in(reg64) g);
        } else {
            asm!("cvta.to.shared.u64 {t}, {s};", "cp.async.cg.shared.global [{t}], [{g}], 16, 0;",
                t = out(reg64) _, s = in(reg64) s, g = in(reg64) g);
        }
    }
}
#[inline(always)]
pub fn cp_async_commit() {
    unsafe { asm!("cp.async.commit_group;") }
}
/// PTX wants the number of groups as a constant. For a larger one all groups are waited for,
/// which is more than was asked and never less.
#[inline(always)]
pub fn cp_async_wait(n: u32) {
    unsafe {
        match n {
            1 => asm!("cp.async.wait_group 1;"),
            2 => asm!("cp.async.wait_group 2;"),
            3 => asm!("cp.async.wait_group 3;"),
            _ => asm!("cp.async.wait_group 0;"),
        }
    }
}

// ---- the entry of a kernel: `tools/device.py` writes one for each `kernel fn`
impl super::Buf {
    #[inline(always)]
    pub unsafe fn global_at(ptr: *mut u32) -> Self {
        super::Buf { ptr, len: 0, shared: false }
    }
    /// A `__shared__` array: `bytes` from the start of the memory that the launch asked for.
    #[inline(always)]
    pub unsafe fn shared_at(bytes: u32) -> Self {
        let base = core::intrinsics::gpu::gpu_launch_sized_workgroup_mem::<u32>();
        super::Buf { ptr: base.byte_add(bytes as usize), len: 0, shared: true }
    }
}
impl<K> super::Thread<K> {
    #[inline(always)]
    pub unsafe fn start() -> Self {
        super::Thread { _kernel: core::marker::PhantomData }
    }
}

// ---- the host half has no code here
pub struct State;
pub struct Host;
pub struct Ticket;
macro_rules! host_only { ($($name:ident($($a:ident: $t:ty),*) $(-> $r:ty)?;)*) => { $(
    pub fn $name($(_: $t),*) $(-> $r)? { unsafe { no_device_code_for_host_calls() } }
)* } }
host_only! {
    device_new() -> State;
    alloc(d: &mut State, len: u32) -> super::Buf;
    alloc_shared(d: &mut State, len: u32) -> super::Buf;
    upload(d: &mut State, b: &super::Buf, i: u32, v: u32);
    download(d: &State, b: &super::Buf, i: u32) -> u32;
    alloc_host(d: &State, len: u32) -> Host;
    host_len(h: &Host) -> u32;
    host_get(h: &Host, i: u32) -> u32;
    host_set(h: &mut Host, i: u32, v: u32);
    copy_in(d: &mut State, h: Host, b: &super::Buf, at: u32) -> Ticket;
    copy_out(d: &State, b: &super::Buf, at: u32, h: Host) -> Ticket;
    queued_wait(q: Ticket) -> Host;
}
pub fn launch<K>(_: &mut State, _: &K, _: u32, _: u32) {
    unsafe { no_device_code_for_host_calls() }
}
