// gpu.rs -- TRUSTED GPU model for "footprint contracts" (WarpDRF, CUDA configuration).
//
// Everything in this file is trusted. Kernel code lives in other files. A kernel file is NOT a
// crate root: check.py generates the root, which includes this file as the trusted module
// `crate::gpu` and the kernel file as the module `crate::kernel`, locked with
// `#[verus::untrusted]` and `#[forbid(unsafe_code)]`, and runs
// `verus --no-cheating --no-external-by-default` on it. Kernel files start with
// `use crate::gpu::*;`.
//
// This file needs Verus with the participation pass (source/vir/src/warp_participation.rs). The roles given to
// the functions below (`#[verifier::cluster(...)]`, `#[verifier::block(...)]`,
// `#[verifier::warp(...)]`) make that pass enforce what no library precondition can express:
//   - every branch/loop that encloses a synchronisation event has a guard obtained from
//     `uniform_cluster` / `uniform_block` / `uniform_warp`, and no thread leaves early
//     before an event
//     (the structural half of Condition 2);
//   - events are performed only by functions that declare it, never through a closure, a
//     function value or `dyn`;
//   - everything a kernel body can reach is checked by Verus, including for termination.
//
// Each `requires`/`ensures` clause that kernel code can fail carries a tag `// OBL[...]`;
// check.py reads the tag from Verus's own diagnostic to say WHICH obligation failed.
#![verus::trusted]
#![allow(unused_imports)]
#![allow(dead_code)]

use vstd::prelude::*;

verus! {

/// What the functions below do: on the device, and on the host.
#[cfg(target_arch = "nvptx64")]
#[path = "rt_device.rs"]
#[verifier::external]
pub(crate) mod rt;

#[cfg(not(target_arch = "nvptx64"))]
#[path = "rt_host.rs"]
#[verifier::external]
pub(crate) mod rt;

// =====================================================================================
// 1. Launch model
// =====================================================================================
// A launch runs a GRID of `gdim` blocks (gridDim = (gdim,1,1)), each of `bdim` threads
// (blockDim = (bdim,1,1)), in CLUSTERS of `cdim` consecutive blocks (`__cluster_dims__(cdim,
// 1, 1)`; a launch without cluster dimensions has cdim = 1: every block is a cluster of its
// own). Warp width 32, lanes x-contiguous: warp = tid / 32, lane = tid % 32.
// All statements below are about the REFERENCE execution of the launch: threads run in a
// fixed order, each up to its next barrier or warp primitive; a primitive fires when all
// its participants have arrived. There is a barrier for each of the three nested groups: the
// warp, the block and the cluster. Nothing synchronises two different clusters.
//
// A `Launch` value is the launch as seen from ONE block: every thread of block `bidx` has the
// same `Launch` value, two blocks of one launch agree on `gdim`, `bdim` and `cdim`.

/// The reference execution of one launch, as observed by one block. Opaque: kernel code can
/// only name the values below.
#[verifier::external_body]
pub ghost struct Run {
    _private: (),
}

impl Run {
    /// Value of location (buf, i) during the interval of warp `warp` (of the observing block)
    /// that has cluster phase `cp`, block phase `bp` and warp phase `wp`, PROVIDED no thread of
    /// the grid may write it concurrently with that interval (see `State::quiescent`). Has no
    /// lane parameter: it is warp-uniform.
    pub uninterp spec fn stable(self, buf: nat, i: int, cp: nat, bp: nat, warp: nat, wp: nat) -> u32;

    /// Value of location (buf, i) while the observing block is in cluster phase `cp` and block
    /// phase `bp`, PROVIDED no thread of the grid may write it during that interval, in
    /// whatever warp phase (see `State::block_quiescent`). Has no warp and no lane parameter:
    /// it is block-uniform.
    pub uninterp spec fn block_stable(self, buf: nat, i: int, cp: nat, bp: nat) -> u32;

    /// Values (RFC 0005). Value of location (buf, i) at the instant the observing block ENTERS
    /// block phase `bp` (of cluster phase `cp`): all its threads have executed `bp` block
    /// barriers and none has executed more; `bp == 0` is the start of the launch. Of a
    /// `__shared__` buffer: the block's own instance. Unlike `block_stable` it has no
    /// proviso: it is the memory at one instant, whoever stores to the cell afterwards. Phases
    /// are counted up to one past the last: the block "enters" that one when all its threads
    /// have finished. What is known about it: `Buf::read`, `Thread::left_phase`, `launch_v`.
    ///
    /// Values on a grid (RFC 0006). On a grid of several blocks this is the block's OWN VIEW of memory:
    /// what a cell held at the start of the launch, with the stores of this block's threads
    /// up to that instant, and without the stores of the other blocks. For every cell the
    /// block may access the two are the same, because no other block may store to such a
    /// cell (Condition 1 between blocks). For a cell that another block stores to, the view
    /// is not what memory holds, and nothing lets a thread or the host take it for that: a
    /// thread cannot load the cell, and the host is told about the device's memory only for
    /// cells that no other block may store to (`launch_grid_v`).
    pub uninterp spec fn at(self, buf: nat, i: int, cp: nat, bp: nat) -> u32;

    /// The run of the whole launch, of which the observing block's run is a part. All blocks
    /// of one launch have the same (`Launch::other_block`).
    pub uninterp spec fn grid(self) -> GridRun;

    /// Operand that lane `lane` of warp `warp` (of the observing block) supplies to the
    /// collective at position `pos` of the warp schedule.
    pub uninterp spec fn operand(self, warp: nat, pos: nat, lane: nat) -> u32;

    /// Tensor-core values (RFC 0008). Word `slot` of what lane `lane` of warp `warp` supplies to the
    /// tensor-core multiply-accumulate at position `pos` of the warp schedule: slots 0 to 3
    /// are its four registers of A (two 16-bit elements each, the lower one first), slots 4
    /// and 5 its two registers of B, slots 6 to 9 the bits of its four elements of C.
    pub uninterp spec fn mma_operand(self, warp: nat, pos: nat, lane: nat, slot: nat) -> u32;
}

/// The reference execution of one launch as a whole: what all its blocks observe alike.
/// Opaque, like `Run`.
#[verifier::external_body]
pub ghost struct GridRun {
    _private: (),
}

impl GridRun {
    /// Value of the GLOBAL location (buf, i) during the launch, PROVIDED no thread of the
    /// grid may write it at any time (see `State::grid_quiescent`). Has no block, phase or
    /// thread parameter: every thread of the launch that loads the cell gets this value.
    ///
    /// Values on a grid (RFC 0006). It is what the cell held at the start of the launch (`starts_from`).
    pub uninterp spec fn stable(self, buf: nat, i: int) -> u32;

    /// Values on a grid (RFC 0006). The run of block `bidx` of this launch. What is known about it:
    /// `launch_grid_v`.
    pub uninterp spec fn block(self, bidx: nat) -> Run;
}

pub ghost struct Launch {
    pub gdim: nat,  // gridDim.x
    pub bidx: nat,  // blockIdx.x
    pub bdim: nat,  // blockDim.x
    pub cdim: nat,  // blocks in a cluster (1 if the launch has no cluster dimensions)
    pub run: Run,
}

/// The launch as seen from one CLUSTER: every block of the cluster has the same `Cluster`
/// value. It has no block index, so whatever is phrased in terms of it is cluster-uniform.
pub ghost struct Cluster {
    pub gdim: nat,
    pub bdim: nat,
    pub cdim: nat,
    pub cidx: nat,  // index of the cluster in the grid
}

impl Launch {
    /// Clusters are complete: the grid size is a multiple of the cluster size.
    pub open spec fn wf(self) -> bool {
        &&& self.bidx < self.gdim && self.gdim <= 0xffff_ffff && 0 < self.bdim <= 1024
        &&& 0 < self.cdim <= self.gdim && self.gdim % self.cdim == 0
    }

    /// Index of the block's cluster in the grid.
    pub open spec fn cidx(self) -> nat {
        self.bidx / self.cdim
    }

    /// Rank of the block in its cluster (`%cluster_ctarank`, `cluster.block_rank()`).
    pub open spec fn rank(self) -> nat {
        self.bidx % self.cdim
    }

    pub open spec fn cluster(self) -> Cluster {
        Cluster { gdim: self.gdim, bdim: self.bdim, cdim: self.cdim, cidx: self.cidx() }
    }

    /// Number of threads in warp `warp` (the last warp of a block may be partial).
    pub open spec fn warp_size(self, warp: nat) -> nat {
        if 32 * warp + 32 <= self.bdim {
            32
        } else if 32 * warp < self.bdim {
            (self.bdim - 32 * warp) as nat
        } else {
            0
        }
    }

    /// `other` is a DIFFERENT block of the same grid launch: the same dimensions, and the
    /// two runs are parts of one run of the whole launch.
    pub open spec fn other_block(self, other: Launch) -> bool {
        &&& other.wf()
        &&& other.gdim == self.gdim
        &&& other.bdim == self.bdim
        &&& other.cdim == self.cdim
        &&& other.bidx != self.bidx
        &&& other.run.grid() == self.run.grid()
    }

    /// The two blocks (of one launch) are in the same cluster.
    pub open spec fn same_cluster(self, other: Launch) -> bool {
        self.cidx() == other.cidx()
    }
}

/// Is the buffer with identity `buf` a `__shared__` array? Every block has its own instance
/// of such a buffer. A thread writes only the instance of its own block; it can load from the
/// instance of another block of its cluster (distributed shared memory, `Buf::read_remote`).
/// All other buffers are global: one instance, addressable by every thread of the grid.
pub uninterp spec fn is_shared(buf: nat) -> bool;

// =====================================================================================
// 2. Synchronisation events
// =====================================================================================
/// Cluster-level events: cluster-uniform guards and cluster barriers.
pub enum ClusterEv {
    Guard(bool),
    Sync,
}

/// Block-level events: block-uniform guards and block barriers.
pub enum BlockEv {
    Guard(bool),
    Sync,
}

/// Warp-level events: warp-uniform guards, the warp barrier, the warp collectives, and the
/// tensor-core multiply-accumulate.
pub enum WarpEv {
    Guard(bool),
    Sync,
    Shfl,
    ShflXor,
    Reduce,
    Mma,
}

/// The checker's race rule, with a phase for each of the three nested groups: cluster phase
/// = number of cluster barriers executed, block phase = number of `__syncthreads`, warp phase
/// = number of `__syncwarp`. Two accesses of DISTINCT threads of ONE block are potentially
/// concurrent iff their cluster phases are equal, their block phases are equal, and (the
/// threads are in different warps or their warp phases are equal).
/// Accesses of threads of two different blocks of ONE cluster are potentially concurrent iff
/// their cluster phases are equal (see `ClusterProtocol`); those of two different clusters
/// always are (see `GridProtocol`).
pub open spec fn concurrent(t1: nat, cp1: nat, bp1: nat, wp1: nat, t2: nat, cp2: nat, bp2: nat, wp2: nat) -> bool {
    cp1 == cp2 && bp1 == bp2 && (t1 / 32 != t2 / 32 || wp1 == wp2)
}

// =====================================================================================
// 3. The kernel contract (user-supplied; nothing in it is trusted)
// =====================================================================================
pub trait Protocol: Sized {
    /// Launch contract: what the kernel assumes about the launch and its arguments. It must
    /// hold for every block of the launch.
    spec fn pre(&self, l: Launch) -> bool;

    /// Write footprint: may thread `tid` of block `l.bidx` write (buf, i) in cluster phase
    /// `cp`, block phase `bp`, warp phase `wp`? (Of a `__shared__` buffer: the instance of
    /// the thread's own block.)
    spec fn wr(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool;

    /// Read footprint.
    spec fn rd(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, buf: nat, i: int) -> bool;

    /// Cluster schedule: the sequence of cluster events EVERY thread of the cluster executes.
    /// Its parameter is the cluster, not the block, so whatever it says is cluster-uniform.
    open spec fn csched(&self, c: Cluster) -> Seq<ClusterEv> {
        Seq::empty()
    }

    /// A number of cluster barriers that every thread of the cluster is sure to execute.
    /// A load through distributed shared memory must come before the last of them
    /// (`Buf::read_remote`); kernels without such loads leave it at 0.
    open spec fn csyncs(&self, c: Cluster) -> nat {
        0
    }

    /// Block schedule: the sequence of block events EVERY thread of the block executes.
    /// It has no thread parameter, so whatever it says is block-uniform.
    open spec fn bsched(&self, l: Launch) -> Seq<BlockEv> {
        Seq::empty()
    }

    /// Warp schedule: the sequence of warp events EVERY lane of warp `warp` executes.
    /// It has no lane parameter, so whatever it says is warp-uniform.
    open spec fn wsched(&self, l: Launch, warp: nat) -> Seq<WarpEv> {
        Seq::empty()
    }

    /// Rely/guarantee invariant on collective operands: every lane proves it for the value
    /// it supplies at warp-schedule position `pos` and may assume it of the other lanes.
    open spec fn operand_inv(&self, l: Launch, warp: nat, pos: nat, lane: nat, v: u32) -> bool {
        true
    }

    /// Tensor-core values (RFC 0008). The same for the words a lane supplies to a tensor-core
    /// multiply-accumulate (`Run::mma_operand`): every lane proves it for each of its ten
    /// words and may assume it of the words of the other lanes. It is how a kernel says
    /// which element of which matrix a lane holds in which register.
    open spec fn mma_inv(&self, l: Launch, warp: nat, pos: nat, lane: nat, slot: nat, v: u32) -> bool {
        true
    }

    /// Values (RFC 0005). The kernel's promise about what it leaves in memory: `v` is a value
    /// that cell (buf, i) may hold when the block LEAVES block phase `bp`. It is about the
    /// cells that a thread of the block may write in that phase. Every thread proves it, when
    /// it leaves the phase, for the cells of ITS OWN write footprint (`Thread::sync_threads`,
    /// the end of `Kernel::body`); what the others left is then known to a thread that has
    /// left the phase (`Thread::left_phase`) and to the host after the launch (`launch_v`).
    /// The default promises nothing. (It is to memory what `operand_inv` is to collectives.)
    open spec fn next(&self, l: Launch, cp: nat, bp: nat, buf: nat, i: int, v: u32) -> bool {
        true
    }

    /// Values (RFC 0005). The block phase in which every thread of the block ends, i.e. the
    /// number of block barriers it executes, if the kernel declares it. Checked at the end
    /// of `Kernel::body`; needed by `launch_v`, which tells the host about every phase up to
    /// this one.
    open spec fn last_phase(&self, l: Launch) -> Option<nat> {
        None
    }

    /// Asynchronous copies (RFC 0009). Does the kernel issue asynchronous copies
    /// (`Buf::cp_async`)? A kernel that says so is held to what they need: it waits for every
    /// copy before it ends, it does not touch the cells of a copy that is in flight, and its
    /// footprints declare a copy in every block phase in which it is in flight. A kernel
    /// that does not say so cannot issue one, and nothing is asked of it.
    open spec fn async_copies(&self) -> bool {
        false
    }

    /// Condition 1 inside one block, the two-thread obligation: whenever the footprints let
    /// two distinct threads of the block touch the same location, one of them writing, the two
    /// accesses are NOT concurrent under the checker's rule.
    proof fn race_free(
        &self,
        l: Launch,
        t1: nat,
        cp1: nat,
        bp1: nat,
        wp1: nat,
        t2: nat,
        cp2: nat,
        bp2: nat,
        wp2: nat,
        buf: nat,
        i: int,
    )
        requires
            l.wf(),
            self.pre(l),
            t1 < l.bdim,
            t2 < l.bdim,
            t1 != t2,
            self.wr(l, cp1, bp1, wp1, t1, buf, i),
            self.wr(l, cp2, bp2, wp2, t2, buf, i) || self.rd(l, cp2, bp2, wp2, t2, buf, i),
        ensures
            !concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2),  // OBL[race-free: a write conflicts with a concurrent access of another thread]
    ;
}

/// Condition 1 between two blocks of a launch WITHOUT clusters. Required of every kernel that
/// is launched on a grid of more than one block with `launch_grid`. Every block is then a
/// cluster of its own and no barrier orders two blocks, so a write of one block conflicts
/// with ANY access of another block to the same location, whatever the phases: the
/// footprints may let two blocks meet only on `__shared__` buffers, of which each block has
/// its own instance.
pub trait GridProtocol: Protocol {
    proof fn grid_free(
        &self,
        l1: Launch,
        t1: nat,
        cp1: nat,
        bp1: nat,
        wp1: nat,
        l2: Launch,
        t2: nat,
        cp2: nat,
        bp2: nat,
        wp2: nat,
        buf: nat,
        i: int,
    )
        requires
            l1.wf(),
            l1.other_block(l2),
            self.pre(l1),
            self.pre(l2),
            t1 < l1.bdim,
            t2 < l2.bdim,
            self.wr(l1, cp1, bp1, wp1, t1, buf, i),
            self.wr(l2, cp2, bp2, wp2, t2, buf, i) || self.rd(l2, cp2, bp2, wp2, t2, buf, i),
        ensures
            is_shared(buf),  // OBL[grid-race-free: a write conflicts with an access of another block (no barrier orders two blocks)]
    ;
}

/// The contract of a kernel that is launched in clusters (`launch_cluster`) or that loads
/// through distributed shared memory (`Buf::read_remote`).
///
/// The cluster barrier orders the blocks of one cluster as `__syncthreads` orders the warps
/// of one block: two accesses of threads of two blocks of one cluster are potentially
/// concurrent iff their cluster phases are equal. Nothing orders two clusters.
pub trait ClusterProtocol: Protocol {
    /// Load footprint of distributed shared memory: may thread `tid` of block `l.bidx` load
    /// cell `i` of the instance of the `__shared__` buffer `buf` that belongs to the block of
    /// rank `rank` of its cluster, in phases (`cp`, `bp`, `wp`)?
    spec fn rd_remote(&self, l: Launch, cp: nat, bp: nat, wp: nat, tid: nat, rank: nat, buf: nat, i: int) -> bool;

    /// Condition 1 between two blocks of one launch. Whenever the footprints let a thread
    /// of block `l1` write a location that a thread of another block `l2` may touch
    ///  - a global cell, or
    ///  - a cell of block `l1`'s instance of a `__shared__` buffer, which `l2` loads through
    ///    distributed shared memory,
    /// the two blocks are in the same cluster and the two accesses are in different cluster
    /// phases: a cluster barrier lies between them.
    proof fn cluster_free(
        &self,
        l1: Launch,
        t1: nat,
        cp1: nat,
        bp1: nat,
        wp1: nat,
        l2: Launch,
        t2: nat,
        cp2: nat,
        bp2: nat,
        wp2: nat,
        buf: nat,
        i: int,
    )
        requires
            l1.wf(),
            l1.other_block(l2),
            self.pre(l1),
            self.pre(l2),
            t1 < l1.bdim,
            t2 < l2.bdim,
            self.wr(l1, cp1, bp1, wp1, t1, buf, i),
            ({
                ||| !is_shared(buf) && (self.wr(l2, cp2, bp2, wp2, t2, buf, i) || self.rd(l2, cp2, bp2, wp2, t2, buf, i))
                ||| is_shared(buf) && l1.same_cluster(l2) && self.rd_remote(l2, cp2, bp2, wp2, t2, l1.rank(), buf, i)
            }),
        ensures
            l1.same_cluster(l2) && cp1 != cp2,  // OBL[cluster-race-free: a write conflicts with an access of another block that no cluster barrier orders]
    ;

    /// Condition 1 inside one block, for a load of the block's OWN instance through
    /// distributed shared memory (rank = the block's own rank): it is an access to the same
    /// memory as the local accesses of the block, so the rule for two threads of one block
    /// applies.
    proof fn remote_free(
        &self,
        l: Launch,
        t1: nat,
        cp1: nat,
        bp1: nat,
        wp1: nat,
        t2: nat,
        cp2: nat,
        bp2: nat,
        wp2: nat,
        buf: nat,
        i: int,
    )
        requires
            l.wf(),
            self.pre(l),
            t1 < l.bdim,
            t2 < l.bdim,
            t1 != t2,
            is_shared(buf),
            self.wr(l, cp1, bp1, wp1, t1, buf, i),
            self.rd_remote(l, cp2, bp2, wp2, t2, l.rank(), buf, i),
        ensures
            !concurrent(t1, cp1, bp1, wp1, t2, cp2, bp2, wp2),  // OBL[race-free: a write conflicts with a concurrent access of another thread]
    ;
}

/// Global cells indexed `blockIdx.x * blockDim.x + threadIdx.x` (in either operand order) are
/// distinct for distinct blocks. A verified convenience lemma for `grid_free` proofs.
pub proof fn lemma_block_offset(b1: nat, t1: nat, b2: nat, t2: nat, d: nat)
    requires
        t1 < d,
        t2 < d,
        b1 != b2,
    ensures
        b1 * d + t1 != b2 * d + t2,
        d * b1 + t1 != d * b2 + t2,
{
    if b1 < b2 {
        assert(b1 * d + d <= b2 * d && d * b1 == b1 * d && d * b2 == b2 * d) by (nonlinear_arith)
            requires
                b1 < b2,
        ;
    } else {
        assert(b2 * d + d <= b1 * d && d * b1 == b1 * d && d * b2 == b2 * d) by (nonlinear_arith)
            requires
                b2 < b1,
        ;
    }
}

// ---- Values (RFC 0005): how the memory of one block phase becomes that of the next --------
//
// Under Condition 1 a cell is written, in one block phase, by threads that are pairwise not
// concurrent: by one thread, or by lanes of one warp in different warp phases. `step` speaks
// about the two simple cases and says nothing about the third.

/// Thread `t` is the only thread of the block that may write (buf, i) in block phase `bp`.
pub open spec fn sole_writer<K: Protocol>(k: K, l: Launch, cp: nat, bp: nat, t: nat, buf: nat, i: int) -> bool {
    &&& t < l.bdim
    &&& exists|q: nat| #[trigger] k.wr(l, cp, bp, q, t, buf, i)
    &&& forall|t2: nat, q2: nat| t2 < l.bdim && t2 != t ==> !#[trigger] k.wr(l, cp, bp, q2, t2, buf, i)
}

/// No thread of the block may write (buf, i) in block phase `bp`.
///
/// Values on a grid (RFC 0006). The condition "and for a global cell no thread of another block at any
/// time" is gone: `Run::at` is the block's own view, which the other blocks do not change.
pub open spec fn no_writer<K: Protocol>(k: K, l: Launch, cp: nat, bp: nat, buf: nat, i: int) -> bool {
    forall|t: nat, q: nat| t < l.bdim ==> !#[trigger] k.wr(l, cp, bp, q, t, buf, i)
}

/// Values on a grid (RFC 0006). No thread of ANOTHER block of the launch may write (buf, i), at any time.
/// Then the device's memory and the block's own view agree on the cell.
pub open spec fn others_quiet<K: Protocol>(k: K, l: Launch, buf: nat, i: int) -> bool {
    forall|l2: Launch, c: nat, p: nat, q: nat, t: nat|
        l.other_block(l2) && k.pre(l2) && t < l2.bdim ==> !#[trigger] k.wr(l2, c, p, q, t, buf, i)
}

/// Values on a grid (RFC 0006). No thread of this block may write (buf, i), at any time.
pub open spec fn never_writes<K: Protocol>(k: K, l: Launch, buf: nat, i: int) -> bool {
    forall|c: nat, p: nat, q: nat, t: nat| t < l.bdim ==> !#[trigger] k.wr(l, c, p, q, t, buf, i)
}

/// Values on a grid (RFC 0006). A block that may store to a global cell is alone with it: Condition 1
/// between blocks (`GridProtocol::grid_free`). Proved, not assumed.
pub proof fn lemma_owner_alone<K: GridProtocol>(k: K, l: Launch, cp: nat, bp: nat, wp: nat, t: nat, buf: nat, i: int)
    requires
        l.wf(),
        k.pre(l),
        t < l.bdim,
        k.wr(l, cp, bp, wp, t, buf, i),
        !is_shared(buf),
    ensures
        others_quiet(k, l, buf, i),
{
    assert forall|l2: Launch, c: nat, p: nat, q: nat, t2: nat|
        l.other_block(l2) && k.pre(l2) && t2 < l2.bdim implies !#[trigger] k.wr(l2, c, p, q, t2, buf, i) by {
        if k.wr(l2, c, p, q, t2, buf, i) {
            k.grid_free(l, t, cp, bp, wp, l2, t2, c, p, q, buf, i);
        }
    }
}

/// The memory when the block enters phase `bp + 1`, from the memory when it entered `bp`:
///  - a cell with a sole writer holds a value the kernel promised (`Protocol::next`): the
///    writer proved the promise, when it left the phase, for the value it left there, and
///    nobody else can have changed the cell;
///  - a cell nobody may write holds what it held.
pub open spec fn step<K: Protocol>(k: K, l: Launch, cp: nat, bp: nat, buf: nat, i: int) -> bool {
    &&& (exists|t: nat| #[trigger] sole_writer(k, l, cp, bp, t, buf, i)) ==> k.next(
        l,
        cp,
        bp,
        buf,
        i,
        l.run.at(buf, i, cp, (bp + 1) as nat),
    )
    &&& no_writer(k, l, cp, bp, buf, i) ==> l.run.at(buf, i, cp, (bp + 1) as nat) == l.run.at(buf, i, cp, bp)
}

/// A kernel = a contract + a per-thread body. (Two traits because Verus's trait-cycle check
/// rejects a method body that instantiates library generics with the impl it belongs to.)
pub trait Kernel: Protocol {
    /// The code of one thread. `opens_invariants none` makes it DEVICE code: Verus then lets
    /// it call only functions that are themselves declared `opens_invariants none`, i.e. the
    /// device-side operations of this file (sections 4 and 5), vstd's primitive operations
    /// (wrapping arithmetic etc.) and user helpers that carry the same clause. It cannot call
    /// the host side (`Device::new`, `alloc`, `launch`), locks, or anything else that blocks.
    #[verifier::cluster(convergent)]
    fn body(&self, th: &mut Thread<Self>)
        requires
            old(th)@.at_entry(*self),
            old(th).stores() == Map::<(nat, int), u32>::empty(),  // values (RFC 0005)
            old(th).flights() == Map::<(nat, int), Flight>::empty(),  // asynchronous copies (RFC 0009)
        ensures
            final(th)@.block_done(),  // OBL[barrier-uniformity: thread ends without completing the block schedule]
            final(th)@.warp_done(),  // OBL[participation: thread ends without completing its warp schedule]
            final(th)@.cluster_done(),  // OBL[cluster-uniformity: thread ends without completing the cluster schedule]
            final(th)@.syncs_done(),  // OBL[dsm-exited: thread ends before it has executed the number of cluster barriers that the contract declares (`csyncs`)]
            // values (RFC 0005)
            final(th).keeps_promise(),  // OBL[values: the thread ends a block phase leaving, in a cell of its write footprint, a value the kernel did not promise (`next`)]
            final(th)@.kernel.last_phase(final(th)@.launch) is Some ==> final(th)@.bphase == final(th)@.kernel.last_phase(
                final(th)@.launch,
            ).unwrap(),  // OBL[values-phases: thread ends in another block phase than the contract declares (`last_phase`)]
            // asynchronous copies (RFC 0009)
            final(th)@.kernel.async_copies() ==> final(th).flights() == Map::<(nat, int), Flight>::empty(),  // OBL[async-awaited: thread ends with a copy that it has not waited for]
        opens_invariants none  // OBL[device-code: kernel code may only call device-side operations (functions declared `opens_invariants none`)]
    ;
}

// =====================================================================================
// 4. The per-thread handle
// =====================================================================================
/// Ghost state of one GPU thread.
pub ghost struct State<K> {
    pub kernel: K,
    pub launch: Launch,
    pub tid: nat,
    pub cphase: nat,  // cluster phase = number of cluster barriers executed
    pub bphase: nat,  // block phase = number of block barriers executed
    pub wphase: nat,  // warp phase  = number of warp barriers executed
    pub cpc: nat,  // position in the cluster schedule
    pub bpc: nat,  // position in the block schedule
    pub wpc: nat,  // position in the warp schedule
}

impl<K: Protocol> State<K> {
    pub open spec fn warp(self) -> nat {
        self.tid / 32
    }

    pub open spec fn lane(self) -> nat {
        self.tid % 32
    }

    pub open spec fn at_entry(self, k: K) -> bool {
        &&& self.kernel == k
        &&& self.launch.wf()
        &&& k.pre(self.launch)
        &&& self.tid < self.launch.bdim
        &&& self.cphase == 0
        &&& self.bphase == 0
        &&& self.wphase == 0
        &&& self.cpc == 0
        &&& self.bpc == 0
        &&& self.wpc == 0
    }

    pub open spec fn cluster_done(self) -> bool {
        self.cpc == self.kernel.csched(self.launch.cluster()).len()
    }

    /// The thread has executed the cluster barriers that the contract promises (`csyncs`).
    pub open spec fn syncs_done(self) -> bool {
        self.cphase >= self.kernel.csyncs(self.launch.cluster())
    }

    pub open spec fn block_done(self) -> bool {
        self.bpc == self.kernel.bsched(self.launch).len()
    }

    pub open spec fn warp_done(self) -> bool {
        self.wpc == self.kernel.wsched(self.launch, self.warp()).len()
    }

    /// The next event of the cluster schedule is `e`.
    pub open spec fn cluster_ev(self, e: ClusterEv) -> bool {
        self.cpc < self.kernel.csched(self.launch.cluster()).len() && self.kernel.csched(
            self.launch.cluster(),
        )[self.cpc as int] == e
    }

    /// The next event of the block schedule is `e`.
    pub open spec fn block_ev(self, e: BlockEv) -> bool {
        self.bpc < self.kernel.bsched(self.launch).len() && self.kernel.bsched(self.launch)[self.bpc as int]
            == e
    }

    /// The next event of this thread's warp schedule is `e`.
    pub open spec fn warp_ev(self, e: WarpEv) -> bool {
        self.wpc < self.kernel.wsched(self.launch, self.warp()).len() && self.kernel.wsched(
            self.launch,
            self.warp(),
        )[self.wpc as int] == e
    }

    pub open spec fn may_write(self, buf: nat, i: int) -> bool {
        self.kernel.wr(self.launch, self.cphase, self.bphase, self.wphase, self.tid, buf, i)
    }

    pub open spec fn may_read(self, buf: nat, i: int) -> bool {
        self.kernel.rd(self.launch, self.cphase, self.bphase, self.wphase, self.tid, buf, i) || self.kernel.wr(
            self.launch,
            self.cphase,
            self.bphase,
            self.wphase,
            self.tid,
            buf,
            i,
        )
    }

    /// No thread of the GRID may write (buf, i) concurrently with this thread's current
    /// interval. Lane-independent. Two parts:
    ///  - no thread of this block, in an interval that is concurrent with the current one;
    ///  - if the buffer is global: no thread of any other block, in any phase. (Stronger
    ///    than needed for a block of the same cluster, where another cluster phase would do.)
    /// A `__shared__` buffer is written by the threads of its own block only.
    pub open spec fn quiescent(self, buf: nat, i: int) -> bool {
        &&& forall|t: nat, q: nat|
            t < self.launch.bdim && (t / 32 != self.warp() || q == self.wphase) ==> !#[trigger] self.kernel.wr(
                self.launch,
                self.cphase,
                self.bphase,
                q,
                t,
                buf,
                i,
            )
        &&& (is_shared(buf) || forall|l2: Launch, c: nat, p: nat, q: nat, t: nat|
            self.launch.other_block(l2) && self.kernel.pre(l2) && t < l2.bdim ==> !#[trigger] self.kernel.wr(
                l2,
                c,
                p,
                q,
                t,
                buf,
                i,
            ))
    }

    /// No thread of the GRID may write (buf, i) while this thread's block is in its current
    /// cluster phase and block phase, in whatever warp phase. Thread-independent. `quiescent`
    /// with the warp taken out: also the thread's own warp must not write the location in
    /// another warp phase of the interval.
    pub open spec fn block_quiescent(self, buf: nat, i: int) -> bool {
        &&& forall|t: nat, q: nat|
            t < self.launch.bdim ==> !#[trigger] self.kernel.wr(
                self.launch,
                self.cphase,
                self.bphase,
                q,
                t,
                buf,
                i,
            )
        &&& (is_shared(buf) || forall|l2: Launch, c: nat, p: nat, q: nat, t: nat|
            self.launch.other_block(l2) && self.kernel.pre(l2) && t < l2.bdim ==> !#[trigger] self.kernel.wr(
                l2,
                c,
                p,
                q,
                t,
                buf,
                i,
            ))
    }

    /// No thread of the GRID may write the GLOBAL location (buf, i) at any time of the
    /// launch: no thread of this block and no thread of another block, in any phase.
    /// Independent of the thread, of its block and of its phases. (A `__shared__` buffer has
    /// an instance per block, so it has no value for the whole launch.)
    pub open spec fn grid_quiescent(self, buf: nat, i: int) -> bool {
        &&& !is_shared(buf)
        &&& forall|c: nat, p: nat, q: nat, t: nat|
            t < self.launch.bdim ==> !#[trigger] self.kernel.wr(self.launch, c, p, q, t, buf, i)
        &&& forall|l2: Launch, c: nat, p: nat, q: nat, t: nat|
            self.launch.other_block(l2) && self.kernel.pre(l2) && t < l2.bdim ==> !#[trigger] self.kernel.wr(
                l2,
                c,
                p,
                q,
                t,
                buf,
                i,
            )
    }

    pub open spec fn operand_ok(self, lane: nat, v: u32) -> bool {
        self.kernel.operand_inv(self.launch, self.warp(), self.wpc, lane, v)
    }

    /// Tensor-core values (RFC 0008). The kernel's invariant on a word of a
    /// multiply-accumulate at the position where this thread is.
    pub open spec fn mma_ok(self, lane: nat, slot: nat, v: u32) -> bool {
        self.kernel.mma_inv(self.launch, self.warp(), self.wpc, lane, slot, v)
    }

    /// Values (RFC 0005). The kernel has no cluster barrier. The rule for values is stated
    /// for block phases only; the cluster level is not part of this proposal.
    pub open spec fn block_phases_only(self) -> bool {
        self.kernel.csched(self.launch.cluster()).len() == 0
    }

    /// Values (RFC 0005). Apart from this thread itself, nobody can have stored to (buf, i)
    /// since the block entered its current block phase, GIVEN that this thread may access the
    /// cell now. Condition 1 then already excludes every thread of another warp (in the whole
    /// block phase), every other lane of this warp in the current warp phase, and for a
    /// global cell every other block. What it does not exclude, and what this predicate asks
    /// for, is another lane of this thread's warp in another warp phase of the block phase.
    pub open spec fn undisturbed(self, buf: nat, i: int) -> bool {
        &&& self.block_phases_only()
        &&& forall|t: nat, q: nat|
            t < self.launch.bdim && t != self.tid && t / 32 == self.warp() && q != self.wphase ==> !#[trigger] self.kernel.wr(
                self.launch,
                self.cphase,
                self.bphase,
                q,
                t,
                buf,
                i,
            )
    }

    /// State after a cluster event / block event / warp event.
    pub open spec fn cluster_step(self) -> Self {
        State { cpc: self.cpc + 1, ..self }
    }

    pub open spec fn block_step(self) -> Self {
        State { bpc: self.bpc + 1, ..self }
    }

    pub open spec fn warp_step(self) -> Self {
        State { wpc: self.wpc + 1, ..self }
    }
}

/// Asynchronous copies (RFC 0009). A copy in flight: the cell it reads, the value it
/// carries (what the source held when the copy was issued), and its group: `None` while the
/// group is open, then the number of groups that the thread has committed after it.
pub ghost struct Flight {
    pub src: nat,
    pub at: int,
    pub value: u32,
    pub group: Option<nat>,
}

/// `cp.async.commit_group` closes the open group: its copies are now of the most recent
/// group, and every committed group is one group older.
pub open spec fn committed(f: Flight) -> Flight {
    Flight {
        group: match f.group {
            None => Some(0nat),
            Some(k) => Some(k + 1),
        },
        ..f
    }
}

/// Is the copy one that `cp.async.wait_group n` waits for: of a committed group that is not
/// among the most recent `n`?
pub open spec fn awaited(f: Flight, n: nat) -> bool {
    f.group is Some && f.group.unwrap() >= n
}

/// Does `cp.async.wait_group n` end the flight of the copy to cell `d`?
pub open spec fn ends(flights: Map<(nat, int), Flight>, d: (nat, int), n: nat) -> bool {
    flights.contains_key(d) && awaited(flights[d], n)
}

/// The per-thread handle. Opaque and zero-sized; only the launch rules create one.
/// `&Thread`  = capability to access memory within the current footprint;
/// `&mut Thread` = capability to execute synchronisation events.
#[verifier::external_body]
#[verifier::reject_recursive_types(K)]
pub struct Thread<K> {
    _kernel: core::marker::PhantomData<K>,
}

impl<K: Protocol> Thread<K> {
    pub uninterp spec fn view(&self) -> State<K>;

    // ---- Values (RFC 0005) ------------------------------------------------------------
    /// What this thread has stored since the block entered its current block phase: the cells
    /// and, for each, the value of its last store. Empty at the entry of the body
    /// (`launch_v` and the other launch rules create the handle so) and after `sync_threads`.
    pub uninterp spec fn stores(&self) -> Map<(nat, int), u32>;

    // ---- Asynchronous copies (RFC 0009) --------------------------------------------------
    /// The copies of this thread that are in flight, by the cell they write: issued
    /// (`Buf::cp_async`) and not yet waited for (`cp_async_wait`). Empty at the entry of the
    /// body.
    pub uninterp spec fn flights(&self) -> Map<(nat, int), Flight>;

    /// A copy of this thread is in flight to (buf, i).
    pub open spec fn lands_in(&self, buf: nat, i: int) -> bool {
        self.flights().contains_key((buf, i))
    }

    /// A copy of this thread is in flight from (buf, i).
    pub open spec fn feeds(&self, buf: nat, i: int) -> bool {
        exists|d: (nat, int)| #[trigger]
            self.flights().contains_key(d) && self.flights()[d].src == buf && self.flights()[d].at == i
    }

    /// The footprints of block phase `bp` declare a copy of this thread from (src, j) to
    /// (dst, i): the destination in the write footprint and the source in the read
    /// footprint, in EVERY warp phase. So Condition 1 keeps every other thread away from
    /// the destination, and every other thread's stores away from the source, for the whole
    /// block phase: a warp barrier does not end a copy.
    pub open spec fn declares(&self, bp: nat, dst: nat, i: int, src: nat, j: int) -> bool {
        forall|q: nat|
            #![trigger self@.kernel.wr(self@.launch, self@.cphase, bp, q, self@.tid, dst, i)]
            #![trigger self@.kernel.rd(self@.launch, self@.cphase, bp, q, self@.tid, src, j)]
            self@.kernel.wr(self@.launch, self@.cphase, bp, q, self@.tid, dst, i) && (self@.kernel.rd(
                self@.launch,
                self@.cphase,
                bp,
                q,
                self@.tid,
                src,
                j,
            ) || self@.kernel.wr(self@.launch, self@.cphase, bp, q, self@.tid, src, j))
    }

    /// The footprints of block phase `bp` declare every copy of this thread that is in
    /// flight.
    pub open spec fn flights_declared(&self, bp: nat) -> bool {
        forall|d: (nat, int)| #[trigger]
            self.flights().contains_key(d) ==> self.declares(bp, d.0, d.1, self.flights()[d].src, self.flights()[d].at)
    }

    // ---- Zero fill and copies of 16 bytes (RFC 0014) --------------------------------------
    /// Neither cell of a copy from (src, j) to (dst, i) that this thread is about to issue
    /// is a cell of a copy of this thread that is in flight. (The three clauses that
    /// `Buf::cp_async` asks for.)
    pub open spec fn clear_of_flights(&self, dst: nat, i: int, src: nat, j: int) -> bool {
        &&& !self.lands_in(dst, i)
        &&& !self.feeds(dst, i)
        &&& !self.lands_in(src, j)
    }

    /// What a copy issued now from (src, j) carries: zero if it does not take its source
    /// (`take` false: source size 0), and otherwise what `Buf::read` says of a load of the
    /// source at this point. (With `take`, the four clauses of `Buf::cp_async`.)
    pub open spec fn carries(&self, src: nat, j: int, take: bool, v: u32) -> bool {
        &&& !take ==> v == 0
        &&& take && self@.quiescent(src, j) ==> v == self@.launch.run.stable(
            src,
            j,
            self@.cphase,
            self@.bphase,
            self@.warp(),
            self@.wphase,
        )
        &&& take && self@.block_quiescent(src, j) ==> v == self@.launch.run.block_stable(src, j, self@.cphase, self@.bphase)
        &&& take && self@.grid_quiescent(src, j) ==> v == self@.launch.run.grid().stable(src, j)
        &&& take && self@.undisturbed(src, j) ==> v == self.leaves(src, j)
    }

    /// `cp.async.commit_group`: the copies this thread has issued since its last commit
    /// become a group. Local to the thread: no event of a schedule, no phase.
    #[verifier::external_body]
    pub fn cp_async_commit(&mut self)
        requires
            old(self)@.kernel.async_copies(),  // OBL[async-declared: the kernel does not say that it issues asynchronous copies (`async_copies`)]
        ensures
            final(self)@ == old(self)@,
            final(self).stores() == old(self).stores(),
            final(self).flights().dom() == old(self).flights().dom(),
            forall|d: (nat, int)|
                old(self).flights().contains_key(d) ==> #[trigger] final(self).flights()[d] == committed(
                    old(self).flights()[d],
                ),
        opens_invariants none
    {
        rt::cp_async_commit()
    }

    /// `cp.async.wait_group n`: wait until the copies of every committed group of this
    /// thread but the most recent `n` are complete. They are no longer in flight. A copy
    /// whose group is still open is not waited for. Local to the thread.
    ///
    /// This is where the write of a copy becomes visible to the thread that issued it, and
    /// where the reference execution has it: each copy that the wait ends is recorded here
    /// as the thread's store of the copy's value to its destination, in the block phase of
    /// the wait. The cells are then the thread's own: it can load from the destination and
    /// store to either cell. Another thread can touch them only in a later block phase, as
    /// for any store.
    #[verifier::external_body]
    pub fn cp_async_wait(&mut self, n: u32)
        requires
            old(self)@.kernel.async_copies(),  // OBL[async-declared: the kernel does not say that it issues asynchronous copies (`async_copies`)]
        ensures
            final(self)@ == old(self)@,
            // the stores the thread had, and each copy that the wait ends as a store of its value
            forall|d: (nat, int)| #[trigger]
                final(self).stores().contains_key(d) <==> old(self).stores().contains_key(d) || ends(
                    old(self).flights(),
                    d,
                    n as nat,
                ),
            forall|d: (nat, int)| #[trigger]
                final(self).stores().contains_key(d) ==> final(self).stores()[d] == if ends(
                    old(self).flights(),
                    d,
                    n as nat,
                ) {
                    old(self).flights()[d].value
                } else {
                    old(self).stores()[d]
                },
            forall|d: (nat, int)| #[trigger]
                final(self).flights().contains_key(d) <==> old(self).flights().contains_key(d) && !awaited(
                    old(self).flights()[d],
                    n as nat,
                ),
            forall|d: (nat, int)|
                final(self).flights().contains_key(d) ==> #[trigger] final(self).flights()[d] == old(self).flights()[d],
        opens_invariants none
    {
        rt::cp_async_wait(n)
    }

    /// The value this thread leaves in (buf, i) if it leaves the block phase now: its last
    /// store, or what the cell held when the block entered the phase.
    pub open spec fn leaves(&self, buf: nat, i: int) -> u32 {
        if self.stores().contains_key((buf, i)) {
            self.stores()[(buf, i)]
        } else {
            self@.launch.run.at(buf, i, self@.cphase, self@.bphase)
        }
    }

    /// Every cell of this thread's write footprint for the current block phase is left with
    /// a value the kernel promised (`Protocol::next`). A cell the footprint lets the thread
    /// write and that it did not store to counts with the value it had.
    pub open spec fn keeps_promise(&self) -> bool {
        forall|buf: nat, i: int, q: nat| #[trigger]
            self@.kernel.wr(self@.launch, self@.cphase, self@.bphase, q, self@.tid, buf, i) ==> self@.kernel.next(
                self@.launch,
                self@.cphase,
                self@.bphase,
                buf,
                i,
                self.leaves(buf, i),
            )
    }

    /// A block phase that this thread has left is over for the whole block: the barrier that
    /// ended it let all threads of the block pass together, and each of them proved
    /// `keeps_promise` there. So the memory of the next phase is the `step` of this one.
    /// The fact is about the launch this thread runs in (`self@.launch`), not about a
    /// `Launch` value that proof code can build.
    ///
    /// It is an operation of the handle like the others (executable, no code), not a lemma:
    /// a lemma takes its receiver as a ghost value, and a ghost value of this type is not
    /// evidence of anything (proof code can name one that no launch created, or the state
    /// the handle will have later). An executable call needs the handle itself, in the
    /// state it is in.
    #[verifier::external_body]
    pub fn left_phase(&self, bp: Ghost<nat>, buf: Ghost<nat>, i: Ghost<int>)
        requires
            bp@ < self@.bphase,  // OBL[values-left: the block phase is not over for this thread]
            self@.block_phases_only(),  // OBL[values-cluster: the rule for values is not stated for kernels with cluster barriers]
        ensures
            step(self@.kernel, self@.launch, self@.cphase, bp@, buf@, i@),
        opens_invariants none
    {
    }

    // ---- launch queries -------------------------------------------------------------
    /// threadIdx.x
    #[verifier::external_body]
    pub fn thread_idx(&self) -> (r: u32)
        ensures
            r == self@.tid,
        opens_invariants none
    {
        rt::thread_idx()
    }

    /// blockDim.x
    #[verifier::external_body]
    pub fn block_dim(&self) -> (r: u32)
        ensures
            r == self@.launch.bdim,
        opens_invariants none
    {
        rt::block_dim()
    }

    /// blockIdx.x
    #[verifier::external_body]
    pub fn block_idx(&self) -> (r: u32)
        ensures
            r == self@.launch.bidx,
        opens_invariants none
    {
        rt::block_idx()
    }

    /// gridDim.x
    #[verifier::external_body]
    pub fn grid_dim(&self) -> (r: u32)
        ensures
            r == self@.launch.gdim,
        opens_invariants none
    {
        rt::grid_dim()
    }

    /// `%cluster_ctarank` (`cluster.block_rank()`): rank of the block in its cluster
    #[verifier::external_body]
    pub fn cluster_rank(&self) -> (r: u32)
        ensures
            r == self@.launch.rank(),
            r < self@.launch.cdim,
        opens_invariants none
    {
        rt::cluster()
    }

    /// `%cluster_nctarank` (`cluster.dim_blocks().x`): number of blocks in a cluster
    #[verifier::external_body]
    pub fn cluster_dim(&self) -> (r: u32)
        ensures
            r == self@.launch.cdim,
        opens_invariants none
    {
        rt::cluster()
    }

    // ---- barriers -------------------------------------------------------------------
    /// `cluster.sync()`, i.e. `barrier.cluster.arrive.release.aligned;
    /// barrier.cluster.wait.acquire.aligned`: cluster barrier. Advances the cluster phase.
    /// PTX: when the wait completes, the "memory accesses ... requested, in program order,
    /// prior to the preceding barrier.cluster.arrive by all threads in the cluster are
    /// complete and visible to the executing thread". In a launch without cluster dimensions
    /// the cluster is the block.
    #[verifier::external_body]
    #[verifier::cluster(primitive)]
    pub fn cluster_sync(&mut self)
        requires
            old(self)@.cluster_ev(ClusterEv::Sync),  // OBL[cluster-uniformity: the cluster barrier is not the next event of the cluster schedule]
        ensures
            final(self)@ == (State { cphase: old(self)@.cphase + 1, ..old(self)@.cluster_step() }),
            final(self).stores() == Map::<(nat, int), u32>::empty(),  // values (RFC 0005)
            final(self).flights() == old(self).flights(),  // asynchronous copies (RFC 0009)
        opens_invariants none
    {
        rt::cluster()
    }

    /// __syncthreads(): block barrier. Advances the block phase.
    #[verifier::external_body]
    #[verifier::block(primitive)]
    pub fn sync_threads(&mut self)
        requires
            old(self)@.block_ev(BlockEv::Sync),  // OBL[barrier-uniformity: __syncthreads is not the next event of the block schedule]
            old(self).keeps_promise(),  // OBL[values: the thread ends a block phase leaving, in a cell of its write footprint, a value the kernel did not promise (`next`)]
            old(self)@.kernel.async_copies() ==> old(self).flights_declared(old(self)@.bphase + 1),  // OBL[async-footprint: a copy is in flight in a block phase whose footprints do not declare it]
        ensures
            final(self)@ == (State { bphase: old(self)@.bphase + 1, ..old(self)@.block_step() }),
            final(self).stores() == Map::<(nat, int), u32>::empty(),  // values (RFC 0005)
            final(self).flights() == old(self).flights(),  // asynchronous copies (RFC 0009)
        opens_invariants none
    {
        rt::sync_threads()
    }

    /// __syncwarp(): warp barrier (full mask). Advances the warp phase.
    #[verifier::external_body]
    #[verifier::warp(primitive)]
    pub fn sync_warp(&mut self)
        requires
            old(self)@.warp_ev(WarpEv::Sync),  // OBL[participation: __syncwarp is not the next event of the warp schedule]
        ensures
            final(self)@ == (State { wphase: old(self)@.wphase + 1, ..old(self)@.warp_step() }),
            final(self).stores() == old(self).stores(),  // values (RFC 0005)
            final(self).flights() == old(self).flights(),  // asynchronous copies (RFC 0009)
        opens_invariants none
    {
        rt::sync_warp()
    }

    // ---- declared-uniform control ------------------------------------------------------
    /// Declares `c` as the condition of a branch or loop that encloses a cluster barrier.
    /// It must equal the value the cluster schedule gives, hence be the same in every thread
    /// of the cluster.
    #[verifier::external_body]
    #[verifier::cluster(primitive, uniform)]
    pub fn uniform_cluster(&mut self, c: bool) -> (r: bool)
        requires
            old(self)@.cluster_ev(ClusterEv::Guard(c)),  // OBL[cluster-uniformity: guard is not cluster-uniform]
        ensures
            r == c,
            final(self)@ == old(self)@.cluster_step(),
            final(self).stores() == old(self).stores(),  // values (RFC 0005)
            final(self).flights() == old(self).flights(),  // asynchronous copies (RFC 0009)
        opens_invariants none
    {
        c
    }

    /// Declares `c` as the condition of a branch or loop that encloses a block barrier.
    /// It must equal the value the block schedule gives, hence be the same in every thread
    /// of the block.
    #[verifier::external_body]
    #[verifier::block(primitive, uniform)]
    pub fn uniform_block(&mut self, c: bool) -> (r: bool)
        requires
            old(self)@.block_ev(BlockEv::Guard(c)),  // OBL[barrier-uniformity: guard is not block-uniform]
        ensures
            r == c,
            final(self)@ == old(self)@.block_step(),
            final(self).stores() == old(self).stores(),  // values (RFC 0005)
            final(self).flights() == old(self).flights(),  // asynchronous copies (RFC 0009)
        opens_invariants none
    {
        c
    }

    /// Declares `c` as the condition of a branch or loop that encloses a warp primitive.
    /// It must equal the value the warp schedule gives, hence be the same in every lane.
    #[verifier::external_body]
    #[verifier::warp(primitive, uniform)]
    pub fn uniform_warp(&mut self, c: bool) -> (r: bool)
        requires
            old(self)@.warp_ev(WarpEv::Guard(c)),  // OBL[participation: guard of a warp primitive is not warp-uniform]
        ensures
            r == c,
            final(self)@ == old(self)@.warp_step(),
            final(self).stores() == old(self).stores(),  // values (RFC 0005)
            final(self).flights() == old(self).flights(),  // asynchronous copies (RFC 0009)
        opens_invariants none
    {
        c
    }

    // ---- warp collectives (full mask). They do NOT advance any phase. ---------------------
    /// __shfl_sync(0xffffffff, v, src): the operand of lane `src`.
    #[verifier::external_body]
    #[verifier::warp(primitive)]
    pub fn shfl(&mut self, v: u32, src: u32) -> (r: u32)
        requires
            old(self)@.warp_ev(WarpEv::Shfl),  // OBL[participation: shuffle is not the next event of the warp schedule]
            old(self)@.operand_ok(old(self)@.lane(), v),  // OBL[operand-inv: operand violates the declared operand invariant]
            src < 32,
        ensures
            final(self)@ == old(self)@.warp_step(),
            final(self).stores() == old(self).stores(),  // values (RFC 0005)
            final(self).flights() == old(self).flights(),  // asynchronous copies (RFC 0009)
            old(self)@.launch.run.operand(old(self)@.warp(), old(self)@.wpc, old(self)@.lane()) == v,
            32 * old(self)@.warp() + src < old(self)@.launch.bdim ==> r == old(self)@.launch.run.operand(
                old(self)@.warp(),
                old(self)@.wpc,
                src as nat,
            ) && old(self)@.operand_ok(src as nat, r),
        opens_invariants none
    {
        rt::shfl(v, src)
    }

    /// __shfl_xor_sync(0xffffffff, v, mask): the operand of lane `lane ^ mask`.
    #[verifier::external_body]
    #[verifier::warp(primitive)]
    pub fn shfl_xor(&mut self, v: u32, mask: u32) -> (r: u32)
        requires
            old(self)@.warp_ev(WarpEv::ShflXor),  // OBL[participation: xor-shuffle is not the next event of the warp schedule]
            old(self)@.operand_ok(old(self)@.lane(), v),  // OBL[operand-inv: operand violates the declared operand invariant]
            mask < 32,
        ensures
            final(self)@ == old(self)@.warp_step(),
            final(self).stores() == old(self).stores(),  // values (RFC 0005)
            final(self).flights() == old(self).flights(),  // asynchronous copies (RFC 0009)
            old(self)@.launch.run.operand(old(self)@.warp(), old(self)@.wpc, old(self)@.lane()) == v,
            32 * old(self)@.warp() + xor_lane(old(self)@.lane(), mask) < old(self)@.launch.bdim ==> r
                == old(self)@.launch.run.operand(
                old(self)@.warp(),
                old(self)@.wpc,
                xor_lane(old(self)@.lane(), mask),
            ) && old(self)@.operand_ok(xor_lane(old(self)@.lane(), mask), r),
        opens_invariants none
    {
        rt::shfl_xor(v, mask)
    }

    /// warp_reduce_sum(v): the wrapping sum of the operands of all lanes of the warp.
    /// The value is specified for a complete warp only (32 lanes); it is then the same in
    /// every lane.
    #[verifier::external_body]
    #[verifier::warp(primitive)]
    pub fn reduce_sum(&mut self, v: u32) -> (r: u32)
        requires
            old(self)@.warp_ev(WarpEv::Reduce),  // OBL[participation: reduction is not the next event of the warp schedule]
            old(self)@.operand_ok(old(self)@.lane(), v),  // OBL[operand-inv: operand violates the declared operand invariant]
        ensures
            final(self)@ == old(self)@.warp_step(),
            final(self).stores() == old(self).stores(),  // values (RFC 0005)
            final(self).flights() == old(self).flights(),  // asynchronous copies (RFC 0009)
            old(self)@.launch.run.operand(old(self)@.warp(), old(self)@.wpc, old(self)@.lane()) == v,
            old(self)@.launch.warp_size(old(self)@.warp()) == 32 ==> r == reduce_result(
                old(self)@.launch.run,
                old(self)@.warp(),
                old(self)@.wpc,
            ),
            old(self)@.launch.warp_size(old(self)@.warp()) == 32 ==> forall|j: nat|
                j < 32 ==> old(self)@.operand_ok(
                    j,
                    #[trigger] old(self)@.launch.run.operand(old(self)@.warp(), old(self)@.wpc, j),
                ),
        opens_invariants none
    {
        rt::reduce_sum(v)
    }

    // ---- tensor cores: safety, and the value as far as PTX specifies it (RFC 0008) ---------
    /// `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {c}, {a}, {b}, {c}`: one
    /// multiply-accumulate `C += A * B` of a 16x16 by a 16x8 tile on the tensor cores. Every
    /// lane supplies its fragments of the three matrices in registers (`a`, `b`: two BF16
    /// values per word) and receives its fragment of the result.
    ///
    /// What is checked is what PTX requires of the instruction (PTX ISA 9.5, section
    /// "Multiply-and-Accumulate Instruction: mma"): "all threads in the warp must execute the
    /// same mma instruction"; in conditionally executed code only "if it is known that all
    /// threads in the warp evaluate the condition identically, otherwise behavior is
    /// undefined"; and undefined also "if any thread in the warp has exited". So it is
    ///  - a warp primitive: the participation pass keeps it out of lane-dependent control and
    ///    away from lanes that left early;
    ///  - an event of the warp schedule, like every other warp primitive;
    ///  - allowed in a complete warp of 32 threads only.
    /// It touches no memory, so it has no footprint, and it advances no phase: PTX gives no
    /// memory-ordering guarantee for it, unlike `bar.warp.sync`.
    ///
    /// Tensor-core values (RFC 0008). The result is specified as far as PTX specifies it. PTX leaves
    /// "the accumulation order, rounding, and handling of subnormal inputs" of the BF16 form
    /// unspecified, so element (r, j) of D is not said to be a sum: it is ONE FUNCTION
    /// (`mma_bf16_elem`, uninterpreted) of row r of A, column j of B and C[r][j]. Which lane
    /// holds which element in which register is the layout of PTX (`mma_a`, `mma_b`,
    /// `mma_c`, `mma_row`, `mma_col` below). The matrices are those of the whole warp: a
    /// lane gets its own four elements of D, which depend on the words of other lanes, as
    /// the result of a shuffle does. So, as for a shuffle, every lane proves the kernel's
    /// invariant for what it supplies (`Protocol::mma_inv`) and may assume it of the others.
    #[verifier::external_body]
    #[verifier::warp(primitive)]
    pub fn mma_bf16(&mut self, c: [f32; 4], a: [u32; 4], b: [u32; 2]) -> (d: [f32; 4])
        requires
            old(self)@.warp_ev(WarpEv::Mma),  // OBL[participation: mma.sync is not the next event of the warp schedule]
            old(self)@.launch.warp_size(old(self)@.warp()) == 32,  // OBL[complete-warp: mma.sync needs a complete warp of 32 threads]
            forall|s: nat| s < 10 ==> old(self)@.mma_ok(old(self)@.lane(), s, #[trigger] mma_word(c, a, b, s)),  // OBL[operand-inv: operand violates the declared operand invariant]
        ensures
            final(self)@ == old(self)@.warp_step(),
            final(self).stores() == old(self).stores(),  // values (RFC 0005)
            final(self).flights() == old(self).flights(),  // asynchronous copies (RFC 0009)
            // what this lane supplied
            forall|s: nat|
                s < 10 ==> #[trigger] old(self)@.launch.run.mma_operand(
                    old(self)@.warp(),
                    old(self)@.wpc,
                    old(self)@.lane(),
                    s,
                ) == mma_word(c, a, b, s),
            // what every lane of the warp supplied satisfies the kernel's invariant
            forall|j: nat, s: nat|
                j < 32 && s < 10 ==> old(self)@.mma_ok(
                    j,
                    s,
                    #[trigger] old(self)@.launch.run.mma_operand(old(self)@.warp(), old(self)@.wpc, j, s),
                ),
            // the lane's four elements of D
            forall|i: nat|
                i < 4 ==> #[trigger] d@[i as int] == mma_d(
                    old(self)@.launch.run,
                    old(self)@.warp(),
                    old(self)@.wpc,
                    mma_row(old(self)@.lane(), i),
                    mma_col(old(self)@.lane(), i),
                ),
        opens_invariants none
    {
        rt::mma_bf16(c, a, b)
    }
}

// ---- Tensor-core values (RFC 0008): the multiply-accumulate m16n8k16, 16-bit multiplicands ----
//
// PTX ISA, "Matrix Fragments for mma.m16n8k16 with floating point type", with
// groupID = %laneid >> 2 and threadID_in_group = %laneid % 4:
//
//   A (16 x 16), a0 .. a7 in four registers, two elements each, low to high:
//       row = groupID                          for ai where 0 <= i < 2 || 4 <= i < 6
//             groupID + 8                      otherwise
//       col = threadID_in_group * 2 + (i & 1)       for ai where i < 4
//             threadID_in_group * 2 + (i & 1) + 8   for ai where i >= 4
//   B (16 x 8), b0 .. b3 in two registers:
//       row = threadID_in_group * 2 + (i & 1)       for bi where i < 2
//             threadID_in_group * 2 + (i & 1) + 8   for bi where i >= 2
//       col = groupID
//   C and D (16 x 8), c0 .. c3 in four registers:
//       row = groupID                          for ci where i < 2
//             groupID + 8                      for ci where i >= 2
//       col = threadID_in_group * 2 + (i & 1)
//
// Below, the same read the other way: for an element of a matrix, the lane and the element
// index that hold it. gpu/tests/model/tensor_values/tj1_layout.rs proves that the two readings
// agree (every element of every matrix is held exactly once).

/// The word a lane supplies in slot `s` (`Run::mma_operand`).
pub open spec fn mma_word(c: [f32; 4], a: [u32; 4], b: [u32; 2], s: nat) -> u32 {
    if s < 4 {
        a@[s as int]
    } else if s < 6 {
        b@[s - 4]
    } else {
        f32_to_bits(c@[s - 6])
    }
}

/// Element `e` (0 or 1) of a register that holds two 16-bit elements, the lower one first.
pub open spec fn half(w: u32, e: nat) -> u32 {
    if e == 0 {
        w & 0xffff
    } else {
        w >> 16
    }
}

/// A[r][k], for 0 <= r < 16 and 0 <= k < 16, as a 16-bit pattern.
pub open spec fn mma_a(run: Run, warp: nat, pos: nat, r: int, k: int) -> u32 {
    let lane = ((r % 8) * 4 + (k % 8) / 2) as nat;
    let i = ((if k >= 8 { 4int } else { 0 }) + (if r >= 8 { 2int } else { 0 }) + k % 2) as nat;
    half(run.mma_operand(warp, pos, lane, i / 2), i % 2)
}

/// B[k][j], for 0 <= k < 16 and 0 <= j < 8, as a 16-bit pattern.
pub open spec fn mma_b(run: Run, warp: nat, pos: nat, k: int, j: int) -> u32 {
    let lane = (j * 4 + (k % 8) / 2) as nat;
    let i = ((if k >= 8 { 2int } else { 0 }) + k % 2) as nat;
    half(run.mma_operand(warp, pos, lane, 4 + i / 2), i % 2)
}

/// C[r][j], for 0 <= r < 16 and 0 <= j < 8.
pub open spec fn mma_c(run: Run, warp: nat, pos: nat, r: int, j: int) -> f32 {
    let lane = ((r % 8) * 4 + j / 2) as nat;
    let i = ((if r >= 8 { 2int } else { 0 }) + j % 2) as nat;
    f32_of_bits(run.mma_operand(warp, pos, lane, 6 + i))
}

/// The row and the column of element `i` (0 to 3) of a lane's fragment of C and of D.
pub open spec fn mma_row(lane: nat, i: nat) -> int {
    lane / 4 + (if i >= 2 { 8int } else { 0 })
}

pub open spec fn mma_col(lane: nat, i: nat) -> int {
    ((lane % 4) * 2 + i % 2) as int
}

/// D[r][j] of `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, from row r of A (16
/// elements), column j of B (16 elements) and C[r][j]. Not interpreted: PTX does not say
/// in which order the sixteen products are added, nor how the sums are rounded. It is a
/// function, and it has the position as an argument, so that nothing is assumed about two
/// positions being computed alike.
pub uninterp spec fn mma_bf16_elem(r: int, j: int, a: Seq<u32>, b: Seq<u32>, c: f32) -> f32;

/// D[r][j] of the multiply-accumulate at position `pos` of the schedule of warp `warp`.
pub open spec fn mma_d(run: Run, warp: nat, pos: nat, r: int, j: int) -> f32 {
    mma_bf16_elem(
        r,
        j,
        Seq::new(16, |k: int| mma_a(run, warp, pos, r, k)),
        Seq::new(16, |k: int| mma_b(run, warp, pos, k, j)),
        mma_c(run, warp, pos, r, j),
    )
}

// ---- Float values (RFC 0008) ------------------------------------------------------------------
//
// A cell holds 32 bits. A float is kept in a cell as its bits (`float_as_uint`,
// `uint_as_float`), and the two conversions are inverse to each other. An operation of the
// device on floats is a function of its operands: the result is named, not computed (the
// functions below are uninterpreted), so a kernel and a host can say WHICH operations were
// applied to which values in which order, and nothing about what the result is as a number.

/// The float with these bits.
pub uninterp spec fn f32_of_bits(u: u32) -> f32;

/// A float is its 32 bits: the two conversions are inverse to each other.
#[verifier::external_body]
pub proof fn lemma_f32_of_its_bits(x: f32)
    ensures
        f32_of_bits(f32_to_bits(x)) == x,
{
}

#[verifier::external_body]
pub proof fn lemma_bits_of_f32(u: u32)
    ensures
        f32_to_bits(f32_of_bits(u)) == u,
{
}

/// `add.f32`, `sub.f32`, `mul.f32`, `div.f32`, `max.f32`, `ex2.approx.f32`, `lg2.approx.f32`,
/// `sqrt.rn.f32`.
pub uninterp spec fn fadd(a: f32, b: f32) -> f32;

pub uninterp spec fn fsub(a: f32, b: f32) -> f32;

pub uninterp spec fn fmul(a: f32, b: f32) -> f32;

pub uninterp spec fn fdiv(a: f32, b: f32) -> f32;

pub uninterp spec fn fmax(a: f32, b: f32) -> f32;

pub uninterp spec fn fexp2(a: f32) -> f32;

pub uninterp spec fn flog2(a: f32) -> f32;

pub uninterp spec fn fsqrt(a: f32) -> f32;

/// `setp.lt.f32`
pub uninterp spec fn flt(a: f32, b: f32) -> bool;

#[verifier::external_body]
pub fn f_add(a: f32, b: f32) -> (r: f32)
    ensures
        r == fadd(a, b),
    opens_invariants none
{
    rt::f_add(a, b)
}

#[verifier::external_body]
pub fn f_sub(a: f32, b: f32) -> (r: f32)
    ensures
        r == fsub(a, b),
    opens_invariants none
{
    rt::f_sub(a, b)
}

#[verifier::external_body]
pub fn f_mul(a: f32, b: f32) -> (r: f32)
    ensures
        r == fmul(a, b),
    opens_invariants none
{
    rt::f_mul(a, b)
}

#[verifier::external_body]
pub fn f_div(a: f32, b: f32) -> (r: f32)
    ensures
        r == fdiv(a, b),
    opens_invariants none
{
    rt::f_div(a, b)
}

#[verifier::external_body]
pub fn f_max(a: f32, b: f32) -> (r: f32)
    ensures
        r == fmax(a, b),
    opens_invariants none
{
    rt::f_max(a, b)
}

#[verifier::external_body]
pub fn f_exp2(a: f32) -> (r: f32)
    ensures
        r == fexp2(a),
    opens_invariants none
{
    rt::f_exp2(a)
}

#[verifier::external_body]
pub fn f_log2(a: f32) -> (r: f32)
    ensures
        r == flog2(a),
    opens_invariants none
{
    rt::f_log2(a)
}

#[verifier::external_body]
pub fn f_sqrt(a: f32) -> (r: f32)
    ensures
        r == fsqrt(a),
    opens_invariants none
{
    rt::f_sqrt(a)
}

#[verifier::external_body]
pub fn f_lt(a: f32, b: f32) -> (r: bool)
    ensures
        r == flt(a, b),
    opens_invariants none
{
    a < b
}

// ---- 16-bit floats: the conversions between f32 and BF16 (RFC 0012) -------------------------
//
// A BF16 value is a pattern of 16 bits (PTX ISA, "bf16 data format": "a 16-bit floating point
// format with 8 bits for exponent and 7 bits for mantissa"). It is kept in a u32, two to a
// register, the first in the lower half: that is how the tensor-core primitive reads its
// multiplicands (`half`). The two conversions of the device are functions of their operand:
// the result is named, not computed, like the operations above. No law relates them: nothing
// says that a float survives the way to 16 bits and back, nor which pattern a number has.

/// `cvt.rn.bf16.f32` (CUDA's `__float2bfloat16`): the BF16 value nearest to a float, as its
/// pattern.
pub uninterp spec fn bf16_of_f32(x: f32) -> u32;

/// `cvt.f32.bf16` (CUDA's `__bfloat162float`): the float that a BF16 pattern stands for.
pub uninterp spec fn f32_of_bf16(h: u32) -> f32;

/// ASSUMED: the result of the conversion has 16 bits.
#[verifier::external_body]
pub proof fn lemma_bf16_is_16_bits(x: f32)
    ensures
        bf16_of_f32(x) <= 0xffff,
{
}

#[verifier::external_body]
pub fn f_to_bf16(x: f32) -> (r: u32)
    ensures
        r == bf16_of_f32(x),
        r <= 0xffff,
    opens_invariants none
{
    rt::f_to_bf16(x)
}

#[verifier::external_body]
pub fn bf16_to_f(h: u32) -> (r: f32)
    requires
        h <= 0xffff,  // OBL[bf16-pattern: a BF16 value is a pattern of 16 bits: take one half of the register]
    ensures
        r == f32_of_bf16(h),
    opens_invariants none
{
    rt::bf16_to_f(h)
}

/// Two 16-bit elements in one register, the first in the lower half.
pub open spec fn pack16(lo: u32, hi: u32) -> u32 {
    (lo & 0xffff) | ((hi & 0xffff) << 16)
}

/// Proved, not assumed: `half` reads back what `pack16` put there.
pub proof fn lemma_half_of_pack16(lo: u32, hi: u32)
    ensures
        half(pack16(lo, hi), 0) == lo & 0xffff,
        half(pack16(lo, hi), 1) == hi & 0xffff,
        lo <= 0xffff ==> half(pack16(lo, hi), 0) == lo,
        hi <= 0xffff ==> half(pack16(lo, hi), 1) == hi,
{
    assert(((lo & 0xffff) | ((hi & 0xffff) << 16)) & 0xffff == lo & 0xffff) by (bit_vector);
    assert(((lo & 0xffff) | ((hi & 0xffff) << 16)) >> 16 == hi & 0xffff) by (bit_vector);
    assert(lo <= 0xffff ==> lo & 0xffff == lo) by (bit_vector);
    assert(hi <= 0xffff ==> hi & 0xffff == hi) by (bit_vector);
}

/// Proved, not assumed: a half of a register is a pattern of 16 bits.
pub proof fn lemma_half_is_16_bits(w: u32, e: nat)
    ensures
        half(w, e) <= 0xffff,
{
    assert(w & 0xffff <= 0xffff) by (bit_vector);
    assert(w >> 16 <= 0xffff) by (bit_vector);
}

/// `__float_as_uint(x)`: the bits of a float32, to keep it in a `Buf` (whose cells are u32).
#[verifier::external_body]
pub fn float_as_uint(x: f32) -> (r: u32)
    ensures
        r == f32_to_bits(x),
        f32_of_bits(r) == x,  // float values (RFC 0008): the bits determine the float
    opens_invariants none
{
    x.to_bits()
}

/// `__uint_as_float(u)`: the float32 with bits `u`.
#[verifier::external_body]
pub fn uint_as_float(u: u32) -> (r: f32)
    ensures
        f32_to_bits(r) == u,
        r == f32_of_bits(u),  // float values (RFC 0008)
    opens_invariants none
{
    f32::from_bits(u)
}

/// Lane selected by an xor-shuffle.
pub open spec fn xor_lane(lane: nat, mask: u32) -> nat {
    ((lane as u32) ^ mask) as nat
}

/// Wrapping sum of the operands of lanes 0..n of a collective.
pub open spec fn operand_sum(run: Run, warp: nat, pos: nat, n: nat) -> u32
    decreases n,
{
    if n == 0 {
        0
    } else {
        operand_sum(run, warp, pos, (n - 1) as nat).wrapping_add(run.operand(warp, pos, (n - 1) as nat))
    }
}

/// Result of a sum reduction over a complete warp. It has no lane parameter.
pub open spec fn reduce_result(run: Run, warp: nat, pos: nat) -> u32 {
    operand_sum(run, warp, pos, 32)
}

// =====================================================================================
// 5. Device memory
// =====================================================================================
/// A buffer of u32 cells: global memory (one instance for the grid) or a `__shared__` array
/// (one instance per block), see `is_shared`.
#[verifier::external_body]
pub struct Buf {
    ptr: *mut u32,
    len: usize,
    shared: bool,
}

// The kernel object, hence its buffers, is shared by all threads of the launch.
#[verifier::external]
unsafe impl Sync for Buf {

}

#[verifier::external]
unsafe impl Send for Buf {

}

impl Buf {
    /// Identity of the buffer: a location is a pair (id, index), within one block if the
    /// buffer is `__shared__`.
    pub uninterp spec fn id(&self) -> nat;

    pub uninterp spec fn len(&self) -> nat;

    /// Is this a `__shared__` array (one instance per block)?
    pub open spec fn shared(&self) -> bool {
        is_shared(self.id())
    }

    /// Read cell `i`. Conformance: the cell is in the thread's read or write footprint for
    /// its current phases.
    ///
    /// The value. Every write is inside the write footprint of its thread and phase
    /// (`write`), and the footprints are race free. So a location that the footprints let
    /// nobody write during an interval keeps one value throughout that interval, and every
    /// thread that loads it there gets that value. This is stated for three intervals, from
    /// the finest to the coarsest:
    ///  - the current warp phase of the thread's warp (`quiescent`): the value is the same
    ///    in every lane of the warp, `run.stable(..)`;
    ///  - the current block phase of the thread's block (`block_quiescent`): the same in
    ///    every thread of the block, `run.block_stable(..)`. The interval is well defined:
    ///    a thread is in block phase `bp` of cluster phase `cp` between two barriers that
    ///    all threads of the block pass together;
    ///  - the whole launch, for a global location (`grid_quiescent`): the same in every
    ///    thread of every block, `run.grid().stable(..)`.
    /// Each condition implies the one before it, and the values then coincide: they are the
    /// value this one load returned.
    #[verifier::external_body]
    pub fn read<K: Protocol>(&self, i: u32, th: &Thread<K>) -> (r: u32)
        requires
            i < self.len(),  // OBL[bounds: read index out of bounds]
            th@.may_read(self.id(), i as int),  // OBL[conformance: read outside the declared footprint of the current phase]
            th@.kernel.async_copies() ==> !th.lands_in(self.id(), i as int),  // OBL[async-in-flight: access to a cell of a copy of this thread that is in flight]
        ensures
            th@.quiescent(self.id(), i as int) ==> r == th@.launch.run.stable(
                self.id(),
                i as int,
                th@.cphase,
                th@.bphase,
                th@.warp(),
                th@.wphase,
            ),
            th@.block_quiescent(self.id(), i as int) ==> r == th@.launch.run.block_stable(
                self.id(),
                i as int,
                th@.cphase,
                th@.bphase,
            ),
            th@.grid_quiescent(self.id(), i as int) ==> r == th@.launch.run.grid().stable(self.id(), i as int),
            // Values (RFC 0005). A cell that nobody else can have stored to since the block
            // entered the phase (`undisturbed`) holds what this thread stored there last, and
            // what it held at the entry of the phase if the thread has not stored to it. The
            // guard is on BOTH cases: another lane of the warp may have overwritten the
            // thread's own store behind a warp barrier.
            th@.undisturbed(self.id(), i as int) ==> r == th.leaves(self.id(), i as int),
        opens_invariants none
    {
        rt::read(self.ptr, i)
    }

    /// Distributed shared memory: load cell `i` of the instance of this `__shared__` array
    /// that belongs to the block of rank `rank` of the thread's cluster, i.e.
    /// `ld.shared::cluster` at the address `mapa.shared::cluster` gives
    /// (`cluster.map_shared_rank(&a[i], rank)`). With the thread's own rank it is the
    /// thread's own instance.
    ///
    /// Beyond the footprint, the memory must EXIST. PTX: "The executing CTA has to make sure
    /// that the shared memory of the peer CTA exists before communicating with it via shared
    /// memory and the peer CTA hasn't exited before completing the shared memory operation."
    /// CUDA's rule for it is a cluster barrier on either side: after the first one every
    /// block has started, and a block cannot pass a later one, hence cannot exit, before the
    /// loading thread arrives there too. So the load must lie between two cluster barriers:
    /// in a cluster phase of at least 1, and with a cluster barrier still to come (`csyncs`).
    ///
    /// The value is not specified.
    #[verifier::external_body]
    pub fn read_remote<K: ClusterProtocol>(&self, rank: u32, i: u32, th: &Thread<K>) -> (r: u32)
        requires
            self.shared(),  // OBL[dsm-shared: only a `__shared__` array has an instance in every block]
            rank < th@.launch.cdim,  // OBL[dsm-rank: the cluster has no block of that rank]
            i < self.len(),  // OBL[bounds: read index out of bounds]
            1 <= th@.cphase,  // OBL[dsm-started: remote load before the first cluster barrier (the other blocks may not have started)]
            th@.cphase < th@.kernel.csyncs(th@.launch.cluster()),  // OBL[dsm-exited: remote load with no cluster barrier promised after it (the block that owns the memory may have exited)]
            th@.kernel.rd_remote(
                th@.launch,
                th@.cphase,
                th@.bphase,
                th@.wphase,
                th@.tid,
                rank as nat,
                self.id(),
                i as int,
            ),  // OBL[conformance: remote load outside the declared footprint of the current phase]
        opens_invariants none
    {
        rt::cluster()
    }

    /// Write cell `i`. Conformance: the cell is in the thread's write footprint for its
    /// current phases.
    ///
    /// Values (RFC 0005). The store is recorded in the thread's `stores`, so the handle is
    /// now `&mut`. Nothing else about the thread changes.
    #[verifier::external_body]
    pub fn write<K: Protocol>(&self, i: u32, v: u32, th: &mut Thread<K>)
        requires
            i < self.len(),  // OBL[bounds: write index out of bounds]
            old(th)@.may_write(self.id(), i as int),  // OBL[conformance: write outside the declared footprint of the current phase]
            old(th)@.kernel.async_copies() ==> !old(th).lands_in(self.id(), i as int) && !old(th).feeds(self.id(), i as int),  // OBL[async-in-flight: access to a cell of a copy of this thread that is in flight]
        ensures
            final(th)@ == old(th)@,
            final(th).stores() == old(th).stores().insert((self.id(), i as int), v),
            final(th).flights() == old(th).flights(),  // asynchronous copies (RFC 0009)
        opens_invariants none
    {
        rt::write(self.ptr, i, v)
    }

    /// Asynchronous copies (RFC 0009). `cp.async.ca.shared.global [self + i], [src + j], 4`:
    /// start a copy of cell `j` of the global buffer `src` to cell `i` of this `__shared__`
    /// array. The instruction returns at once; the copy is in flight until the thread waits
    /// for it (`Thread::cp_async_commit`, then `Thread::cp_async_wait`).
    ///
    /// In the reference execution the copy loads the source when the instruction returns
    /// and stores to the destination at the wait that ends it (`Thread::cp_async_wait`),
    /// which is where PTX makes the write visible to the thread. The returned ghost value
    /// is what the copy carries, with what `read` says of a load of the source at this
    /// point; nothing is recorded as stored yet. What makes the reference speak for the
    /// device, where the copy runs at some time between the two, is that nothing can tell
    /// the difference while the copy is in flight:
    ///  - the thread itself does not load from the destination and stores to neither cell
    ///    (`read`, `write`, and the last three clauses below for another copy);
    ///  - no other thread touches the destination or stores to the source: the footprints
    ///    declare the copy in this block phase (here) and in every later one that it is
    ///    still in flight in (`Thread::sync_threads`), so Condition 1 applies to it as to a
    ///    store that takes that long;
    ///  - the thread waits for it before it ends (`Kernel::body`).
    /// The rule is stated for kernels without cluster barriers, like the rule for values.
    #[verifier::external_body]
    pub fn cp_async<K: Protocol>(&self, i: u32, src: &Buf, j: u32, th: &mut Thread<K>) -> (v: Ghost<u32>)
        requires
            old(th)@.kernel.async_copies(),  // OBL[async-declared: the kernel does not say that it issues asynchronous copies (`async_copies`)]
            old(th)@.block_phases_only(),  // OBL[async-cluster: the rule for asynchronous copies is not stated for kernels with cluster barriers]
            self.shared(),  // OBL[async-kind: cp.async copies from global memory to a `__shared__` array]
            !src.shared(),  // OBL[async-kind: cp.async copies from global memory to a `__shared__` array]
            i < self.len(),  // OBL[bounds: write index out of bounds]
            j < src.len(),  // OBL[bounds: read index out of bounds]
            old(th).declares(old(th)@.bphase, self.id(), i as int, src.id(), j as int),  // OBL[async-footprint: a copy is in flight in a block phase whose footprints do not declare it]
            !old(th).lands_in(self.id(), i as int),  // OBL[async-in-flight: access to a cell of a copy of this thread that is in flight]
            !old(th).feeds(self.id(), i as int),  // OBL[async-in-flight: access to a cell of a copy of this thread that is in flight]
            !old(th).lands_in(src.id(), j as int),  // OBL[async-in-flight: access to a cell of a copy of this thread that is in flight]
        ensures
            final(th)@ == old(th)@,
            final(th).flights() == old(th).flights().insert(
                (self.id(), i as int),
                Flight { src: src.id(), at: j as int, value: v@, group: None },
            ),
            final(th).stores() == old(th).stores(),
            // what a load of the source returns here (`read`)
            old(th)@.quiescent(src.id(), j as int) ==> v@ == old(th)@.launch.run.stable(
                src.id(),
                j as int,
                old(th)@.cphase,
                old(th)@.bphase,
                old(th)@.warp(),
                old(th)@.wphase,
            ),
            old(th)@.block_quiescent(src.id(), j as int) ==> v@ == old(th)@.launch.run.block_stable(
                src.id(),
                j as int,
                old(th)@.cphase,
                old(th)@.bphase,
            ),
            old(th)@.grid_quiescent(src.id(), j as int) ==> v@ == old(th)@.launch.run.grid().stable(
                src.id(),
                j as int,
            ),
            old(th)@.undisturbed(src.id(), j as int) ==> v@ == old(th).leaves(src.id(), j as int),
        opens_invariants none
    {
        rt::cp_async(self.ptr, i, src.ptr, j, true);
        Ghost::assume_new()
    }

    /// Zero fill (RFC 0014). `cp.async.ca.shared.global [self + i], [src + j], 4, n` with
    /// the source size `n = 4` if `take` holds and `n = 0` if not. PTX: the bytes of the
    /// destination beyond the source size are filled with zeros.
    ///
    /// It is `cp_async` with one more thing known of the value that the copy carries: it is
    /// zero if the copy does not take its source. Everything that `cp_async` asks for is
    /// asked for here, also of a copy that does not take its source: `j` is a cell of `src`,
    /// the footprints declare it as read, and the thread does not store to it while the copy
    /// is in flight. So the rule says nothing about what the device does with the address of
    /// a source of size 0, and the argument of `cp_async` holds as it stands: a zero that
    /// lands at some time before the wait cannot be told from a zero stored at the wait.
    #[verifier::external_body]
    pub fn cp_async_zfill<K: Protocol>(&self, i: u32, src: &Buf, j: u32, take: bool, th: &mut Thread<K>) -> (v: Ghost<u32>)
        requires
            old(th)@.kernel.async_copies(),  // OBL[async-declared: the kernel does not say that it issues asynchronous copies (`async_copies`)]
            old(th)@.block_phases_only(),  // OBL[async-cluster: the rule for asynchronous copies is not stated for kernels with cluster barriers]
            self.shared(),  // OBL[async-kind: cp.async copies from global memory to a `__shared__` array]
            !src.shared(),  // OBL[async-kind: cp.async copies from global memory to a `__shared__` array]
            i < self.len(),  // OBL[bounds: write index out of bounds]
            j < src.len(),  // OBL[bounds: read index out of bounds]
            old(th).declares(old(th)@.bphase, self.id(), i as int, src.id(), j as int),  // OBL[async-footprint: a copy is in flight in a block phase whose footprints do not declare it]
            !old(th).lands_in(self.id(), i as int),  // OBL[async-in-flight: access to a cell of a copy of this thread that is in flight]
            !old(th).feeds(self.id(), i as int),  // OBL[async-in-flight: access to a cell of a copy of this thread that is in flight]
            !old(th).lands_in(src.id(), j as int),  // OBL[async-in-flight: access to a cell of a copy of this thread that is in flight]
        ensures
            final(th)@ == old(th)@,
            final(th).flights() == old(th).flights().insert(
                (self.id(), i as int),
                Flight { src: src.id(), at: j as int, value: v@, group: None },
            ),
            final(th).stores() == old(th).stores(),
            old(th).carries(src.id(), j as int, take, v@),
        opens_invariants none
    {
        rt::cp_async(self.ptr, i, src.ptr, j, take);
        Ghost::assume_new()
    }

    /// Copies of 16 bytes (RFC 0014). `cp.async.cg.shared.global [self + i], [src + j], 16, n`
    /// with the source size `n = 16` if `take` holds and `n = 0` if not: the four cells from
    /// `i` and the four cells from `j`, with one instruction. It is four copies of one cell
    /// each, issued together into the open group, each with the rule of `cp_async_zfill`.
    ///
    /// PTX: an address that is not a multiple of the access size is undefined behaviour. A
    /// buffer starts at a multiple of 16 bytes (`gpu/ASSUMPTIONS.md`), so the rule asks that
    /// both indices are multiples of four cells.
    #[verifier::external_body]
    pub fn cp_async16<K: Protocol>(&self, i: u32, src: &Buf, j: u32, take: bool, th: &mut Thread<K>) -> (v: Ghost<Seq<u32>>)
        requires
            old(th)@.kernel.async_copies(),  // OBL[async-declared: the kernel does not say that it issues asynchronous copies (`async_copies`)]
            old(th)@.block_phases_only(),  // OBL[async-cluster: the rule for asynchronous copies is not stated for kernels with cluster barriers]
            self.shared(),  // OBL[async-kind: cp.async copies from global memory to a `__shared__` array]
            !src.shared(),  // OBL[async-kind: cp.async copies from global memory to a `__shared__` array]
            i % 4 == 0,  // OBL[async-align: the destination of a copy of 16 bytes does not start at a multiple of four cells]
            j % 4 == 0,  // OBL[async-align: the source of a copy of 16 bytes does not start at a multiple of four cells]
            i + 4 <= self.len(),  // OBL[bounds: write index out of bounds]
            j + 4 <= src.len(),  // OBL[bounds: read index out of bounds]
            old(th).declares(old(th)@.bphase, self.id(), i as int, src.id(), j as int),  // OBL[async-footprint: a copy is in flight in a block phase whose footprints do not declare it]
            old(th).declares(old(th)@.bphase, self.id(), i + 1, src.id(), j + 1),  // OBL[async-footprint: a copy is in flight in a block phase whose footprints do not declare it]
            old(th).declares(old(th)@.bphase, self.id(), i + 2, src.id(), j + 2),  // OBL[async-footprint: a copy is in flight in a block phase whose footprints do not declare it]
            old(th).declares(old(th)@.bphase, self.id(), i + 3, src.id(), j + 3),  // OBL[async-footprint: a copy is in flight in a block phase whose footprints do not declare it]
            old(th).clear_of_flights(self.id(), i as int, src.id(), j as int),  // OBL[async-in-flight: access to a cell of a copy of this thread that is in flight]
            old(th).clear_of_flights(self.id(), i + 1, src.id(), j + 1),  // OBL[async-in-flight: access to a cell of a copy of this thread that is in flight]
            old(th).clear_of_flights(self.id(), i + 2, src.id(), j + 2),  // OBL[async-in-flight: access to a cell of a copy of this thread that is in flight]
            old(th).clear_of_flights(self.id(), i + 3, src.id(), j + 3),  // OBL[async-in-flight: access to a cell of a copy of this thread that is in flight]
        ensures
            final(th)@ == old(th)@,
            v@.len() == 4,
            final(th).flights() == old(th).flights().insert(
                (self.id(), i as int),
                Flight { src: src.id(), at: j as int, value: v@[0], group: None },
            ).insert(
                (self.id(), i + 1),
                Flight { src: src.id(), at: j + 1, value: v@[1], group: None },
            ).insert(
                (self.id(), i + 2),
                Flight { src: src.id(), at: j + 2, value: v@[2], group: None },
            ).insert(
                (self.id(), i + 3),
                Flight { src: src.id(), at: j + 3, value: v@[3], group: None },
            ),
            final(th).stores() == old(th).stores(),
            old(th).carries(src.id(), j as int, take, v@[0]),
            old(th).carries(src.id(), j + 1, take, v@[1]),
            old(th).carries(src.id(), j + 2, take, v@[2]),
            old(th).carries(src.id(), j + 3, take, v@[3]),
        opens_invariants none
    {
        rt::cp_async16(self.ptr, i, src.ptr, j, take);
        Ghost::assume_new()
    }
}

// =====================================================================================
// 6. Host side: allocation and launch
// =====================================================================================
// None of the functions below is declared `opens_invariants none`, so Verus rejects a call
// of any of them from kernel code (`Kernel::body` and whatever it calls).

/// The device as the host sees it. A launch borrows it exclusively.
#[verifier::external_body]
pub struct Device {
    rt: rt::State,
}

impl Device {
    /// Identities of the buffers allocated through this handle.
    pub uninterp spec fn allocated(&self) -> Set<nat>;

    #[verifier::external_body]
    pub fn new() -> (d: Device)
        ensures
            d.allocated() == Set::<nat>::empty(),
    {
        Device { rt: rt::device_new() }
    }

    /// Allocate a global buffer. Buffer identities are unique: the new one differs from every
    /// buffer this handle allocated before.
    #[verifier::external_body]
    pub fn alloc(&mut self, len: u32) -> (b: Buf)
        ensures
            b.len() == len,
            !b.shared(),
            !old(self).allocated().contains(b.id()),
            final(self).allocated() == old(self).allocated().insert(b.id()),
            // Values on a grid (RFC 0006). An allocation does not change what the other buffers hold.
            forall|buf: nat, i: int|
                old(self).allocated().contains(buf) ==> #[trigger] final(self).mem(buf, i) == old(self).mem(buf, i),
    {
        rt::alloc(&mut self.rt, len)
    }

    /// Declare a `__shared__` array of `len` cells: every block of a launch gets its own
    /// instance.
    #[verifier::external_body]
    pub fn alloc_shared(&mut self, len: u32) -> (b: Buf)
        ensures
            b.len() == len,
            b.shared(),
            !old(self).allocated().contains(b.id()),
            final(self).allocated() == old(self).allocated().insert(b.id()),
            // Values on a grid (RFC 0006). An allocation does not change what the other buffers hold.
            forall|buf: nat, i: int|
                old(self).allocated().contains(buf) ==> #[trigger] final(self).mem(buf, i) == old(self).mem(buf, i),
    {
        rt::alloc_shared(&mut self.rt, len)
    }
}

// ---- Values (RFC 0005): what the host knows of the contents of global buffers ---------------
impl Device {
    /// Contents of the global buffer `buf` once everything that the host has queued so far has
    /// run (RFC 0017): the launches and the copies of one device run one after the other, in
    /// the order in which the host calls them, and a call may return before they have run.
    pub uninterp spec fn mem(&self, buf: nat, i: int) -> u32;

    /// Host to device, one cell (a stand-in for a copy of a slice). `v` is taken at the call.
    #[verifier::external_body]
    pub fn upload(&mut self, b: &Buf, i: u32, v: u32)
        requires
            old(self).allocated().contains(b.id()),
            !b.shared(),
            i < b.len(),
        ensures
            final(self).allocated() == old(self).allocated(),
            forall|buf: nat, j: int| #[trigger]
                final(self).mem(buf, j) == (if buf == b.id() && j == i {
                    v
                } else {
                    old(self).mem(buf, j)
                }),
    {
        rt::upload(&mut self.rt, b, i, v)
    }

    /// Device to host, one cell. Waits until everything queued before it has run.
    #[verifier::external_body]
    pub fn download(&self, b: &Buf, i: u32) -> (v: u32)
        requires
            self.allocated().contains(b.id()),
            !b.shared(),
            i < b.len(),
        ensures
            v == self.mem(b.id(), i as int),
    {
        rt::download(&self.rt, b, i)
    }
}

// ---- Queued copies (RFC 0017): host memory that a copy in the queue holds --------------------
// The device reads or writes the host's buffer at a moment that the host does not know, so from
// the call to the moment the copy has run the buffer is not the host's: `copy_in` and `copy_out`
// take it away, and `Queued::wait` gives it back. A buffer has one owner (neither type is `Copy`
// or `Clone`, and neither can be made by hand), so a program that touches a buffer in the queue
// is not Rust.

/// An array of cells in page-locked host memory.
#[verifier::external_body]
pub struct HostBuf {
    rt: rt::Host,
}

impl View for HostBuf {
    type V = Seq<u32>;

    uninterp spec fn view(&self) -> Seq<u32>;
}

impl HostBuf {
    #[verifier::external_body]
    pub fn len(&self) -> (n: u32)
        ensures
            n == self@.len(),
    {
        rt::host_len(&self.rt)
    }

    #[verifier::external_body]
    pub fn get(&self, i: u32) -> (v: u32)
        requires
            i < self@.len(),  // OBL[host-buffer: an index beyond the end of a host buffer]
        ensures
            v == self@[i as int],
    {
        rt::host_get(&self.rt, i)
    }

    #[verifier::external_body]
    pub fn set(&mut self, i: u32, v: u32)
        requires
            i < old(self)@.len(),  // OBL[host-buffer: an index beyond the end of a host buffer]
        ensures
            final(self)@ == old(self)@.update(i as int, v),
    {
        rt::host_set(&mut self.rt, i, v)
    }
}

/// A host buffer that a copy in the queue holds. Its view is what the buffer holds once the
/// copy has run.
#[verifier::external_body]
pub struct Queued {
    rt: rt::Ticket,
}

impl View for Queued {
    type V = Seq<u32>;

    uninterp spec fn view(&self) -> Seq<u32>;
}

impl Queued {
    /// Waits until the copy has run, and no longer (what was queued after it may still be
    /// running), and gives the buffer back. Does not return if the copy or anything queued
    /// before it failed.
    #[verifier::external_body]
    pub fn wait(self) -> (h: HostBuf)
        ensures
            h@ == self@,
    {
        HostBuf { rt: rt::queued_wait(self.rt) }
    }
}

impl Device {
    /// A page-locked host buffer of `len` cells.
    #[verifier::external_body]
    pub fn alloc_host(&self, len: u32) -> (h: HostBuf)
        ensures
            h@.len() == len,
    {
        HostBuf { rt: rt::alloc_host(&self.rt, len) }
    }

    /// Queue a copy of the whole of `h` to the cells of `b` from `at` on.
    #[verifier::external_body]
    pub fn copy_in(&mut self, h: HostBuf, b: &Buf, at: u32) -> (q: Queued)
        requires
            old(self).allocated().contains(b.id()),  // OBL[copy-buffer: a copy names a buffer that this device did not allocate]
            !b.shared(),  // OBL[copy-buffer: a copy between the host and a shared array]
            at + h@.len() <= b.len(),  // OBL[copy-bounds: a copy ends beyond the end of the buffer]
        ensures
            final(self).allocated() == old(self).allocated(),
            q@ == h@,
            forall|buf: nat, j: int| #[trigger]
                final(self).mem(buf, j) == (if buf == b.id() && at <= j < at + h@.len() {
                    h@[j - at]
                } else {
                    old(self).mem(buf, j)
                }),
    {
        Queued { rt: rt::copy_in(&mut self.rt, h.rt, b, at) }
    }

    /// Queue a copy of the cells of `b` from `at` on to the whole of `h`.
    #[verifier::external_body]
    pub fn copy_out(&self, b: &Buf, at: u32, h: HostBuf) -> (q: Queued)
        requires
            self.allocated().contains(b.id()),  // OBL[copy-buffer: a copy names a buffer that this device did not allocate]
            !b.shared(),  // OBL[copy-buffer: a copy between the host and a shared array]
            at + h@.len() <= b.len(),  // OBL[copy-bounds: a copy ends beyond the end of the buffer]
        ensures
            q@.len() == h@.len(),
            forall|k: int| 0 <= k < h@.len() ==> #[trigger] q@[k] == self.mem(b.id(), at + k),
    {
        Queued { rt: rt::copy_out(&self.rt, b, at, h.rt) }
    }
}

/// The run of `l` starts from the contents the device has: what a thread loads from a global
/// cell in block phase 0, before anybody stored to it, is what the host put there.
///
/// Values on a grid (RFC 0006). Second clause: so is the value that a cell nobody writes has for the
/// whole launch (`GridRun::stable`), which is how a contract names what all blocks load.
pub open spec fn starts_from(l: Launch, dev: Device) -> bool {
    &&& forall|buf: nat, i: int|
        dev.allocated().contains(buf) && !is_shared(buf) ==> #[trigger] l.run.at(buf, i, 0, 0) == dev.mem(buf, i)
    &&& forall|buf: nat, i: int|
        dev.allocated().contains(buf) && !is_shared(buf) ==> #[trigger] l.run.grid().stable(buf, i) == dev.mem(buf, i)
}

/// `k<<<1, bdim>>>(..)` with what the launch does to memory: ONE block, a kernel without
/// cluster barriers that declares its last block phase.
///
///  - The kernel's precondition is asked only of runs that start from the device's contents,
///    so it can speak about what the buffers hold (`l.run.at(buf, i, 0, 0)`).
///  - The run that took place is returned as a ghost value. For it the host knows the `step`
///    of every block phase, the last included (every thread proved `keeps_promise` at the
///    end of the body), and that the device now holds the memory after the last phase.
///    These are facts about this one run; nothing is said about a `Launch` value that the
///    host could build itself.
#[verifier::external_body]
pub fn launch_v<K: Kernel + Sync>(dev: &mut Device, k: &K, bdim: u32) -> (run: Ghost<Run>)
    requires
        0 < bdim <= 1024,  // OBL[launch: illegal block size]
        forall|l: Launch|
            l.gdim == 1 && l.bidx == 0 && l.bdim == bdim && l.cdim == 1 && starts_from(l, *old(dev)) ==> #[trigger] k.pre(
                l,
            ),  // OBL[launch-contract: the launch does not satisfy the kernel's precondition]
        footprint_within(*k, 1, 1, bdim as nat, old(dev).allocated()),  // OBL[launch-buffers: the footprint mentions a buffer that this device did not allocate]
        forall|l: Launch|
            l.gdim == 1 && l.bidx == 0 && l.bdim == bdim && l.cdim == 1 ==> (#[trigger] k.last_phase(l)) is Some
                && k.csched(l.cluster()).len() == 0,  // OBL[values-phases: the kernel does not declare its last block phase, or has cluster barriers]
    ensures
        final(dev).allocated() == old(dev).allocated(),
        ({
            let l = Launch { gdim: 1, bidx: 0, bdim: bdim as nat, cdim: 1, run: run@ };
            let last = k.last_phase(l).unwrap();
            &&& starts_from(l, *old(dev))
            &&& forall|bp: nat, buf: nat, i: int| bp <= last ==> #[trigger] step(*k, l, 0, bp, buf, i)
            &&& forall|buf: nat, i: int|
                final(dev).allocated().contains(buf) && !is_shared(buf) ==> #[trigger] final(dev).mem(buf, i)
                    == run@.at(buf, i, 0, (last + 1) as nat)
            // Values on a grid (RFC 0006). A cell that no thread may write is as it was. (It follows from
            // the steps, phase by phase; said here so that the host need not go through them.)
            &&& forall|buf: nat, i: int|
                final(dev).allocated().contains(buf) && !is_shared(buf) && never_writes(*k, l, buf, i)
                    ==> #[trigger] final(dev).mem(buf, i) == old(dev).mem(buf, i)
        }),
{
    rt::launch(&mut dev.rt, k, 1, bdim);
    Ghost::assume_new()
}

// ---- Values on a grid (RFC 0006): a launch of several blocks, with what it does to memory -------------

/// The launch as block `b` of the grid sees it.
pub open spec fn block_of(run: GridRun, gdim: nat, b: nat, bdim: nat) -> Launch {
    Launch { gdim, bidx: b, bdim, cdim: 1, run: run.block(b) }
}

/// What the host knows of one block `l` of a launch that took the device from `before` to
/// `after`:
///  - the block's view starts from the device's contents;
///  - the `step` of every one of its block phases, the last included;
///  - for a global cell that no OTHER block may store to, the device holds what the block's
///    view ends with. (For a cell that another block stores to, this block's view says
///    nothing about the device: ask that block.)
pub open spec fn block_ran<K: Protocol>(k: K, l: Launch, before: Device, after: Device) -> bool {
    let last = k.last_phase(l).unwrap();
    &&& starts_from(l, before)
    &&& forall|bp: nat, buf: nat, i: int| bp <= last ==> #[trigger] step(k, l, 0, bp, buf, i)
    &&& forall|buf: nat, i: int|
        after.allocated().contains(buf) && !is_shared(buf) && others_quiet(k, l, buf, i) ==> #[trigger] after.mem(buf, i)
            == l.run.at(buf, i, 0, (last + 1) as nat)
}

/// `k<<<gdim, bdim>>>(..)` with what the launch does to memory: a grid of blocks without
/// cluster dimensions, a kernel without cluster barriers that declares the last block phase
/// of every block (it may differ from block to block).
///
///  - The kernel's precondition is asked, for every block, of the runs that start from the
///    device's contents. Every block's view does (`Run::at`).
///  - The run of the launch is returned as a ghost value. Its blocks are `run@.block(b)` for
///    `b < gdim`, and for each of them the host knows `block_ran`, and the kernel's
///    precondition, which it proved for every run that starts so.
///  - A cell that no thread of the grid may write is as it was.
/// These are facts about the blocks of this one run; nothing is said about a `Launch` value
/// that the host could build itself, or about a block that the grid does not have.
#[verifier::external_body]
pub fn launch_grid_v<K: Kernel + GridProtocol + Sync>(dev: &mut Device, k: &K, gdim: u32, bdim: u32) -> (run: Ghost<GridRun>)
    requires
        0 < gdim,  // OBL[launch: illegal grid size]
        0 < bdim <= 1024,  // OBL[launch: illegal block size]
        forall|l: Launch|
            l.gdim == gdim && l.bidx < gdim && l.bdim == bdim && l.cdim == 1 && starts_from(l, *old(dev)) ==> #[trigger] k.pre(
                l,
            ),  // OBL[launch-contract: the launch does not satisfy the kernel's precondition]
        footprint_within(*k, gdim as nat, 1, bdim as nat, old(dev).allocated()),  // OBL[launch-buffers: the footprint mentions a buffer that this device did not allocate]
        forall|l: Launch|
            l.gdim == gdim && l.bidx < gdim && l.bdim == bdim && l.cdim == 1 ==> (#[trigger] k.last_phase(l)) is Some
                && k.csched(l.cluster()).len() == 0,  // OBL[values-phases: the kernel does not declare its last block phase, or has cluster barriers]
    ensures
        final(dev).allocated() == old(dev).allocated(),
        forall|b: nat|
            #![trigger block_of(run@, gdim as nat, b, bdim as nat)]
            b < gdim ==> block_of(run@, gdim as nat, b, bdim as nat).run.grid() == run@ && k.pre(
                block_of(run@, gdim as nat, b, bdim as nat),
            ) && block_ran(*k, block_of(run@, gdim as nat, b, bdim as nat), *old(dev), *final(dev)),
        forall|buf: nat, i: int|
            final(dev).allocated().contains(buf) && !is_shared(buf) && (forall|b: nat|
                b < gdim ==> never_writes(*k, #[trigger] block_of(run@, gdim as nat, b, bdim as nat), buf, i))
                ==> #[trigger] final(dev).mem(buf, i) == old(dev).mem(buf, i),
{
    rt::launch(&mut dev.rt, k, gdim, bdim);
    Ghost::assume_new()
}

/// Every buffer that the footprints of `k` mention, for a launch of `gdim` blocks of `bdim`
/// threads in clusters of `cdim` blocks, is in `bufs`.
pub open spec fn footprint_within<K: Protocol>(k: K, gdim: nat, cdim: nat, bdim: nat, bufs: Set<nat>) -> bool {
    forall|l: Launch, cp: nat, bp: nat, wp: nat, t: nat, buf: nat, i: int|
        #![trigger k.wr(l, cp, bp, wp, t, buf, i)]
        #![trigger k.rd(l, cp, bp, wp, t, buf, i)]
        l.wf() && l.gdim == gdim && l.cdim == cdim && l.bdim == bdim && k.pre(l) && t < bdim && (k.wr(
            l,
            cp,
            bp,
            wp,
            t,
            buf,
            i,
        ) || k.rd(l, cp, bp, wp, t, buf, i)) ==> bufs.contains(buf)
}

/// The same for the load footprint of distributed shared memory.
pub open spec fn remote_footprint_within<K: ClusterProtocol>(k: K, gdim: nat, cdim: nat, bdim: nat, bufs: Set<nat>) -> bool {
    forall|l: Launch, cp: nat, bp: nat, wp: nat, t: nat, rank: nat, buf: nat, i: int|
        #![trigger k.rd_remote(l, cp, bp, wp, t, rank, buf, i)]
        l.wf() && l.gdim == gdim && l.cdim == cdim && l.bdim == bdim && k.pre(l) && t < bdim && k.rd_remote(
            l,
            cp,
            bp,
            wp,
            t,
            rank,
            buf,
            i,
        ) ==> bufs.contains(buf)
}

/// `k<<<1, bdim>>>(..)`: launch ONE block of `bdim` threads running `k.body`.
///
/// The launch rules are the ONLY way a kernel body runs: only here are `Thread` handles
/// created, one per thread, each in the entry state `at_entry(*k)` with its own `tid < bdim`.
/// A launch
///  - shares `k` between its threads, so `K: Sync` (no single-threaded interior mutability);
///  - borrows the device exclusively and may touch only buffers of that device, so no other
///    launch overlaps it;
///  - cannot be issued by kernel code (see `Kernel::body`).
#[verifier::external_body]
pub fn launch<K: Kernel + Sync>(dev: &mut Device, k: &K, bdim: u32)
    requires
        0 < bdim <= 1024,  // OBL[launch: illegal block size]
        forall|l: Launch| l.gdim == 1 && l.bidx == 0 && l.bdim == bdim && l.cdim == 1 ==> #[trigger] k.pre(l),  // OBL[launch-contract: the launch does not satisfy the kernel's precondition]
        footprint_within(*k, 1, 1, bdim as nat, old(dev).allocated()),  // OBL[launch-buffers: the footprint mentions a buffer that this device did not allocate]
    ensures
        final(dev).allocated() == old(dev).allocated(),
{
    rt::launch(&mut dev.rt, k, 1, bdim)
}

/// `k<<<gdim, bdim>>>(..)`: launch a grid of `gdim` blocks of `bdim` threads, without cluster
/// dimensions (every block is a cluster of its own). All blocks run concurrently, so the
/// kernel must also satisfy the two-block obligation (`GridProtocol`).
#[verifier::external_body]
pub fn launch_grid<K: Kernel + GridProtocol + Sync>(dev: &mut Device, k: &K, gdim: u32, bdim: u32)
    requires
        0 < gdim,  // OBL[launch: illegal grid size]
        0 < bdim <= 1024,  // OBL[launch: illegal block size]
        forall|l: Launch| l.gdim == gdim && l.bidx < gdim && l.bdim == bdim && l.cdim == 1 ==> #[trigger] k.pre(l),  // OBL[launch-contract: the launch does not satisfy the kernel's precondition]
        footprint_within(*k, gdim as nat, 1, bdim as nat, old(dev).allocated()),  // OBL[launch-buffers: the footprint mentions a buffer that this device did not allocate]
    ensures
        final(dev).allocated() == old(dev).allocated(),
{
    rt::launch(&mut dev.rt, k, gdim, bdim)
}

/// `k<<<gdim, bdim>>>(..)` of a kernel with `__cluster_dims__(cdim, 1, 1)`: launch a grid of
/// `gdim` blocks of `bdim` threads in clusters of `cdim` consecutive blocks (block `b` has
/// rank `b % cdim` in cluster `b / cdim`). The blocks of a cluster can synchronise
/// (`Thread::cluster_sync`) and load from each other's `__shared__` arrays
/// (`Buf::read_remote`), so the kernel must satisfy the obligations of `ClusterProtocol`.
/// CUDA requires the grid size to be a multiple of the cluster size. The largest cluster
/// that a device supports is not modelled.
#[verifier::external_body]
pub fn launch_cluster<K: Kernel + ClusterProtocol + Sync>(dev: &mut Device, k: &K, gdim: u32, cdim: u32, bdim: u32)
    requires
        0 < gdim,  // OBL[launch: illegal grid size]
        0 < cdim && gdim % cdim == 0,  // OBL[launch: the grid size is not a multiple of the cluster size]
        0 < bdim <= 1024,  // OBL[launch: illegal block size]
        forall|l: Launch| l.gdim == gdim && l.bidx < gdim && l.bdim == bdim && l.cdim == cdim ==> #[trigger] k.pre(l),  // OBL[launch-contract: the launch does not satisfy the kernel's precondition]
        footprint_within(*k, gdim as nat, cdim as nat, bdim as nat, old(dev).allocated()),  // OBL[launch-buffers: the footprint mentions a buffer that this device did not allocate]
        remote_footprint_within(*k, gdim as nat, cdim as nat, bdim as nat, old(dev).allocated()),  // OBL[launch-buffers: the footprint mentions a buffer that this device did not allocate]
    ensures
        final(dev).allocated() == old(dev).allocated(),
{
    rt::cluster()
}

} // verus!
