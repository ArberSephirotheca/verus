# Notes: the WarpDRF paper (arXiv 2610.07541v2)

Area: "WarpDRF: The Unwritten Contract of GPU Warp Programming", Zheyuan Chen, Simon Kagle,
Tiago Cogumbreiro, Tyler Sorensen. arXiv:2610.07541v2 [cs.PL], 7 Oct 2026, 15 pages.

Source read: `2610.07541v2.pdf` (all 15 pages read as page
images, plus `pdftotext -layout` per page to stdout to cross-check every figure and table).

Conventions in these notes
- "(§3.2, p.6)" = section and PDF page of the paper.
- Text inside double quotes is verbatim from the paper (line-break hyphens removed).
- Lines starting with **[READER]** are my own observations / inferences, NOT statements of the paper.
- The formal displays are the grammar (Figure 3) and the MemDRF formula (§3.2); the reference
  semantics, the conformance notion, SSO and the proof are given in prose. Figures 1, 2, 4, 5 are
  code examples; Tables 1-5 are data.

Page map
| Page | Content |
|---|---|
| 1 | Abstract; §1 Introduction |
| 2 | Figure 1; §1 cont.; §1.1 (Defining the contract / Testing implementations / Checking kernels) |
| 3 | §1.1 end, Contributions; §2.1 Execution Hierarchy and Synchronization Scopes; §2.2 Divergence and Collective Participation |
| 4 | Table 1; §2.3 Why Memory DRF Is Insufficient; Figure 2 |
| 5 | §3 intro; §3.1 The WarpDRF Language; Figure 3; "Correspondence to real languages" |
| 6 | §3.1 "Reference semantics"; §3.2 The Contract; §3.3 The Guarantee (start) |
| 7 | Theorem 3.1; "Instantiating conformance"; Spec too weak; Figure 4; SSO; Theorem 3.2; Rocq sentence; proof outline (start) |
| 8 | Proof outline (end); §3.4 Instantiating Configurations; §4 intro |
| 9 | §4.1; Table 2; §4.2; §4.3 (start) |
| 10 | §4.3 cont.; Figure 5; §4.4 WarpDRF: All or Nothing |
| 11 | Table 3; §4.4 end; §5; §5.1 WarpDRF-Faial; §5.2 (Data selection) |
| 12 | Table 4; Table 5; §5.2 cont.; §6 Related Work (start) |
| 13 | §6 cont.; §7 Conclusion; Acknowledgments; refs [1]-[8] |
| 14-15 | refs [8]-[47] |

---------------------------------------------------------------------------------------------------

## 0. Gist in the paper's own words

- Abstract (p.1): "We present WarpDRF, the first abstract warp programming model to make this contract
  precise, with participation rules parameterized by reconvergence guarantees and per-primitive
  requirements so that instantiations match different GPU languages. We prove (formalized in Rocq)
  that a kernel satisfying WarpDRF executes every warp primitive with the participants the reference
  semantics assigns and produces the same results, so a programmer can reason in the reference
  semantics alone."
- §1.1 (p.2): "WarpDRF is a simplified execution model that hides low-level detail such as lockstep
  execution and independent thread scheduling, replacing it with two dependent conditions on memory
  ordering and warp primitive participation. We do not capture any one language in full, but target a
  pragmatic subset that maps straightforwardly onto CUDA, HIP, HLSL, Metal, and SPIR-V."
- §1.1 (p.2): "A kernel satisfies WarpDRF when two conditions hold in its reference execution for
  every input. First, conflicting memory accesses must be ordered, and warp primitives can optionally
  be set to provide that ordering. Second, every dynamic execution of a warp primitive, which we call
  an instance, has an unambiguous set of participants, ranging from all threads in the warp to any
  valid subset. The conditions are dependent, since a primitive orders memory only for its
  participants."
- Why the participant set matters (§1, p.1): "The participant set in turn determines both the value
  the primitive returns and which threads the primitive orders. Because the returned value may decide
  subsequent control flow, and hence subsequent participant sets, the functional behavior of a
  primitive and the orderings the primitive establishes cannot be treated separately."

## 1. Terminology fixed by §2 (pp.3-4)

- "We use block and warp for these concepts" (thread block / threadgroup / workgroup -> *block*;
  warp / wavefront / SIMD-group / subgroup -> *warp*). (§2.1, p.3)
- "We use warp primitive as an umbrella term for two categories. A warp collective, such as a shuffle,
  ballot, reduction, or cooperative matrix instruction, exchanges or combines values across threads.
  A warp barrier waits for participating threads and may provide warp-scoped memory ordering."
  (§2.1, p.3)
- Memory scopes: "Registers are private to a thread, shared or workgroup memory is addressable within
  a block, and global memory is addressable device-wide." (§2.1, p.3)
- Block barrier: "A block barrier such as __syncthreads() coordinates the threads in one block and
  orders their relevant memory accesses." Warp barrier: "A memory-ordering warp barrier such as
  __syncwarp() has narrower scope: it coordinates and orders accesses only among threads of one warp.
  It cannot establish ordering between different warps, even when they belong to the same block
  [24, 39]." (§2.1, p.3)
- Participation and memory ordering are separate effects (§2.1, p.3): "Shuffles, ballots, and
  reductions in CUDA and HIP, their Metal SIMD-group counterparts, and SPIR-V group-nonuniform
  operations exchange or aggregate register values but do not by themselves order accesses to shared
  or workgroup memory. In particular, the _sync suffix on CUDA and HIP collectives identifies
  participating threads; it does not turn the collective into a memory barrier [1, 5, 24, 39]."
  "WarpDRF therefore treats these warp collectives as participation events rather than memory
  boundaries. Only barriers with documented memory semantics provide scoped memory ordering."
- Primitive instance (§2.2, p.3): "One source-level warp primitive may execute multiple times, for
  example when it appears in a loop or a repeated function call. We call each execution a primitive
  instance. Each instance has its own participant set, and a collective's result depends on both
  those participants and the values they supply. Threads reaching the same source location through
  different loop iterations or calls therefore need not belong to the same instance."
- Cooperative matrix (§2.2, p.3): "CUDA WMMA requires all threads in a warp to execute each operation,
  while SPIR-V requires all invocations in the cooperative-matrix scope to be active or none [24, 39].
  Neither specification assigns portable semantics to execution by a proper subset, which motivates
  WarpDRF's fully convergent contract."

### Table 1 (p.4), verbatim
Caption: "Selected specification-level participation rules for warp-scoped primitives [1, 5, 22, 24,
39]. An explicit mask selects participants for one primitive; it does not provide a general
reconvergence guarantee."

| Model | Primitive class | Participants | Divergent-control guarantee |
|---|---|---|---|
| CUDA | Masked collectives | Calling threads named by one consistent mask | Disjoint masks may execute divergently; every non-exited named thread must reach the same intrinsic with the same mask |
| HIP | Cross-thread _sync collectives | Active calling threads named by one consistent 64-bit mask | Every active named thread must execute the same collective with the same mask |
| Metal | SIMD-group collectives | Active threads | Results range over the active threads at the dynamic call |
| SPIR-V | Group-nonuniform operations | Invocations in the same scope-restricted dynamic instance | Structured merges can restore uniform flow; MaximallyReconvergesKHR further constrains dynamic grouping |
| CUDA, Metal, SPIR-V | Cooperative matrix | Complete warp, SIMD-group, or matrix scope | Uniform execution is required |

### §2.3 "Why Memory DRF Is Insufficient" (p.4) and Figure 2
Figure 2 (verbatim; two-thread warp, "assuming barriers permit partial participation and the threads
rejoin after the conditional"):
```
Initial: g[0] = g[1] = 0;
1 g[tid] = tid + 1;
2 if (tid == 0) {
3     warp_sync();          // A: thread 0.
4     local = g[1];
5 }
6 warp_sync();              // B: threads 0 and 1.
7 local2 = g[1 - tid];
```
- "The array g is shared, while local and local2 are local variables of each thread."
- "A supplies no memory ordering between these threads, because thread 1 does not participate. Both
  accesses precede B, so B does not order them either: the write and read race."
- "A memory-race analysis must therefore determine the group before using a warp primitive to order
  accesses."
- "Reconvergence determines the group at B; it does not itself provide B's memory ordering."
- Fix: "Removing A and moving B immediately after the initial writes, before the conditional, orders
  every conflicting write-read pair. The branch can remain divergent ... The moved B also runs in
  warp-uniform control, so its group no longer depends on reconvergence. The original A runs with
  only part of the warp, which is invalid if the primitive requires full-warp participation."
- Non-ordering primitives too: "a collective reached by only part of a warp can be memory-race-free
  while producing a register value that depends on how the threads are grouped."
- The full-warp rule, stated informally (p.4): "WarpDRF establishes a portable fully convergent domain
  by requiring every executed warp primitive to include the complete warp. This rule captures a
  common kernel idiom rather than requiring the whole kernel to be uniform: threads may compute
  different operands and take different paths between primitives, but invoke each warp primitive in
  warp-uniform control."

---------------------------------------------------------------------------------------------------

## 2. The WarpDRF language (§3.1, p.5)

### 2.1 Figure 3, verbatim (p.5)
```
n ∈ Int   x ∈ Var   a ∈ Arr   f ∈ Fun   p ∈ Prim
ord : Prim → {sync, nosync}          orders memory?
req : Prim → {full, any}             participant constraint

e ::= n | x | tid | e ⊕ e | f(e, ..., e)

s ::= x := e                          local assignment
    | x := a[e] | a[e] := e           memory access
    | [x :=] p(e, ..., e)             warp primitive
    | if e then s else s              conditional
    | switch e { n ⇒ s, ... }         multiway branch
    | while e do s                    loop
    | s ; s | skip | break | return   sequencing, exit
```
Caption: "The WarpDRF language. Here tid is the linearized thread identifier, ⊕ ranges over integer
arithmetic and comparisons, and a primitive's result binding is optional."

### 2.2 What the language keeps / abstracts (p.5)
- "It retains the three features relevant to the contract: memory accesses, warp primitives, and
  structured control flow whose conditions may evaluate differently across threads."
- Values: "Scalar values are integers, and any other pure thread-local computation is an uninterpreted
  function f: calls to the same f with equal arguments produce equal results, and the semantics
  assumes no other property. This represents operations such as floating-point arithmetic without
  defining their numerical behavior, keeping the formalization focused on participation, memory
  ordering, and control flow."
- Primitives are abstract: "A call to p denotes a warp primitive and optionally returns a value. Given
  a set of participants, which the reference semantics defines, its result is an uninterpreted
  function over the values those participants provide."
  - The only interpreted primitive in the paper is the test probe `wave_count_bits`: "a warp primitive
    of the WarpDRF language that returns the number of threads participating in it" (§4.1, p.9).
    (Figure 5's CUDA rendering calls it `warp_count(true)`.)

### 2.3 Per-thread vs shared state
- Per-thread: variables `x ∈ Var` ("local assignment"), `tid`, the thread's remaining code. The proof
  outline (p.8) names the per-thread state as "thread code and local values".
- Shared: arrays `a ∈ Arr`; "Every array read or write produces an event recording its thread,
  location, and access mode, either read or write." (§3.2, p.6)
- Per-warp bookkeeping of the semantics: the set of dynamic blocks and the thread set of each
  (see §3 below).

### 2.4 Configuration C (p.5), verbatim
"Languages and devices differ, so our formalism is parameterized by a configuration C that aims to
capture those differences. A configuration supplies:
- the warp width, which is 32 on many systems, famously NVIDIA, but can be any number; some devices
  are as large as 128;
- ord(p), whether a primitive p orders memory among its participants;
- req(p), which participant sets are legal for p; and
- how participation is defined under divergence."

Examples given: "In CUDA, __shfl_sync only exchanges values and has ord(p) = nosync, whereas
__syncwarp has ord(p) = sync. Tensor core operations have req(p) = full, requiring every thread in the
warp, while shuffles and votes may be called with a partial group. The last item is the least
settled: SPIR-V's optional MaximallyReconvergesKHR mode requires reconvergence according to its
structured rules, whereas CUDA provides no analogous general guarantee, which we investigate
empirically in Section 4.3."

### 2.5 Structured-control-flow assumption and exclusions (p.5), verbatim
- "Following SIMT-Step, the language assumes structured control flow with explicit merge points [10];
  unstructured control flow is outside this formalization. None of the 64 CUDA source files
  contributing the 479 kernels in our study uses goto, so this restriction excludes no source-level
  control flow encountered in that evaluation."
- "Atomics, asynchronous copies, and cross-block synchronization are also outside the language. These
  features occur in only six of the 479 kernels, none of which uses a warp primitive, so they exclude
  no kernel from the 95-kernel evaluation set. Prior work shows how relaxed GPU atomics can be
  incorporated into a data-race-freedom model [42]; we leave that extension to future work."
- Bitmasks: "CUDA and HIP further allow a call to name its participants with a bitmask. We do not
  model bitmasks, since no other language supports them; in practice the value passed is frequently
  __activemask(), which reports whichever threads control flow has already brought to the call rather
  than requiring a particular set."
- Scope disclaimer: "Our language is intentionally small and general. Given the subtle differences
  between real GPU languages, we do not present it as a complete formalization of any one of them, but
  it covers the constructs used by many impactful kernels (Section 5.2). The mapping is most direct
  for SPIR-V, Metal, and HLSL: array accesses become loads and stores, a warp corresponds to a
  subgroup or SIMD-group, and primitive calls become the corresponding subgroup operations."
- `switch` is a first-class construct on purpose: "Figure 3 therefore represents switch directly
  rather than translating it into nested conditionals." (§3.4, p.8; reason: SPIR-V OpSwitch grouping
  freedom, see §5.1 below.)

---------------------------------------------------------------------------------------------------

## 3. Reference semantics (§3.1, p.6), verbatim

- Starting point: "We adopt the bulk-synchronous, block-level semantics used by earlier GPU analysis
  tools [8, 12, 32]: one thread runs until it reaches a barrier, then another runs until it reaches a
  barrier, and the barrier is released once every thread has arrived. There is no interleaving, only a
  sequentialized execution of barrier intervals. WarpDRF derives participation from control flow
  rather than from a declaration and extends this semantics to warps by replacing block barriers with
  the participants of a warp primitive."
- Dynamic blocks: "we borrow dynamic basic blocks [10], which lift SPIR-V's notion of a dynamic
  instruction instance [23] to a basic block: each execution of a basic block creates a new dynamic
  block, and a dynamic block is executed by a group of threads rather than by one. The entry point of
  the program is a dynamic block executed by all threads, and a branch creates dynamic blocks executed
  by the threads that take the same path."
- **Participation rule** (the single rule; verbatim): "If a warp primitive occurs in a dynamic block
  executed by the thread set T, and C permits that primitive to occur there, then its participants
  are T. Distinct loop iterations and repeated calls produce distinct dynamic blocks, so threads that
  reach the same source location by different paths are not grouped automatically. Section 4.4 tests
  this behavior."
- Schedule: "The reference semantics therefore picks threads in turn and runs each until it reaches a
  warp primitive, updating the set of dynamic blocks as it goes. A primitive is released once all of
  its participants have arrived, which the semantics cannot determine until the paths of the remaining
  threads are resolved. Threads are picked in a fixed order, so a kernel has exactly one reference
  execution for a given input."
- Memory in the reference: writes take effect immediately ("the reference memory, in which a write
  takes effect at once", proof outline, p.8).
- Relation to "textual alignment" [21]: "Prior work describes correct use of block barriers with
  notions such as textual alignment [21], which asks that every thread reach the same barrier in the
  same loop iteration. To extend that idea to warps we borrow dynamic basic blocks".
- §4.1 (p.9) restates the oracle: "execute each thread in turn, switching at a warp primitive and
  releasing it once all its participants arrive. The interpreter creates a dynamic execution graph
  that tracks dynamic blocks, similar to SIMT-Step [10], and updates each block's participation list
  as threads branch."

Properties of the reference semantics that matter downstream
- Deterministic: exactly one reference execution per input (fixed thread order).
- No interleaving between primitives: each thread runs alone up to its next warp primitive.
- A primitive instance is a joint step of the dynamic block's whole thread set T.
- "Input" = initial array contents plus launch configuration (§4.1: "A test is a WarpDRF dialect
  module and a launch configuration giving the number of threads and the warp width. It initializes
  arrays that contain values for the test.").

---------------------------------------------------------------------------------------------------

## 4. The contract (§3.2, p.6) — verbatim

Framing: "WarpDRF states its conditions over the reference semantics rather than over the executions
a target system may produce. Classic DRF is stated the same way: a program is data-race-free if no
sequentially consistent execution has a race, and a guarantee then transfers that reasoning to real
implementations. Both conditions are properties of the kernel. First, conflicting memory accesses
must be ordered. Second, every warp primitive must run with a group that the configuration C
guarantees. The second condition is new. Without it a kernel could rely on a grouping that C leaves
open, and a target system free to group threads differently would change either the memory ordering
or the result of a primitive."

Definitions:
- "Write E for the reference execution of a kernel on a given input, and let M_E be the memory events
  in E. Every array read or write produces an event recording its thread, location, and access mode,
  either read or write. Every executed warp primitive has the participant set determined by its
  dynamic block, as defined in Section 3.1."
- **Happens-before**: "The happens-before relation hb_E is transitive, and contains each thread's
  program order and the ordering added by warp primitives with ord(p) = sync, which applies only among
  that primitive's participants."

**Condition 1: memory DRF.** "Two events in M_E conflict when they come from different threads, access
the same location, and at least one is a write. An execution is memory-data-race-free when every
conflicting pair is ordered:
```
MemDRF(E) ≜ ∀ e, f ∈ M_E.  conflict(e, f) ⇒ e hb_E f ∨ f hb_E e.
```
This is the standard DRF condition. WarpDRF changes neither the definition of a conflict nor the
requirement that conflicts be ordered. Its effect on this condition is that ordering from a warp
primitive applies exactly to that primitive's participants."

**Condition 2: unambiguous participation.** "Participation is unambiguous when every warp primitive in
the reference execution has a participant group that C guarantees, and that group satisfies the
primitive's constraint req(p). Which groups those are depends on the configuration; Section 3.4
defines a portable complete-warp case and language-specific cases that admit partial participation."

**Combining the conditions.** "A kernel satisfies WarpDRF for configuration C when its reference
execution is memory-data-race-free and its participation is unambiguous. The two conditions are
dependent: hb_E is built from warp primitives, so the memory condition cannot be evaluated until
participation is settled. Even for a primitive that does not order memory, participation still
matters, because changing the group can change the primitive's result."
(Quantification over inputs is in §1.1, p.2: "when two conditions hold in its reference execution for
every input".)

**[READER]** Figure 4's kernel (p.7) shows that "participation" is semantic, not syntactic: the guard
`r == 0` depends on a shared-memory read `r = g[0]`, and the paper states "The kernel satisfies both
conditions in either configuration" because in the reference execution both threads read 0.

---------------------------------------------------------------------------------------------------

## 5. Configurations (§3.4 p.8, §4.2 p.9)

§3.4 opening (verbatim): "The contract does not change from one target system to another; the
configuration does. Two choices dominate an instantiation. One is per primitive: which operations
order memory among their participants, and which require the complete warp. The other is
reconvergence: which join points bring threads back together, and therefore which divergent regions
may contain a primitive that runs with a partial group."

### 5.1 SPIR-V (partially convergent) — §3.4, p.8
- "Our partially convergent SPIR-V configuration requires an entry point to declare the optional
  MaximallyReconvergesKHR execution mode. For such an entry point, SPIR-V requires invocations to
  reconverge according to the extension's structured rules [22]. These rules fix selection and loop
  merges as well as loop continue targets. OpSwitch retains additional freedom: invocations with the
  same selector remain together, while invocations with different selectors that reach the same case
  may or may not be grouped together."
- "Among primitives, SPIR-V's cooperative matrix operations are the ones with req(p) = full: they
  require every invocation in the matrix scope, which for the physical warps WarpDRF considers is the
  complete warp."

### 5.2 CUDA and HIP (fully convergent, "portable") — §3.4, p.8
- "As Section 3.1 notes, we do not model bitmasks. Our tests pass __activemask(), which queries the
  participants dynamically and so corresponds more closely to the SPIR-V mapping. In pilot experiments
  we could not find any reconvergence rule that reliably gave unambiguous participation for primitives
  with partial groups. We regard this as a serious problem with __activemask(). Code that uses it to
  group a partial warp may work today, but we did not observe any rule that says it will keep
  working."
- "Despite these surprisingly unconstrained behaviors around __activemask(), one rule did hold
  empirically, even if we could not find it stated in the CUDA specification. At a join point where
  every thread of the warp reconverges, all reliably participate in a subsequent primitive. This
  configuration is weaker than the SPIR-V one and is therefore portable: requiring every primitive to
  run with the complete warp leaves nothing for a reconvergence policy to disagree about."
- "SPIR-V and CUDA therefore give two configurations worth testing broadly, which Section 4 does.
  Section 5.1 then implements the portable one, which that testing shows to be empirically valid for
  CUDA, in the Faial race checker."

### 5.3 The three named configurations (§4.2, p.9), verbatim
"We instantiate three configurations. Two are derived in Section 3.4. The third, FMR, is stronger than
any language guarantees, and we include it to observe whether modern deployments fail it. Each
configuration names the dynamic blocks in which a primitive has a guaranteed participant set.
- FMR (full maximal reconvergence). Every dynamic block, so a primitive inside a divergent region runs
  with exactly the threads that branched into it.
- SMR (SPIR-V maximal reconvergence). Every dynamic block except at switch, where invocations that
  reach a common case through different selectors need not be grouped.
- CUDA. Only the dynamic blocks executed by the complete warp.

FMR is strictly stronger than SMR, which is strictly stronger than CUDA, so CUDA represents the most
portable semantics, but also the least flexible, allowing no calls to non-uniform warp primitives."

Restated as placement rules (p.9): "FMR allows warp primitives anywhere in the program, as they would
be unambiguous. SMR allows them in all cases except for join nodes in switch statements. CUDA allows
them only in nodes with full warp participation. Furthermore, because our configurations are totally
ordered, the conformance tests are simply subsets of each other."

Summary table (assembled from §3.4, §4.2, §4.3; empirical column from Table 3)

| Config | Paper's other names | Guaranteed dynamic blocks | Spec basis | Empirical conformance (16 pairs) |
|---|---|---|---|---|
| CUDA | "fully convergent", "portable", "complete-warp case", "weakest" | only blocks executed by the complete warp | none found in CUDA docs ("an empirically tested model") | 16/16 |
| SMR | "partially convergent SPIR-V configuration" | every block except join nodes of `switch` | SPIR-V with `MaximallyReconvergesKHR` [22] | 14/16 (both NVIDIA CUDA pairs fail) |
| FMR | "full maximal reconvergence" | every block | "stronger than any language guarantees" | 10/16 |

"stronger" in the paper = platform guarantees more groups = more kernels satisfy Condition 2.

---------------------------------------------------------------------------------------------------

## 6. The guarantee (§3.3, pp.6-8)

### 6.1 Informal statement (p.6)
"The guarantee is the classic DRF one [3]: a kernel that satisfies WarpDRF produces the same reads and
the same final memory on a target system as it does in the reference semantics, so a programmer can
reason in the reference semantics alone. Earlier GPU semantics establish analogous agreement between
lockstep and interleaving executions for race-free kernels [12, 27]."

### 6.2 Conforming target (pp.6-7), verbatim
"The novel component of WarpDRF is that participation must be settled before the memory argument can
run. A target system is conforming when it behaves as its configuration C describes, does not let a
primitive instance take effect until every thread that may still reach it has arrived or taken a path
that excludes it, provides the ordinary DRF guarantee with warp primitives supplying the
synchronization edges among their participants, and preserves the specified behavior of operations
under compilation. The last two are standard."

So conformance = four clauses: (1) behaves as C describes; (2) the waiting rule; (3) ordinary DRF
guarantee with warp primitives as sync edges among participants; (4) compilation preserves specified
behaviour of operations.

### 6.3 Theorem 3.1 (p.7), verbatim
"Theorem 3.1 (WarpDRF guarantee). If a kernel satisfies WarpDRF for configuration C, then on a
conforming target system it executes each warp primitive with the participants that the reference
semantics assigns, and produces the same reads and the same final memory as the reference execution."

"The theorem does not require every participant group to be a complete warp. If C enables maximal
reconvergence in SPIR-V, the theorem covers the partial groups guaranteed by that mode, provided the
reference semantics determines those groups."

"Theorem 3.1 is stated against conformance, a property we require of a target, not one we establish.
Before outlining a proof we therefore fix a base semantics, instantiating conformance with a concrete
warp execution model. SIMT-Step provides a family of such models for a single warp, totally ordered
by strength, where a stronger model restricts when a primitive may execute and therefore admits fewer
executions [10]. We examine two members of this family. The first is too weak to support WarpDRF, and
the next strongest is sufficient."

### 6.4 Memory model used for the base semantics: "delayed visibility" (p.7)
"Both use the same memory model, which we deliberately make weak. Following GPUVerify, a write stays
private to its thread until that thread participates in a memory-ordering primitive, and an execution
aborts as soon as it races [8]. We call this delayed visibility."

### 6.5 Spec (speculative subgroup operations) is too weak (p.7), Figure 4
"The weaker of the two is speculative subgroup operations (Spec), which executes a primitive with the
threads currently known to participate, speculating that no additional threads will join."
Figure 4 (verbatim; threads 0 and 1 form the complete warp; `warp_sync` orders memory among its
participants):
```
Initial: g[0] = 0;
1 int r = g[0];
2 if (r == 0) {
3     warp_sync();
4     if (tid == 0)
5         g[0] = 1;
6 }
```
- Reference execution: `R0(0), R1(0), S({0,1}), W0(1)`. "Thread 0 waits until thread 1 has decided
  whether to join, so both read 0 and both participate. The only cross-thread conflict is thread 1's
  read against thread 0's write, and the primitive orders it. The kernel satisfies both conditions in
  either configuration."
- Spec also permits `R0(0), S({0}), W0(1), R1(0)`: "thread 0 executes the primitive alone while thread
  1 has not yet decided, then writes 1. That write is still private, so thread 1 reads 0, and the
  primitive did not include thread 1, so nothing orders the write before the read. The two race and
  the execution aborts. ... A kernel that satisfies both conditions can have a Spec execution that
  races and forms a group the reference never assigns. Therefore Spec does not provide a sound base
  semantics for WarpDRF."

### 6.6 SSO (synchronous subgroup operations) (p.7), verbatim
"The next strongest model is synchronous subgroup operations (SSO). An instance executes only when
every thread that may still reach it is already waiting there. Deciding which threads those are is
the delicate part of the semantics: the test inspects both arms of an unresolved branch and the
relevant loop iterations, and it does not predict the result of a future read. The rule constrains
only the moment at which a primitive executes. Between primitives, threads advance independently and
in any order, so SSO is far weaker than lockstep and admits the fine-grained interleaving that
independent thread scheduling exposes. SSO is nonetheless strong enough to support WarpDRF, and it
remains strong enough under delayed visibility."

### 6.7 Theorem 3.2 (p.7), verbatim
"Theorem 3.2 (SSO supports WarpDRF). Fix an input to a single-warp kernel whose reference execution
terminates and satisfies both WarpDRF conditions, for either the fully convergent or the partially
convergent configuration. Then no SSO execution with delayed visibility races, and every terminating
one assigns the same participants to each instance, returns the same reads to each thread, and
produces the same final memory as the reference."

### 6.8 What is mechanized in Rocq — every statement the paper makes
- p.7, right after Theorem 3.2: "We mechanize the theorem in Rocq, covering structured loops, early
  exits, primitive arguments and results, and both choices of ord(p)."
- Abstract (p.1): "We prove (formalized in Rocq) that a kernel satisfying WarpDRF executes every warp
  primitive with the participants the reference semantics assigns and produces the same results".
- §1.1 (p.2): "We formalize the proof in Rocq over SIMT-Step's synchronous subgroup operations (SSO)
  [10], in which threads advance independently and a primitive waits for every thread that may still
  reach it."
- Contributions (p.3): "a guarantee, formalized in Rocq, that satisfying kernels match the reference
  semantics."

Assumptions / scope of the mechanized statement (all from Theorem 3.2's text):
1. single-warp kernel;
2. the reference execution terminates;
3. the reference execution satisfies both conditions;
4. configuration is the fully convergent or the partially convergent one;
5. target = SSO execution with delayed visibility;
6. conclusions: (a) no SSO execution races; (b) every *terminating* SSO execution agrees with the
   reference on participants per instance, reads per thread, final memory.

### 6.9 Proof outline (pp.7-8), condensed with the load-bearing sentences verbatim
"Fix a finished reference execution for the input, which condition 1 makes memory-data-race-free. The
argument matches any SSO execution with delayed visibility against it, in two parts."
1. Rearrangement: "An action enabled in a state remains enabled after a different action runs, because
   a thread excluded from an instance cannot become one of its participants later. Two adjacent
   independent actions can then be exchanged without changing any recorded event, where reference
   memory DRF rules out the case that would otherwise block the exchange, a conflicting pair of
   accesses with nothing between them to order it. Together these move any action enabled at the start
   to the front, so any finite target prefix can be matched by a permutation of the reference
   execution."
2. Delayed visibility vs reference memory: "Let logical memory be the result of applying every pending
   write to shared memory in issue order. We induct over target steps, maintaining that the two
   executions agree on thread code and local values, that logical memory agrees with reference memory
   at every address, and that all pending writes to one address belong to a single thread. The key
   fact is that a pending write cannot conflict with another thread's access before its author
   participates in a memory-ordering primitive, and this follows from reference DRF alone. Read
   agreement therefore follows from the reference being race-free, and we never assume that the target
   is race-free. Primitive readiness, participants, and arguments depend only on thread code and local
   values, so they agree as well, and the joint step returns the same result to each participant."
3. Combination: "No target execution races, because its events match those of a prefix of a memory-DRF
   reference execution, so none aborts. The waiting rule gives each instance the participants the
   reference assigns, which condition 2 places among the groups C guarantees. Publishing the remaining
   pending writes at termination makes the final memories agree."

---------------------------------------------------------------------------------------------------

## 7. Section 4: testing implementations (pp.8-11)

### 7.1 Method (§4 intro, §4.1)
- "WarpDRF's guarantee requires a conforming target system. We ask if a system conforms, focusing on
  participation, the novel component of WarpDRF and the property languages document the least. ...
  The oracle is efficient to compute because WarpDRF has a single output for a given input; there is
  no need to enumerate interleavings." (§4, p.8)
- "we implement the language of Section 3.1 as the WarpDRF MLIR dialect. Its operations are the memory
  accesses, warp primitives, and structured control flow of Figure 3. This dialect could be used as
  the foundation for more analysis, but for now we use it for conformance testing." (§4.1, p.9)
- Raisers to target languages; "The GLSL path emits a shader embedded in an Amber script, which Amber
  compiles to SPIR-V and executes through Vulkan. We note that HLSL does not have a mapping to
  synchronizing warp primitives; however, our tests only deal with participation, so it does not
  impact this investigation." (§4.1, p.9)
- Launch: "For each target, we launch exactly one complete warp: if the target warp width is W, the
  launch contains W threads. As in SIMT-Step, we obtain W from the target rather than fixing one width
  for every device [10]." (§4.1, p.9)
- Observation: `wave_count_bits`; "Every thread calls it and stores the result at an array index no
  other thread writes. The resulting array of counts is what we compare ... Such a mismatch is a
  difference in participation, the second condition of WarpDRF" (§4.1, p.9). So only Condition-2
  conformance is tested, not memory ordering.
- "The oracle interpreter implements FMR, the strongest configuration. However, conformance does not
  test if participation is stronger than required, only if it is not weaker. Thus, we do not need to
  implement ambiguous warp primitive semantics. Instead, conformance testing can be instantiated over
  FMR by constraining where warp primitives are allowed." (§4.2, p.9)
- Generator: "It emits conditionals, loops, switch statements, function calls, and early exits. Some
  conditional expressions are intentionally statically obvious, so that the compiler would attempt to
  flatten loops. Other conditionals cannot be known by the compiler, since they depend on input arrays
  that are set to specific values. Branches are set to be uniform or divergent at random. The
  generator at all times tracks the dynamic execution graph and places warp primitives ... at random
  places allowed by configuration C." (§4.2, p.9)

### 7.2 Table 2 (p.9), verbatim
| Parameter group | Setting |
|---|---|
| Test campaign | 10,000 tests per configuration; seeds 0-9,999 |
| Launch | One complete warp, W × 1 × 1; W ∈ {16, 32, 64} is queried from the target |
| Control-flow bounds | Nesting depth ≤ 3; loop trips 1-4; switch cases 2-4 |
| Helper bounds | Control nesting ≤ 3; call nesting ≤ 2; at least 3 control operations |
| Generation probabilities | 0.3 each for break/continue, post-switch primitive, divergent helper call, switch-before-helper, and nested-helper loop |
| Conditions | Thread-ID expressions or uniform-random input arrays |

### 7.3 Table 3 (p.11): mismatches out of 10,000 tests per configuration
Caption: "A column places warp primitives only where that configuration guarantees a participant set,
so a system conforms to a configuration when that cell and every cell to its left are green. ... The
-O0 row is an additional compiler configuration; the other rows cover 16 device/backend pairs."

| Device | Backend | CUDA | SMR | FMR |
|---|---|---|---|---|
| Intel Arc A770 | GLSL/Amber | 0 | 0 | 0 |
| Intel UHD 770 | GLSL/Amber | 0 | 0 | 0 |
| Mali G710 | GLSL/Amber | 0 | 0 | 0 |
| NVIDIA RTX 4070 | GLSL/Amber | 0 | 0 | 4,810 |
| NVIDIA RTX 4070 | CUDA | 0 | 747 | 1,431 |
| NVIDIA RTX 4070 | CUDA, -Xcicc=-O0 (extra row) | 0 | 0 | 470 |
| AMD RX 7900 XT | GLSL/Amber | 0 | 0 | 0 |
| AMD RX 7900 XT | HIP | 0 | 0 | 0 |
| Jetson T5000 (Thor) | CUDA | 0 | 747 | 1,438 |
| PowerVR DXT-48-1536 | GLSL/Amber | 0 | 0 | 24 |
| Apple M4 | Metal | 0 | 0 | 0 |
| Apple M1 | Metal | 0 | 0 | 0 |
| Samsung Xclipse 940 | GLSL/Amber | 0 | 0 | 0 |
| NVIDIA RTX 4070 Laptop | HLSL/DirectX | 0 | 0 | 870 |
| Intel Raptor Lake-S Mobile | HLSL/DirectX | 0 | 0 | 0 |
| Qualcomm Adreno X1-85 | GLSL/Amber | 0 | 0 | 1,370 |
| Qualcomm Adreno X1-85 | HLSL/DirectX | 0 | 0 | 0 |

Backend count: GLSL/Amber 8, CUDA 2, HIP 1, Metal 2, HLSL/DirectX 3 = 16 pairs (+1 extra -O0 row).

### 7.4 Findings (§4.3, pp.9-10), verbatim
- CUDA config: "In our study, all GPUs and their corresponding stacks honor this instantiation of
  WarpDRF, thus providing a real portable programming interface. However, this comes at the cost of
  functionality, as non-uniform warp primitives are not allowed at all."
- "Conformance implies three properties of warp execution that we could not find stated in the CUDA
  documentation:
  - warps begin converged;
  - there is no spurious divergence, so a path through the control-flow graph on which the warp is
    fully converged remains fully converged; and
  - full reconvergence holds, so a warp that diverges is converged at the join where all of its
    threads meet.
  Each is an exceptionally weak guarantee, but without them we cannot claim this variant of WarpDRF is
  vendor supported in any way, even through informal prose. It remains an empirically tested model."
- SMR: "the two NVIDIA CUDA pairs fall out ... we expected a possible model between CUDA and SMR, but
  in examining the failures we could not determine any reliable pattern that CUDA devices support.
  Because our non-uniform warp primitives are implemented using __activemask() in CUDA, this means
  that __activemask() cannot be relied on to provide a deterministic set of threads in any divergent
  code, an assumption that kernels might make."
- "Metal and HLSL also support the SMR model. Both define a collective's result over the threads
  active when the operation executes, but neither states a general rule for when threads from
  divergent paths must rejoin, so their agreement with SMR is an empirical property of the tested
  implementations."
- FMR: "ten of the sixteen provide FMR. The six that do not are every NVIDIA pair, the PowerVR device,
  and the Adreno under GLSL. For four of them the only failures are in switch statements; the two
  CUDA pairs already fell out at SMR."
- Switch mechanism: "when threads with different selector values reach the same case through
  fallthrough, the reference semantics groups them at that common case, while on the RTX 4070 GLSL
  path the observed operation keeps them in separate groups."

### 7.5 §4.4 "WarpDRF: All or Nothing" (pp.10-11)
- Claim: "The CUDA configuration appears strong, and one might be tempted to assume that its
  components hold on their own: that a non-uniform primitive might not behave well, but that it would
  not affect uniform primitives. This is similar to assuming that benign data races will not impact
  data-race-free accesses, which prior work has shown to be false [9]. We show a similar situation
  here. A non-uniform primitive causes a fully uniform primitive to have its participants split".
- Figure 5 (verbatim):
```
// Launch: one 32-thread warp.
int bound = tid < 16 ? 2 : 4;
for (int outer = 0; outer < bound; ++outer)
  for (int inner = 0; inner < bound; ++inner)
    result[outer][inner][tid] = warp_count(true);
```
  same CUDA source -> `compute_75`: 6 PTX ballot sites, 8 SASS sync pairs, 128 mismatches;
  `compute_110`: 1 PTX ballot site, 1 SASS sync pair, 0 mismatches.
- "All 32 reach the primitive at the four shared coordinates (0, 0), (0, 1), (1, 0) and (1, 1), where
  the reference semantics gives 32 participants. On a Jetson AGX Thor the compute_75 build returns 16
  at all four, so 128 of the 320 counts the kernel records disagree with the reference. The
  compute_110 build returns 32 everywhere, as does a compute_75 variant that makes the inner induction
  variable volatile."
- "The failure lands on full-warp coordinates. At every other coordinate only threads 16-31 arrive,
  and those are interleaved with the shared ones, so the kernel is outside the CUDA configuration and
  this is not a conformance failure. It is worse: calling a primitive non-uniformly in the kernel
  changed the result where the whole warp was present."
- "Thus WarpDRF should seek to get buy-in from implementors ... We believe our CUDA conditions are
  permissive, have conformance across a large fuzzed data set, and could hopefully be incorporated
  into the specification. Until then, our WarpDRF contract remains an empirical model, but we do not
  see any more permissive semantics to provide."
- PTX experiment (p.11): each PTX body executed through "direct Driver API loading, driver-link JIT
  compilation, and standalone ptxas. Across 100 repetitions, every path preserves the result of its
  input PTX ... the observed participant grouping follows the PTX control-flow structure selected by
  the CUDA compiler, rather than the target declaration or the subsequent compilation path."

**[READER]** Consequence of §4.4: the contract is a whole-kernel property. One primitive instance that
violates Condition 2 can change the participants of other instances that individually look full-warp.

---------------------------------------------------------------------------------------------------

## 8. Section 5: WarpDRF-Faial (pp.11-12)

### 8.1 What it is (§5, §5.1, p.11)
- "We produce the first static checker for an empirically validated warp programming model by
  extending Faial for the portable CUDA configuration. WarpDRF-Faial checks memory ordering and
  full-warp participation separately."
- "WarpDRF-Faial checks CUDA kernels for the two conditions of Section 3.2, reporting each condition
  separately and reporting a kernel as WarpDRF only when both conditions succeed. Our analysis builds
  on the GPU verification framework Faial [11, 33]."
- Faial before this work: "a static data-race analyzer that previously had no support for warp
  primitives [11]" (§1.1, p.2).
- Only the CUDA (full-warp) configuration is implemented; SMR/FMR are not.

### 8.2 Verifying Condition 1 (memory DRF) — verbatim (p.11)
"Our analysis assigns a block phase and a warp phase to each memory access. Two instructions alter the
phases: a block-level barrier synchronization (__syncthreads) increments the block phase for every
thread in the block, and a warp barrier synchronization (__syncwarp) increments warp phase for the
threads in that warp. To check the DRF condition we apply the two-thread reduction technique [31],
where a conflict happens when the block phases are equal and either the threads are in different
warps, or the two accesses are in the same warp and have equal warp phases. Alarm: the counterexample
(a program state) of the two accesses that may race."

As a formula (**[READER]** paraphrase of the sentence above), two accesses by distinct threads t1, t2
to the same location with at least one write are a potential race iff
`block_phase1 == block_phase2 && (warp(t1) != warp(t2) || warp_phase1 == warp_phase2)`.

### 8.3 Verifying Condition 2 (unambiguous participation) — verbatim (p.11)
"The analysis checks that: 1) each warp primitive has a full-warp mask, 2) each branch guarding a warp
primitive has a warp-uniform condition, and 3) each loop containing a warp primitive has warp-uniform
bounds. In short, the code that controls warp primitives must be warp-uniform, while the remaining
code can be warp-divergent. The thread-dependent load in block_reduce does not control its subsequent
warp reduction, so the checker accepts it. Alarm: the warp primitive that may execute with only part
of its warp."

### 8.4 Abstractions / approximations visible from the paper
- Two-thread reduction [31] for Condition 1.
- Phase counters (block phase, warp phase) in place of an explicit hb relation.
- Uniformity of guards/loop bounds for Condition 2.
- Primitive results are over-approximated per thread: "the checker treats a full-warp reduction result
  as potentially different in each thread" (§5.2, p.12).
- Kernels are analyzed without caller preconditions: "the checker analyzes a kernel under a weaker
  input contract than its current callers provide" (§5.2, p.12).
- Launch configuration is not known to the checker: "the checker cannot prove that block-uniform
  bounds and warp-aligned thread ranges select complete warps" (§5.2, p.12).
- Index arithmetic: "the checker cannot prove that the kernels' template-dependent index calculations
  assign distinct buffer slices or output elements to different threads" (§5.2, p.12).

### 8.5 Evaluation on llama.cpp (§5.2, pp.11-12)
- "At commit 42fc243, llama.cpp contains 479 CUDA kernels across 64 source files. In this experiment
  we only consider the 95 kernels (out of 479) that use at least one warp primitive. In this
  experiment, we run WarpDRF-Faial once per kernel with a timeout of 60 seconds."
- Validation method: "We manually validate each alarm reported. To validate the alarms, we group them
  by source location and reported cause, inspect a representative specialization, and inspect caller
  constraints when they can exclude the reported path."

Table 4 (p.12): kernels per condition (rows: Condition 1 memory; columns: Condition 2 participation)

| Memory \ Participation | Pass | Fail | Total |
|---|---|---|---|
| Pass | 65 (68.4%) | 0 (0.0%) | 65 (68.4%) |
| Fail | 29 (30.5%) | 1 (1.1%) | 30 (31.6%) |
| Total | 94 (98.9%) | 1 (1.1%) | 95 (100%) |

Findings (verbatim): "We found that 65 of the 95 kernels are automatically deemed WarpDRF. We manually
validated the remaining 30 kernels and found 18 buggy kernels; the other 12 have only false-positive
or caller-discharged alarms. This means that 77 kernels (65 + 12, or 81.1%) satisfy both conditions.
The 18 buggy kernels group as MoE selection (12), MMVF partial accumulation (4), ID compaction (1),
and shared reduction-buffer reuse (1)."

Alarm totals (verbatim): "Across all kernels, WarpDRF-Faial found 67 memory alarms and 3 participation
alarms". Classification: "confirmed when the defect can be reproduced, input-conditional when the
alarm requires values such as NaNs or duplicate identifiers, caller-discharged when current callers
exclude it, and false positive otherwise."

Table 5 (p.12): alarms by source-level cause

| Cause category | Condition | Alarms | Outcome |
|---|---|---|---|
| Vector-attention indexing | Memory | 10 | False positive |
| Tiled-attention ownership | Memory | 2 | False positive |
| ID output indexing | Memory | 3 | False positive |
| Vector-attention participation | Participation | 3 | False positive |
| MXFP4 scatter ownership | Memory | 2 | Caller-discharged |
| Q8 scatter ownership | Memory | 27 | Caller-discharged |
| SSM output layout | Memory | 2 | Caller-discharged |
| MoE post-bias NaN | Memory | 12 | Input-conditional |
| Duplicate-ID collision | Memory | 1 | Input-conditional |
| MMVF shared-slot writes | Memory | 6 | Confirmed |
| Shared reduction-buffer reuse | Memory | 1 | Confirmed |
| ID shared-memory handoff | Memory | 1 | Confirmed |
| Total | | 70 | |

Outcome totals (sums of Table 5): false positive 18; caller-discharged 31; input-conditional 13;
confirmed 8. The text confirms "The 18 false-positive alarms" and "The 31 caller-discharged alarms".

Per-outcome explanations (verbatim, p.12)
- False positives: "Ten vector-attention memory alarms and two tiled-attention memory alarms arise
  because the checker cannot prove that the kernels' template-dependent index calculations assign
  distinct buffer slices or output elements to different threads. ... Three ID-compaction memory
  alarms arise because the checker treats a full-warp reduction result as potentially different in
  each thread. In the kernel, every thread receives the same reduction result and then uses its
  thread identifier to access a different output element. The remaining three alarms concern
  participation: the checker cannot prove that block-uniform bounds and warp-aligned thread ranges
  select complete warps. The supported template and launch configurations make those bounds multiples
  of the warp width, so each affected warp executes the primitive with either all of its threads or
  none of them."
- Caller-discharged: "For the MXFP4 and Q8 scatter kernels, it therefore allows two thread groups to
  map to the same compact output row and report conflicting writes. The callers construct an inverse
  map in which each compact row has a unique owner; within that row, thread guards assign each packed
  field to one thread. ... For the SSM kernel, the checker similarly allows the result and state
  pointers to overlap. The caller's tensor layout places the state region after the result region ...
  These conclusions apply to the current callers rather than to arbitrary calls satisfying only the
  kernel's local parameter types."
- Input-conditional: "A post-bias NaN can make MoE-selection threads choose different experts and
  write the same output. Duplicate IDs can make two threads write different values to one shared entry
  in the ID-compaction kernel."
- Confirmed: "In MMVF, every thread of a warp writes one shared slot without ordering. The shared
  reduction-buffer alarm arises when a later reduction overwrites the buffer while another warp is
  still reading it. The ID shared-memory handoff is unordered as its intervening shuffle coordinates
  register values but does not order shared memory. We reported this bug in issue #28376 and proposed
  a warp memory barrier before the shared-array reads. Merged upstream PR #28475 subsequently fixed
  the handoff by adding that barrier."
- Figure 1 (p.2) is this last bug: "a pattern abstracted from llama.cpp's mm_ids_helper ... A divergent
  subset S writes shared memory before a warp shuffle, after which the warp reads the array. The
  shuffle does not order shared memory, so the write and read conflict. In CUDA, the shuffle's bitmask
  names the required participants; WarpDRF-Faial checks both the participation requirement and the
  missing memory ordering." Code of Figure 1(a):
```
1 // executed by
2 // one warp per block
4 // warp divergent branch
5 if (cond)
6   // write
7   shared[i] = ...;
9 shfl_sync(...);
11 // read
12 ... = shared[j];
```

- Motivating statistic (p.1): "6,061 of 27,383 disassembled function bodies of NVIDIA's cuBLAS use
  warp primitives."

### 8.6 Every stated limitation, collected
Model / language
1. "We do not capture any one language in full" (§1.1, p.2); "we do not present it as a complete
   formalization of any one of them" (§3.1, p.5).
2. Unstructured control flow excluded (§3.1, p.5).
3. "Atomics, asynchronous copies, and cross-block synchronization are also outside the language."
   Relaxed atomics left "to future work" (§3.1, p.5).
4. Bitmasks not modeled (§3.1, p.5; §3.4, p.8).
5. Scalars are integers; other computation is uninterpreted (no numeric semantics) (§3.1, p.5).
6. Configuration derivations are "best-effort" because "Language specifications are often informal"
   (§3, p.5).
Guarantee
7. Conformance is "a property we require of a target, not one we establish" (§3.3, p.7).
8. Theorem 3.2 is for a single-warp kernel, terminating reference execution, SSO + delayed visibility
   (§3.3, p.7).
9. Spec (speculative) targets are not covered: "Spec does not provide a sound base semantics for
   WarpDRF" (§3.3, p.7).
Empirical status
10. The CUDA configuration is not in the CUDA documentation: "It remains an empirically tested model"
    (§4.3, p.10); "Until then, our WarpDRF contract remains an empirical model" (§4.4, p.10).
11. `__activemask()` "cannot be relied on to provide a deterministic set of threads in any divergent
    code" (§4.3, p.10).
12. Metal/HLSL agreement with SMR "is an empirical property of the tested implementations" (§4.3).
13. Conformance testing observes only participation, with one complete warp per launch; "HLSL does not
    have a mapping to synchronizing warp primitives" (§4.1, p.9).
14. All-or-nothing: non-uniform use of one primitive can break another, uniform, primitive (§4.4).
15. "This dialect could be used as the foundation for more analysis, but for now we use it for
    conformance testing." (§4.1, p.9)
Checker
16. Implements only the portable CUDA configuration (§5, p.11).
17. 60 s timeout per kernel (§5.2, p.11).
18. False positives from index arithmetic, per-thread treatment of reduction results, and unknown
    launch configuration (§5.2, p.12).
19. Caller-discharged alarms because the kernel is analyzed "under a weaker input contract than its
    current callers provide"; the manual conclusions "apply to the current callers rather than to
    arbitrary calls satisfying only the kernel's local parameter types" (§5.2, p.12).
20. Alarm validation is manual and by "representative specialization" (§5.2, p.12).

---------------------------------------------------------------------------------------------------

## 9. Related work as the paper characterizes it (§6, pp.12-13; also §1, §3)

| Work | What the paper says |
|---|---|
| Adve & Hill weak ordering [3] | "Weak ordering established the DRF style of reasoning: programmers use synchronization to order conflicting accesses and then reason in a simpler reference model" (§6, p.12) |
| Heterogeneous-race-free models [19, 42] | "adapt that argument to hierarchical machines by attaching scopes to synchronization and memory operations" (§6, p.12) |
| PTX / Vulkan / heterogeneous formal models [4, 34, 45] | "formal work has characterized the guarantees that heterogeneous systems, PTX, and Vulkan actually provide"; "All of this begins with synchronization operations whose participants are already fixed. WarpDRF keeps the DRF argument but not that premise" (§6, pp.12-13) |
| GPUVerify [8] | Source of the bulk-synchronous reference semantics ("used by earlier GPU analysis tools [8, 12, 32]", §3.1 p.6) and of the delayed-visibility memory model ("Following GPUVerify, a write stays private to its thread until that thread participates in a memory-ordering primitive, and an execution aborts as soon as it races [8]", §3.3 p.7). Listed among analyzers that "treat synchronization as occurring among every thread at a fixed level of the hierarchy ... and have no notion of an execution-determined subset of a warp synchronizing [8, 11, 19, 33]" (§1, p.2), and among "uniformity and barrier-divergence analyses [that] identify where a collective may execute safely [8, 21, 28]" (§6, p.13) |
| Bardsley & Donaldson, Warps and Atomics [7] | "GPUVerify was extended to reason about implicit, coarse-grained synchronization within fixed warps and about atomics [7]" (§6, p.13) |
| Collingbourne et al. [12]; Kojima & Igarashi Hoare logic [27] | "Earlier work compares interleaving and lockstep GPU semantics and establishes their agreement for race-free programs [12, 27]" (§6, p.13; same in §3.3 p.6) |
| Faial [11, 33] | "a static data-race analyzer that previously had no support for warp primitives [11]" (§1.1); "the GPU verification framework Faial [11, 33]" (§5.1); in the "[8, 11, 19, 33]" list of tools with fixed-level synchronization (§1, p.2) |
| Li & Gopalakrishnan [31] | source of "the two-thread reduction technique" (§5.1, p.11) |
| GKLEE [32] | cited for the bulk-synchronous semantics (§3.1, p.6) |
| BARRACUDA, CURD, HiRace, Simulee [15, 40, 20, 47] | "Dynamic tools including BARRACUDA, CURD, and HiRace detect races in GPU executions, while Simulee targets CUDA synchronization bugs through memory-access modeling"; "These approaches do not define the participant group of an explicit warp primitive under divergent control flow; WarpDRF makes that group part of the contract." (§6, p.13) |
| SIMT-Step [10] | "determines the threads that execute a subgroup operation together from dynamic basic blocks" (§6, p.13); source of dynamic blocks, of the Spec/SSO family, and of Figure 4 ("adaptation of SIMT-Step's Figure 10"). §1 (p.2): "A separate line defines participation and identifies where primitives can execute [10, 28], but offers no rule for a programmer to follow." |
| WGSL uniformity analysis [28], Kamil & Yelick textually aligned barriers [21] | "uniformity and barrier-divergence analyses identify where a collective may execute safely [8, 21, 28]" (§6, p.13); textual alignment "asks that every thread reach the same barrier in the same loop iteration" (§3.1, p.6) |
| SPIR-V control flow [26], maximal reconvergence [22] | "expose the structured joins such reasoning needs" (§6, p.13) |
| Kuiper [35], Sharma et al. [41], [7] | "Verification tools cover fixed-warp synchronization, producer-consumer patterns, and source-level correctness requirements [7, 35, 41]. These describe how participants form." (§6, p.13) |
| Testing lines [14, 25, 29, 30, 43, 44] | "These campaigns target memory consistency and progress, where a reference model already fixes the expected result. Section 4 applies the method to participation, which first required a contract to supply one." (§6, p.13) |
| Hardware/compiler grouping [13, 16, 17, 38], libraries [36, 37] | "This line studies grouping as a performance question." (§6, p.13) |

What the paper says distinguishes WarpDRF
- "WarpDRF makes participation a condition of a data-race-freedom guarantee, then checks whether
  implementations and deployed kernels satisfy it." (§6, p.13)
- "a warp primitive orders only the threads that execute it together, so its participants must be
  established before its memory ordering can be used." (§6, p.13)
- "the intuition that keeps deployed kernels correct has never been stated as a data-race-freedom
  contract, nor has the code that relies on it been checked against one." (§1, p.2)
- Claims of novelty: "the first abstract warp programming model to make this contract precise"
  (abstract); "the first DRF checker for an empirically validated warp model" (abstract).

---------------------------------------------------------------------------------------------------

## 10. Statements about deductive / type-based / annotation-based approaches

The paper's checker is the static analyzer WarpDRF-Faial. Its statements that bear on such
approaches:
- §4.1 (p.9): "This dialect could be used as the foundation for more analysis, but for now we use it
  for conformance testing."
- §5.2 (p.12), on where the automatic checker's alarms come from: caller input contracts ("analyzes a kernel under a
  weaker input contract than its current callers provide"), a functional fact about primitive results
  ("treats a full-warp reduction result as potentially different in each thread"), launch facts
  ("cannot prove that block-uniform bounds and warp-aligned thread ranges select complete warps"),
  and index-distinctness reasoning ("template-dependent index calculations").
- §6 (p.13) cites a Hoare logic for GPU kernels [27] and Kuiper (dependent types + separation logic)
  [35].

---------------------------------------------------------------------------------------------------

## 11. Classification of the contract's obligations by kind of property
(**[READER]** this whole section is my classification of what the paper states; kinds: (i) one thread
in isolation, (ii) pairwise relational over two threads, (iii) whole warp / thread set at once,
(iv) depends on launch-configuration facts.)

| Obligation (paper source) | Kind | Notes |
|---|---|---|
| Condition 1, MemDRF: every conflicting pair of events from different threads is hb-ordered (§3.2) | (ii) | Quantifies over pairs of events of two distinct threads. The checker uses the two-thread reduction [31] (§5.1). |
| hb_E edges from a `sync` primitive apply "only among that primitive's participants" (§3.2) | (iii) feeding (ii) | hb depends on the participant set of each instance, so Condition 1 "cannot be evaluated until participation is settled". Under the CUDA configuration plus Condition 2, every instance's participants are the complete warp, which is what lets the checker replace hb by per-access phase counters. |
| Which warp a thread belongs to; "different warps" clause of the conflict test (§5.1); `__syncwarp` cannot order across warps (§2.1) | (iv) | Depends on warp width (a configuration parameter, §3.1) and the launch's block shape. |
| Condition 2, CUDA configuration: every primitive instance sits in a dynamic block executed by the complete warp (§4.2) | (iii) | Semantically a statement about the thread set of a dynamic block. |
| Checker's reduction of Condition 2: "each branch guarding a warp primitive has a warp-uniform condition"; "each loop containing a warp primitive has warp-uniform bounds" (§5.1) | (ii) | Warp-uniformity = any two threads of the same warp evaluate the guard/bound equally: a 2-safety (pairwise) property. It is semantic: Figure 4's guard depends on a shared-memory read and still satisfies the condition (§3.3). |
| Checker's "each warp primitive has a full-warp mask" (§5.1) | (i) + (iv) | A per-call-site assertion on an argument value; what "full" means depends on warp width / whether the warp is complete. |
| `req(p) = full` for tensor-core / cooperative-matrix primitives (§3.1, §3.4) | (iii) | Coincides with Condition 2 under the CUDA configuration; is an extra constraint under SMR/FMR. |
| Condition 2 under SMR/FMR: instance in any guaranteed dynamic block (all but switch joins / all) (§4.2) | (iii) | Participant set = thread set of the dynamic block; cannot be reduced to "all threads agree". Not implemented by WarpDRF-Faial. |
| Primitive result = "an uninterpreted function over the values those participants provide" (§3.1) | (iii) | Any functional fact about a result (e.g. a full-warp reduction returns the same value to every thread, §5.2) quantifies over all participants' operands. Needed even for race-freedom when later indices or guards depend on the result (the 3 ID-compaction false positives). |
| Complete warps exist: thread ranges and bounds are multiples of the warp width; "one warp per block" (Figure 1); the three participation false positives (§5.2) | (iv) | Launch-configuration facts not visible in the kernel body. |
| Caller facts: non-overlap of result/state pointers, unique owner per compact row, no NaN, no duplicate IDs (§5.2) | input preconditions | Not launch configuration, but also outside the kernel body; 31 caller-discharged + 13 input-conditional alarms. |
| Conformance of the target: warps begin converged, no spurious divergence, full reconvergence (§4.3); waiting rule; DRF guarantee; compilation preserves operations (§3.3) | platform assumption | Not a proof obligation on the kernel; an assumption of Theorem 3.1, empirically tested for 16 device/backend pairs. |

Pure single-thread safety (kind (i)) obligations such as array bounds or arithmetic overflow are not
part of WarpDRF.

What the guarantee licenses (from Theorem 3.1/3.2 as stated)
- Once both conditions are established for the reference execution on every input, a conforming
  target (a) runs every primitive instance with the reference's participants and (b) yields the same
  reads per thread and the same final memory. So all further reasoning (functional correctness
  included) may be done in the reference semantics only: deterministic, one execution per input, no
  interleaving, writes visible immediately, primitives as joint steps of a dynamic block's thread set.
- The two conditions themselves are also stated on the reference execution, so establishing them
  never requires reasoning about interleavings, independent thread scheduling, lockstep, or delayed
  visibility.
- Limits of the license: mechanized only for a single warp, terminating reference executions and
  SSO + delayed visibility; conclusions are about terminating target executions; conformance of real
  CUDA is empirical; it is whole-kernel (all-or-nothing, §4.4).

---------------------------------------------------------------------------------------------------

## 13. Quick-reference numbers

| Item | Value | Where |
|---|---|---|
| cuBLAS function bodies using warp primitives | 6,061 of 27,383 | §1, p.1 |
| Conformance tests | 10,000 per configuration, seeds 0-9,999; 3 configurations | Table 2, p.9 |
| Device/backend pairs | 16 (+1 extra `-O0` compiler row) | Table 3, p.11 |
| Pairs conforming to CUDA / SMR / FMR | 16 / 14 / 10 | Table 3, §4.3 |
| SMR mismatches on NVIDIA CUDA pairs | 747/10,000 (RTX 4070), 747/10,000 (Jetson Thor) | Table 3 |
| Figure 5 mismatches (compute_75, Thor) | 128 of 320 recorded counts | §4.4, p.10 |
| llama.cpp commit | 42fc243 | §5.2, p.11 |
| CUDA kernels / source files | 479 / 64 | §5.2, p.11 |
| Kernels using a warp primitive (evaluated) | 95 | §5.2, p.11 |
| Kernels using excluded features (atomics, async copies, cross-block sync) | 6 of 479, none with a warp primitive | §3.1, p.5 |
| Timeout | 60 s per kernel | §5.2, p.11 |
| Auto-verified WarpDRF kernels | 65 (68.4%) | Table 4 |
| Kernels with a memory alarm / a participation alarm | 30 / 1 | Table 4 |
| Alarms | 70 = 67 memory + 3 participation | §5.2, Table 5 |
| Alarm outcomes | 18 false positive, 31 caller-discharged, 13 input-conditional, 8 confirmed | Table 5 |
| Buggy kernels after validation | 18 (MoE selection 12, MMVF partial accumulation 4, ID compaction 1, shared reduction-buffer reuse 1) | §5.2, p.12 |
| Kernels satisfying both conditions after validation | 77 (81.1%) | §5.2, p.12 |
| Upstream report / fix | issue #28376 / merged PR #28475 | §5.2, p.12 |
