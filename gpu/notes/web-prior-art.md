# Web prior art: deductive / SMT-based verification of GPU kernels

Date of all web retrievals: 2026-11-28. This file states facts and their evidence; it does not propose a design.

Conventions
- `[V]` = verified by reading the primary source myself (PDF text, repo file, or doc page fetched today).
- `[L]` = likely: taken from a search-engine summary, a secondary source, or an abstract only.
- `[U]` = unverified / could not confirm.
- "Parametric" below means: the proof holds for all thread counts / grid sizes / array sizes satisfying a precondition, as opposed to one concrete launch geometry.

---------------------------------------------------------------------------------------------------

## 0. Headline findings (read this first)

1. The closest existing system *by approach* is **Kuiper** (PLDI 2026, F*/Pulse): a GPU model written as a library inside a general SMT-backed, separation-logic verifier; per-thread CUDA-style kernel functions; a kernel-launch rule that lifts per-thread triples; barriers as resource redistribution; DRF + functional correctness; extraction to CUDA. Kuiper **does not check participation** for `__syncthreads`, tensor-core `mma`, `__syncwarp`, or warpgroup `wgmma`: the paper says so twice, and the repository today says so in source comments (section 2.9). [V]
2. The closest existing system *in the Rust ecosystem* is **cuda-oxide `#[verify(...)]`** (NVIDIA/cuda-rust): Rust SIMT kernels (rustc MIR after mem2reg) are transcribed to **Lean 4**, and bounds, pairwise shared-memory race freedom per `sync_threads()` phase, and `uniform_barriers` are proved automatically with `omega` and decidable CFG checks. It is a *preview that first landed on 2026-11-23* (five days before this survey; section 2.12.1). [V]
3. The closest existing system *by property and encoding* is **GPUVerify** (two-thread reduction + predicated lock-step execution in Boogie, barrier divergence, `--warp-sync=X`), followed by **Faial** (memory access protocols, SMT). GPUVerify's warp support assumes implicit lock-step warps ("a warp synchronization occurs between the threads on execution of every instruction"), i.e. the pre-Volta contract, and has no explicit warp primitives (section 2.1). [V]
4. Several 2025-2026 tools do handle explicit warp-level synchronisation (Volta, Racer, LARK, Exo-GPU), but all of them execute a **concrete launch geometry** (statically known thread counts / shapes / control flow) rather than proving a parametric contract (section 2.10). [V]
5. I found **no Verus (or Prusti / Creusot / Kani / Aeneas / Flux) work that verifies a GPU kernel's data-race freedom**. Verus's own publication list (64 entries at commit bfffda99) has no GPU entry; Verus GitHub issues and discussions have no GPU/CUDA/SPIR-V/shader/wgpu thread. Two outside projects use Verus near GPUs, neither for kernel DRF: SHARD (Verus tokenised state machines as a backend for CUDA atomics) and fe2o3 (a Verus model of one AMD "wave" as a sequential state transformer) (section 2.12). [V]
6. I found **no Rust verifier with relational / hyperproperty support** (product programs, self-composition, k-safety). The only "two executions" style property in the Verus ecosystem (OwlC constant-time) is obtained by type abstraction, not relational verification (section 2.13). [V for OwlC; negative result is search-bounded]

---------------------------------------------------------------------------------------------------

## 1. Comparison table

Columns: P = property; T = technique; A = annotations required; W = warp / subgroup coverage; Par = parametric in thread count; FC = functional correctness.

| System (year, venue) | P | T | A | W | Par | FC |
|---|---|---|---|---|---|---|
| PUG (FSE 2010) | races, barrier placement, bank conflicts, asserts | SMT (Yices), symbolic two-thread interleaving encoding, barrier intervals, loop summaries | none (loop invariants built in, *assumed*) | none | [U] (two symbolic threads; parametric variant is the later PUGpara) | assertions only |
| GKLEE (PPoPP 2012) + GKLEEp, SESA | races, deadlocks, perf bugs | concolic execution (KLEE) | none | models lock-step warps; "porting races" | no (bug finding) | no |
| GPUVerify (OOPSLA 2012; TOPLAS 2015; ESOP 2013; OOPSLA 2013; CAV 2014) | intra/inter-group DRF, barrier divergence | SDV semantics, two-thread reduction, predicated lock-step sequentialisation to Boogie, Houdini invariant inference | optional `__invariant`, `__requires`, barrier invariants | NFM 2014: implicit lock-step warps (`--warp-sync=X`), atomics by abstraction | theory: any gs/ts; CLI takes block/grid dims as arguments | only via hand-written barrier invariants |
| VerCors GPGPU (SCP 2014; SEFM 2015; TCS 2022; CAV 2024) | DRF + functional correctness | permission-based separation logic, kernel/group/thread/barrier contracts, encoding to Chalice/Boogie then Viper | heavy: permissions, barrier contracts, loop invariants, ghost state, triggers | none (no `__syncwarp`, shuffle, `mma`) | yes | yes |
| Hobor-Gherghina (ESOP 2011; LMCS 2012) | DRF for Pthreads barriers | CSL, barrier definitions with a finite automaton, Coq soundness, HIP/SLEEK | barrier definitions | n/a | n/a | yes (CSL) |
| GPUCSL (JIP 2016) | DRF + barrier-divergence freedom | CSL in Coq, thread-ID-independence type system | manual Coq | none | yes | yes |
| Kojima-Igarashi (TOCL 2017) | partial correctness of SIMT kernels | Hoare logic with enabled-thread set, lock-step semantics | manual | lock-step only | yes | yes |
| WEFT (PLDI 2015) | producer-consumer named-barrier correctness | sound + complete for warp-specialised kernels, static | none | warp-specialisation with named barriers; lock-step assumed | [U] | no |
| Faial (CAV 2021; FMSD 2023; OOPSLA 2024) | DRF | memory access protocols (behavioural types), barrier aligning/splitting, SMT (Z3), Coq-mechanised | none; needs thread-config assumptions / asserts in practice | none in published versions (`__syncthreads` only) | yes | no |
| Pico (POPL 2026) | exact relational cost (uncoalesced accesses, bank conflicts) | relational cost analysis over warps, Rocq-mechanised | none | warp as cost unit | yes | no |
| Descend (PLDI 2024) | memory safety + DRF by typing | Rust-style ownership/borrowing over execution resources, views | types | none; block-wide `sync` only, checked not to be under a `split` | yes | no |
| Prism (PLDI 2026) | collectives execute with the right thread group | typed perspectives, core calculus Bundl, type-and-perspective safety | types | yes (warp, tensor core); DRF explicitly not a goal | yes | no |
| Exo-GPU (arXiv 2609.16389, 2026) | sequential-parallel equivalence | collective analysis (static) + abstract-machine interpretation | scheduling annotations | yes (warp MMA convergence by "collective tiling") | sync check only for concrete sizes | equivalence to sequential program |
| cuTile Rust (arXiv 2606.15991, 2026) | DRF of safe tile kernels (paper proof) | Rust ownership + tile partitioning | none | none (tile programs are single-threaded); safe SIMT is future work | yes | no |
| Kuiper (PLDI 2026) | memory safety, DRF, functional correctness | F*/Pulse CSL, located resources, forall+, kernel descriptions, barrier tokens | heavy (2738 lines F*/Pulse for a 137-line CUDA GEMM) | tensor cores modelled as assumed primitives; participation not modelled | yes | yes |
| Volta (OOPSLA 2026) | DRF, deadlock freedom, equivalence | PTX symbolic execution of "structured CTAs", Agda confluence lemma | none | `bar.warp.sync`, `shfl.sync`, `activemask`, `ldmatrix`, `mma.sync`, `wmma`; mismatched participant sets = stuck | no (static thread count, shapes, control flow) | equivalence to reference |
| Racer (arXiv 2610.28429, 2026) | equivalence, races | PTX symbolic execution, lock-step CTA scheduler, shape reduction | none | "supported warp and tensor-core collectives" | no | equivalence |
| LARK (arXiv 2611.02028, 2026) | DRF + equivalence to PyTorch | Lean 4 machine model with warp/block/grid "cuts", agent-written proofs | none by humans (agents) | `mma`, `ldmatrix` as warp-collective cuts; non-converged cut = fault; partial masks refused | [L] pinned launch geometry | yes (exact arithmetic) |
| ProofWright (arXiv 2511.12294, 2025/26) | memory safety, DRF, some equivalence | LLM agents writing VerCors annotations + Rocq | agent-generated | limited by VerCors: no `mma`/`wgmma` | yes | 14% of KernelBench L1 |
| VeriCUDA / Cuq (GitHub, 2025-26) | PTX-style consistency for litmus + one 8-thread reduction | Rust-like IR in Rocq, regex MIR extractor | manual Rocq | none | no (N=8) | one fixed reduction |
| SHARD (USTC, 2025) | "security" of CUDA: host API misuse, kernel VCs, atomics | Clang + backward taint, Dafny for kernel VCs, **Verus** for symbolic state machines | annotations in comments | none | [U] | partial |
| WarpDRF-Faial (arXiv 2610.07541) | WarpDRF | Faial extension | - | yes | yes | no |

---------------------------------------------------------------------------------------------------

## 2. Per-system facts

### 2.1 GPUVerify line (Imperial / MSR)

Sources [V]: OOPSLA 2012 (doi 10.1145/2384616.2384625); TOPLAS 37(3) Art. 10, 2015 (doi 10.1145/2743017); ESOP 2013; barrier invariants OOPSLA 2013; CAV 2014; NFM 2014 (doi 10.1007/978-3-319-06200-6_18); tool docs (https://multicore.doc.ic.ac.uk/tools/GPUVerify/docs/_sources/basic_usage.txt and advanced_features.txt); Donaldson, "From Formal Methods to Fuzzing and Back", arXiv 2611.12338v1, 9 Nov 2026.

Property and technique
- TOPLAS abstract: "a technique for the formal verification of GPU kernels, addressing two classes of correctness properties: data races and barrier divergence", a synchronous, delayed visibility (SDV) semantics, and "a method for reducing the task of verifying a massively parallel GPU kernel to that of verifying a sequential program."
- Two-thread reduction, TOPLAS contribution list: "an abstract version of the SDV semantics that models a pair of threads, and a soundness theorem showing that data race- and barrier divergence-freedom of a massively parallel kernel according to the SDV semantics can be established by proving data race- and barrier divergence-freedom for each pair of threads using the abstract semantics."
- Soundness statement (TOPLAS Thm 4.1): "Let P be a KPL kernel executed by gs groups and ts threads per group. If no execution of P under the equality abstraction with respect to any (G', T') (representing a pair of threads) leads to error, then no concrete execution of P leads to error." Thm 4.2 is the same for the adversarial abstraction.
- Race instrumentation as summarised in NFM 2014 section 2.3: "Let (s, t) denote the pair of threads under consideration, and associate with each array A a set R_A of read offsets and W_A of written offsets. Execution of a write instruction where s and t write to A at offsets o_s and o_t, respectively, is modelled by adding o_s to W_A and then checking that o_t does not belong to R_A ∪ W_A." At a barrier both sets are emptied for every array.
- Shared-state abstractions (NFM 2014 section 2.3): "Adversarial abstraction: shared arrays are removed altogether, and every read from a shared array instead returns a non-deterministic value. Equality abstraction: shared arrays are updated non-deterministically (havocked) each time a barrier is reached."
- Barrier divergence example, TOPLAS section 2.2: `if ((lid%2) == 0) barrier(); else barrier();` "then kernel behavior is undefined". Uniformity is enforced by predicated execution of the pair.
- ESOP 2013: lock-step predicated semantics extended from structured programs to "arbitrary reducible control flow graphs"; "for terminating kernels either both semantics compute identical results or both behave erroneously."
- Barrier invariants (OOPSLA 2013 abstract): the two-thread reduction makes "the contents of the shared state nondeterministic each time threads synchronise at a barrier ... This coarse abstraction prohibits verification of data-dependent kernels." The abstract then introduces barrier invariants. Used to verify three prefix sums and stream compaction.

Warps and atomics (NFM 2014)
- Definition 2.2 (warp- and atomic-aware race): "An execution of a GPU kernel has a data race if two distinct threads access a common memory location, at least one of the accesses modifies the location, at least one of the accesses is non-atomic, and no barrier or warp synchronization between the threads separates these accesses." Premise stated just before it: "If two threads are in the same warp then a warp synchronization occurs between the threads on execution of every instruction."
- Re-sync method (section 3.1): "after each uniform read and write instruction with associated array A, the sets R_A and W_A are set to be empty if the threads under consideration belong to the same warp." For divergence: "for threads s, t, with enabled predicates p_s, p_t, the reset is predicated by p_s ∧ p_t."
- Two-pass method (section 3.2): inter-warp pass constrains s, t to different warps; intra-warp pass constrains them to the same warp and "for each write instruction we check that the offsets o_s and o_t being written to are different; there is no need to maintain read and write sets or analyze read instructions."
- Equality abstraction needs more havoc under warps (section 3.3): "after a write instruction to array A, the array A must be havocked to reflect the fact that other unmodelled threads in the warp have also modified A."
- Atomics: adversarial abstraction plus an atomic set A_A; refined abstraction for "repetition-free" atomics (`atomic_inc` returns values assumed pairwise distinct, `assume z_s != z_t`), "technically unsound because it does not take into account the possibility of overflow".
- Evaluation: 199 CUDA + 190 OpenCL kernels; warp-awareness verified 7 kernels that were false positives; two-pass faster than re-sync; one case (dwtHaar1D) "re-sync requires a loop invariant that makes reference to whether the threads under consideration are in the same warp, which GPUVerify does not infer."
- No explicit warp primitives (`__shfl*`, `__syncwarp`, ballot) appear in the paper. The model is the implicit lock-step warp.

Automation and annotations (docs, fetched today)
- CLI: `gpuverify --blockDim=<block-dimensions> --gridDim=<grid-dimensions> <CUDA file>`; `--local_size`, `--num_groups` for OpenCL. `--warp-sync=X`: "Synchronize threads within warps, sized X." Wildcard `*` is documented only for `--kernel-args` and `--kernel-arrays`.
- Annotations: `__assert`, `__invariant` ("a synonym for `__assert`"), `__requires`, `__global_requires`, `__global_ensures`, `__global_assert`; barrier invariants and procedure specs are listed as `todo` sections in the docs.
- Houdini: candidates of the form `_bX ==> e` with `:existential` Booleans.

Lessons stated by the tool's lead (Donaldson 2026, section 3, "GPUVerify: limits of scale") [V]
- "invariant inference was unpredictable. Verifying kernels with loops typically required intricate invariants relating the memory locations that a thread accesses to its thread and block ids: invariants we could not reasonably expect GPU programmers to write." When inference failed, the user was left with a possible data race report that at first glance could not be told apart from a real bug.
- "we were at the mercy of the quirks of SMT solvers. Much of our engineering effort went into solver-friendly encodings, such as quantifier-free representations of the sets of memory accesses used for race checking."
- "the two-thread abstraction that made GPUVerify scale also imposed a hard limit on what it could prove. Because the effects of all other threads on shared memory are over-approximated, GPUVerify reports false alarms for data-dependent kernels ..." Barrier invariants were introduced for such kernels, but had to be written by hand.
- Founding assumption: "if execution barriers are the only means of synchronisation (a property of many GPU kernels, and one that was almost ubiquitous when we started the project in 2011), a race-free kernel behaves deterministically."

### 2.2 PUG, GKLEE, ESBMC-GPU

- PUG, Li and Gopalakrishnan, FSE 2010, doi 10.1145/1882291.1882320. Abstract (hgpu.org/?p=2770) [V]: "the first comprehensive symbolic verifier for kernels written in CUDA C ... using Satisfiability Modulo Theories (SMT) tools, detecting bugs such as data races, incorrectly synchronized barriers, bank conflicts, and wrong results. PUG's innovative ideas include a novel approach to symbolically encode thread interleavings, exact analysis for correct barrier placement, special methods for avoiding interleaving generation, dividing up the analysis over barrier intervals, and handling loops through three approaches: loop normalization, overapproximation, and invariant finding."
- GPUVerify TOPLAS on PUG [V]: "Unlike GPUVerify, which must prove or discard all invariants that it generates, the loop invariants inserted by PUG are assumed to be correct." VerCors SCP 2014 on PUG [V]: "They were the first to observe that to ensure data race freedom it was sufficient to verify the interleavings of two arbitrary threads."
- GKLEE, Li et al., PPoPP 2012, doi 10.1145/2145816.2145844. Abstract (hgpu.org/?p=6906) [V]: concolic framework that "can analyze C++ GPU programs, locating the aforesaid correctness and performance bugs", generating concrete tests as witnesses. NFM 2014 [V]: "The GKLEE tool accurately models warp-based execution"; its atomics extension enumerates schedules with delay bounding; "cannot be used to verify absence of defects"; no floating point.
- ESBMC-GPU [L]: SMT-based context-bounded model checking of CUDA with an operational model of CUDA libraries and partial-order reduction (SAC 2016; Concurrency and Computation 2017). Bounded, not deductive.

### 2.3 VerCors line (Twente / Eindhoven)

Sources [V]: Blom, Huisman, Mihelčić, "Specification and verification of GPGPU programs", Sci. Comput. Program. 95 (2014) 376-388, doi 10.1016/j.scico.2014.03.013, accepted version (https://ris.utwente.nl/ws/files/6778627/submitted-2013-07-08.pdf); Safari and Huisman, TCS 912 (2022) 81-98, doi 10.1016/j.tcs.2022.02.027; Armborst et al., "The VerCors Verifier: A Progress Report", CAV 2024, doi 10.1007/978-3-031-65630-9_1; Şakar et al. (Alpinist), FMSD 67 (2025) 316-372, doi 10.1007/s10703-025-00480-7; van den Haak, Wijs, Huisman, arXiv 2605.13616v1, 13 May 2026; repo utwente-fmt/vercors, branch `dev`, pushed 2026-11-27. SEFM 2015 atomics paper (Amighi, Darabi, Blom, Huisman, doi 10.1007/978-3-319-22969-0_5) only via abstract [L].

The logic (SCP 2014)
- Simplified permissions: "we can use a simplified permission system that only distinguishes between read-write and read-only permissions; rw and rd". Resource formulas: `R ::= e | Perm(x, π) | R * R | e ⇒ R | *_{α:e} R(α)`, π ∈ {rd, rw}, a positive fragment ("this will make tool support much easier").
- Four specification levels (section 2.2); the first three paraphrased, the fourth verbatim:
  - kernel specification: a triple (K_res, K_pre, K_post), where the resource formula K_res covers all resources in global memory that the host program passes to the kernel;
  - group specification: a triple (G_res, G_pre, G_post);
  - thread specification: (T^res_pre, T_pre, T^res_post, T_post), which distributes the permissions and conditions of the work group over its threads; the resources before and after execution may differ, because threads of a work group can exchange permissions;
  - "A barrier specification (B_res, B_pre, B_post) specifies resources, and a pre- and postcondition for each barrier in the kernel. B_res specify how permissions are redistributed over the threads (depending on the barrier flag, these can be permissions on local memory only, on global memory only, or a combination of global and local memory)."
- Barrier rule (Fig. 6): `{R_cur, B_pre(bid)} bid : barrier(F) {B_res(bid), B_post(bid)}`. "The requirement that the preconditions within a group imply the postconditions is not enforced by this rule. This requirement must be checked separately."
- Global proof obligations (Thm 2): `K_res ⊒ *_{gid} G_res(gid)`; `G_res(gid) ⊒ *_{tid ∈ Tid(gid)} T^res_pre(tid)`; `G_res(gid) ⊒ *_{tid} B_res(bid, tid)` for every barrier; `K_pre ⇒ ∀gid. G_pre(gid)`; `G_pre(gid) ⇒ ∀tid. T_pre(tid)`; `(∀tid. T_post(tid)) ⇒ G_post`; `(∀gid. G_post(gid)) ⇒ K_post`. Conclusion: every execution "will: (i) never encounter a data race; and (ii) upon termination satisfies K_post."
- Semantics: "all possible interleavings between two barriers"; no warps. Contrast stated by the authors: other tools verify "the interleaving of two arbitrary threads, whereas we verify an arbitrary single thread, and also consider functional correctness."
- Barrier divergence is excluded *syntactically*: "lock-step-safe" private variables; "By requiring that conditions in conditionals and loops that contain lock-step sensitive statements are lock-step-safe, we can guarantee that the program is barrier divergence free". They add that "techniques such as those employed in GPUVerify can be adapted to implement a semantic check".
- Tool input needs only thread + barrier specs: "for the tool implementation it is sufficient to provide the thread and the barrier specifications"; group/kernel specs are generated by universal quantification.
- Relation to Hobor-Gherghina: "Since OpenCL barriers are simpler, our specifications also are much simpler. ... In contrast, Hobor et al. need a complete state machine to specify the barrier behaviour."

Known problem in that logic (reported by Asakura et al. 2016; see 2.5 below): "their assumption that thread ID independence of a kernel implies barrier divergence freedom does not hold" (it needs race freedom as a prerequisite).

Current tool state
- CAV 2024 [V]: "VerCors initially supported verifying data race freedom and functional correctness of GPU kernels using barriers and atomic operations by manually encoding kernels into PVL (using parallel blocks). Support for verification directly at the level of the OpenCL or CUDA program has now been added, by implementing a translation from kernels into parallel blocks." The report also lists support for both dynamic and static local memory (CUDA's shared memory) as added, and support for local and global memory fences for barriers as present for OpenCL.
- Repo header `res/universal/res/c/cuda.h` (dev, fetched today) [V]: `#define __syncthreads() __vercors_barrier__(__vercors_local_mem_fence__ | __vercors_global_mem_fence__)`; `#define atomicAdd(tgt, val) __vercors_atomic__ { (tgt)[0] += (val); }` (also `atomicMin`, `atomicRelax`); OpenCL-style `get_sub_group_size()`, `get_sub_group_id()`, `get_sub_group_local_id()` are declared only as `pure` extern functions. There is no `__syncwarp`, no `__shfl_*`, no `mma`. Repo tree has no path matching warp/shfl/shuffle.
- Grammar `src/parsers/antlr4/LangGPGPUParser.g4` [V]: `gpgpuBarrier : valEmbedContract? GPGPU_BARRIER '(' gpgpuMemFenceList ')'`, `gpgpuAtomicBlock : valEmbedWith? GPGPU_ATOMIC compoundStatement valEmbedThen?`, `gpgpuCudaKernelInvocation`.
- Concrete CUDA annotation syntax, `examples/concepts/gpgpu/static_shared_cuda.cu` [V]:

```c
/*@
  context blockDim.x == 32 && blockDim.y == 1 && blockDim.z == 1;
  ...
  context \gtid<n ==> Perm({:out[\gtid]:}, write);
  requires \ltid == 0 ==> Perm(s[0], write);
  ensures \gtid<n ==> {:out[\gtid]:} == \old(out[\gtid]) + in[0];
@*/
__global__ void blur_x(int* in, int* out, int n) {
  __shared__ int s[1];
  ...
```
  Not shown: the remaining `context` clauses of this contract (bounds on `gridDim`, the pointers and `n`, and a fractional permission on `in[0]`), and the contract attached to `__syncthreads()` in the body, which requires `Perm(s[0], write)` and `s[0] == in[0]` from thread 0 and ensures `Perm(s[0], write \ blockDim.x)` and `s[0] == in[0]` for every thread.

Proof-effort and solver lessons (Safari and Huisman 2022) [V]
- "As we use non-linear access patterns to an array (i.e., 2 × tid and 2 × tid + 1) in the prefix sum algorithms, the underlying theorem prover Z3 has a hard time to prove or refute complicated proof obligations with nested quantifiers".
- "we encounter non-termination problems with the verification in the tool, as Z3 cannot prove nor refute the properties when they are all in one file. To solve this problem, we split up the code over several files."
- Ghost state around barriers was not expressible for CUDA, so "as a temporary workaround we added a few explicit assumptions in the CUDA programs".
- "GPUVerify benefits from more automation, while we need to specify the annotations manually."
- van den Haak et al. 2026 abstract: quantifier rewriting so "suitable triggers can be generated" and non-aliasing / immutability constructs gave "a reduction of verification time by, on average, a factor of 9, with outliers being up to 150 times faster" on typical GPU kernels.

Agentic users of VerCors [V]
- ProofWright (Chatterjee, Zagieboylo, Damani, Hari, Kozyrakis; arXiv 2511.12294v2, 18 Mar 2026): "verifies memory safety and data race freedom for 74% of the kernels generated by an LLM" on KernelBench L1; "full semantic equivalence for 14%". Section 7: "At present, VerCors supports core constructs such as shared memory accesses and synchronization primitives (e.g., _syncthreads), but does not yet model several modern CUDA features commonly used in high-performance kernels, including tensor core instructions (mma, wgmma). These limitations are not inherent to ProofWright itself; the framework is agnostic to the verification backend and only requires a deductive verifier capable of reasoning about correctness through user-provided annotations."
- Browne, Lee, Salvi, "Proving LLM-Generated GPU Kernels Correct and Safe: Floating-Point Verification in Lean and VerCors", arXiv 2610.24548v1, 17 Oct 2026, NeurIPS 2026 workshop: Velvet (Lean) for equivalence over floats, VerCors as the thread/memory-safety gate.

### 2.4 Barriers in Concurrent Separation Logic (Hobor and Gherghina)

ESOP 2011, LNCS 6602, 276-296, doi 10.1007/978-3-642-19718-5_15; journal version "…: Now With Tool Support!", LMCS 8(2:02) 2012, arXiv 1203.6412. [V]
- Property: DRF and functional correctness of programs with Pthreads-style barriers.
- "Our key insight is that a barrier is used to simultaneously redistribute ownership of resources (typically, permission to read/write memory cells) between multiple threads."
- Core equation: `*_i Pre_i = *_i Post_i` "is almost true"; corrected to carry the frame and barrier state: `*_i Pre_i = F * barrier(bn, full, cs)` and `*_i Post_i = F * barrier(bn, full, ns)`.
- "the barriers need to have stages as well—a piece of ghost state associated with the barrier. We model this by building a finite automaton into the barrier definition."
- Soundness machine-checked in Coq; tool support by modifying HIP/SLEEK.
- Both VerCors (barrier specification) and Kuiper (barrier token with iteration counter) cite this as their barrier rule's origin.

### 2.5 GPUCSL and the Hoare logic for SIMT

- Asakura, Masuhara, Aotani, "Proof of Soundness of Concurrent Separation Logic for GPGPU in Coq", J. Inf. Process. 24(1) 132-140, 2016, doi 10.2197/ipsjjip.24.132 [V]. "GPUCSL ensures barrier divergence freedom in addition to" DRF; "formalized thread ID independence as a type system and proved its soundness"; found that "Blom et al. overlooked the prerequisite to the thread ID independence of a program, namely the absence of data races in the program". Incompleteness admitted: a program can be free of barrier divergence "yet is not thread ID independent. Such a program cannot be verified by GPUCSL."
- Kuiper's related work on it [V]: "their proof rule for kernel launches and barrier specification closely resembles ours, however they do not model blocks, shared memory, or distinctions between CPU and GPU global memory."
- Kojima and Igarashi, "A Hoare Logic for GPU Kernels", ACM TOCL 18(1) Art. 3, 2017, doi 10.1145/3001834 [V abstract]: Hoare triples extended with "an extra component representing the set of enabled threads"; soundness and relative completeness only for a restricted class; "if a program is race-free, then the lockstep and interleaving semantics produce the same result."

### 2.6 Faial line (UMass Boston / RHUL)

Sources [V]: CAV 2021 (doi 10.1007/978-3-030-81685-8_19); FMSD 63(1) 134-171 (doi 10.1007/s10703-023-00415-0); OOPSLA 2024 (doi 10.1145/3689797); "Hidden assumptions in static verification of data-race free GPU programs", LNCS 14564, 2025, doi 10.1007/978-3-031-97492-2_6; POPL 2026 Pico (doi 10.1145/3776693).
- CAV 2021: "a novel compositional analysis for DRF, based on access memory protocols. These protocols are behavioral types that codify the way threads interact over shared memory." Pipeline (Fig. 1): inference from CUDA, well-formedness check, barrier aligning, barrier splitting, quantification, SMT backend. "our DRF analysis of access memory protocols can be soundly and completely reduced to the satisfiability of an SMT formula"; "fully mechanized in Coq"; "does not require code annotations or array size information"; "it does not require user-provided loop invariants." Separates "concurrency analysis (i.e., could these two expressions run in parallel?) and data-race conflict detection (i.e., do these array indices match?)".
- OOPSLA 2024 (FaialAA): True Positive Theorem for control-independent and data-independent (CIDI) kernels; "59.5% of 2,770 programs are CI and DI".
- Hidden assumptions (2025): "We studied a dataset of 191 data-race free programs and found that 98% needs specific thread configuration to be analyzable, and that 27% needs user-provided assertions to be analyzable."
- Synchronisation coverage as characterised by a third party (Volta paper, section 7) [V]: "FaialAA represents the state of the art in sound data race freedom checking, but, like most prior work, supports only basic synchronization primitives such as syncthreads and does not support syncwarp."
- Pico (POPL 2026): "the first static relational-cost analysis for GPU warp-level parallelism that can give exact bounds even in the presence of thread divergence ... mechanized proofs in Rocq". This is a relational analysis across the threads of a warp, for cost, not for DRF.

### 2.7 WEFT

Sharma, Bauer, Aiken, "Verification of Producer-Consumer Synchronization in GPU Programs", PLDI 2015, doi 10.1145/2737924.2737962 [L, abstract via search]: first operational semantics for named barriers; verification of warp-specialised kernels; sound and complete for the common class. The SIMT-Step paper (Proc. ACM Program. Lang. 10, PLDI, 2026, doi 10.1145/3808297) notes its model "assumes lockstep execution and therefore does not capture independent thread progress within a subgroup."

### 2.8 Language-based approaches (types, not verification)

Descend (Köpcke, Gorlatch, Steuwer; PACMPL 8 PLDI Art. 181, 2024, doi 10.1145/3656411; arXiv 2305.03448) [V]
- "Descend's extended Borrow checking ensures that execution resources safely access memory regions without introducing data races. For this, we introduced views describing safe parallel access patterns of memory regions."
- Barrier check by typing: `split(X) block at 32 { first_32_threads => { sync } }` is rejected: "`sync` not performed by all threads in the block".
- No atomics, no warp collectives. Prism's assessment [V]: "Descend lacks support for many collective operations like Tensor Cores; in fact, because Descend allows threads to read their own IDs and thus induce data-dependent control flow, adding such support is not possible with its current design. ... while Descend does formalize a type system, it does not attempt to prove any properties about it."

Prism (Bansal, Sainati, Cutler, Amarasinghe, Ragan-Kelley; "Modular GPU Programming with Typed Perspectives", PLDI 2026 [L: listed as Distinguished Paper]; arXiv 2511.11939) [V]
- "typed perspectives, which materialize, at the type level, the granularity at which the programmer is controlling the behavior of threads"; core calculus Bundl with "type-and-perspective safety".
- Problem statement matches the participation half of WarpDRF: "If the condition on line 2 were instead tid >= 0 && tid < 30, making fewer than 32 threads reach line 14, the result would be undefined. ... if the condition on line 2 were instead tid >= 1 && tid < 33, the result would still be invalid, even though 32 threads would execute it."
- "Preventing data races is not one of Prism's goals. In Prism, data races can occur within a partition". Future work: "prove the liveness property ... that all threads sharing perspective π eventually reach the parts of a program viewed at that π."

Exo-GPU (Akeley, Ikarashi, Ragan-Kelley; arXiv 2609.16389v1, 14 Sep 2026; venue [U]) [V]
- "treat parallelism and synchronization as mere annotations on sequential code"; safety = "sequential-parallel equivalence".
- "Through collective analysis (Section 4), we annotate each statement with a collective tiling, specifying which thread(s) execute each statement instance. This enables static analysis of the thread assignment counts, ensuring instructions with thread convergence requirements (e.g. warp MMA) are used correctly."
- Limitation: "our current synchronization checking approach – translation to abstract machine IR followed by software interpretation – supports only concrete problem sizes".

cuTile Rust (Elibol, Roesch, Gelado, Buehler, Garland; "Fearless Concurrency on the GPU", arXiv 2606.15991v2, 17 Sep 2026) [V]
- "We prove the safe surface data-race-free under Tile IR's memory model" (Theorem A.1, paper proof). "Instead of launching a grid of thread blocks, a tile kernel is launched as a grid of single-threaded tile programs".
- Not covered: "shared-memory layout, and thread-level synchronization. Code that requires explicit control of these mechanisms is written in CUDA C++ and composed through host-side FFI." "A kernel body is the subset of Rust that the JIT lowers from the source AST, type-checked by rustc but not compiled by it."
- Stated open problem (section 9): "The future direction of this work is a safe SIMT model ... SIMT code is hard to make safe statically because hundreds of threads in a thread block share memory and synchronize explicitly; safe code must know which threads execute an instruction together and which values are uniform across them."
- Its related work lists the Rust-to-GPU compilers: Rust-CUDA, rust-gpu, cuda-oxide, "GPU Offload in Rust" (arXiv 2608.13759), CubeCL.

WGSL uniformity (Lee-Jones, Wickerson, Donaldson, PACMPL 10 PLDI Art. 253, 2026, doi 10.1145/3808331) [V abstract]: WebGPU "mandates uniformity analysis—a static check that rejects programs that could cause barrier divergence"; operational semantics for TinyWGSL that "rigorously defines barrier divergence in the context of WGSL for the first time"; soundness and precision flaws found in the specified analysis, four spec changes accepted; mechanised in Alloy (bounded).

### 2.9 Kuiper (the closest system by approach)

Sources [V]: Martínez, Köpcke, Fiala, Ebner, Ramananandro, Steuwer, Sorensen, Swamy, "Kuiper: Correct and Efficient GPU Programming with Dependent Types and Separation Logic", PACMPL 10 PLDI Art. 202, June 2026, 25 pp., doi 10.1145/3808280 (https://mtzguido.github.io/pubs/kuiper-pldi26.pdf); repo FStarLang/kuiper ("GPU kernel verification with Pulse", created 2024-06-20, pushed 2026-11-27); Martínez and Sorensen, "The Next Frontier for AI-Generated Kernels: Correctness", PAgE '26 workshop; RESOLVE, arXiv 2610.05683v1, 5 Oct 2026.

What it is
- "a language for safe and verified efficient CPU/GPU programming embedded as an extensible library within the F* dependently typed language. We rely on F*'s support for dependent types and its associated Pulse concurrent separation logic to develop a program logic in which to prove CPU/GPU programs safe, data-race free, and functionally correct."
- Shallow embedding: "Kuiper libraries in Pulse model a reference GPU programming model, including for blocks, warps, threads, tensor cores, barriers, shared memory, and vectorized memory access. With GPU features described just as libraries, one can easily adjust or extend them".
- Extensions to Pulse: located resources (`loc_id`, `on l p`, `loc l`, `is_send_across vis p`), changing "PulseCore's definition of separation logic predicates from mem → prop to mem × loc_id → prop", inspired by RustBelt's thread-ID-indexed ownership; and `∀+`, "universal separating conjunction over possibly infinite domains" using refinement types, e.g. `(∀+ (i : α). p_i) = p_k ∗ (∀+ (i : α{i ≠ k}). p_i)`.
- Extraction: Karamel to CUDA, compiled by nvcc.

Rules (reconstructed from the PDF text, section 2.3-2.4; check against the PDF before quoting formally)
- Simple launch: `C = launch<B,T>(kf)`, `∀i,j. is_send_across gpu_of P_{i,j}`, `{P_{i,j}} kf(i,j) {Q_{i,j}}` ⊢ `{cpu ∗ on gpu0 (∀+ (i j : N{i<B ∧ j<T}). P_{i,j})} C {on gpu0 (∀+ ... Q_{i,j})}`.
- Barrier: `{thread_id i ∗ barrier_token(p, q, i, it) ∗ p(i, it)} syncthreads() {thread_id i ∗ barrier_token(p, q, i, it+1) ∗ q(i, it)}` with `admissible(p, q)`: "for all iterations it, ∀+ i. p(i, it) ⇝ ∀+ i. q(i, it)".
- Full launch: premises `admissible(p,q)`; `∀i. is_send_across gpu_of (P_i, Q_i)`; `∀i j. is_send_across block_of (R_{i,j}, S_{i,j})`; `∀+ i. P_i ∗ live_shmem(refs_of sh) ⇝ ∀+ i j. R_{i,j}`; `{R_{i,j} ∗ barrier_tok(p, q, j, 0)} kf(i,j) {S_{i,j} ∗ barrier_tok(p, q, j, bc(i))}`; `∀+ i j. S_{i,j} ⇝ ∀+ i. Q_i ∗ live_shmem(refs_of sh)`; conclusion `{cpu ∗ on gpu (∀+ i. P_i)} launch<B,T,sh,p,q>(kf) {on gpu (∀+ i. Q_i)}`. "This bc is a user-provided function that dictates the number of barrier synchronizations done by each block, hence enforcing that the threads in a block agree on the number of times the barrier is used (it does not, however, enforce the syntactic alignment required by CUDA".
- Current repo interface, `src/lib/kuiper/Kuiper.Barrier.fsti` (verbatim, fetched today):

```fstar
fn barrier_wait
  ()
  (#n : erased nat)
  (#c : contract n)
  (#it : erased nat)
  (#tid : enatlt n)
  preserves barrier_tok c
  preserves thread_id n tid
  requires barrier_state it     ** c.rin it tid
  ensures  barrier_state (it+1) ** c.rout it tid
```
  with `type barrier_transform (#n:nat) (c : contract n) = it:nat -> stt_ghost unit emp_inames (requires forall+ (i:natlt n). c.rin it i) (ensures fun _ -> forall+ (i:natlt n). c.rout it i)`.

What it does not do (quotations verbatim)
- Paper, Limitations: "the requirement that kernel threads must synchronize on the same barrier instruction (importantly, if (_) sync() else sync() is not equivalent to sync()). Kuiper cannot yet model this—one way of doing so would be extending the checker with a notion of active threads as in prior work on GPU verification [Betts et al. 2012]."
- Paper, section 4.3: "An important limitation is that we do not model the collective aspect of the MMA operations. All threads in a warp must call the MMA operation together, the behavior being undefined if some threads do not participate (e.g., if they call mma_sync in a thread-specific control-dependent way)." The authors expect that the technique they use for barriers could be adapted to enforce this, and leave it to future work.
- Paper: "our results are far from foundational ... an official semantics of CUDA or the GPU hardware does not exist, so the model we provide in Pulse via a shallow embedding is our best effort"; "we assume mma_sync as a primitive rather than modeling a tensor core within Pulse"; "Pulse so far only offers partial correctness". `launch_async` / `sync_device` are justified "only informally".
- Repo, `src/lib/kuiper/Kuiper.Barrier.Warp.fsti` (fetched today):

```fstar
(* Barrier_wait but for warps.  (__syncwarp())
  TODO: implement properly using a contract that goes in the kernel description,
  instead of this inline proof that could be thread-dependent and thus unsound
  (not all threads agree on the barrier). *)
fn warp_barrier_wait
  ()
  (p q: natlt warp_size -> slprop)
  ...
  requires p (tid % warp_size)
  ensures  q (tid % warp_size)
```
  Not shown: `let warp_size = 32`; the argument `proof` (a `stt_ghost` computation that requires `forall+ (i:natlt warp_size). p i` and ensures `forall+ (i:natlt warp_size). q i`); the implicit arguments `#n` and `#tid`; and `preserves thread_id n tid`.
- Repo, `src/lib/kuiper/Kuiper.TensorCore.WGMMA.fsti` header comment, on what it calls an assumed hardware interface: "All 128 threads of an aligned warpgroup must call the same operations with the same operands. Participation, convergence and publication of shared-memory writes are NOT modelled."
- The PLDI paper contains no mention of warp shuffles or `__syncwarp` (grep of the paper's text for shfl/syncwarp: none).

Effort and scale (paper Table 1): GEMM naive 393 lines F*/Pulse -> 41 CUDA; BlockTiling2D 1636 -> 107; TensorCore2D 2738 -> 137; tree reduction 464 -> 26; atomic reduction 735 -> 23; dot product 277 -> 40; stencil 324 -> 33; softmax 224 -> 68; "Generic Supporting Libraries 12,546"; "Kuiper Framework 10,311"; "around 42k lines" in total. Atomics use Pulse invariants in Owicki-Gries style with ghost Boolean per thread. Floats via a `real_like` approximation class.

Follow-ups
- KuiperBench (PAgE '26): "Using Kuiper ... we present verified implementations for all 100 KernelBench Level 1 tasks, written almost entirely by LLM coding agents."
- RESOLVE (Vedadi Gargary, Martínez, Burckhardt, Ebner, Jangda, Musuvathi, Sorensen): binary-instrumentation determinism testing, agent-made "reduced-concurrency" kernels, then F*/Pulse proofs. "The fused GEMMs in particular use concurrency and hardware features outside Kuiper's directly supported subset"; reduction keeps "the least concurrency the instruction requires, which for a tensor core is a single warp, and for the warpgroup instructions on Hopper is four."

### 2.10 Concrete-geometry checkers that do model warp-level synchronisation

Volta (Driscoll, Dubey, Wei, Kayal, Sharma, Aiken, "Equivalence Checking of ML GPU Kernels", arXiv 2511.12638v3, 16 Aug 2026, doi 10.1145/3839470; OOPSLA 2026 [L: PACMPL 10 OOPSLA2 Art. 338]) [V]
- "Volta, soundly verifies data race and deadlock freedom of kernels utilizing barrier synchronization (Theorem 1) in time proportional to the number of instructions. ... Barrier synchronization operations include mma.sync and syncwarp".
- Restriction: "structured-CTAs. Importantly, the number of threads, the sizes of tensors, the targets of pointers, and the values of any expressions that are branched on must be statically known."
- Participation in the semantics: rule Sync "advances the threads blocked at a sync I, but only if every thread in I is at a sync I or return." With I = {1, ..., N} it models the PTX instruction syncthreads; with I ⊆ {k, ..., k + 31} and k mod 32 = 1 it models the warp-level barriers, such as syncwarp with a mask or the tensor-core mma.sync. "The program is stuck if a thread i1 synchronizes on I1 and another i2 on I2, where I1 ≠ I2 and i1, i2 ∈ I1 ∩ I2."
- Starts from independent thread scheduling: "NVIDIA GPUs support independent thread scheduling, meaning that in the absence of explicit synchronization, each thread executes independently."
- Supported PTX collectives: "bar.sync, bar.warp.sync, shfl.sync, activemask, ldmatrix, mma.sync, and wmma". Confluence lemma formalised in Agda. Rejects Harris' warp-synchronous reductions Red-5..7 as racy.
- On prior DRF tools: "Several analyses rely on reductions ... that are sound only when the synchronization primitive is a barrier across all threads. ... in the presence of syncwarp and tensor core operations, which synchronize only subsets of threads, the barrier interval assumption no longer holds."

Racer (Vu, Tan; arXiv 2610.28429v1, 20 Oct 2026) [V]: PTX-level symbolic equivalence; "a lockstep CTA scheduler"; a thread at a barrier waits until all required participants have arrived; "The scheduler also coordinates the participants of supported warp and tensor-core collectives. If required threads cannot meet at the same synchronization point, execution is refused." Reads/writes recorded "in epochs, the intervals between CTA-wide barriers". "82 real bugs in 23 libraries"; of these "Volta detects only 9", 41 because of unsupported instructions.

LARK (Zhang et al., arXiv 2611.02028v1, 1 Nov 2026) [V]
- Lean 4 machine model `M = (Σ, I, sem, cut)` with `cut : I → {⊥, coll, warp, block, grid, halt}`: "a barrier is a cut at its level, a return the halt, and a warp-collective operation such as mma a cut of kind coll, where the lanes of the warp meet and the operation executes once over all their registers." Faults include "a non-converged cut".
- Obligation 1 (race freedom): "for every phase ϕ and every two distinct units u_j, u_k of it, W_ϕ(u_j) ∩ W_ϕ(u_k) = ∅ and W_ϕ(u_j) ∩ R_ϕ(u_k) = ∅. A warp-collective step counts as one more unit ... it must meet no lane's footprint within the warp-level phase around its coll cut, since that cut orders execution, not memory."
- Reduction is trusted, not proved: "This is Lipton's reduction ... we rely on it at every level as metatheory, not as a Lean proof".
- Limits: "Concurrency is phase-structured: blocks that communicate within a phase, benign races, and warps that halt early are rejected. ... asynchronous operations (TMA, wgmma, mbarrier), atomics, partial masks, bf16, 8-bit types, non-polynomial addresses, and multi-dimensional blocks are refused".

### 2.11 Other recent items worth knowing
- "Taming Bitwise Behavior in GPU Kernels with Tensor Core" (Yang, Riasanovsky, Deng, Sarkar; arXiv 2609.11356v1, 10 Sep 2026) [V title/abstract only]: reduction-order / bitwise reproducibility; not a DRF tool.
- Gimlet Labs blog (July 2026) [L]: PyTorch-Triton equivalence with Z3.

### 2.12 Rust + GPU + verification

#### 2.12.1 cuda-oxide `#[verify(...)]` (NVIDIA) — Lean 4, preview

Sources [V], all fetched today: docs https://nvidia.github.io/cuda-rust/cuda-oxide/gpu-safety/the-safety-model.html, .../gpu-safety/verified-kernels.html, .../advanced/warp-level-programming.html, .../appendix/supported-features.html; repo NVIDIA/cuda-rust ("NVIDIA's CUDA platform for Rust. Host runtime crates plus Tile (cutile-rs) and SIMT (cuda-oxide) kernel programming models in idiomatic Rust.", created 2026-04-22, pushed 2026-11-28), directory `cuda-oxide/oxide-proofs-preview/`; NVIDIA blog "Introducing CUDA Rust: two tracks for writing GPU kernels", 8 Sep 2026 [L via fetch summary].

- cuda-oxide is "a Rust-to-CUDA compiler that lets you write (SIMT) GPU kernels in safe(ish), idiomatic Rust. It compiles standard Rust code directly to PTX"; "The v0.1.0 release is an early-stage alpha". It is a custom rustc codegen backend (MIR -> Pliron IR -> LLVM -> PTX) [L].
- Timeline: the first commit touching `oxide-proofs-preview` is dated 2026-11-23: "feat(cuda-oxide): compile-time Lean 4 kernel verification (#[verify], preview) ..." (GitHub commits API, 12 commits on that path, newest 2026-11-28). [V]
- Three layers: Layer 1 types (`DisjointSlice<T, IndexSpace>` + `ThreadIndex<'kernel, IndexSpace>`, an "unforgeable witness ... minted only from hardware registers ... `!Send + !Sync + !Copy + !Clone`"; `Uniform<T>` for launch-uniform scalars: "device code cannot forge a `Uniform<T>` from thread-varying data"); Layer 2 `#[verify(...)]`; Layer 3 scoped `unsafe`.
- Layer 2: "Adding `#[verify(...)]` next to `#[launch_contract(...)]` hands the kernel's PostMem2Reg MIR to Lean 4 at compile time". Preview scope: "a validated subset of PostMem2Reg integer, shared-memory, barrier, 2-CTA cluster, and Blackwell tcgen05 / TMEM MIR through the pinned Lean v4.33.1 toolchain. Kernels outside that subset fail closed at compile time".
- Clauses and meaning (docs table): `no_oob_idx` "Every buffer read and write index stays below its length"; `no_data_race` "No two threads conflict on shared memory in the same step"; `disjoint_writes` "Two different threads never write to the same output slot"; `writes_all_elems`; `uniform_barriers` "Every thread in the block reaches every barrier"; `tmem_lifecycle`. "`no_data_race(TILE)` on a `SharedArray` always requires `uniform_barriers` in the same `#[verify(...)]` attribute."
- Technique: "Race freedom & phases: Proved across thread pairs and barriers"; "it turns every memory access and thread pair into plain integer math"; barriers and async ops "are tracked in a small control-flow state machine". Failures are either an `omega` counterexample over `bx`, `tx`, `sliceLen i`, or `checkUniformBarriersWith ... = true` failing by `rfl`.
- Rust-side split of obligations: "Unlike a C or CUDA C++ verifier, Lean 4 does not need to prove pointer validity, alignment, or buffer non-aliasing from scratch" (borrow checker at the host launch site proves outputs do not alias inputs).
- Lean contracts, from `CudaOxide/Contracts/Program.lean` (the first one verbatim):

```lean
def MirDisjointWrites (f : MirFunc) (paramId : Nat) : Prop :=
  ∀ env : InputEnv, ∀ t₁ t₂ : ThreadCtx, ∀ ev₁ ev₂ : MemEvent,
    f.validInput env →
    f.validThread t₁ → f.validThread t₂ →
    EmitsEvent f env t₁ ev₁ → EmitsEvent f env t₂ ev₂ →
    ev₁.space = .global → ev₂.space = .global →
    ev₁.bufId = paramId → ev₂.bufId = paramId →
    (ev₁.isWrite = true ∨ ev₂.isWrite = true) →
    ev₁.index = ev₂.index →
    t₁ = t₂
```
  `MirNoSharedRace (f : MirFunc) (cfg : ControlFlowCfg) (sharedId : Nat)`, not reproduced here, is `UniformBarriers f cfg ∧` the same implication for events in `.shared` space with `bufId = sharedId`, with three more premises: `t₁.bx = t₂.bx → t₁.by_ = t₂.by_` (the two threads are in one block), `ev₁.phase = ev₂.phase`, and `¬ asyncOrdered f env ev₁ ev₂`.
  `MemEvent.phase` is "Monotonic CTA barrier phase (`syncThreads` count executed prior to this event)". `ThreadCtx` = `{bx, by_, tx, ty : Nat}`; `validThread` requires `t.tx < f.blockDimX ∧ t.ty < f.blockDimY ∧ ...`; grid coordinates and slice lengths are universally quantified.
- `UniformBarriersCfg` (`CudaOxide/Contracts/ControlFlow.lean`) is structural: for every block `b` containing `sync_threads()`: `activeGuardAt cfg b = .tr` ("sits outside thread-divergent `if` guards") and, if acyclic, `¬ PathAvoiding cfg [b] 0 ret` for every return block; plus loop-header conditions for cyclic barriers, mbarrier arrival counts, back-pressure, and "every upward-exposed `SharedArray` read is dominated from entry `0` by a guaranteed initializer/barrier". Soundness in `Proofs/ControlFlow/{Lattice,Soundness,Uniformity}.lean`; README claims "0 sorryAx".

#### 2.12.2 VeriCUDA (formerly Cuq)
neelsomani/vericuda, "A pipeline that translates Rust GPU code into formal Coq models, as a foundation for memory model proofs" (created 2025-10-21, pushed 2026-07-18; README) [V]. "This is not an end-to-end verifier and is not connected to the Coq PTX model of Lustig et al." Rust nightly with `nvptx64-nvidia-cuda`; "A regex-driven prototype that extracts memory actions from `rustc -Z dump-mir` for three curated examples"; fixed `NTHREADS = 8` tree reduction; barrier uniformity "is an explicit trace-shape assumption where required"; no fences, RMW, or warp-level features.

#### 2.12.3 Uses of Verus near GPUs
- SHARD (Zhao, Hua; USTC; author-hosted PDF dated 2025-07-24; venue [U]) [V]: annotations in CUDA comments; "For kernel function verification tasks, we leverage Dafny as the verification backend"; "for the verification of concurrency issues, we adopt Verus as the core tool for symbolic state machine verification". Its example is the counting-with-tickets pattern (`unstamped_tickets`, `stamped_tickets`, transition `tr_inc`, invariant `main_inv`) attached to an `atomicAdd` by comment markers `//count2N.tr_inc() { ... }`. No barriers-as-phases DRF, no warps. The link between the state machine and the kernel code is by annotation.
- fe2o3 (harsh-nod/fe2o3, "Experimental single-source Rust GPU compiler, direct-KFD runtime, deterministic simulator, and semantic tooling for AMD GPUs", created 2026-08-05) [V]: CI workflow pins Verus `0.2026.08.09.92f466f`; `crates/fe2o3-kernel-analysis/verus/gfx942_fill_wave_v1.rs` begins "// Shared complete closed-wave projection; not ISA or compiler refinement." and models one 64-lane wave as a struct (`vgprs: [[u32; 4]; 64]`, `exec_mask: u64`, ...) with `spec fn active(mask: u64, lane: int) -> bool { mask & (1u64 << lane) != 0 }` and `by (bit_vector)` lemmas. This is a sequential functional model of a wave, not a concurrency proof. Its roadmap issue #288 (2026-10-02) lists Kuiper's gap as "MMA collective participation and general progress remain gaps to compare explicitly".
- hekate-math (Verus project list entry, 2026-09-10) [V from the Verus repository]: "the NEON kernels ... are proven in Verus against a GF(2^k) model" — CPU SIMD intrinsics specified in Verus, not GPU.

#### 2.12.4 Negative results for Verus itself [V, as of 2026-11-28]
- The Verus repository, `source/docs/publications-and-projects/_projects/` (commit bfffda99, 2026-11-27): 64 entries; `grep -i -w "gpu|cuda|shader|spir-v|opencl|accelerator"` matches none (the only "kernel" hit is the Atmosphere OS kernel).
- Rest of the Verus tree: the only match for gpu/cuda/spirv/shader/opencl/wgpu/nvptx is rustc's own diagnostic in the vendored `source/rustc_hir_typeck/src/diagnostics.rs:1290` (`functions with the "gpu-kernel" ABI cannot be called`).
- GitHub issue/PR search on verus-lang/verus (REST search API, unauthenticated): "GPU" 1 hit (PR #1990, unrelated), "CUDA" 1 hit (issue #1237, vargo RUSTFLAGS, unrelated), "SPIR-V" 0, "shader" 0, "wgpu" 0, "OpenCL" 0, "hyperproperty" 0, "relational" 0, "noninterference" 0.
- GitHub Discussions search (HTML, validated with control query "atomic" = 5 hits): GPU, CUDA, shader, SPIR-V, wgpu, SIMD, hyperproperty: "There are no matching discussions."
- Web searches for Kani / Prusti / Creusot / Aeneas / Flux + GPU returned no verification of GPU device code (only host-side wgpu type harnesses and an obligation-export crate). [search-bounded]

### 2.13 Relational / hyperproperty techniques and Rust verifiers

- GPUVerify / PUG: DRF is "a pairwise property: a data race always occurs between exactly two threads" (OOPSLA 2013). GPUVerify's sequential Boogie program "models the lock-step execution of two threads" with predicated control flow; this is a specialised self-product of the kernel with itself, proved sound once (TOPLAS Thm 4.1/4.2), after which ordinary single-program VC generation is used.
- A non-relational alternative used by VerCors, Kuiper, cuda-oxide: quantify over *one arbitrary thread* and get pairwise disjointness from ownership (VerCors: "we verify an arbitrary single thread"), or state disjointness directly as a two-thread universally quantified VC over per-thread access events (cuda-oxide `MirDisjointWrites`, LARK Obligation 1, Faial's SMT reduction).
- General relational techniques for SMT-based deductive verifiers: self-composition and product programs (Barthe et al.) [L]; modular product programs (Eilers, Müller, Hitz; ESOP 2018, doi 10.1007/978-3-319-89884-1_18; TOPLAS 42(1) 2020) "enable modular proofs of arbitrary k-safety hyperproperties for sequential programs using off-the-shelf verifiers", implemented for Nagini on Viper [L]; Hyper Hoare Logic (Dardinier, Müller; PACMPL 8 PLDI Art. 207, 2024, doi 10.1145/3656437) [V abstract]; Hypra, a Viper-based verifier for it (OOPSLA 2024) [L, exact title not confirmed]; CommCSL / HyperViper for concurrent information flow [L].
- Rust verifiers: I found no relational or hyperproperty feature in Verus, Prusti, Creusot, Kani, Aeneas or Flux (web search + Verus issue/discussion search above). [search-bounded negative]
- The one adjacent Verus project: OwlC (Singh, Gancher, Parno; USENIX Security 2025) [V]: section "Constant-Time via Type Abstraction": secrets are "encapsulated in an opaque type that only allows constant-time" operations (`SecretBuf`); "we trust that our secret type is implemented in constant time". No two-execution reasoning.
- Uniformity ("this value is the same in all threads of the group") is the hyperproperty every participation check needs. Existing treatments: predicated two-thread execution (GPUVerify), syntactic lock-step-safe variables (VerCors; found unsound without DRF by GPUCSL), type systems (GPUCSL thread-ID independence, Descend execution resources, Prism perspectives via dependency tracking, cuda-oxide `Uniform<T>`), CFG guard analysis with a Lean soundness proof (cuda-oxide `activeGuardAt`), specified dataflow analysis (WGSL), dynamic stuckness on concrete runs (Volta, Racer, LARK).

---------------------------------------------------------------------------------------------------

## 3. Lessons recorded by the sources (factual)

1. Two proven encodings of barrier-synchronised DRF exist, and they differ in who writes what.
   - Ownership / permission redistribution at barriers (Hobor-Gherghina -> VerCors -> GPUCSL -> Kuiper): one arbitrary thread is verified; a barrier is a contract `*_i Pre_i ⇒ *_i Post_i` proved once; functional correctness comes for free; annotation cost is high (Kuiper: 2738 proof lines for a 137-line kernel; VerCors: manual permissions, ghost state, triggers).
   - Pairwise footprint disjointness per barrier phase (PUG, GPUVerify, Faial, LARK, Racer): automatic or near-automatic, no functional correctness; needs every thread's barrier count to align, so it *depends on* barrier uniformity (cuda-oxide makes `no_data_race` require `uniform_barriers`).
2. Uniformity and DRF are mutually dependent in the literature: GPUCSL showed thread-ID independence implies divergence freedom only for race-free programs; cuda-oxide's race contract assumes uniform barriers; WarpDRF couples participation and DRF. Syntactic uniformity arguments have been wrong before (Blom et al. per Asakura et al.; WGSL spec per Lee-Jones et al.).
3. Every deductive system that models warp-level collectives today treats participation as an unchecked assumption (Kuiper `warp_barrier_wait` TODO, Kuiper WGMMA "NOT modelled"). The systems that do check it (Volta, Racer, LARK, Exo-GPU) only do so for a concrete geometry; the systems that enforce it statically do it by restricting the language (Prism, Exo-GPU, Descend) and do not prove DRF (Prism) or do not support collectives (Descend).
4. GPUVerify's warp mode and Kojima-Igarashi / WEFT assume lock-step warps. Volta states the current NVIDIA position ("independent thread scheduling ... in the absence of explicit synchronization, each thread executes independently") and rejects warp-synchronous reductions as racy. A warp model for a new tool cannot reuse GPUVerify's "re-sync after every instruction" rule unchanged.
5. Warp shuffles do not order memory in the two tools that state it explicitly: LARK ("that cut orders execution, not memory") and the WarpDRF paper.
6. SMT pain points reported by people who built these tools: non-linear index arithmetic (`2*tid`, `row*stride+col`) with nested quantifiers (VerCors); trigger selection for nested quantifiers (van den Haak et al.: 9x average speed-up from rewriting); quantifier-free encodings of access sets (GPUVerify); solver-version instability (GPUVerify; Kuiper TODO: "Try newer Z3's to see if we can get rid of --retry, --z3refresh"). cuda-oxide does not use an SMT solver: VCs are plain `Nat` inequalities discharged by Lean's `omega` through a `mir_vc` tactic (the README also names `mir_def_sym_table` and `mir_mul_mono`; I did not read their definitions).
7. Preconditions are unavoidable: Faial needed a specific thread configuration for 98% and user assertions for 27% of 191 DRF kernels; GPUVerify has `__requires`; VerCors examples start with `context blockDim.x == 32 && ...`; cuda-oxide has `#[launch_contract(block = ..., requires = (...))]` checked on the host at launch.
8. Rust's borrow checker already discharges part of the obligation at the launch boundary (cuda-oxide: buffers live, aligned, output not aliasing inputs; cuTile Rust: partitioned `&mut`). What it cannot express is per-element exclusivity across thousands of threads sharing one `&mut [T]` or a `static mut SharedArray`.
9. Trusted bases are large everywhere: Kuiper trusts its Pulse model of CUDA and Karamel/nvcc; LARK trusts Lipton reduction and per-operation semantics "measured against the hardware"; VeriCUDA's MIR link is regex-based. None of them links to an empirically validated subgroup semantics such as SIMT-Step / WarpDRF.
10. LLM agents are now the main producers of annotations for these tools (ProofWright on VerCors; KuiperBench: all 100 KernelBench L1 tasks in Kuiper "written almost entirely by LLM coding agents"; LARK; RESOLVE; the Lean+VerCors pipeline). ProofWright explicitly asks for "a deductive verifier capable of reasoning about correctness through user-provided annotations" that covers modern CUDA features.

---------------------------------------------------------------------------------------------------

## 4. Closest existing systems

- By approach (GPU model as a library in a general, SMT-backed, ownership-based verifier; parametric; DRF + functional correctness; extraction to GPU code): **Kuiper**. Differences from a Verus version that are visible from the sources: host logic is impredicative CSL (PulseCore) with located resources and `∀+`; the kernel is written in Pulse and extracted to CUDA C by Karamel, not compiled from Rust; participation is not checked.
- By ecosystem and automation (Rust kernel source, attribute-level specs, push-button proof of DRF + barrier uniformity): **cuda-oxide `#[verify]`**. Difference: Lean 4 exporter rather than a Rust verifier.
- By property and encoding (SMT, pairwise, barrier divergence, warps): **GPUVerify** (and **Faial** for the parametric, annotation-free DRF core that WarpDRF-Faial extends).
- By contract structure for barriers in an SMT-based permission verifier: **VerCors** (kernel/group/thread/barrier specifications; `\forall*` iterated separating conjunction; `\ltid`, `\gtid`).

## 5. What no existing system does (as of 2026-11-28, within the sources above)

1. No deductive, contract-based, thread-count-parametric verifier checks **participation of explicit warp-level collectives** (`__shfl*_sync`, reductions, ballot, `__syncwarp`, `mma_sync`, `wgmma`) together with DRF. Kuiper leaves it as an assumption; VerCors has no such primitives; GPUVerify only has implicit lock-step warps; Volta / Racer / LARK / Exo-GPU check it only on concrete geometries. (WarpDRF-Faial, `faial-subgroup`, is the only parametric checker of this, and it is a static analyser without functional correctness.)
2. No tool other than WarpDRF-Faial checks a DRF contract **parameterised by reconvergence configuration / per-primitive requirements** validated against multiple GPU languages. Kuiper, Volta, Racer, LARK, Exo-GPU are all CUDA/PTX-specific (LARK also HIP).
3. No Rust verifier (Verus, Prusti, Creusot, Kani, Aeneas, Flux) has a GPU kernel model, a kernel-launch rule, or a barrier rule; none has been used to prove DRF of a GPU kernel.
4. No system proves **functional correctness of Rust-source GPU kernels**. Kuiper's source is Pulse; VeriCUDA proves one fixed 8-thread reduction on a hand-written IR.
5. No system combines, in one framework, (a) per-thread SIMT source code, (b) parametric DRF, (c) participation / uniformity for block *and* warp scopes, and (d) functional correctness. Kuiper has a, b, d; GPUVerify has a, b (given dims), block-level c; Prism has a, c.
6. No warp-*scoped* memory-ordering rule (a `__syncwarp`-style barrier that redistributes permissions or resets footprints only within a warp, soundly, under independent thread scheduling) exists in a deductive tool: Kuiper's `warp_barrier_wait` is marked possibly unsound; GPUVerify's intra-warp reset is tied to lock-step execution.
7. No SMT-based deductive verifier's GPU model is connected to a mechanised or empirically validated subgroup semantics (SIMT-Step TLA+ / WarpDRF Rocq proof). Kuiper calls its model "our best effort"; Exo-GPU: "We do not show that our generated code is correct with respect to any formal CUDA semantics."
8. No Rust verifier offers relational / k-safety verification, so a two-thread reduction or a uniformity proof has no off-the-shelf support there.

---------------------------------------------------------------------------------------------------

## 6. Source index (URL, date)

Primary PDFs read
- Kuiper PLDI 2026 — https://mtzguido.github.io/pubs/kuiper-pldi26.pdf
- KuiperBench (PAgE '26) — https://mtzguido.github.io/pubs/kuiperbench.pdf
- RESOLVE — https://arxiv.org/pdf/2610.05683
- Warps and Atomics, NFM 2014 — https://www.doc.ic.ac.uk/~afd/papers/2014/NFM.pdf
- GPUVerify OOPSLA 2012, OOPSLA 2013, ESOP 2013, CAV 2014, TOPLAS 2015 — https://www.doc.ic.ac.uk/~afd/papers/{2012/OOPSLA,2013/OOPSLA,2013/ESOP,2014/CAV,2015/TOPLAS}.pdf
- Donaldson retrospective — https://arxiv.org/pdf/2611.12338
- VerCors GPGPU SCP 2014 (accepted version) — https://ris.utwente.nl/ws/files/6778627/submitted-2013-07-08.pdf
- Safari and Huisman TCS 2022 — https://ris.utwente.nl/ws/files/277832002/Safari_2022_Formal_verification_of_parallel_pre.pdf
- VerCors progress report CAV 2024 — https://link.springer.com/content/pdf/10.1007/978-3-031-65630-9_1.pdf
- Alpinist FMSD 2025 — https://link.springer.com/content/pdf/10.1007/s10703-025-00480-7.pdf
- Scalable deductive verification of data-level parallel programs — https://arxiv.org/pdf/2605.13616
- ProofWright — https://arxiv.org/pdf/2511.12294
- Lean + VerCors — https://arxiv.org/pdf/2610.24548
- Hobor and Gherghina LMCS — https://arxiv.org/pdf/1203.6412
- GPUCSL — https://prg.is.titech.ac.jp/papers/pdf/asakura2015jip.pdf
- Kojima and Igarashi TOCL — https://www.fos.kuis.kyoto-u.ac.jp/~kozima/paper/hl-simt-tocl.pdf
- Faial CAV 2021 / FMSD / OOPSLA 2024 / hidden assumptions / PLACES 2022 — https://cogumbreiro.github.io/assets/{faial-cav21,faial-fmsd23,faial-oopsla24,faial-vivekfest24,provable-races-places22}.pdf
- Pico POPL 2026 — https://cogumbreiro.github.io/assets/faial-popl26.pdf
- Descend — https://arxiv.org/pdf/2305.03448
- Prism — https://arxiv.org/pdf/2511.11939
- Exo-GPU — https://arxiv.org/pdf/2609.16389
- cuTile Rust — https://arxiv.org/pdf/2606.15991
- Volta — https://arxiv.org/pdf/2511.12638
- Racer — https://arxiv.org/pdf/2610.28429
- LARK — https://arxiv.org/pdf/2611.02028
- WGSL uniformity — https://jameslee-jones.github.io/assets/pdf/Uniformity_Analysis_in_the_WebGPU_Shading_Language.pdf
- SHARD — https://csslab-ustc.github.io/publications/2025/gpu-security-full.pdf
- OwlC — https://www.andrew.cmu.edu/user/bparno/papers/owlc.pdf
- Bitwise behaviour — https://arxiv.org/pdf/2609.11356

Repositories and docs read (all 2026-11-28)
- FStarLang/kuiper `main`: `src/lib/kuiper/Kuiper.Barrier.fsti`, `Kuiper.Barrier.Warp.fsti`, `Kuiper.TensorCore.WGMMA.fsti`, `TODO`, `FOOTGUNS.txt`
- utwente-fmt/vercors `dev`: `res/universal/res/c/cuda.h`, `src/parsers/antlr4/LangGPGPUParser.g4`, `examples/concepts/gpgpu/*.cu`
- NVIDIA/cuda-rust `main`: `cuda-oxide/oxide-proofs-preview/{README.md, CudaOxide/Contracts/*.lean, CudaOxide/Mir/*.lean, lean-toolchain}`; docs pages
- neelsomani/vericuda README
- harsh-nod/fe2o3: issue #288, `.github/workflows/runtime-model-verus.yml`, `crates/fe2o3-kernel-analysis/verus/gfx942_fill_wave_v1.rs`
- GPUVerify docs sources
- verus-lang/verus: issue search API results and discussion search pages

Abstract-only or search-summary sources
- PUG and GKLEE abstracts — https://hgpu.org/?p=2770, https://hgpu.org/?p=6906
- Hyper Hoare Logic — https://arxiv.org/abs/2301.10037
- WEFT, ESBMC-GPU, modular product programs, Hypra, SEFM 2015 atomics, NVIDIA CUDA Rust blog — search summaries only.

## 7. Things I could not confirm
- Whether GPUVerify accepts symbolic block/grid dimensions (docs show numeric forms only; Safari and Huisman say "the input size must be bounded").
- Whether LARK's theorems are parametric in launch geometry (its example uses `def gemmLaunch : Launch := .pinned 32 1 32`).
- Venue of Exo-GPU (author file name suggests a PLDI 2026 full version) and of SHARD.
- Exact title of the Hypra paper; details of the SEFM 2015 VerCors atomics logic (group / kernel invariants) beyond its abstract.
- Whether Prusti exposes Viper's product-program machinery (no evidence found).
