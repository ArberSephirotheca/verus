# SIMT-Step paper: factual notes for the Verus/WarpDRF feasibility study

Area: "SIMT-Step Execution: A Flexible Operational Semantics for GPU Subgroup Behavior"
(Chen, Rehman, Martínez, Sorensen; Proc. ACM Program. Lang. 10, PLDI, Article 219, June 2026, 25 pages,
doi 10.1145/3808297; received 2025-11-14, accepted 2026-04-03).

## 0. Sources, citation conventions, provenance

| Tag | Source | Notes |
|---|---|---|
| `[P p.N]` | `3808297.pdf`, PDF page N = article page 219:N | Read page-by-page as images (all 25 pages). Rules in Figs. 7/8 checked against the page images. |
| `[TLA file:line]` | Tag `v1.0.1` (commit `f6ac04a1a9e6`) of the repository | Repository = `github.com/ArberSephirotheca/gpu-subgroup_semantics-TLAPlus` (the paper's ref [8]). Commit `f6ac04a1a9e6` dated 2026-03-17. This is BEFORE paper acceptance (2026-04-03); the Zenodo snapshot (ref [9], doi 10.5281/zenodo.19626183) was not read and may differ. Treat TLA facts as "tag `v1.0.1` (commit `f6ac04a1a9e6`)". |
| `[§N, p.M]` | the WarpDRF paper (arXiv 2610.07541v2), section N and PDF page M | WarpDRF paper text, used for cross-references. |

Not read: the paper's supplementary material (it is said to contain the per-instruction-class
execution-mode table, the formal definitions of the auxiliary functions such as `get_child`, the
unconditional-branch/label/merge rules, device details, and the reduced Samsung test case). Anything that the
paper defers to "supplementary material" is therefore `unverified` here unless the TLA+ repository at tag `v1.0.1` shows it.

The paper's evidence is (a) an executable TLA+ model checked with TLC on small litmus
tests and (b) a fuzzing campaign on real GPUs.

---

## 1. What the paper is and is not

- Goal: "a formal and flexible operational semantics for subgroup execution" whose core object is the
  *dynamic basic block*; instructions can be "collective, synchronous, or independent" [P p.1 abstract].
- Motivation: "compilers may transform the program, potentially disrupting source-level synchronous behavior
  even if the hardware is synchronous. As a result, no GPU programming language provides rigorous semantics
  for subgroup execution." [P p.1 abstract]
- Status: "SIMT-Step was developed in discussion with official GPU specification groups; and while there has
  not yet been any official adoption, SIMT-Step is designed to accommodate a spectrum of behaviors and
  optimizations." [P p.4 §1.2]
- Not an official SPIR-V formalization: "although our semantics utilize SPIR-V instructions, we make no claim
  of being an official formalization of SPIR-V." [P p.5]
- Scope: "This work focuses on intra-subgroup behavior; however, we believe our semantics compose
  straightforwardly across scopes, e.g., by instantiating each rule per subgroup." [P p.5]
- Memory: "we assume a sequentially consistent (SC) memory model for most of this paper. However, real GPU
  programming languages have relaxed memory models, and some, such as SPIR-V, do not support SC." [P p.5]
  §4.5 sketches a release/acquire fragment only.
- Operations in focus: non-uniform subgroup operations ("not all threads in a subgroup are required to
  participate. This work focuses on these non-uniform variants." [P p.6 §2.1]).

---

## 2. Dynamic basic blocks (§3, [P p.8-9])

### 2.1 Execution model the definition sits on

"We build on standard operational semantics, where a program execution E is a sequence of atomic steps. Each
step corresponds to a static instruction execution, called a dynamic instance in SPIR-V [18], denoted i. An
execution is a sequence of such instances: E = i0 -> i1 -> ... . In a concurrent program, E interleaves
dynamic instances from all threads, subject to synchronization constraints. We write E_t for the projection
of E to thread t, and i_t when instance i is executed by t." [P p.8]

"Dynamic blocks extend the notion of dynamic instances to basic blocks. A static basic block b, when
executed, produces a dynamic block instance db. Multiple threads may execute the same dynamic block, which
captures convergent thread execution. An execution E is now associated with a dynamic execution graph D,
which records the dynamic blocks executed across all threads." [P p.8]

### 2.2 Static basic block b (CFG node) [P p.8]

- Block Label (`b.label`): "A unique label provided by the code."
- Children (`b.C`): "The immediate children b in the CFG."
- Merge Block (`b.merge`): "If b has multiple children, then it must specify the basic block where the
  children merge."

### 2.3 Dynamic block db [P p.8]

- Basic Block (`db.b`): "The associated static basic block."
- ID (`db.id`): "A unique ID as there can be multiple dynamic blocks for a given basic block."
- Threads (`db.T`): "The set of all threads that execute db. To ease presentation, we will assume that all
  threads in db.T belong to the same subgroup. If more threads are executing the kernel, then they can simply
  be partitioned into disjoint sets based on their subgroup."
- Children (`db.C`): "The children dynamic blocks of db in the dynamic execution graph."
- Dynamic Block Merge Target (`db.merge`): "If db.b has a merge instruction, then this is the dynamic block
  where db.T will reconverge after any potential divergence."

Structural alignment: "Each dynamic block db must align with the structure of its corresponding basic block
(db.b) in the CFG. For example, the basic blocks of the dynamic children of db must correspond to basic
children of db.b. The same condition applies to the merge relationships." [P p.8]

Auxiliary fields added in §4 [P p.10]:
- `ms`: "a stack of dynamic block ids, which is used to manage reconvergence in the merge block. Each dynamic
  block maintains its own merge stack (db.ms) ... The stack records dynamic blocks that were designated as
  merge targets by previously executed control flow."
- `sis`: "a dictionary mapping each static synchronous instruction in db.b to a Boolean value indicating
  whether the subgroup is currently synchronized at that instruction."
- `U`: "Unknown threads (U) track threads for which it is unknown whether they will be active in db."

### 2.4 Convergence/divergence rules (verbatim, [P p.8])

"The dynamic execution graph tracks converged execution through the Threads (T) set for each dynamic block.
The following rules dictate constraints on this set and on the dynamic execution graph structure."

- **Initial**: "There exists a single initial dynamic block db0 corresponding to the first basic block in
  the shader: db0.T contains all the threads."
- **No spurious divergence**: "Once a thread starts executing a dynamic block, it will continue executing
  the same dynamic block until a block terminating instruction."
- **Branching**: "If two threads are executing the same dynamic block and then branch to the same basic
  block, they must also branch to the same dynamic block."
- **Reconvergence**: "If db contains a merge block (db.merge), then there must exist db' later in the
  execution that is associated with db.merge, which is executed by the same thread set T. Furthermore, there
  must not exist another db'' such that (1) db'' lies in the execution sequence between db and db'; and (2)
  db'''s associated basic block is the merge target of db. Intuitively, this states that threads must
  reconverge at a merge block as early as possible. This property captures the maximal reconvergence [25]."
- **Non repeating**: "A thread t cannot execute the same dynamic basic block twice."
- **Acyclic**: "The dynamic execution graph must be acyclic."

### 2.5 How "convergence of a subgroup" is defined

- Converged = member of the same dynamic block instance: "These rules allow the dynamic block thread set (T)
  to specify which threads are converged in db, and thus, if a subgroup operation appears in db, it must be
  executed by all threads in db.T." [P p.9]
- Active threads / participation: "Threads belonging to the same subgroup that execute the same dynamic
  block are said to be active threads for that dynamic block (and its constituent instructions). If a dynamic
  block contains a subgroup operation, then all of its active threads will participate in that operation."
  [P p.4 §1.2]
- Lifecycle: "All threads begin execution in the dynamic entry block; threads that take the same branch
  continue together into a subsequent shared dynamic block, with designated dynamic blocks where divergent
  threads will merge." [P p.4]
- Note (reader's observation, follows from the text): convergence is a control-flow-history notion (same
  dynamic instance), not simultaneity. Whether converged threads are at the same pc at the same time depends
  on the instruction class (section 3.4 below).

### 2.6 How dynamic instances are identified

In the paper:
- Only as "a unique ID" (`db.id`), allocated when a dynamic block is created during execution ("the ability
  to construct semantic objects, such as dynamic blocks, during execution" [P p.10]). The initial block has
  `id = 0` [P p.11].
- Identity sharing is fixed by two rules: the Branching rule (same parent instance + same target static
  block => same child instance) and the merge stack: "`get_child` reuses an existing block when the merge
  stack indicates that the successor is the merge block; otherwise it creates a fresh dynamic block and
  inherits the parent's merge stack." [P p.14]. The formal definition of `get_child` is in the supplementary
  material (`unverified`, not available).
- Loops: distinct iterations give distinct instances. Fig. 5 [P p.9]: "Because the dynamic execution graph
  must be acyclic, db2 and db4 must be disjoint dynamic blocks, and thus it is guaranteed that the first two
  iterations of the loop must execute two distinct instances of the subgroup operation with thread 0 and
  thread 1 as the participating threads, respectively. Merging them is not allowed."
- Loop bookkeeping is NOT in the paper text: "While SIMT-Step supports loops (as they appear in SPIR-V),
  their semantics require additional bookkeeping compared to conditionals. These mechanisms are encoded
  precisely in our TLA+ semantics, where the dynamic block stack and merge rules handle per-iteration control
  flow. To keep the presentation accessible, the main paper text focuses on control flow encoded by
  conditionals." [P p.5]

In the TLA+ repository at tag `v1.0.1`:
- A dynamic block is the record
  `DynamicBlock(sis, currentThreadSet, executeSet, notExecuteSet, unknownSet, labelIdx, id, mergeStack, children)`
  [TLA forward-progress/validation/MCProgram.tla:307-318]. It is identified by the pair `(labelIdx, id)`
  (all lookups test `DB.labelIdx = ... /\ DB.id = ...`, e.g. MCProgram.tla:634, 644, 657-658).
- `id` values come from one global counter (`globalCounter`, init 0, MCProgram.tla:1127-1128). Children and
  merge-stack entries are `UniqueBlockId(blockIdx, counter)` records (MCProgram.tla:496-498).
- First thread to branch out of a dynamic block allocates IDs for ALL branch targets at once
  (`childrenContainsAllBranchDB`, `updatedChildren`, MCProgram.tla:566-599); later threads from the same
  block find the same children. This implements the Branching rule under independent branches.
- At a header block (block with a merge instruction, `IsHeaderBlock`, MCProgram.tla:435-436) the merge
  block's unique id is pushed on the merge stack unless it is already on top
  (`mergeStackContainsCurrent`/`updatedMergeStack`, MCProgram.tla:571-576). A branch target that is a merge
  block found on the merge stack reuses that recorded counter (MCProgram.tla:590-592) and the new block's
  stack is `PopUntilBlock(...)` (MCProgram.tla:724). This is how all paths (and all loop iterations exiting
  to the loop's merge block) reach one instance.
- Four thread sets per dynamic block, each indexed by workgroup: `currentThreadSet` (now executing),
  `executeSet` (have entered), `notExecuteSet` (known not to execute), `unknownSet` (paper's U).
  The per-subgroup active set is computed at use sites as
  `currentDB.currentThreadSet[wg] \intersect ThreadsWithinSubgroupNonTerminated(sg, wg)`
  (e.g. MCThreads.tla:657-661).
- Evolution of the sets on an independent branch by thread t out of block P (`BranchUpdate`): t leaves
  `P.currentThreadSet`; the chosen child gets t added to `currentThreadSet`/`executeSet` and removed from
  `unknownSet` (MCProgram.tla:657-668); every non-chosen, non-merge child gets t added to `notExecuteSet` and
  removed from `unknownSet` (MCProgram.tla:671-684); a newly created child starts with
  `unknownSet = (P.current ∪ P.execute ∪ P.notExecute ∪ P.unknown) \ {t}` (`unionSet`, MCProgram.tla:618-619,
  728-742, 777-791). So "unknown" initially means "every thread associated with the parent that has not yet
  branched".
- The counter numbering is schedule-dependent (it increases in the order branches happen to execute).
  To keep TLC's state space finite the model restores earlier `DynamicBlockSet`/`globalCounter` values when
  a branch reaches a state whose `pc/state/threadLocals/globalVars` match a recorded snapshot
  (`snapShotMap`, `MeaningfulUpdate`, MCThreads.tla:83-122, 1571-1586) and constrains
  `globalCounter <= 100` (MCProgressModel.tla:124). These are model-checking devices, not semantics.

### 2.7 Fig. 5 worked example [P p.9]

```glsl
1 for (int i = 0; i < 3; i++) {
2   // loop block
3   if (tid == i || i == 2) {
4     // cond block
5     subgroupOp(...);
6   }
7 }
```
Two threads (tid 0, 1), same subgroup. Dynamic execution graph as drawn:

| id | b | merge | T |
|---|---|---|---|
| db0 | intial | | {0,1} |
| db1 | loop | db3 | {0,1} |
| db2 | cond | | {0} |
| db3 | loop | db5 | {0,1} |
| db4 | cond | | {1} |
| db5 | loop | db7 | {0,1} |
| db6 | cond | | {0,1} |
| db7 | final | | {0,1} |

Edges: db0->db1; db1->db2, db1->db3, db2->db3; db3->db4, db3->db5, db4->db5; db5->db6, db5->db7, db6->db7.
The figure "approximates basic blocks from the high-level code (a SPIR-V version would be more precise but
more complex). For example, the cond dynamic blocks (db2, db4, and db6) are shown as one dynamic block when
they would actually be separate blocks for the selection header, conditional body, and merge block of the
conditional." Iteration i=0: op executed only by thread 0; i=1: only thread 1; i=2: both.

### 2.8 Stated limitation: escaping merge targets [P p.9]

"We assume that given a dynamic block db with a merge block db.merge, they must both have the same thread
set, i.e., db.T = db.merge.T. However, SPIR-V provides an exception to this condition: a thread can terminate
before executing the merge target. We have explored candidate semantics under these conditions in our TLA+
implementation, but more work is needed to understand the impact of such behaviors."

TLA+ candidate semantics: `Terminate(t)` removes t from `currentThreadSet` and `unknownSet` of every
dynamic block (`TerminateUpdate`, MCProgram.tla:1110-1122; MCThreads.tla:1899-1907), and all alignment
checks use `ThreadsWithinSubgroupNonTerminated`. SPIR-V `OpReturn` is compiled to the TLA+ instruction
`"Terminate"` (Homunculus/compiler/src/codegen/common.rs:113).

### 2.9 Workgroup barriers [P p.9]

"Although this work focuses on subgroups, it can naturally support the more common workgroup-level barrier
semantics. The textual alignment requirement of workgroup barriers [22, 34] seems to correspond with dynamic
basic blocks, although with stronger uniformity requirements than subgroup operations. That is, a db
containing a workgroup barrier must be executed by (and thus synchronizes across) all threads in the
workgroup, otherwise it is undefined behavior."

---

## 3. Operational semantics (§4, [P p.9-15])

### 3.1 Object language (Fig. 6, [P p.10])

```
tid     ∈ {0, ..., n-1}                         Thread IDs
ℓ       ∈ Label                                  Basic block labels
a       ∈ Addr                                   Memory addresses
r       ∈ Reg                                    Thread-local registers
v       ∈ Val                                    Values (e.g., integers)
S       ::= shader f {B+}                        A shader function f
B       ::= Label ; N* ; Merge? ; Term           A basic block
Label   ::= label(ℓ)                             A label instruction
N       ::= Load r <- a                          Load from memory
          | Store a <- Operand                   Store to memory
          | r <- SG_op(op, Operand)              Subgroup operation
          | Local(Operand*)                      An abstract local instr.
Term    ::= branch(ℓ)                            Unconditional branch
          | branchCond(Operand, ℓ1, ℓ2)          Conditional branch
Merge   ::= selectionMerge(ℓ)                    Merge instruction
Operand ::= r | v                                A value or register
```
Observations (as printed): one shader function; loads/stores are "(sequentially consistent atomic) memory loads and stores"; `Local` is "an abstract
thread-local Local instruction"; "The subgroup operation takes an additional op argument that specifies its
operation, e.g., add." Instructions are "(statically) partitioned into the following sets: labels (Label),
block-terminating instructions (Term), merge instructions (Merge), and normal instructions (N)". [P p.10]

SPIR-V instructions the paper names (Table 2, [P p.7]): subgroup operations `OpGroupAdd` ("Returns the sum
of values provided by all active threads"), `OpGroupAllEqual` ("Return true if the provided values from all
participating threads are equal"), `OpGroupBroadcast` ("Broadcasts a value from one specified participating
thread to all others"); label `OpLabel`; terminators `OpBranch`, `OpBranchCond`, `OpReturn`; merge
`OpSelectionMerge` ("Declares the merge block for a conditional construct"). Fig. 4 [P p.7] shows the
if-then-else shape: `%entry` (OpSelectionMerge %merge; OpBranchConditional %c %then %else), `%then` and
`%else` each ending in `OpBranch %merge`, and `%merge` containing the subgroup op.

### 3.2 State (Table 3, [P p.10])

| Name | Definition | Description |
|---|---|---|
| σ_t | ≜ ⟨pc_t, db_t, R_t⟩ | "Thread state: the program counter, current dynamic block, and register file for thread t." |
| Σ | ≜ ⟨σ_0, σ_1, ..., σ_{n-1}⟩ | "Group state: tuple of thread states in a subgroup of size n." |
| M | : a ↦ v | "Global memory mapping each address a to a value v." |
| D | = {db_0, ..., db_n} | "Set of dynamic blocks forming the dynamic execution graph." |
| State | ≜ ⟨M, Σ, D⟩ | "Full SIMT-Step system state." |

Single-subgroup restriction: "For simplicity, we restrict our semantics to a single subgroup unless
explicitly stated otherwise. Extending to arbitrary grid configurations involves partitioning T for each
dynamic block, which is supported in our TLA+ implementation. Our semantics adopt the style of TLA+,
including using guarded transition systems and the ability to construct semantic objects, such as dynamic
blocks, during execution." [P p.9-10]

Initial state for shader S [P p.11]:
```
entry := label of the entry basic block of S
db0   := ⟨id = 0, b = entry, C = ∅, merge = none, ms = [],
          sis = [I ↦ False | I ∈ SyncInstr(entry)], T = AllThreads, U = ∅⟩
Σ(t)  := ⟨pc = pc(entry), db = db0, R = R0(t)⟩      ∀t ∈ db0.T
M     := M0   (initial global memory, from host inputs)
D     := {db0}
```
"SyncInstr(b) is the set of synchronous instructions in the basic block entry (which is flexible depending on
the intended semantics), and AllThreads is the thread IDs of all threads."

### 3.3 Transition relations and the Align guard [P p.11]

```
→t ⊆ (ThreadState × M × D) × (ThreadState × M × D)      single-thread transition
→g ⊆ (GroupState  × M × D) × (GroupState  × M × D)      group transition
```
- →t: "These rules operate on a single thread state σ, possibly updating the group state of memory (through
  memory operations) or the set of dynamic blocks (through branching). These single-thread transitions define
  the smallest step relation governing individual thread behavior."
- →g: "execution operates atomically across all active threads in the subgroup. These rules can update all
  thread local states, memory, and the set of dynamic blocks."
- Guard: "We will utilize the guard Align(pc, db), which checks whether all threads in the dynamic block db
  are aligned at the same program counter pc."
- With independent branches Align is strengthened: "this constraint cannot be satisfied until db knows all
  of its threads, that is, the unknown thread set of db must be empty. This condition must therefore be added
  as a constraint to Align." [P p.15]
- TLA+ form of Align:
  `aligned == unknown_subgroup_threads = {} /\ \A sthread \in active_subgroup_threads: pc[sthread] = currentPc`
  [TLA MCThreads.tla:661, 851]; a thread that finds the guard false goes to state `"subgroup"` (waiting)
  [TLA MCThreads.tla:687-689].

### 3.4 The three instruction execution classes

Wording 1 [P p.4 §1.2]:
1. "**Independently**: Threads execute these instructions independently under a standard concurrency model,
   with any allowed interleaving possible."
2. "**Synchronously**: These instructions implicitly synchronize active threads."
3. "**Collectively**: The operations execute collectively (atomically) across active threads."

Wording 2 [P p.11 §4]: "These different instantiations are realized by statically partitioning instructions
into three sets: (1) **independent**: these instructions execute independently, as in traditional
concurrency semantics; (2) **synchronous**: these instructions require all active threads to align on the
instruction, but do not execute the instruction atomically; and (3) **collective**: these instructions
synchronize and execute atomically across the active threads. The supplementary material provides a
comprehensive table detailing the execution mode of each instruction class under the various SIMT-Step
semantics model."

Operational reading:
- independent = a →t rule with no Align premise;
- synchronous = two phases, `T-Sync-Arrive` (needs Align, sets `sis`) then per-thread `T-Sync-Execute`;
- collective = a →g rule with Align premise, one atomic step for all of `db.T`.

Where the difference between synchronous and collective is observable: only through interference between the
individual executions, e.g. from threads outside the dynamic block. The paper's own evidence: "the smallest
configuration for the Collective Mem test is (2,2) as opposed to (1,2). This is larger because it requires
two subgroups to potentially disrupt atomicity violations in collective memory operations." [P p.19 §6]

### 3.5 Rules inside a basic block (Fig. 7, [P p.12]), transcribed as printed

```
I[σ.pc] = Local(Operand)      R' = Exec(I[σ.pc], σ.R)
------------------------------------------------------- (T-Local)
⟨σ, M, D⟩ →t ⟨σ[pc := pc + 1, R := R'], M, D⟩

I[σ.pc] = Load r <- a         v = M(a)
------------------------------------------------------- (T-Load)
⟨σ, M, D⟩ →t ⟨σ[pc := pc + 1, R := R[r ↦ v]], M, D⟩

I[σ.pc] = Store a <- Operand  v = eval(Operand, σ.R)
------------------------------------------------------- (T-Store)
⟨σ, M, D⟩ →t ⟨σ[pc := pc + 1], M[a ↦ v], D⟩

∃ db ∈ D  Align(db, Σ)
------------------------------------------------------- (T-Sync-Arrive)
⟨σ, M, D⟩ →t ⟨σ, M, D[db.sis[I[σ.pc]] := True]⟩

σ.db.sis[I[σ.pc]] = True      ⟨σ, M, D⟩ →t ⟨σ', M', D'⟩
------------------------------------------------------- (T-Sync-Execute)
⟨σ, M, D⟩ →t ⟨σ', M', D'[db.sis[I[σ.pc]] := False]⟩

∃ db ∈ D (Align(db, Σ) ∧ ∀i ∈ d.T  Σ(i) →t Σ'(i))
------------------------------------------------------- (G-Collective-Local)
⟨Σ, M, D⟩ →g ⟨Σ', M, D⟩

∃ db ∈ D (Align(db, Σ) ∧ ∀ i ∈ db.T  I = I[Σ(i).pc] ∧
  (M', {R'_u}_{u∈db.T}) = ExecSG(db.T, I, {Σ(u).R}_{u∈db.T}, M) ∧
  ∀ u ∈ db.T  Σ'(u) = Σ(u)[R := R'_u])
------------------------------------------------------- (G-Collective-Subgroup)
⟨Σ, M, D⟩ →g ⟨Σ', M', D⟩

∃ db ∈ D (Align(db, Σ) ∧ ∀ i ∈ db.T  I = I[Σ(i).pc] ∧
  (M', {R'_u}_{u∈db.T}) ∈ ExecMem_collective(db.T, I, {R_u}_{u∈db.T}, M) ∧
  ∀ u ∈ db.T  Σ'(u) = Σ(u)[R := R'_u])
------------------------------------------------------- (G-Collective-Mem)
⟨Σ, M, D⟩ →g ⟨Σ', M', D⟩
```

Explanatory text:
- "Allowing memory operations to execute independently within a basic block allows some flexible behaviors;
  for example, the interleaved behavior in Fig. 2, becomes possible. In the SIMT-Step models, SCF and weaker
  models permits independent execution around memory operations." [P p.12]
- Synchronous: "First, T-Sync-Arrive fires once all threads are aligned on the instruction ... which selects
  a dynamic block in which all active threads share the same program counter. This triggers an update to the
  synchronous-instruction status in the dynamic block (db.sis), setting the entry for the synchronous
  instruction to True. Once this status is set, threads proceed with the T-Sync-Execute step, where each
  thread may take a step individually according to the thread-local semantics (→t). Our SIMT-Step model SM
  instantiates memory operations as synchronous." [P p.12]
- Collective: "These rules apply when all active threads in a dynamic block are aligned at the same
  instruction. In this case, the instruction is executed atomically across the threads, and its semantics
  (→g) are defined over the group state rather than an individual thread." [P p.13]
- ExecSG: "applies the subgroup semantics, producing updated memory and per-thread register values. For
  example, if I is subgroupAdd, ExecSG sums the input values provided by all active threads and returns the
  result to each thread." [P p.13] (Equality in the rule: one result.)
- ExecMem_collective: "given the active thread set, the instruction, their registers, and the global memory,
  it returns a set of possible outcomes representing the nondeterminism of concurrent memory effects when
  threads write to the same address. The operational rule chooses one such outcome". [P p.13]
  (Membership in the rule: a set of results.)
- "In our SIMT-Step models, all direct variants (CM, SM, SCF, and SSO) execute subgroup operations
  collectively, as non-collective semantics quickly become complex (see Sec. 4.4). The strongest model (CM)
  also executes loads collectively, ensuring threads observe the same value when reading the same location.
  Collective store semantics are less clear, but could be defined for example, by selecting the value from
  the highest-ID thread. However, some GPU models (e.g., CUDA) leave this undefined, stating that 'which
  thread performs the final write is undefined' [45, §7.1]." [P p.13]

### 3.6 Control-flow rules (Fig. 8, [P p.13]), transcribed as printed

```
I[σ.pc] = branch(ℓ)
(db', D') = get_child(σ.db, ℓ, σ.db.T, D)
------------------------------------------------------- (T-Ubranch)
⟨σ, M, D⟩ →t ⟨σ[pc := db'.b, db := db'], M, D'⟩

I[σ.pc] = branchCond(c, ℓt, ℓf)      b = eval(c, σ.R)
(db', D') = get_child(σ.db, (b ? ℓt : ℓf), σ.db.T, D)
------------------------------------------------------- (T-Cbranch)
⟨σ, M, D⟩ →t ⟨σ[pc := db'.b, db := db'], M, D'⟩

∃ db ∈ D (Align(db, Σ) ∧
  ∀ i ∈ db.T  I[Σ(i).pc] = branchCond(c, ℓt, ℓf) ∧
  (db_t, D_t) = get_child(db, ℓt, db.T, D) ∧
  (db_f, D_f) = get_child(db, ℓf, db.T, D) ∧
  A_t = {u ∈ db.T | eval(c, σ_u.R)},  A_f = db.T \ A_t ∧
  ∀u ∈ A_t : Σ'(u) = Σ(u)[pc := db_t.b, db := db_t] ∧
  ∀v ∈ A_f : Σ'(v) = Σ(v)[pc := db_f.b, db := db_f])
------------------------------------------------------- (G-Collective-Cbranch)
⟨Σ, M, D⟩ →g ⟨Σ', M, D_t ∪ D_f⟩
```
- Collective control flow: "collective control flow instructions ensure that all threads within a dynamic
  block leave and enter basic blocks together, ensuring that the active thread sets for dynamic blocks are
  known at creation." The unconditional branch, label and merge collective rules are "provided in
  supplemental material ... similar to G-Collective-Local" (`unverified`). [P p.13]
- "The active threads are then partitioned into A_t and A_f depending on whether they satisfy the branch
  condition. ... The group-level transition →g commits these updates and incorporates D_t and D_f into the
  dynamic-block set." [P p.14]
- Diverged sets: "If a thread set diverges to two different dynamic blocks, SIMT-Step conservatively permits
  the most permissive behavior across the two sets: arbitrary interleavings. However, a specification may
  choose to prioritize one divergent path over another, with paths synchronizing at the merge block. It would
  not be difficult to extend SIMT-Step to support such constraints. Indeed, earlier versions of the CUDA
  documentation state that divergent paths are serialized (§4.1[43])." [P p.14]
- "Our SIMT-Step model SCF (along with the stronger models) instantiates control flow instructions to be
  collective." [P p.14]

### 3.7 Independent branches, unknown thread sets, implicit synchronization (§4.3, [P p.14-15])

- Design constraints: "(1) we utilize an operational semantics; (2) we avoid introducing complex mechanisms
  such as speculative execution or symbolic values; and (3) subgroup operations remain collective, since they
  must combine values across all threads in a dynamic block. Under those constraints, we propose the weakest
  semantics we are able to derive. Given its complexity, we outline the formalism here and refer the reader
  to our TLA+ implementation for further details." [P p.14]
- Unknown thread sets: "If threads are allowed to branch in a non-collective manner, e.g., T-UBranch and
  T-CBranch from Fig. 8, then dynamic blocks may not know their complete set of executing threads at creation
  time. That is, a thread t could branch out of a dynamic block db and begin executing a new dynamic block
  db', while another thread t' ∈ db.T may eventually take the same branch. However, until t' takes the
  branch, it will not appear in db'.T. To account for this, we add an Unknown Thread Set to dynamic blocks
  db.U to track the set of threads for which it is not yet known whether they will execute the block."
  [P p.14-15]
- Implicit synchronization (the defining property of SSO): "Due to Align, threads must wait to execute a
  collective operation until any potential participating thread has branched to a path where it is guaranteed
  not to execute the collective. Thus, while the collective operations do not individually synchronize
  threads 0 and 1, they are indirectly synchronized through the branch on line 6. As a result, even with
  independent branching, the synchronized behavior is guaranteed when subgroup operations are included. In
  our SIMT-Step models, SSO embodies this behavior. It only provides collective operations around subgroup
  operations, and implements all other relaxations." [P p.15]
  Consequence visible in Fig. 9: a subgroup op whose participant set is a single thread still cannot fire
  until the other subgroup thread has executed its branch.
- TLA+: after any independent branch/terminate, every waiting thread whose block now has
  `unknownSet = {}` and all current threads at the same pc and state is released to `"ready"`
  (`StateUpdate`, MCThreads.tla:58-70).

---

## 4. Candidate instantiations and distinguishing tests

### 4.1 Table 1 [P p.4]

| SIMT-Step model | Description (verbatim) | Tests (relaxed allowed in, synchronous enforced in) |
|---|---|---|
| Collective Memory (CM) | "Memory/subgroup ops, branches, and labels are collective" | (NA, Fig. 3) |
| Sync. Memory (SM) | "Memory is synchronous but not collective" | (Fig. 3, Fig. 2) |
| Sync. Control Flow (SCF) | "Synchronizes at basic block entry, exits via collectives" | (Fig. 2, Fig. 9 without sg) |
| Sync. SG Op (SSO) | "Synchronizes at SG ops and associated control dependencies" | (Fig. 9 without sg, Fig. 9 with sg) |
| Speculative SG Op (Spec) | "May speculatively run SG ops before synchronization" | (Fig. 10, Fig. 11) |
| Symbolic SG op (Symb) | "SG Ops don't synchronize and return symbolic values" | (Fig. 11, NA) |

Caption: "Tests are given as pairs, where the model allows the relaxed behavior in the first test, and
enforces the synchronous behavior in the second. ... The first model (strongest) has no test in which it
shows relaxations; conversely, the last model (weakest) has no test in which it guarantees the synchronous
behavior. Color shading indicates semantic complexity, with the lighter shaded SSO requires extra guards in
semantics, and the darker shaded Spec and Symb requiring advanced semantic concepts, such as speculation and
symbolic reasoning."

"These instantiations can be ordered from stronger (more synchronization) to weaker (more independence). ...
Our tools and implementations focus on the first four models, which we dub direct models, as we deem the
last two models too complex for detailed exploration." [P p.4] Spec and Symb are the "indirect" models: "we
find the semantic consequences of such relaxations highly complex and likely not useful to practitioners.
Accordingly, we do not implement either model in TLA+. We call these models indirect and do not explore them
beyond high-level tests. However, we note they received serious consideration in specification group
discussions, as they allow incredible flexibility in implementations." [P p.15 §4.4]

### 4.2 Instruction class per model

From the paper text (the full table is in the unavailable supplement):

| Model | Subgroup ops | Memory ops | Control flow (branch/label/merge) | Source |
|---|---|---|---|---|
| CM | collective | collective (loads; store semantics "less clear") | collective | Table 1; [P p.13] |
| SM | collective | synchronous | collective | [P p.12], [P p.14] |
| SCF | collective | independent | collective | [P p.12], [P p.14] |
| SSO | collective, Align needs U = ∅ | independent | independent | [P p.15] |
| Spec | may fire with the threads currently in db.T; executions where an unknown thread later joins are pruned | (not specified) | independent | [P p.15-16], not implemented |
| Symb | independent, return symbolic values concretized later | independent | independent | [P p.16], not implemented |

The TLA+ repository's version of the table [TLA README.md:427-432; MCProgram.tla:283-299]:

| `tla_synchronization_id` | Label | Collective | Synchronous | Independent |
|---|---|---|---|---|
| 1 | SSO | subgroup ops (`OpGroup*`) | none | all remaining |
| 2 | SCF | subgroup ops + control flow (`OpBranch`, `OpBranchConditional`, `OpSwitch`, `OpLabel`) | none | others |
| 3 | SM | subgroup ops + control flow | `OpAtomicLoad`, `OpAtomicStore`, `OpAtomicOr` | others |
| 4 | CM | subgroup ops + control flow + all memory ops | none | others |

### 4.3 The idiomatic tests (verbatim programs and allowed outcomes)

**Fig. 1** [P p.2], participation in converged / diverged / merged code (two threads, one subgroup):
```c
 1 int main() {
 2   // exec. by {0,1}; result of 2
 3   int val_a = subgroupAdd(1);
 4   int val_b;
 5   if (tid == 0)
 6     // exec. by {0}; result of 1
 7     val_b = subgroupAdd(1);
 8   else
 9     // exec. by {1}; result of 1
10     val_b = subgroupAdd(1);
11   // exec. by {0,1}; result of 2
12   int val_c = subgroupAdd(1);
13 }
```
"Intuitively, a compiler should not flatten the if/else control flow even though both paths contain the same
instruction, as it would impact the participating threads, returning 2 instead of 1. Similarly, the system
should ensure that both threads converge before the subgroup operation on line 12." [P p.3]

**Fig. 2** [P p.2], SM test (without line 10) / subgroup-op-as-synchronization (with line 10):
```c
Init: g[0] = 0, g[1] = 0;
 1 int main() {
 2   int index_a, index_b;
 3   if (tid == 0) {
 4     index_a = 0; index_b = 1;
 5   }
 6   if (tid == 1) {
 7     index_a = 1; index_b = 0;
 8   }
 9   atomicStore(&g[index_a], 0);
10   (opt.) subgroupAdd(0);
11   atomicStore(&g[index_b], 1);
12 }
Allowed behaviors
Lockstep:     g[0] == 1 && g[1] == 1 ;
Interleaving: g[0] == 1 && g[1] == 1 || g[0] == 0 && g[1] == 1 || g[0] == 1 && g[1] == 0 ;
```

**Fig. 3** [P p.5], CM test ("executed by many threads across subgroups"):
```c
Initial: int *loc = 0;
1 atomicStore(loc, tid);
2 int read = atomicLoad(loc);
3 assert(subgroupAllEqual(read));
Allowed behaviors
Collective Memory:     assertion passes
Non-collective Memory: assertion fails
```

**Fig. 9** [P p.14], SCF test (without sg ops) / SSO test (with sg ops):
```c
Initial: g[0] = 0, g[1] = 0;
 1 int main() {
 2   int index_a, index_b;
 3   if(tid == 0) index_a = 0; index_b = 1;
 4   if(tid == 1) index_a = 1; index_b = 0;
 5   atomicStore(&g[index_a], 0);
 6   if (tid == 0){
 7     (opt.) subgroupAdd(1);
 8     atomicStore(&g[index_b], 1);
 9   } else{
10     (opt.) subgroupAdd(1);
11     atomicStore(&g[index_b], 1);
12   }
13 }
Allowed behaviors
Synchronized: g[0] == 1 && g[1] == 1 ;
Relaxed:      g[0] == 1 && g[1] == 1 || g[0] == 0 && g[1] == 1 || g[0] == 1 && g[1] == 0 ;
```

**Fig. 10** [P p.15], Spec test (asks for participants, not final state):
```c
Initial: int x = 0;
1 int cond = atomicLoad(x);
2 if (cond == 0) {
3   subgroupAdd(0);
4   atomicStore(&x, 1);
5 }
Allowed subgroup_all participants
Non-speculative: {0, 1}
Speculative:     {0, 1} || {1} || {0}
```
"If speculation is allowed, then any subset of threads can independently execute the collective and then
make the block unreachable, satisfying the speculation." "This is counterintuitive because the speculation
effectively justifies itself." "This exact test spurred a lengthy discussion (with no resolution) within the
specification groups, with an internal discussion board having 89 comments from nearly all major GPU vendors.
Most participants agreed that the behavior was too relaxed, but the flexibility was desirable." [P p.15-16]

**Fig. 11** [P p.16], Symb test (thin air):
```c
Initial: g[0] = 0;
1 int index_a, index_b;
2 if(tid == 0) index_a = 0; index_b = 1;
3 if(tid == 1) index_a = 1; index_b = 0;
4 int b = atomicLoad(&g[index_a]);
5 int a = subgroupBroadcast(b, 0);
6 atomicStore(&g[index_b], a);
Allowed behaviors
Symbolic (thin-air): g[0]==Any
```
"This constitutes a thin-air execution, despite all memory operations being sequentially consistent." "the
SIMT-Step model Symb could theoretically execute subgroup operations symbolically ... At this point, there
are no more possible relaxations. There are no operations that are executing collectively or synchronously.
Thus Symb represents the extreme end of independent subgroup execution." "We observed no out-of-thin-air
values. To avoid such issues (even at the specification level), one approach is to allow a compiler to
replace a subgroup operation with a subgroup synchronization barrier, omitting the collective operation."
[P p.16]

### 4.4 Test patterns and generalization (§5.2, [P p.19])

- CM: "corresponds to Fig. 3 and tests whether memory loads are executed collectively."
- SM: "corresponds to Fig. 2 without the subgroup operation and tests whether memory operations execute
  synchronously."
- SCF: "corresponds to Fig. 9 without the subgroup operations and tests whether threads have synchronous
  control flow."
- SSO: "corresponds to Fig. 9 with the subgroup operations included. It tests if subgroup operations
  synchronize with associated control flow."
- Common pattern: "they construct a racy (scheduler-dependent) program that, under fully independent
  execution, admits all interleavings, then examine which behaviors are allowed (or observed) to infer
  synchronization. The exception is the CM test, which checks atomicity".
- Generalized over W-W, R-W, W-R access pairs: "This gives us 10 possible base tests" (CM has only W-R; SM,
  SCF, SSO have three each, see Fig. 13 columns), arbitrary thread counts / subgroup sizes > 1, buffer
  indexed by thread id ("Each thread accesses its own slot, then the next slot in the subgroup (wrapping at
  the end)").
- Fuzzing: GraphicsFuzz, "100k variants (10K each)"; "While GraphicsFuzz is unaware of subgroup semantics,
  manual inspection confirms that it preserves the actual operations (memory and subgroup operations) and the
  control-flow relationships between them".

---

## 5. Empirical campaign (§7, [P p.20-22])

### 5.1 Setup

- "Tests are written in GLSL and executed using Amber [17]." Requirements: "VK_KHR_shader_subgroup,
  VK_KHR_shader_maximal_reconvergence, and SPIR-V 1.3+."
- Memory orders: "Given that GLSL (and SPIR-V) do not support sequentially consistent atomics, our tests use
  the strongest available operations: release for stores and acquire for loads."
- Grid: "the largest portable grid (65K workgroups × 128 threads)"; "Total runtime is roughly 700 hours".
- Discards: ~14% invalid programs from GraphicsFuzz; <1% per device compiler errors; <1% runtime errors on
  the Samsung device.
- "Results aggregate 10K fuzzed variants per base test, each executed once." [P p.21]

### 5.2 Devices (Table 5, [P p.20])

| GPU | Vendor | SG size |
|---|---|---|
| Radeon RX 7900 | AMD | 64 |
| RTX 4070 Super | NVIDIA | 32 |
| Tegra Orin | NVIDIA | 32 |
| Iris Xe Graphics | Intel | 16 |
| Mali-G710 MP7 | ARM | 16 |
| Xclipse 940 | Samsung | 32 |
| Adreno 740 | Qualcomm | 64 |
| Adreno 730 | Qualcomm | 64 |
| Adreno X1-85 | Qualcomm | 64 |
| M1 | Apple | 32 |

Imagination is named as excluded ("due to subgroup size 1 on our devices"). Apple M1 runs via
the Asahi Linux Vulkan driver.

### 5.3 Fig. 13 reconstructed [P p.22]

Cell = "number of interleaving outcomes" (blank/green = none). Values recovered from the PDF's embedded text
coordinates (`pdftotext -bbox`, page 22), so column/row assignment is exact.

| GPU | SSO R-W | SSO W-R | SSO W-W | SCF R-W | SCF W-R | SCF W-W | SM R-W | SM W-R | SM W-W | CM W-R |
|---|---|---|---|---|---|---|---|---|---|---|
| Radeon 7900 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8968 |
| RTX 4070 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Tegra Orin | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Iris XE | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 8981 |
| Mali-G710 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 7769 |
| Xclipse 940 | 0 | 7 | 1 | 2 | 4 | 2 | 0 | 5 | 1 | 1 |
| Adreno 740 | 0 | 9 | 1 | 0 | 2 | 0 | 1 | 1 | 0 | 9048 |
| Adreno 730 | 0 | 1 | 0 | 4 | 1 | 14 | 9 | 12 | 8 | 9037 |
| Adreno X1-85 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 9199 |
| M1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Cross-check: Adreno 740 non-CM cells sum to 14, matching "all 14 tests that showed non-synchronous behavior
on the native stack instead exhibited synchronous behavior under Mesa" [P p.21]. The SSO R-W column is zero
on every device.

### 5.4 What the paper concludes (verbatim)

- "We observe that most GPUs exhibit strongly synchronous subgroup behavior across our tests. ... A clear
  exception is that nearly all GPUs do not treat memory operations as collective. This behavior is
  illustrated in Fig. 3, where all non-NVIDIA and non-Apple platforms show the non-collective outcome. This
  observation is noteworthy because there exist subgroup-elect idioms (e.g., from [38]) that rely on
  collective memory operations." [P p.5]
- "Non-collective memory behavior was widely observed across many tested devices. The exceptions were NVIDIA
  and Apple, which showed no such behaviors in our experiments, and the Samsung device, which exhibited only
  non-collective memory in one test. These results suggest that Collective Memory (CM) is too strict."
  [P p.21 §7.1]
- "We observe that Non-synchronous behaviors appear only on Qualcomm-based devices and are extremely rare."
  [P p.21 §7.2]
- Reduction: "succeeding only for one test (SM R-W) on Samsung ... The reduced case shows no obvious pattern
  suggesting an aggressive compiler transformation, and assembly inspection was unavailable." [P p.21]
- Relaxed memory as explanation: "Under RA, the W-R and W-W variants correspond to store buffering and 2+2W,
  respectively [5], where weak outcomes are permitted, while the R-W variants correspond to load buffering,
  whose weak outcome is disallowed under RA. We adapted GPUHarbor [33] to test store buffering and 2+2W
  within a subgroup, observing no relaxed outcomes on Qualcomm and Samsung devices. Thus, relaxed memory does
  not explain the non-synchronous subgroup behavior." [P p.21]
- Bottom line: "Despite this investigation, we cannot determine the root cause of these rare non-synchronous
  observations. They may arise from legal reorderings under relaxed memory (e.g., W-W and W-R under RA), from
  complex hardware or software stack behaviors, or from unintended anomalies (e.g., framework bugs). This
  uncertainty affects interpretation: the model must permit the weakest observed behavior, suggesting SSO
  under RA. If the observations are anomalies, GPUs may instead align with a stronger SM-like model. This
  highlights the difficulty of inferring subgroup semantics empirically and the need for clearer vendor
  guidance." [P p.21]
- NVIDIA and independent thread scheduling: "CUDA's independent thread scheduler (Volta onward) [46], which
  is documented to significantly relax warp behaviors, still exhibits synchronous behaviors on NVIDIA
  devices." [P p.5]

---

## 6. Assumptions and what compilers may do

### 6.1 Structured control flow and maximal reconvergence (§2.2, [P p.7])

- "SIMT-Step relies on two key features, both provided by SPIR-V: structured control flow and maximal
  reconvergence, which dictates how threads merge after divergence. As a target language, SPIR-V requires
  source shading language to support these properties to generate valid code."
- "SPIR-V basic blocks begin with OpLabel and end with a terminator such as OpBranch. A branch instruction is
  preceded by a merge instruction, such as OpSelectionMerge, which names the reconvergence block." "When a
  block branches to multiple successors ... SPIR-V requires a merge instruction to specify the reconvergence
  point. Unstructured control flow (e.g., goto) is disallowed; all control flow must be statically nested and
  explicitly merged."
- "SPIR-V specifies a model for handling divergent control flow known as maximal reconvergence [25]. Under
  this model, all subgroup threads that execute a merge instruction reconverge the first time they reach the
  merge target. Thus, in Fig. 4, an OpGroupAdd in the merge block executes over the same threads that
  executed %entry."

### 6.2 CUDA

- "We note that CUDA does not provide the structured control flow or merge properties that SIMT-Step
  requires. Thus, general CUDA cannot be modeled using SIMT-Step; however, there are likely pragmatic subsets
  that could be targeted." [P p.5]
- "CUDA warp operations take an explicit mask, but this does not eliminate the issue because the mask is
  often derived from __activemask, which itself reflects the active threads." [P p.7]

### 6.3 Compiler transformations that break source-level synchrony

- As-if rule plus cross-thread reasoning: "Even with lockstep hardware, a relaxed specification can still be
  exploited by an optimizing compiler via the as-if rule and cross-thread reasoning. ... In Fig. 2, it could
  rewrite line 4 as index_a = 1; index_b = 0;, causing both threads to store 0 to g[0] and 1 to g[1] in the
  final store (line 11), yielding a legal interleaved behavior despite synchronous hardware. This rewrite
  makes both branches identical, enabling flattening and eliminating divergence, which is inefficient on
  GPUs. It may also improve memory access patterns ... Thus, platform implementers may favor more permissive
  specifications that enable such optimizations, even on synchronous hardware." [P p.3]
- Flattening branches that contain subgroup ops changes participants (Fig. 1 quote in section 4.3).
- Removing a subgroup op: "an optimizing compiler could be tempted to replace the operation with a constant
  0. Is removing the subgroup operation entirely allowed? If so, and under interleaving semantics, then one
  could imagine a sequence of transformations: first, removing the subgroup operation; and next, inducing an
  interleaving behavior. Thus, even a subgroup operation may not be sufficient to provide synchronous
  behavior." [P p.3]
- Control dependencies: collective control flow semantics "require preserving the effects of (control)
  dependencies at the programming language level, which has been controversial, e.g., in the C++ memory
  model. However, enforcing synchronization at control flow instructions does not completely prohibit
  optimizing away control dependencies; they would simply need to be replaced with subgroup synchronization
  instructions, which are expected to be lightweight on current hardware." [P p.14]
- Value analysis: "It becomes difficult to constrain the types of analysis a compiler might perform to deduce
  the result of a computation, especially in the presence of advanced techniques, e.g., [48]." [P p.16]
- Hardware/compiler evolution in related work: dynamic warp formation [16], BOWS/DDOS [14], speculative
  reconvergence [11]: "Such techniques may influence subgroup semantics, altering fairness guarantees or
  allowing subgroup composition to change during execution." [P p.22]

### 6.4 Release/acquire fragment (§4.5, [P p.17-18]): sketch only

- State: per-location history H (sequence of writes), per-thread viewfront `vf` (address -> latest visible
  write); M replaced by augmented history with entries `(v, vf_w)`; `join` = pointwise max.
- Independent memory ops: `(T-Store-RA)` "instead of updating M, append (v, σ.vf) to H[a]"; `(T-Load-RA)`
  "it may read any entry in H[a] whose position is at or after σ.vf[a]. If the selected entry is (v, σ'.vf),
  the load returns v and updates σ.vf to join(σ.vf, σ'.vf)."
- Collectives under RA: three candidate designs, none chosen: "Synchronize completely" (all participants
  join viewfronts before the collective; "may be too strong, especially for collectives that do not directly
  access memory, such as subgroup operations"), "Synchronize on collision", "No persistent synchronization"
  ("likely to admit highly counterintuitive behaviors, particularly because a thread may be unable to reason
  about its own memory view from the outcome of the collective operation").
- "Even this fragment raises additional design questions in the SIMT setting, and a full treatment is left to
  future work." "we did not observe relaxed memory behaviors within a subgroup on any tested platform when
  using a robust memory model testing framework." [P p.17-18]

---

## 7. The TLA+ model

### 7.1 What the paper says it covers

- "an executable semantics written in TLA+, covering the four of the models described in §1.2 under the SC
  memory model" [P p.18 §5]. Spec and Symb: "we do not implement either model in TLA+" [P p.15].
- "We implement the semantics from §4 in TLA+, mirroring the specified states and transitions. Our semantics
  implement over 100 SPIR-V instructions to support a GLSL frontend. We model merge instructions and both
  unconditional and conditional branches. We also implement six subgroup operations, including barriers,
  which are treated as collective operations without computation." [P p.18 §5.1]
- "Memory operations, branches, and labels can be configured as independent or collective. Additionally, any
  instruction can be marked for synchronous execution, which we use to implement the SM model." [P p.18]
- Loops ("the dynamic block stack and merge rules handle per-iteration control flow" [P p.5]), multiple
  subgroups ("partitioning T for each dynamic block" [P p.10]), candidate semantics for threads terminating
  before a merge target [P p.9].
- Toolchain (Fig. 12, [P p.18]): GLSL test -> modified glslang -> SPIR-V -> custom compiler -> TLA+
  instruction structure + TLA+ operational model -> TLC -> test outcome. "We extend SPIR-V and glslang
  (through custom #pragma directives) to include grid-configuration directives, synchronization annotations,
  and intra-shader assertions." [P p.18-19]
- Results (Table 4, [P p.20]); config (x, y) = (number of subgroups, subgroup size):

| Test pair | Model | Config (relaxed, strong) | GLSL LoC | SPIR-V LoC | Relaxed witness states / time | Strong verif. states / time |
|---|---|---|---|---|---|---|
| (NA, Fig. 3) | CM | ⟨NA, (2,2)⟩ | (NA, 21) | (NA, 74) | NA / NA | 5065 / 1 s |
| (Fig. 3, Fig. 2) | SM | ⟨(2,2), (1,2)⟩ | (21, 24) | (74, 93) | 3796 / 1 s | 203 / 1 s |
| (Fig. 2, Fig. 9 no sg) | SCF | ⟨(1,2), (1,2)⟩ | (24, 28) | (93, 104) | 211 / 1 s | 227 / 1 s |
| (Fig. 9 no sg, Fig. 9 sg) | SSO | ⟨(1,2), (1,2)⟩ | (28, 30) | (104, 109) | 308 / 1 s | 233 / 1 s |

  "Each test behaves as expected under each implemented model". "All tests run in under one second. This is
  likely because of how small the tests are, the small number of threads, and the heuristics to only
  interleave at shared state changing actions." [P p.19-20]

So the TLA+ work is bounded model checking of 2- and 4-thread litmus tests.

### 7.2 What the TLA+ repository contains at tag `v1.0.1` (commit f6ac04a, 2026-03-17)

Files: `forward-progress/validation/MCProgram.tla` (1151 lines; dynamic blocks, classification, branch
updates), `MCThreads.tla` (2062 lines; per-instruction handlers, `ExecuteInstruction`),
`MCProgressModel.tla` (129 lines; `Init`, `Step`, `Next`, fairness), `ProgramConf.tla`, `Utils.tla`;
`Homunculus/` (Rust SPIR-V -> TLA+ compiler, ~11.2K lines); four example shaders
`example_shader_program/synchronization/{cm,sm,scf,sso}.comp`; Amber suites under `empirical_tests/`.

- Control flow: `OpBranch`, `OpBranchConditional`, `OpSwitch`, `OpSelectionMerge`, `OpLoopMerge`, `OpLabel`,
  `OpReturn` (README.md:440-441); constructs generated by the compiler are typed Selection / Loop / Continue
  / Switch / Case (Homunculus/compiler/src/codegen/cfg.rs:14-21, 429-453).
- Non-uniform subgroup op handler shape (e.g. `OpGroupNonUniformAll`, MCThreads.tla:1265-1319): wait
  (`state = "subgroup"`) while `unknown_subgroup_threads # {}` or some active thread is at a different pc;
  otherwise compute over `active_subgroup_threads`, assign the result to every active thread, set all of them
  `"ready"` and advance all their pcs in one step.
- Uniform variants (`OpGroupAll`, `OpGroupAny`) and `OpControlBarrier`: report UB when
  `notExecuteSet` intersects the scope ("UB: All threads within subgroup must converge at current block ...",
  MCThreads.tla:988-989, 1067-1068), and compute over all threads of the subgroup/workgroup.
- `OpGroupNonUniformBroadcast`: UB if the id is out of range or names a thread in `notExecuteSet`
  ("UB: Id is not part of the scope restricted tangle ..."), UB if "Id is not dynamically uniform"
  (MCThreads.tla:1446-1454).
- Synchronous (Arrive/Execute) handlers: `OpAtomicLoadSync`, `OpAtomicStoreSync`, `OpAtomicOrSync`
  (MCThreads.tla:651-705, 842-883, 325-367); SIS flags are indexed by workgroup, subgroup and pc
  (`EmptySIS`, MCProgram.tla:329).
- Collective memory: `OpAtomicLoadCollective` gives every active thread the value from one memory snapshot
  (MCThreads.tla:748-839); `OpAtomicStoreCollective` builds one assignment set for all active threads
  (MCThreads.tla:902-941).
- Branch evolution: independent `BranchUpdate` (MCProgram.tla:554-794), collective
  `BranchConditionalUpdateSubgroup` (MCProgram.tla:798-1108); when a thread branches to a merge block, it is
  removed from all sets of every block of the construct it leaves (`constructUpdate`, MCProgram.tla:610-642).
- Initial dynamic block: entry label, id 0, `currentThreadSet = executeSet =` all threads per workgroup,
  empty `notExecuteSet`/`unknownSet`, empty merge stack, no children
  (Homunculus/compiler/src/codegen/common.rs:480-512).
- Scheduling: any ready thread may run, but the running thread keeps running until it is at a memory
  operation or not ready (MCProgressModel.tla:86-98): the "only interleave at shared state changing actions"
  heuristic. Schedulers `HSA`/`OBE` with a workgroup fair-execution set come from the forward-progress
  model the module is built on (MCProgressModel.tla:14-63).
- Checked properties (MCProgressModel.cfg): `Liveness` (all threads eventually terminated),
  `AllInstructionsWithinSet`, `AllThreadStatesAreBounded`, `ThreadBelongsExactlyOne` (each thread is in
  exactly one dynamic block's `currentThreadSet`; MCProgram.tla:1136-1145); constraint
  `globalCounter <= 100`. Test assertions are `Assert` instructions (`OpAssert`, MCThreads.tla:1909-1916).
- Stated limitations (README.md:455-460): only CM/SM/SCF/SSO; "not intended as a complete SPIR-V
  implementation"; "The model uses sequentially consistent-style reasoning in the executable semantics".

---

## 8. Everything the paper says about verification / static reasoning

1. Future work: "Future work includes extending SIMT-Step toward more complete relaxed memory models, for
   example following works such as [23, 42], and integrating it into GPU verification frameworks [36] as a
   formal account of subgroup execution semantics." [P p.5] Ref [36] = Martínez et al., "Kuiper: Correct and
   Efficient GPU Programming with Dependent Types and Separation Logic", PLDI 2026 (doi 10.1145/3808280).
2. Prior verifiers assume lockstep: "Many prior works, including formal specifications [7, 34], modeled
   lockstep subgroup execution, with all converged threads advancing together instruction by instruction.
   This assumption seems to remain common in developers, where lockstep execution is often taken as the
   default mental model." [P p.3] ([7] = GPUVerify, [34] = GKLEE.)
3. Related work: "[49] addresses producer-consumer synchronization across subgroups, but their model assumes
   lockstep execution and therefore does not capture independent thread progress within a subgroup. We
   detailed prior work on GPU verification in this area in Sec. 1 and provide a comprehensive history in
   supplementary material." [P p.21-22]
4. Uniformity analysis: "Recent work analyzes WebGPU shaders (WGSL) to statically identify uniform program
   points that are executed by all threads in a subgroup. This analysis enables compiler-checkable safe
   execution of uniform subgroup operations [31]." [P p.22] ([31] = Lee-Jones, Wickerson, Donaldson, PLDI
   2026.)
5. Workgroup barriers / textual alignment correspond to dynamic blocks with a stronger uniformity
   requirement, else UB (section 2.9).
6. Portability warning for idioms: "collective memory behavior has been assumed by several classic GPU
   optimization techniques, such as leader election [39]. Thus, these idioms are unlikely to be reliable
   across diverse GPUs; luckily modern subgroup APIs provide safer and more portable alternatives." [P p.21]
7. The word "verify" in the paper otherwise refers to TLC model checking of the litmus tests ("We verify the
   behavior of a pragmatic subset of the models using TLA+" [P p.6]; Table 4 "Strong Verif.").

---

## 9. Classification: deterministic / nondeterministic / relational (reader's analysis of the rules)

Deterministic given the pre-state (rule has a functional premise):
- thread-local computation `R' = Exec(I, σ.R)` and operand evaluation `eval(Operand, σ.R)`;
- branch direction `b = eval(c, σ.R)`; partition `A_t`, `A_f` in the collective branch;
- `get_child` (written as a function of parent block, target label, thread set, D);
- subgroup-operation result: `(M', {R'_u}) = ExecSG(db.T, I, {Σ(u).R}, M)` is an equality, so the result is
  a function of the participant set, the static instruction, the participants' registers and memory;
- shape of the dynamic execution graph once each thread's sequence of branch directions is fixed: Initial,
  Branching, Reconvergence, Non-repeating and Acyclic leave no freedom in who shares an instance. (The
  WarpDRF proof outline states the related fact "Primitive
  readiness, participants, and arguments depend only on thread code and local values" [§3.3 proof outline, p.8].)

Nondeterministic (choice points):
- which thread takes a →t step, or which aligned dynamic block takes a →g step: arbitrary interleaving of
  independent instructions, including between diverged sets ("arbitrary interleavings" [P p.14]);
- order of individual executions after T-Sync-Arrive;
- `ExecMem_collective` returns a set of outcomes (colliding collective stores);
- under RA, which history entry a load reads;
- Spec: whether a subgroup op fires early with the currently known threads; Symb: resolution of symbolic
  values;
- data-dependent only: a participant set can differ between schedules when a branch condition depends on a
  shared-memory read that is concurrent with a write. Fig. 10 has this shape: the non-speculative models
  still give the unique set {0,1} there (the writer is blocked at the collective until the other thread has
  read), while Spec allows {0,1}, {1} or {0}.
- artifact-only: numeric dynamic-block ids depend on the schedule (global counter).

Inherently relational across threads (not expressible as a property of one thread's state):
- `db.T` (who is converged with me) and `db.U` (who may still join);
- `Align(db, Σ)`: equality of pcs of all active threads, plus `U = ∅`;
- every →g rule: reads the registers of all participants and writes all of them in one step;
- Reconvergence: the merge instance has the same thread set as the header instance;
- SSO's implicit synchronization: a subgroup op with participant set P waits for threads outside P to
  resolve their branches (Fig. 9), so non-participants are part of its enabling condition;
- synchronous instructions: nobody executes until everybody has arrived.

Purely per-thread: `pc_t`, `R_t`, the sequence of `Local` steps, a thread's own branch direction.

---

## 10. Cross-reference: how the WarpDRF paper uses SIMT-Step (pointers only)

- "We formalize the proof in Rocq over SIMT-Step's synchronous subgroup operations (SSO) [10], in which
  threads advance independently and a primitive waits for every thread that may still reach it." [§1.1, p.2]
- "SIMT-Step provides a family of such models for a single warp, totally ordered by strength ... We examine
  two members of this family. The first is too weak to support WarpDRF, and the next strongest is
  sufficient." Spec "does not provide a sound base semantics for WarpDRF" (its Figure 4 adapts SIMT-Step
  Fig. 10); "Theorem 3.2 (SSO supports WarpDRF)" is mechanized in Rocq "covering structured loops, early
  exits, primitive arguments and results". [§3.3, p.7]
- "we borrow dynamic basic blocks [10] ... each execution of a basic block creates a new dynamic block, and a
  dynamic block is executed by a group of threads rather than by one. ... If a warp primitive occurs in a
  dynamic block executed by the thread set T, and C permits that primitive to occur there, then its
  participants are T. Distinct loop iterations and repeated calls produce distinct dynamic blocks" [§3.1, p.6]
- "Following SIMT-Step, the language assumes structured control flow with explicit merge points [10];
  unstructured control flow is outside this formalization." [§3.1, p.5]

---

## 11. Implications for a deductive verifier

1. Participant set is the only cross-thread datum a subgroup-op specification needs. In all four implemented
   models the op fires once, atomically, over exactly `db.T`, and its result is a function of `db.T` and the
   participants' operands (G-Collective-Subgroup).
2. An instance identifier is needed only so that two threads can be said to be in the same instance (hence
   agree on the participant set and on each other's operands). The paper's `id` is an opaque fresh value and
   the artifact's numbering is schedule-dependent, so neither is a canonical name; the Sec. 3 rules make
   instance identity a function of structural position (parent instance + branch target, or header instance
   for a merge block, with a fresh instance per loop iteration).
3. The participant set follows structural rules that can be mirrored in ghost state: whole subgroup at
   entry; split by the branch condition evaluated per thread; restored to the header's set at the merge
   block; fresh per loop iteration. Evaluating the split needs the branch condition of every thread in the
   set, i.e. facts indexed by thread id, not facts about the current thread only.
4. "Converged" means "same dynamic instance", not "same time". A convergence witness for a full subgroup is
   `db.T = whole subgroup`, which holds at entry, at any block reached only through subgroup-uniform branch
   conditions, and at merge blocks whose header had it.
5. Soundness target: SSO is the weakest implemented model and the one the empirical section says must be
   permitted ("SSO under RA"). Under Spec the participant set of an instance depends on timing (Fig. 10
   allows {0,1}, {1} or {0}), so specifications phrased through structurally derived participant sets are
   unsound there.
6. No lockstep assumption is available: under SCF/SSO, memory operations of converged threads interleave
   arbitrarily, and non-collective memory was observed on 7 of 10 devices (in 7769 to 9199 of the 10K
   variants on six of them, once on Xclipse 940). Anything between two collectives has to be reasoned about
   as ordinary concurrency.
7. In the SC semantics a collective is a rendezvous: all participants have finished the preceding
   instructions of that block, and under SSO every thread that could still have joined has already executed
   the branch that excludes it (U = ∅).
   Under release/acquire the effect on memory views is an open three-way design choice, so SIMT-Step does not
   settle whether a subgroup op orders memory.
8. Structure requirement: SIMT-Step needs structured control flow with explicit merge blocks and maximal
   reconvergence.
9. The semantics is stated at SPIR-V-like block granularity. The paper lists the transformations that
   invalidate source-level reasoning (flattening divergent branches containing subgroup ops, removing a
   subgroup op, cross-thread value reasoning under the as-if rule), so a source-level verifier inherits a
   trust assumption on the compiler.
10. The paper's evidence is TLA+/TLC model checking (2 to 4 threads, 10 litmus tests) and tests on devices;
    the mechanized result over SIMT-Step is the WarpDRF Rocq proof over SSO.
11. Uniform operations and workgroup barriers fit the same model with a stronger precondition (the enclosing
    instance must contain every thread of the scope, else UB).
12. Multi-subgroup programs: the paper's rules are for one subgroup; T is partitioned per subgroup. Threads
    of other subgroups are what make synchronous and collective memory distinguishable (Fig. 3 needs (2,2)).

---

## 12. Not established by the sources read

- Formal definition of `get_child`, of collective label/merge/unconditional-branch rules, and the
  per-instruction-class mode table (supplementary material, not read).
- Function calls: not in the paper's language; WarpDRF says repeated calls produce distinct dynamic blocks.
- Non-atomic memory accesses and data races: outside SIMT-Step, which models SC atomic load/store and
  sketches RA.
- Which model each Rust-to-GPU backend actually guarantees: outside this paper. (This paper's tests require
  `VK_KHR_shader_maximal_reconvergence` [P p.20]; the WarpDRF text says a SPIR-V shader must declare the
  `MaximallyReconvergesKHR` execution mode to get rejoining at structured merge points, "whereas general CUDA
  does not promise an analogous rejoining at arbitrary source-level joins" [§2.2, p.3].)
- Root cause of the Qualcomm/Samsung observations ("we cannot determine the root cause").
