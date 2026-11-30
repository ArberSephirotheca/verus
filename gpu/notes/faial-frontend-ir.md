# faial-subgroup: front end and IR chain (source file -> solver input)

Area: everything in `faial-subgroup` that turns a CUDA/WGSL
source file into solver input. All paths below are relative to that repo root.

Provenance
- Repo HEAD: `0403380a` (merge "integration/subgroup-upstream-20260713"), commit date
  2026-11-03, 2639 commits (`git log`).
- Method: read the OCaml sources. NOTHING was built or executed.
  Anything described as "hand-derived" is my reading of the code applied to an
  example, not tool output.
- Confidence labels used: [V] verified in the cited file/lines; [L] likely (inferred
  from several verified code facts, not executed); [U] unverified.

---------------------------------------------------------------------------------

## 0. One-screen summary

```
 .cu  --(external cu-to-json, libclang; JSON or CBOR)-->  Clang-AST JSON  (also .cjson cache)
 .wgsl --(external wgsl-to-json, naga-shaped JSON)----->  naga-like JSON

 CUDA:  JSON -> C_lang.Program -> D_lang.Program -+-> D_to_imp -> Imp.Kernel -> Imp.Scoped.Kernel
                                                  |      -> (inline calls) -> Encode_assigns -> Encode_asserts
                                                  |      -> Protocols.Kernel (MAP: Protocols.Code.t)
                                                  |      -> drf: Wellformed(Synced/Unsynced) -> Aligned -> [Delinearize]
                                                  |             -> Phasesplit -> Locsplit -> Flatacc -> Symbexp.Proof -> Z3
                                                  |
                                                  +-> (only with --subgroup-size N) Subgroup_source.route_program
                                                         -> Subgroup_source.subgroup_kernel
                                                            (Subgroup_matrix.Kernel + site_controls + ordinary_memory_effects
                                                             + uniform_vars + memory_globals + launch facts)
                                                         -> drf: Memory_event.Subgroup_event -> Subgroup_obligation -> Z3
                                                            + Subgroup_uniformity (participation)
 WGSL:  JSON -> W_lang.Program -> W_to_imp -> Imp.Kernel -> (same Imp -> Protocols path)
```

- The subgroup (WarpDRF) path forks at `D_lang` and does NOT go through
  Imp/Protocols. It is a second, independent extractor (4,066 lines) over the
  C-shaped `D_lang` AST. For every subgroup-routed kernel the ordinary pipeline is
  ALSO run on the same `D_lang` program and its `Protocols.Kernel.t` is kept as
  `loop_protocol` (`drf/bin/app.ml:13-16, 487-512`). [V]
- `--subgroup-size` with a `.wgsl` input is rejected (`drf/bin/app.ml:475-478`). [V]
- There is no textual/JSON reader for any mid-level IR (D_lang, Imp, Scoped,
  Protocols.Kernel, subgroup_kernel). Readers exist only for the two front-end JSON
  dialects and for bare `nexp`/`bexp` expressions (section 4). [V]

---------------------------------------------------------------------------------

## 1. Every IR in the chain

### 1.0 Stage names as printed by the tool itself

`inference/bin/c_ast.ml:236-252` (`c-ast` binary) prints, in order: [V]
```
STAGE 1: C                                  (C_lang.Program)
STAGE 2: C with reads/writes as statements  (D_lang.Program)
STAGE 3: IMP                                (Imp.Kernel)
STAGE 4: Scoped                             (Imp.Scoped.Kernel)
STAGE 5: Scoped, calls inlined
STAGE 6: Protocols                          (Protocols.Kernel)
STAGE 7: stats
```
`drf/bin/app.ml:80-112` (`--stop-at` / `--show-*`) names the checker stages: [V]
`map`, `well-formed`, `aligned`, `delin`, `phase-split`, `loc-split`, `flat-acc`, `symbexp`.
These `--stop-at` stages and the Python/Z3 export are "not available for subgroup
kernels" (`drf/README.md:81-83`).

### 1.1 External AST JSON (not in this repo)

- CUDA: `cu-to-json` from `https://gitlab.com/umb-svl/c-to-json` (libclang based;
  `docker/dev.Dockerfile:40-47`). Invoked as a subprocess with
  `--print-id [--launch-params] [--cbor] -I... -D...`
  (`inference/lib/cu_to_json.ml:40-52`). Output is a Clang JSON AST with extra
  nodes/fields: `LaunchParam`, `LaunchParamWarning`, `ConstBindings`, `shared`,
  `mutated`, `canonicalType`, `qualifierParts`, `id`. CBOR decode: `stage0/lib/cbor_json.ml`. [V]
- A file ending in `.cjson` is read as cached cu-to-json JSON
  (`inference/lib/protocol_parser.ml:121-143, 201-204`; `drf/bin/app.ml:369-381, 415-417`). [V]
- WGSL: `wgsl-to-json` (external; `inference/lib/wgsl_to_json.ml`). JSON mirrors
  naga's IR (comments cite `gfx-rs/wgpu .../naga/src/proc/typifier.rs`,
  `inference/lib/w_lang.ml:2001, 2295`; "naga gives a width in bytes" `w_lang.ml:1070`). [V]

### 1.2 `C_lang` (CUDA only) -- `inference/lib/c_lang/`

- Types: `inference/lib/c_lang/ast.ml:40-174`.
  `c_expr` (24 constructors, `ast.ml:40-99`): `SizeOfExpr | Convert | CXXNewExpr |
  CXXDeleteExpr | RecoveryExpr | CharacterLiteral | ArraySubscriptExpr |
  BinaryOperator | CallExpr | ConditionalOperator | CXXConstructExpr |
  CXXBoolLiteralExpr | Ident | CXXOperatorCallExpr | FloatingLiteral |
  IntegerLiteral | MemberExpr | UnaryOperator | UnresolvedLookupExpr | StmtExpr |
  LambdaExpr | PackExpansion | DependentScopeRef`.
  `c_stmt` (`ast.ml:135-157`): `Skip | BreakStmt | GotoStmt | ReturnStmt | ContinueStmt
  | IfStmt | DeclStmt | WhileStmt | ForStmt | DoStmt | SwitchStmt | DefaultStmt |
  CaseStmt | SExpr | AsmStmt | BarrierOp {op; target; args; loc} | Seq`.
- Top level: `C_lang.Def.t = Kernel | Prototype | Declaration | Typedef | Record |
  UsingNamespace | Enum | LaunchParam` (`c_lang/def.ml:10-21`);
  `Program.t = Def.t list` (`c_lang/program.ml:8`).
- A function is a "kernel" iff it carries `__attribute__((global))`
  (`KernelAttr.Default`) or `__attribute__((device))` (`KernelAttr.Auxiliary`)
  (`c_lang/kernel_attr.ml`, `c_lang/def.ml:64-92`, `c_lang/ast.ml:233-238`).
- `C_lang.Kernel.t` carries C++ identity data: `qualifier`, `decl_id`,
  `type_params`, `template_args`, `specialization_kind`, `primary_template_name`
  (`c_lang/c_kernel.ml:11-34`).
- `Program.parse` (`c_lang/program.ml:177-186`) also (a) rewrites `__shared__`
  scalars `x` to `x[0]` (`rewrite_shared_arrays`), (b) removes comma operators and
  GCC statement-expressions, (c) rewrites `cuda::barrier` method calls to `BarrierOp`.

### 1.3 `D_lang` (CUDA only) -- `inference/lib/d_lang.ml` (2,304 lines)

"`D_lang` makes expression-embedded memory accesses explicit statements"
(`inference/README.md:11`). Same C-shaped AST, plus access statements. [V]

```ocaml
(* d_lang.ml:475-536 *)
type d_subscript = { path : Expr.t Field_path.t; index : Expr.t list; ty : Ty.t; location : Location.t }
type d_write  = { target : d_subscript; source : Expr.t; payload : int option; guard : Expr.t option }
type d_read   = { target : Variable.t; source : d_subscript; ty : Ty.t; guard : Expr.t option }
type d_atomic = { target : Variable.t; source : d_subscript; atomic : Expr.t Atomic.t; ty : Ty.t; guard : Expr.t option }

(* d_lang.ml:538-584 *)
module Stmt = struct
  type t =
    | Skip | Seq of t * t
    | WriteAccessStmt of d_write | ReadAccessStmt of d_read | AtomicAccessStmt of d_atomic
    | BreakStmt | GotoStmt | ReturnStmt of Expr.t option | ContinueStmt
    | IfStmt of { cond : Expr.t; then_stmt : t; else_stmt : t }
    | DeclStmt of Decl.t list
    | WhileStmt of d_cond | ForStmt of d_for | DoStmt of d_cond
    | SwitchStmt of d_cond | DefaultStmt of t | CaseStmt of { case : Expr.t; body : t }
    | SExpr of Expr.t | AsmStmt of Expr.t Asm.t
    | BarrierOp of { op : C_lang.BarrierOp.t; target : d_subscript; args : Expr.t list; loc : Location.t option }
    | LambdaDecl of { var; captures; params; body; ret_ty }
  and d_cond = { cond : Expr.t; body : t }
  and d_for  = { init : ForInit.t option; cond : Expr.t option; inc : t; body : t }
end
```
`D_lang.Expr.t` (`d_lang.ml:18-48`) = C_lang expr minus `ArraySubscriptExpr`,
`StmtExpr`, `LambdaExpr`, `PackExpansion`, `DependentScopeRef`.
`D_lang.Kernel.t = { id : Imp.Function_id.t; decl_id; code : Stmt.t; type_params;
template_args; params; attribute : KernelAttr.t; returns_location : bool }`
(`d_lang.ml:938-948`); `Def.t` same 8 cases as C_lang (`d_lang.ml:979-994`).

What `rewrite_exp` does (`d_lang.ml:1449-1739`): every array read becomes
`ReadAccessStmt` into a fresh `@AccessStateN` variable (kind `ReadResult`); every
store becomes `WriteAccessStmt` (with literal `payload` when the stored value is an
integer/bool literal, after conversion to the element type, `d_lang.ml:1853-1874`);
`atomic*` builtins become `AtomicAccessStmt`; every non-void call is hoisted into
`DeclStmt [@AccessStateN = call]` (kind `FunctionResult`); accesses in the RHS of
`&&`, `||`, `?:` get a `guard` (`stamp_guard`, `d_lang.ml:1355-1362, 1635-1655`).
`switch` is lowered to an if-chain when every case ends in `break`
(`lower_switch`, `d_lang.ml:1926-2086`). Loop conditions' hoisted reads are
replayed before the loop and at the end of each iteration (`d_lang.ml:2146-2163`).
Also recognised by name here: `curand_init`, `curand_*` reads (`d_lang.ml:1327-1343, 1606-1632`).
`D_lang.Wmma_call.kind = Fill_fragment | Load_matrix_sync | Mma_sync |
Store_matrix_sync`, classified purely by callee NAME (`d_lang.ml:1231-1260`).

Passes on `D_lang.Program` before lowering:
- `Synthesise_launches.rewrite_program` (only with `--assume-launch`): each
  `LaunchParam` becomes a synthetic `__global__` pseudo-kernel named
  `<kernel>@<file>_<line>` whose body is: const-binding decls; `assert(gridDim.{x,y,z} == ...)`;
  `assert(blockDim.{x,y,z} == ...)`; `assert(path_condition)`; call to the launched
  kernel, which is demoted to `Auxiliary` (`inference/lib/synthesise_launches.ml:14-22, 50-62, 120-161, 293-307`). [V]
- `Lift_lambdas.lift_program`: lambdas -> synthetic `Auxiliary` kernels (`lift_lambdas.ml:5-20`).

### 1.4 `Imp` -- `imp/lib/` (5,068 lines, language-agnostic)

Three sub-IRs.

(a) `Imp.Infer_exp.t` / `Imp.Infer_stmt.t` (pre-inference, still has break/continue/
return/while and "unknown" expressions):
```ocaml
(* imp/lib/infer_exp.ml:4-21 *)
type n = Var of Variable.t | Num of int | Unary of N_unary.t * t | Binary of N_binary.t * t * t
       | NCall of string * t list | NIf of t * t * t | Convert of { ty : Scalar.t; arg : t }
and b = Bool of bool | NRel of N_rel.t * t * t | BRel of B_rel.t * t * t | BNot of t
      | Pred of string * t list | IsThreadUnif of t
and t = NExp of n | BExp of b | Unknown of string
(* imp/lib/infer_stmt.ml:9-55 *)
type t = Skip | Seq | Sync of Sync.t | SyncOp {mode; array; index; loc} | Assert of Infer_exp.t
       | Read {target; path; index; guard} | Atomic {...} | Write {path; index; payload; guard}
       | Foreach {var; last; body} | LocationAlias {target; pointer : Infer_pointer.t}
       | Decl {var; ty; init} | Assign {var; data; ty} | If | Call {result; id; args}
       | Break | Continue | Return of Infer_exp.t option
       | While | DoWhile | For of { init : t; cond : Infer_exp.t; inc : t; body : t }
```
`Unknown lbl` becomes a fresh variable `@UnknownN` (kind `Synthesized`) declared
unset (`infer_exp.ml:126-134, 165-167, 209-211`).

(b) `Imp.Stmt.t` -- `imp/lib/stmt.ml:7-21` (verbatim):
```ocaml
type t =
  | Skip
  | Seq of t * t
  | Sync of Sync.t
  | Assert of Assert.t                (* {visibility : Global | Local; cond : bexp}  imp/lib/assert.ml *)
  | Read of Read.t                    (* {target : (Ty.t * Variable.t) option; path; index; guard} *)
  | Atomic of Atomic_write.t
  | Write of Write.t                  (* {path : nexp Field_path.t; index : nexp list; payload : int option; guard} *)
  | LocationAlias of { target : Variable.t; pointer : Pointer.t }
  | Decl of Decl.t                    (* {var; ty; init : nexp option} *)
  | Assign of { var : Variable.t; data : Exp.nexp; ty : Ty.t }
  | If of (Exp.bexp * t * t)
  | For of (Range.t * t)
  | Star of t                         (* loop whose range could not be inferred *)
  | Call of Call.t                    (* {result; id : Function_id.t; args : nexp list} *)
```
`Imp.Kernel.t = { id; parameters : (Variable.t * (Scalar of Ty.t | Array of Memory.t
| Enum | Unsupported of Ty.t)) list; global_arrays; global_variables : Params.t;
code : Stmt.t; return : nexp option; unsupported; visibility : Global | Device;
grid_dim; block_dim }` (`imp/lib/kernel.ml:110-130` of that file; printed at 135-157).
`Imp.Pointer.t = Base | Row | Lane | Shift {offset : Elements | Bytes{amount; step}}
| Select | Linear` (`imp/lib/pointer.ml:202-217`).

(c) `Imp.Scoped.Code.t` -- `imp/lib/scoped.ml:7-18` (verbatim; binders contain their scope):
```ocaml
type t =
  | Skip | Sync of Sync.t | Assert of Assert.t
  | Access of Mem_access.t            (* {path; index; mode : Access.Mode.t; id} *)
  | Call of (Call.t * t)
  | If of (Exp.bexp * t * t)
  | For of (Range.t * t)
  | Assign of { var : Variable.t; ty : Ty.t; data : Exp.nexp; body : t }
  | Decl of (Decl.t * t)
  | PointerBind of { var : Variable.t; pointer : Pointer.t; body : t }
  | Seq of t * t
```
(d) `Imp.Encode_assigns.t` -- `imp/lib/encode_assigns.ml:4-16`: `Access | Assert |
Sync | If | For | Seq | Skip | Decl {var; ty; body}` (assignments substituted away).

`Imp.Compiler.compile` (`imp/lib/compiler.ml:7-70`) order: `vars_distinct` ->
`resolve_pointers` -> `read_addresses` -> reject if `unnamed_access`
(`UnnamedRegion`) -> `filter_locs` -> `bind_uniform_reads` -> `fix_assigns` ->
`Encode_assigns.from_scoped` -> `Idiom_rewrite.rewrite` ->
`Encode_asserts.from_encode_assigns` -> hoist leading `If(b,p,Skip)`/`Decl` into
`pre`/`local_variables` -> `Kernel.reset_variable_kind`.
`compile_all` (`compiler.ml:72-104`): `Scoped.Kernel.from_imp` ->
`Inline_calls.inline_calls` -> `compile`.

### 1.5 `Protocols` = the memory-access-protocol (MAP) IR -- `protocols/lib/`

THE GRAMMAR, verbatim.

```ocaml
(* protocols/lib/code.ml:8-15 *)
type t =
  | Access of Access.t
  | Sync of Sync.t
  | If of bexp * t * t
  | Loop of { cond_range : Cond_range.t; body : t }
  | Seq of t * t
  | Skip
  | Decl of { var : Variable.t; ty : Ty.t; cond : bexp; body : t }

(* protocols/lib/access.ml:1-9, 40 *)
module Mode = struct
  type t = Read | Write of int option     (* payload: literal stored, for benign races *)
         | Atomic of Exp.nexp Atomic.t
end
type t = { array : Variable.t; index : Exp.nexp list; mode : Mode.t; id : Id.t }   (* Id.t = int *)

(* protocols/lib/sync.ml:3-29 *)
module Mode = struct type t = Arrive | Wait | ArriveAndWait | ArriveAndDrop end
type t = { mode : Mode.t; id : Exp.nexp; participants : Exp.nexp option; loc : Location.t option }
(* __syncthreads = { ArriveAndWait; id = Num 0; participants = None } *)

(* protocols/lib/cond_range.ml:6 *)
type t = { range : Range.t; cond : bexp }

(* protocols/lib/range.ml:4-5, 56-65 *)
module Step = struct type t = Plus of nexp | Mult of nexp end
type direction = Increase | Decrease
type t = { var : Variable.t; ty : Scalar.t; dir : direction;
           lower_bound : nexp; upper_bound : nexp; step : Step.t }      (* both bounds INCLUSIVE *)

(* protocols/lib/exp.ml:5-38 *)
type nexp =
  | Var of Variable.t
  | Num of int
  | Binary of N_binary.t * nexp * nexp
  | Unary of N_unary.t * nexp
  | NCall of string * nexp list
  | ReadResult of { array : Variable.t; version : int; ty : Scalar.t option; address : bool; args : nexp list }
  | Convert of { ty : Scalar.t; arg : nexp }
  | NIf of bexp * nexp * nexp
  | CastInt of bexp
and bexp =
  | Bool of bool
  | NRel of N_rel.t * nexp * nexp
  | BRel of B_rel.t * bexp * bexp
  | BNot of bexp
  | Pred of string * nexp list
  | CastBool of nexp
  | Distinct of nexp list
  | AtomicResult of { target : Variable.t; array : Variable.t; index : nexp list;
                      operation : nexp Atomic.Operation.t }
  | IsThreadUnif of nexp

(* protocols/lib/n_binary.ml:3-13 *)  BitOr | BitXOr | BitAnd | LeftShift | RightShift of Signedness.t
                                      | Plus of s | Minus of s | Mult of s | Div of s | Mod of s
(* protocols/lib/n_unary.ml:1 *)      BitNot | Negate
(* protocols/lib/n_rel.ml:1-7 *)      Eq | Neq | Lt of s | Le of s | Gt of s | Ge of s
(* protocols/lib/b_rel.ml:1 *)        BOr | BAnd
(* protocols/lib/scalar.ml:1-2 *)     type kind = Sint | Uint | Float | Bool   type t = { kind; size : Bit8|Bit16|Bit32|Bit64 }
(* protocols/lib/atomic.ml *)         Operation: Add|Sub|Inc|Dec|And|Or|Xor|Min|Max|Exch|CAS{expected;new_val}
                                      Scope: Device | Block | System

(* protocols/lib/kernel.ml:7-26 *)
type t = {
  name : string;
  global_variables : Params.t;          (* thread-global scalars; Params.t = (bexp * Ty.t) Variable.Map.t *)
  local_variables : Params.t;           (* thread-local scalars *)
  arrays : Memory.t Variable.Map.t;     (* Memory.t = {hierarchy : SharedMemory|GlobalMemory|ConstantMemory;
                                                       size : int option list; data_type : string list; layout} *)
  pre : bexp;                           (* "A thread-local pre-condition that is true on all phases." *)
  code : Code.t;
  visibility : Visibility.t;            (* Global | Device *)
  grid_dim : Dim3.t option;
  block_dim : Dim3.t option;
}
```
- Variables are identified by NAME STRING only (`protocols/lib/variable.ml:43`,
  `compare = String.compare x1.name x2.name`); the GPU runtime variables are the
  literal names `threadIdx.{x,y,z}`, `blockIdx.*`, `blockDim.*`, `gridDim.*`
  (`variable.ml:50-61`). The WGSL path maps `local_invocation_id`->`threadIdx`,
  `workgroup_id`->`blockIdx`, `num_workgroups`->`gridDim`
  (`inference/lib/w_to_imp.ml:98-103`) and
  `global_invocation_id.i`->`tid_i + bid_i*bdim_i` (`w_to_imp.ml:227-232, 329-331`). [V]
- Architecture defaults conjoined into `pre` by `Kernel.apply_arch`: `0 <= tid < bdim`,
  `0 <= bid < gdim`, `dim >= 1`, `warpSize == 32`, plus
  `is_thread_distinct [tid_x;tid_y;tid_z]` (block level) (`protocols/lib/architecture.ml:11-69`). [V]
- Printer (output only): `Kernel.to_s` (`kernel.ml:418-430`), `Code.to_s`
  (`code.ml:267-296`). Concrete syntax produced: `ro a[i] @3`, `rw a[i]`, `rw(1) a[i]`,
  `atomicAdd a[i]`; `__syncthreads;` or `<id>.<mode>(<participants>);`;
  `if (b) {..} else {..}`; `foreach (x ∈ int | lb ≤ x ≤ ub; x += s;↓ if cond) {..}`;
  `int x; assume b;` (a `Decl`; body printed un-nested); `skip;`.

### 1.6 Checker IRs in `drf/lib` (ordinary path) -- for orientation only

```ocaml
(* drf/lib/unsynced.ml:6-12 *)  type t = Skip | Assert of bexp | Access of Access.t | Cond of bexp * t
                                       | Loop of Norm_range.t * t | Seq of t * t
(* drf/lib/synced.ml:6-7 *)     type t = Sync of Unsynced.t | SeqLoop of (Unsynced.t * loop) | Seq of t * t
                                and loop = { cond_range : Cond_range.t; body : t * Unsynced.t }
(* drf/lib/wellformed.ml:7 *)   Code.t = SInst of Synced.t | UInst of Unsynced.t | Both of Synced.t * Unsynced.t
(* drf/lib/aligned.ml:75-79 *)  Code.t = Sync of Unsynced.t | Loop of {cond_range; body} | Seq of t * t
(* drf/lib/phasesplit.ml:8-9, 41-54 *)  Phased.t = { code : Unsynced.t; ranges : Cond_range.t list }
(* drf/lib/locsplit.ml:8-21 *)  Kernel.t = { name; array_name; global_variables; local_variables; ranges; code : Unsynced.t }
(* drf/lib/flatacc.ml:13-14, 36, 60-69 *)
   CondAccess.t = { access : Access.t; cond : bexp }     Code.t = CondAccess.t list
   Kernel.t = { name; array_name; approx_local_variables; exact_local_variables; code; pre; runtime }
(* drf/lib/symbexp.ml:452 *)    Proof.t (a Protocols.Formula.t per (phase, array)); Symbexp.translate at :795-797
```
`Wellformed.Code.from_proto` maps EVERY `Sync _` to a full barrier
(`| Sync _ -> SInst Synced.skip`, `drf/lib/wellformed.ml:37`): `Sync.id`, `mode`
and `participants` are not consulted by the DRF pipeline. [V]
`Decl` must be hoisted first (`Kernel.hoist_decls`, `protocols/lib/kernel.ml:268-306`;
`wellformed.ml:38, 125`). Pipeline order: `drf/bin/app.ml:745-810`.

### 1.7 `W_lang` (WGSL only) -- `inference/lib/w_lang.ml` (3,756 lines)

```ocaml
(* w_lang.ml:3121-3167 *)
module Statement = struct
  type t =
    | Block of t list
    | If of { condition; accept : t list; reject : t list }
    | Switch of { selector; cases : switch_case list }
    | Loop of { body : t list; continuing : t list; break_if : Expression.t option }
    | Break | Continue | Return of Expression.t option | Kill
    | Barrier of { storage : bool; work_group : bool; sub_group : bool }
    | Store of { pointer; value }
    | ImageStore of {...}
    | Atomic of { pointer; fun_; value; result; location }
    | WorkGroupUniformLoad of { pointer; result }
    | Call of { function_ : string; arguments; result }
    | SubgroupBallot of { result : Ident.t; predicate : Expression.t option }
    | SubgroupGather of { mode : GatherMode.t; argument; result }
    | SubgroupCollectiveOperation of { op : SubgroupOperation.t; collective_op : CollectiveOperation.t; argument; result }
```
`Expression.t` at `w_lang.ml:2206-2251`; `Program.t = ProgramEntry.t list`,
`ProgramEntry.t = EntryPoint | Declaration | Function` (`w_lang.ml:3705-3744`).
`W_to_imp` (839 lines): `Barrier _ -> Infer_stmt.Sync (Sync.syncthreads ())` for
EVERY barrier regardless of `sub_group` (`w_to_imp.ml:741`); `SubgroupBallot`,
`SubgroupGather`, `SubgroupCollectiveOperation`, `WorkGroupUniformLoad`,
`ImageStore`, `Kill`, `Switch` fall into `| _ -> None`, which keeps only the reads
occurring in their argument expressions (`w_to_imp.ml:764-770`). Entry point's
`@workgroup_size` becomes `block_dim` (`w_to_imp.ml:822-828`). [V]

### 1.8 Subgroup IRs (CUDA only)

`inference/lib/subgroup_matrix.ml` (512) + `.mli` (217); `inference/lib/subgroup_source.ml`
(4,066) + `.mli` (87). Full detail in section 3.

---------------------------------------------------------------------------------

## 2. What is abstracted at each step, and the assumption behind it

### 2.1 Table

| Step | What is dropped / approximated | Mechanism (file:line) | Assumption that makes it OK (as coded / commented) |
|---|---|---|---|
| source -> Clang JSON | macros, templates, overloads resolved by Clang | external | none (Clang semantics) |
| C_lang -> D_lang | expression structure of accesses; evaluation order of hoisted reads/calls | `d_lang.ml:1449-1887` | accesses hoisted in evaluation order; short-circuit operands get `guard`s |
| D_lang -> Imp: data values | all non-integer data. Non-int locals are skipped ("parse_decl: skipping non-int local variable", `d_to_imp.ml:830-836`); float literal -> `Num (Float.to_int n)` with warning (`d_to_imp.ml:122-125`); unsupported expressions -> `Unknown` (`d_to_imp.ml:228-232`) -> fresh unconstrained `@UnknownN` | | array CONTENTS are irrelevant to which cells are touched unless they flow into an index/guard; then they are an unconstrained symbol |
| stored values | only `payload : int option` = the literal stored (`access.ml:8`), used so that two writes of the same literal do not conflict (`Access.Mode.can_conflict`, `access.ml:21-25`; `symbexp.ml` `wval/wknown`) | | "benign data-race" definition; payload dropped when a pointer view changes units (`pointer.ml` `keeps_payload`) |
| reads of shared memory | value of a read = `ReadResult {array; version; ...}`, an uninterpreted symbol `$read_<array>(version, idx...)` (`scoped.ml:445-507`, `read_symbol.ml`). `version` counts same-thread stores sequenced before; loads in a loop that stores to the array are left unbound (fresh unset decl) | `Scoped.Code.bind_uniform_reads` | "A cross-thread store with no barrier in between needs no version bump, since it races with the read on its own" (`scoped.ml:447-450`) |
| integer arithmetic | kept symbolically with signedness on operators and explicit `Convert {ty; arg}`; `sizeof` unknown -> 4 with warning (`d_to_imp.ml:116-120`); `x & 1` -> `x % 2 != 0`; `x & (x-1) == 0` -> `pow2(x) || x == 0` (`d_to_imp.ml:161-188`) | | bit-vector or integer encodings both exist downstream (`protocols/lib/gen_z3.ml:93-115, 172-194`) |
| pure library calls | whitelist -> `NCall`/`Pred`: `divUp, min, max, log2, log, sqrt, __ffs, __ffsll, __clz, __clzll, __popc, __popcll, __umulhi` (`protocols/lib/functions.ml:75-195`); predicates `pow2, pow3, uint32, uint16, uint8, bvumul_noovfl, nonneg, __is_pow2` (`predicates.ml:19-75`); `__is_thread_unif`/`__is_thread_distinct` -> `IsThreadUnif` (`exp.ml:458-466`) | | uninterpreted function with range postcondition |
| other calls | resolved through `D_lang.SignatureDB` (decl id, then name+type, then method lookup) -> `Call` -> fully INLINED (`imp/lib/inline_calls.ml`). Unresolved: `Skip` (`d_to_imp.ml:1031`), result = `Unknown` | | default `Opaque_call_policy.Skip_without_arrays`: a body-less callee with a parameter it can write through makes the kernel REJECTED (`UndefinedKernel`); recursion rejected (`RecursiveCall`) (`opaque_call_policy.ml:16, 37-45`; `inline_calls.ml:401-439`; `rejected_kernel.ml:4-8`) |
| pointers / aliasing | `T *p = a + k` -> `LocationAlias` -> `PointerBind` -> substituted into every access with unit rescaling (`Pointer.Offset.Bytes/Elements`, `Index.Span` for wider views) (`d_to_imp.ml:434-471, 739-809`; `scoped.ml:103-215, 335-347`; `pointer.ml`). Struct/record params are decomposed per field (`Type_tree`, `Field_path`) | | if an access cannot be named in terms of a known array the kernel is rejected (`UnnamedRegion`, `compiler.ml:25-27`). Obligations are generated per array name (`locsplit.ml:40-57`; subgroup: `memory_event.ml` `group_by_location`). "Recognizing a `__restrict__` pointer type does not itself add a no-alias proof" (`inference/README.md:113`) |
| control flow | `if (c) break/continue/return;` -> `Assert (not c)` with `Local` visibility (guards the rest of the scope) (`infer_stmt.ml:128-129`; `encode_asserts.ml:90-93` of that file); any other `break`/`continue`/`return` -> `Skip` (`infer_stmt.ml:152-154`); `goto` -> `Skip` (`d_to_imp.ml:1297`); straight-line conditional scalar assignments are if-converted to `NIf` (`infer_stmt.ml:156-313`) | | |
| `assert`, `static_assert`, `__requires`, `__builtin_assume` | -> `Assert` `Global` (`d_to_imp.ml:505-512, 1046-1050`) -> conjoined into the enclosing binder's `cond` or kernel `pre` (`encode_asserts.ml`) | | user assumption; `--ignore-asserts` drops them |
| loops | section 2.2 | | |
| barriers | `__syncthreads()` and 1-arg `sync(...)` -> `Sync.syncthreads` (`d_to_imp.ml:1036-1045`); `cuda::barrier` methods -> `SyncOp`; inline PTX `bar.sync N[,M]` -> `Sync` (`ptx.ml`) | | DRF checker treats all as full barriers (1.6) |
| Imp -> Protocols | scalar assignments substituted away (`Encode_assigns.from_scoped`); a value whose inlined size exceeds `infer_cond_bound` (default 512 nodes) is replaced by an unconstrained local (`encode_assigns.ml:87-94, 150-166`) | | |
| Protocols -> Flatacc | sequential order inside a phase, loop nesting (ranges become conjuncts) | drf | two-thread reduction |

Kernel parameters: integer scalars and enums become thread-GLOBAL variables with
type-range bounds (`imp/lib/kernel.ml` `ParameterList.to_params`; `scoped.ml:891-896`;
`params.ml:12-13`); pointer/array params become arrays with `GlobalMemory`
(`SharedMemory` if `shared`) (`d_to_imp.ml:631-702`); float and other params are
`Unsupported` and are not bound at all. Integral non-type template parameters
become thread-global variables (`d_to_imp.ml:1583-1593`). [V]

### 2.2 Loops: ranges, strides, invariants

No loop invariant is ever requested or synthesised. Loops are replaced by their
iteration space; the body is analysed once with the loop variable symbolic. [V]

- Inference is syntactic, on `(init; cond; inc)` plus top-level body increments:
  `imp/lib/for.ml:261-334` (`Infer.parse`), bounds `369-392`, step `394-436`.
  Accepted comparators `< <= > >= !=`; accepted increments `+ - * / << >>` by an
  expression. Examples from the code comments: `(int i = 0; i < 4; i++)` ->
  `lower=0, upper=4-1, Increase, Plus 1`; `i > 0; i--` -> `lower = 1+lb, upper=init,
  Decrease`; `i *= k`/`i <<= n` -> `Step.Mult`; `!=` needs a constant-sign total step.
  `while (c) {..; x = x op e}` is tried as a `for` with empty init (`infer_while`, `for.ml:485-487`).
- Representation: `Range.t {var; ty; dir; lower_bound; upper_bound; step = Plus e | Mult e}`
  with INCLUSIVE bounds. As a formula (`protocols/lib/range.ml:130-149`):
  `Plus 1`: `lb <= x <= ub`; `Plus n`: additionally `(x - lb) % n == 0 /\ n > 0`;
  `Mult (Num base)`: `x in {base^k | base^k <= 0xFFFFFFFF} /\ base > 1`;
  `Mult e` with non-literal `e`: prints
  "range_to_cond: unsupported range" and constrains only `e > 1`. [V]
- Later, strided additive loops are re-parametrised over a unit-stride index
  (`drf/lib/norm_range.ml:1-60`).
- Failure to infer -> `Stmt.Star body` (`for.ml:481-483`) -> `For (unknown_range x, s)`
  with a fresh bound `@loop_N` (range `1 <= ? <= @loop_N`). If the loop body
  contains a barrier, `@loop_N` is made thread-GLOBAL (type `char`), otherwise it is
  a thread-local unset declaration (`imp/lib/scoped.ml:737-746, 831-840`). [V]
- Scalars modified in a loop: (i) other additive induction variables get a
  closed form at loop entry `v = v_inc * ((i - lb)/step) + v` (`for.ml:76-100`,
  `extract_incs`) and a final value after the loop (`post_for_assigns`,
  `for.ml:111-133`); (ii) anything else assigned in a loop or branch is re-declared
  unset (havoc) at the loop body head and after the construct
  (`Scoped.Code.fix_assigns`, `scoped.ml:669-733`). So the implicit invariant is
  "true" plus recognised affine induction. [V]
- Barriers inside loops (ordinary path) are handled by `Aligned.PreCode.align`
  (`drf/lib/aligned.ml:39-66`): first iteration peeled, body paired with the
  previous iteration's tail via `Range.prev`, last iteration leaked via
  `Range.lossy_last`. (Checker side; listed here because it constrains what a
  front end must deliver: a `Range.t` with computable `first/prev/next/last`.)
- In the SUBGROUP path loops are NOT turned into ranges at all; see 3.6.

---------------------------------------------------------------------------------

## 3. The subgroup (WarpDRF) extension in the front end

### 3.1 Routing

- Enabled only by `--subgroup-size N` (`drf/bin/app.ml:562-571`). "Without
  `--subgroup-size`, the CLI deliberately uses upstream lowering" (`inference/README.md:40`).
- `Subgroup_source.route_program ?target_config ?only_kernel ?launch_wrappers
  : D_lang.Program.t -> (routed_kernel list, error) result`
  (`subgroup_source.mli:77-82`; impl `subgroup_source.ml:3863-3975`).
  `routed_kernel = Ordinary_source of D_lang.Kernel.t | Subgroup_matrix of subgroup_kernel`.
- A `__global__` kernel takes the subgroup route iff its body syntactically contains
  a "subgroup-requiring" call (`call_requires_subgroup`, `subgroup_source.ml:2020-2024`:
  a WMMA name, one of the 10 collective names with the right arity, or `__syncwarp`)
  or (transitively, fixpoint `close_subgroup_dependencies`, `3889-3906`) calls a
  `__device__` helper that does. `__syncthreads` alone does NOT select the route.
- Steps inside `route_program`: uniquify global kernel names with `_2`, `_3`...
  suffixes (`3668-3714`); inline `--assume-launch` wrappers
  (`Launch_wrapper_link.rewrite_program`, `3162-3666`); compute
  `uniform_preserving_device_calls` (fixpoint over device functions whose bodies
  only combine their arguments, seeded with `["__umulhi"; "make_uint2"]`, `3716-3836`).
- Target configuration is the single supported mapping (`subgroup_matrix.ml:41-129`):
  ```ocaml
  type cuda_lane_mapping = Thread_idx_x_contiguous of { subgroup_size : subgroup_size }
  type t = Cuda of cuda_config | Missing of { target : target }
  (* same_subgroup: left.y = right.y /\ left.z = right.z /\ left.x / size = right.x / size   (:97-107) *)
  ```

### 3.2 Exact list of recognised primitives (all by callee NAME + arity)

`subgroup_source.ml:1823-1861`, `2084-2097`, `d_lang.ml:1231-1260`: [V]

| Source spelling | Arity | IR produced | Phase effect |
|---|---|---|---|
| `__syncthreads` | any | `SM.Stmt.Workgroup_barrier` (kind workgroup, mem_sem `Acq_rel`) | `workgroup_phase += 1` |
| `__syncwarp` | 0, or 1 with statically full mask | `SM.Stmt.Subgroup_barrier` (kind subgroup, `Acq_rel`) | append site id to `subgroup_phase` |
| `warp_sum`, `warp_reduce_sum` | 1 | `Subgroup_collective (Operation_payload {op=Add; collective_op=Reduce})` | none |
| `warp_max`, `warp_reduce_max` | 1 | `... {op=Max; Reduce}` | none |
| `warp_reduce_all` | 1 | `... {op=All; Reduce}` (bool operand) | none |
| `warp_reduce_any` | 1 | `... {op=Any; Reduce}` (bool operand) | none |
| `__shfl_sync(mask, v, lane[, width])` | 3 or 4 | `Gather_payload {mode = Broadcast lane}` | none |
| `__shfl_down_sync(mask, v, d[, width])` | 3 or 4 | `Gather_payload {mode = Shuffle_down d}` | none |
| `__shfl_up_sync(mask, v, d[, width])` | 3 or 4 | `Gather_payload {mode = Shuffle_up d}` | none |
| `__shfl_xor_sync(mask, v, m[, width])` | 3 or 4 | `Gather_payload {mode = Shuffle_xor m}` | none |
| `fill_fragment(frag, value)` | 2 | `Matrix_collective {kind=Fill_fragment; memory=None}` | none |
| `load_matrix_sync(frag, ptr, ldm)` | 3 | `Matrix_collective {Load_matrix_sync; memory=Some (Read footprint)}` | none |
| `mma_sync(d, a, b, c)` | 4 | `Matrix_collective {Mma_sync; None}` | none |
| `store_matrix_sync(ptr, frag, ldm, layout)` | 4 | `Matrix_collective {Store_matrix_sync; Some (Write footprint)}` | none |

Also special-cased: `assert`/`static_assert` at top level -> launch precondition
(3.5); `ggml_cuda_get_physical_warp_size()` evaluates to the configured subgroup
size (`subgroup_source.ml:570-573`); `min/fminf`, `max/fmaxf`, `__half2float`,
`__float2half_rn` in expressions (`190-207`).

- The six `warp_*` names are user-level helper names (ggml-cuda style), trusted BY
  NAME: a call with that name and one argument is treated as a full-warp reduction
  and its body is not examined (`call_is_directly_handled` wins over helper
  inlining, `subgroup_source.ml:2502-2523`). Reduction results are added to
  `uniform_vars`; shuffle results are not (`2004-2010`). [V]
- NOT recognised anywhere in the repo (grep over all `.ml/.mli/.cu/.md` finds no
  code): `__ballot_sync`, `__any_sync`, `__all_sync`, `__match_any_sync`,
  `__match_all_sync`, `__activemask`. The IR has `Collective.Ballot` /
  `Ballot_payload` (`subgroup_matrix.ml:200, 205`) but `subgroup_source.ml` never
  constructs it. [V for the absence of code]
- The cooperative-groups `sync(...)` call and `cuda::barrier`/PTX barriers are
  handled only in the ordinary path; the subgroup extractor ignores `BarrierOp`,
  `AsmStmt`, `LambdaDecl` (`subgroup_source.ml:2911`).
- WMMA: fragment shape is parsed out of the printed C++ type string
  (`fragment<Use, M, N, K, T, Layout>` -> rows = 2nd arg, cols = 3rd arg;
  `fragment_args`, `parse_fragment_shape`, `subgroup_source.ml:1191-1237`); layout
  from the substring `row_major`/`col_major` in the fragment type or layout
  argument (`1239-1257`). `inference/cuda_include/mma.h` (47 lines) is a
  parser-only shim. Footprint type:
  ```ocaml
  (* subgroup_matrix.ml:306-318 *)
  type footprint = Scalar of Access.t
                 | Rectangular of { base : Access.t; rows; cols; leading_dimension : Exp.nexp;
                                    layout : Row_major | Col_major; row : Variable.t; col : Variable.t }
  type memory_effect = Read of footprint | Write of footprint
  ```
  The footprints are extracted but NOT consumed by the checker: `grep
  "matrix_memory_effect|indexed_access|footprint|Rectangular" drf/lib/*.ml` is
  empty; `Memory_event.add_stmt` turns a `Matrix_collective` into a `Boundary`
  event only (`drf/lib/memory_event.ml:239-241`); `drf/README.md:123-125` says the
  same. [V]

### 3.3 Participation masks

```ocaml
(* subgroup_source.ml:1776-1781 *)
let full_subgroup_mask (state : collect_state) (expr : D_lang.Expr.t) : bool =
  match (target_subgroup_size_value state, int_constant_of_expr state expr) with
  | Some size, Some mask when size < Sys.int_size - 1 ->
      Int.equal mask (-1) || Int.equal mask ((1 lsl size) - 1)
  | Some _, Some -1 -> true
  | Some _, Some _ | Some _, None | None, _ -> false
```
- The mask must fold to a compile-time integer constant (`int_constant_of_expr`,
  `561-616`: literals, `constant_values` facts, conversions, arithmetic) equal to
  `-1` or `2^size - 1`. Anything else is a hard extraction error:
  `Unsupported_matrix_call { op; reason = "subgroup ordering requires a statically
  full participation mask" }` (`1805-1813`, `1883-1887`). No partial masks, no
  `__activemask()`, no symbolic masks. The 4th `width` argument of shuffles is ignored. [V]
- "Participation" itself is then checked as control-flow uniformity of the site
  (3.4 `site_control`), not through the mask.

### 3.4 Data model handed to the solver (verbatim)

```ocaml
(* inference/lib/subgroup_source.ml:25-67 == subgroup_source.mli:19-64 *)
type routed_kernel = Ordinary_source of D_lang.Kernel.t | Subgroup_matrix of subgroup_kernel

and ordinary_memory_kind = Ordinary_read | Ordinary_write | Ordinary_atomic

and ordinary_memory_site = { id : int; source_order : int; label : string;
                             location : Stage0.Location.t option }

and ordinary_memory_phase = { workgroup : int; subgroup : SM.Site.id list }

and ordinary_memory_effect = {
  kind : ordinary_memory_kind;
  site : ordinary_memory_site;
  access : Access.t;                       (* array name, index list (nexp), mode *)
  source_conditions : Exp.bexp list;
  runtime_condition : Exp.bexp option;     (* always None when produced by the extractor, :1642 *)
  phase : ordinary_memory_phase;
  target_config : SM.Target_config.t;
}

and site_control = {
  site_id : SM.Site.id;
  source_order : int;
  conditions : Exp.bexp list;              (* enclosing control stack, outermost first *)
  memory_conditions : Exp.bexp list;       (* launch preconditions @ conditions (matrix: + alias/definedness) *)
  uniform_vars : Variable.Set.t;           (* snapshot at the site *)
  numeric_aliases : Exp.nexp Variable.Map.t;   (* snapshot at the site *)
}

and subgroup_kernel = {
  matrix_kernel : SM.Kernel.t;             (* {name; target_config; body : SM.Stmt.t list} -- FLAT list in source order *)
  site_controls : site_control list;
  uniform_vars : Variable.Set.t;
  memory_globals : Variable.Set.t;
  ordinary_memory_effects : ordinary_memory_effect list;
  launch_precondition : Exp.bexp;
  launch_dimensions : Exp.nexp Variable.Map.t;   (* blockDim.* / gridDim.* := expr *)
}

(* inference/lib/subgroup_matrix.ml *)
module Site    = struct type t = { id : int; location; label : string option; may_repeat : bool } end   (* :3-11 *)
module Barrier = struct type mem_sem = No_memory_semantics | Acquire | Release | Acq_rel
                        type kind = { storage : bool; workgroup : bool; subgroup : bool; mem_sem }
                        type t = { site : Site.t; kind : kind } end                                       (* :131-141 *)
module Collective = struct
  type operand = Numeric of Exp.nexp | Bool of Exp.bexp
  type gather_mode = Broadcast_first | Broadcast of nexp | Shuffle of nexp | Shuffle_down of nexp
                   | Shuffle_up of nexp | Shuffle_xor of nexp
  type operation = Reduce | Inclusive_scan | Exclusive_scan
  type subgroup_operation = All | Any | Add | Mul | Min | Max | And | Or | Xor
  type payload = Ballot_payload of { result; predicate : bexp option }
               | Gather_payload of { mode; argument : operand; result : Variable.t }
               | Operation_payload of { op; collective_op; argument; result }
  type t = { site : Site.t; payload : payload } end                                                       (* :185-218 *)
module Stmt = struct
  type t = Workgroup_barrier of Barrier.t | Subgroup_barrier of Barrier.t
         | Subgroup_collective of Collective.t | Matrix_collective of Matrix.collective end               (* :455-460 *)
```
The vocabulary (`storage/workgroup/subgroup`, `GatherMode`, `CollectiveOperation`,
`SubgroupOperation`) is the same as naga's / `W_lang`'s (`w_lang.ml:2929-3033, 3135`),
but only the CUDA extractor populates it.

"Source event". The README term ("subgroup source events", `drf/README.md:14`)
corresponds to two record families:
1. extractor side: one `ordinary_memory_effect` per STATIC access site (read, write
   or atomic statement of `D_lang`) that is not on a thread-private local array,
   plus one `SM.Stmt.t` + `site_control` per barrier/collective/matrix site;
2. checker side (`drf/lib/memory_event.ml:65-105`): `event = Memory of memory |
   Boundary of boundary`, with
   `memory = { origin; source_site : string option; source_order; access;
   source_conditions; runtime_condition; condition; phase : {workgroup; subgroup};
   target_config }` and `boundary = { kind = Workgroup_barrier | Subgroup_barrier |
   Subgroup_collective | Matrix_collective of kind; site; source_order;
   control_conditions; uniform_vars; phase_before; phase_after; target_config }`.
   `memory.condition = b_and_ex (source_conditions @ runtime)` (`:184`).

What exactly goes into `source_conditions` of an access
(`record_ordinary_memory_effect`, `subgroup_source.ml:1603-1653`):
```
Exp.dedup_conditions (alias_conditions @ definedness_conditions @ memory_conditions)
  memory_conditions      = [access guard] @ launch_preconditions @ control_stack   (each normalised)
  alias_conditions       = for every variable reachable from the access/conditions that has a
                           numeric alias:  v == alias(v)  (+ definedness of alias(v)), transitively (:1576-1601)
  definedness_conditions = rhs != 0 for every Div/Mod in the index or conditions (Exp.n_definedness_conditions, exp.ml:482-517)
```
Normalisation: `x & m` with `m+1` a power of two becomes `x % (m+1)`
(`normalize_solver_nexp`, `1429-1485`).
The access itself (`access_of_subscript`, `1487-1562`): array = subscript base name
(field path flattened into the name), rewritten through `pointer_aliases`
(`{source; offset; required_controls}`) or `aggregate_aliases`; an access through
an invalidated / path-dependent pointer alias is a hard error
("pointer alias is path-dependent or invalidated").

Per-site dataflow facts maintained by the extractor (`collect_state`, `263-294`):
`uniform_vars`, `memory_globals`, `thread_x_coordinate_vars`, `constant_values`,
`numeric_aliases`, `pointer_aliases`, `aggregate_aliases`,
`invalid_pointer_aliases`, `private_arrays`, `control_stack`,
`workgroup_phase : int`, `subgroup_phase : Site.id list`,
`launch_preconditions_rev`, `launch_dimensions`. Joins at `if` and loops take
intersections (`join_scalar_facts`, `378-445`; `join_if_scalar_facts`, `482-492`).

Uniformity classification (structural) used to build `uniform_vars`
(`expr_is_source_uniform`, `688-725`; `nexp_is_source_uniform`, `727-768`):
uniform = literals, `blockIdx.*`, `blockDim.*`, `gridDim.*`, `threadIdx.y/z`
(given the x-contiguous config), `threadIdx.x / N` when `N` = configured size,
variables in `uniform_vars`, results of the six reduction helpers, calls to
uniform-preserving functions with uniform args. Non-uniform: `threadIdx.x`,
`threadIdx.x % n`, `NCall`, `ReadResult`, `Pred`, unknown calls. A variable is
added to `uniform_vars`/`constant_values`/`thread_x_coordinate_vars` only if the
enclosing control stack is uniform (`update_scalar_facts_from_expr`, `974-1006`).
Initial `uniform_vars` = ALL kernel parameters (including pointers) + non-type
template parameters (`uniform_vars_of_kernel_params`, `2930-2941`);
initial `memory_globals` = the same set (`1299`).

`memory_globals` = variables that the checker keeps as ONE shared symbol for both
symbolic threads; everything else is renamed per task
(`drf/lib/memory_event.ml` `project_nexp` `:715`, `project_bexp` `:753`, `obligation_goal`
`:866-915`). Final `memory_globals` also absorbs every free name of the launch
precondition (`subgroup_source.ml:3145-3147`).

### 3.5 Launch facts

- `record_assertion` (`subgroup_source.ml:2066-2082`): an `assert`/`static_assert`
  whose enclosing control stack is EMPTY contributes its condition (and its
  definedness conditions) to `launch_preconditions_rev`; if it has the shape
  `blockDim.a == e` or `gridDim.a == e` it is also stored in `launch_dimensions`,
  with `Conflicting_launch_dimension` on disagreement (`2034-2064`). Asserts under
  any control are ignored (no fact).
- `--assume-launch`: wrappers synthesised by `Synthesise_launches` are inlined by
  `Launch_wrapper_link.inline_wrapper` (`3616-3648`): requires "a terminal direct
  kernel call"; resolves the callee by name, arity, then template-argument key,
  then type; binds parameters and INTEGRAL template parameters as declarations;
  alpha-renames callee binders to `@faial_inline_<id>:<name>` (`3182-3191`).
  Missing/ambiguous targets are errors (`3586-3614`).
- Template facts: integral non-type template arguments become `uniform_vars`,
  `memory_globals` and `constant_values` (`add_template_argument_facts`, `830-848`).
- Further ggml-cuda-specific launch rows live in `drf/lib/launch_contract*.ml`
  (5,361 lines).

### 3.6 Phases and loops in the subgroup extractor

- `workgroup_phase` is a counter incremented once per SYNTACTIC `__syncthreads`
  encountered in source order (`enter_workgroup_phase`, `1334-1335`;
  `workgroup_barrier_stmt`, `2013-2018`). `subgroup_phase` is the list of
  `__syncwarp` site ids seen so far (`enter_subgroup_phase`, `1337-1339`); it is
  NOT reset by a workgroup barrier (neither here nor in
  `Memory_event.Phase.enter_workgroup`, `drf/lib/memory_event.ml:49-50`). [V]
- Branches: both arms are walked with the SAME phase state threaded through
  (then-arm first, then else-arm starting from the then-arm's exit phase;
  `collect_stmt` `IfStmt`, `2727-2762`: `else_entry = restore_scalar_facts then_exit
  (scalar_facts_of state)` restores only scalar facts). [V]
- Loops are not converted to ranges. `ForStmt` (`2763-2805`): the body is walked
  ONCE under the guard `cond /\ loop_induction_facts`, where
  `loop_induction_facts` (`2346-2368`) = `[(i - init) % step == 0; init <= i]`
  when the increment is `i = i + c` with a positive constant `c`; the loop
  variable's numeric alias is dropped (`loop_numeric_alias_state`). `while`/`do`
  bodies are walked once under `cond` (`2806-2813`). The loop variable is an
  ordinary non-global variable, hence an independent symbol per symbolic thread in
  the obligation.
- `break`/`continue` under non-uniform control and any `goto` are extraction
  errors (`Unsupported_participation_control`, `2881-2910`); `if (c) return;`
  guards the continuation with `!c` (`early_return_continuation_guard`, `2644-2667, 2719-2726`).
- REPEATED SITES: `Site.t.may_repeat` exists and the checker would refuse a
  repeating memory-ordering barrier (`Repeated_dynamic_site_unsupported`,
  `drf/lib/memory_event.ml:269-285`) and fall back to the loop-aware protocol
  (`drf/bin/app.ml:1075-1080`, `Subgroup_solver.is_repeated_site_boundary`
  `drf/lib/subgroup_solver.ml:926-935`).

### 3.7 Worked example (hand-derived, not tool output)

`examples/drf/drf-subgroup-shuffle-syncwarp.cu`, flags `--subgroup-size 32 --block-dim 32`
(expected exit 0 in `examples/drf/test.ml:170-172`):
```c
__global__ void syncwarp_orders_memory_after_shuffle(int *output) {
  __shared__ int scratch[1];
  if (threadIdx.x == 0) { scratch[0] = 1; }
  int value = __shfl_sync(0xffffffffu, (int)threadIdx.x, 0);
  __syncwarp();
  output[threadIdx.x] = scratch[0] + value;
}
```
Expected extraction by my reading of `collect_stmt`:
```
ordinary#0 order#0  write scratch[0]            control = threadIdx.x == 0   phase W0/S[]
site#0     order#1  __shfl_sync  Gather(Broadcast 0)  control = true          (no phase change)
site#1     order#2  __syncwarp   Subgroup_barrier                             subgroup_phase := [1]
ordinary#1 order#3  read  scratch[0]            control = true               phase W0/S[1]
ordinary#2 order#4  write output[threadIdx.x]   control = true               phase W0/S[1]
uniform_vars ⊇ {output}; memory_globals ⊇ {output}
```
Pair (write scratch[0] @S[], read scratch[0] @S[1]) gets the extra conjunct
`not same_subgroup(t1, t2)`, unsatisfiable with blockDim = 32 = subgroup size. In
`racy-subgroup-shuffle.cu` (no `__syncwarp`) both keys are `[]`, the conjunct is
`true`, and the pair is a race (expected exit 1, `test.ml:152-154`).

The extractor's own text dump (output only) is
`subgroup_kernel_artifact_summary` (`subgroup_source.ml:4054-4066`), first line
`artifact: ocaml-subgroup-matrix-v1`, used by
`inference/test/emit_subgroup_artifact.ml` (which prints
`claim_label: rust_extension_oracle`, line 109).

---------------------------------------------------------------------------------

## 4. CUDA/C++-specific versus language-agnostic; input formats

### 4.1 What is language-specific

CUDA/C++/Clang-specific (inference/lib, ~10.4K lines + 4.9K subgroup):
- `c_lang/` (4,132): Clang node kinds (`FunctionTemplateDecl`, `CXXMethodDecl`,
  `ClassTemplateSpecializationDecl`, `LambdaExpr`, `CXXOperatorCallExpr`, ...),
  `__attribute__((global|device|shared|constant))`, template arguments,
  specialization kinds, `this`, closures, launch parameters.
- Types: C type STRINGS (`qualType`/`desugaredQualType`) parsed by
  `Ty.of_c_string` via `J_type.parse` (`inference/lib/j_type.ml:13-31`); record
  layouts (`offsetBits`, `size`, `align`); typedef resolution; CUDA vector types
  `uintN` with lanes `x,y,z,w` and `make_<type>N` constructors (`d_to_imp.ml:514-530`).
- `d_lang.ml` (2,304) and `d_to_imp.ml` (1,730): C expression forms, pointer
  arithmetic in bytes, `&a[i]`, `*p`, `p->f`, member paths, overload/method
  resolution (`SignatureDB`), `curand_*`, `memcpy` of private scalars, `atomic*`
  name parsing, cooperative-groups `sync`, `cuda::barrier`, inline PTX.
- Launch handling: `c_lang/launch_param.ml` (170), `synthesise_launches.ml` (307),
  `host_translate.ml` (202), `Gv_parser` (GPUVerify-style `//pass` +
  `//--blockDim=[..] --gridDim=[..]` header lines, `protocols/lib/gv_parser.ml`).
- `subgroup_source.ml` (4,066): consumes `D_lang` directly; depends on C++
  identifiers (`decl_id`, qualifiers, template args) for helper resolution and on
  printed C++ type strings for WMMA fragments; primitive recognition is by CUDA
  spelling.

Language-agnostic (but with CUDA vocabulary baked into variable NAMES):
- `stage0/lib` (2,049), `protocols/lib` (6,189), `protocols/parsing` (524),
  `imp/lib` (5,068): `Imp.Kernel.t` downwards. The WGSL front end proves this layer
  is reusable: `W_to_imp.translate : W_lang.Program.t -> Imp.Kernel.t list`
  (`w_to_imp.ml:830-839`) feeds the same `Imp.Compiler.compile_all`.
  `Function_id.of_name` exists for "a front end with no overloading, no namespaces
  and no templates" (`imp/lib/function_id.ml:16-19`).
- `Subgroup_matrix` (types only) is language-neutral; `subgroup_kernel` is
  neutral data (`Exp`, `Access`, `Variable`), but nothing except the CUDA extractor
  builds it.

### 4.2 Is there a stable textual/JSON format for a mid-level IR?  No. (At the commit described here. A later commit added `--export-protocol`, a JSON export of the protocol.)

Evidence: [V]
- `protocols/parsing/` contains exactly: `exp_parser.mly` + `exp_lexer.mll`
  (start symbols `nexp_main`, `bexp_main` only, `exp_parser.mly:37-38`),
  `assumption_parser.ml` (`--assume` clauses), `tactics_parser.mly` +
  `tactics_lexer.mll` (Z3 tactic scripts), `parsers.ml` (three wrappers:
  `TacticParser`, `NExpParser`, `BExpParser`). No statement/protocol/kernel grammar.
- A repo-wide grep for `of_json|from_json|Yojson...from|from_string|from_file`
  outside tests finds JSON readers only for: `Dim3`, `C_lang` (cu-to-json),
  `W_lang` (wgsl-to-json), CBOR, cost-analysis side tools, launch-contract test
  manifests.
- All IRs have printers (`to_s`/`to_string`/`print`) and no readers.
  `codegen/` (`faial-gen`, 673 lines) goes the other way: `Protocols.Kernel.t` ->
  CUDA source text or a TOML table of CUDA strings (`codegen/corvo.ml:29-44`,
  `codegen/tgen.ml:30-51`).
- Tests build IRs as OCaml values (e.g. `inference/test/test_subgroup_source.ml`
  constructs `D_lang.Stmt.t` directly and calls `Source.route_program`).

So the possible targets for a non-CUDA front end are:
1. OCaml API, ordinary DRF: build `Imp.Kernel.t list` -> `Imp.Compiler.compile_all`
   (or build `Protocols.Kernel.t` directly) -> `drf` pipeline. Language-neutral.
2. OCaml API, WarpDRF: build `Subgroup_source.subgroup_kernel` directly (plus a
   `Protocols.Kernel.t` `loop_protocol`, which `drf/bin/app.ml:460-469` requires)
   -> `Memory_event.Subgroup_obligation.obligations` + `Subgroup_uniformity.check_kernel`.
   Or build `D_lang.Program.t` (C-shaped) and reuse `route_program`.
3. JSON, existing dialects: emit the wgsl-to-json dialect (naga-shaped, reasonably
   small, has `Barrier{sub_group}` and `Subgroup*` statements) -- but that path
   cannot reach the subgroup checker today (4.3); or emit the Clang-AST dialect /
   `.cjson` (large and C++-specific).
4. Text: the `--assume` expression syntax is the only stable textual syntax, and
   only for `bexp`/`nexp`.

### 4.3 The WGSL JSON dialect (closest thing to a mid-level JSON IR)

Top level = JSON list of entries (`W_lang.Program.parse`, `w_lang.ml:3749-3752`);
every object has a `"kind"` field (`Rjson.get_kind`, `stage0/lib/rjson.ml:266`).
Entry kinds: `EntryPoint {name, stage, workgroup_size, function}`,
`Function {name, result, arguments, locals, body}`,
`GlobalDeclaration | ConstDeclaration | Override {name, ty, init, ...}`
(`w_lang.ml:3503-3514, 3567-3579, 3636-3673, 3711-3725`).

Fragment below is HAND-CONSTRUCTED from the field names the parser reads
(`w_lang.ml:1290-1313, 1431-1464, 1737-1767, 2617-2724, 2963-3032, 3256-3338`);
it was not produced by `wgsl-to-json` and has not been run through the parser:
```json
[
 {"kind": "EntryPoint", "name": "k", "stage": "Compute", "workgroup_size": [64, 1, 1],
  "function": {
   "name": "k", "result": null,
   "arguments": [ {"name": "tid", "binding": <Binding>,
                   "ty": {"name": null, "inner": {"kind": "Vector", "size": <VectorSize>,
                                                   "scalar": {"kind": "Uint", "width": 4}}}} ],
   "locals": [],
   "body": [
     {"kind": "Barrier", "value": {"storage": true, "work_group": true, "sub_group": false}},
     {"kind": "SubgroupCollectiveOperation", "op": "Add", "collective_op": "Reduce",
      "argument": {"kind": "Literal", "value": {"kind": "u32", "value": 1}},
      "result": {"kind": "SubgroupOperationResult",
                 "ty": {"name": null, "inner": {"kind": "Scalar", "value": {"kind": "Uint", "width": 4}}}}},
     {"kind": "SubgroupGather",
      "mode": {"kind": "ShuffleXor", "value": {"kind": "Literal", "value": {"kind": "u32", "value": 1}}},
      "argument": <Expression>, "result": {"kind": "SubgroupOperationResult", "ty": <Type>}},
     {"kind": "Store",
      "pointer": {"kind": "Access", "base": {"kind": "GlobalVariable", "name": "data", "ty": <Type>},
                  "index": <Expression>,
                  "location": {"filename": "k.wgsl", "line_number": 9, "line_position": 3, "length": 7}},
      "value": <Expression>}
   ]}}
]
```
(`<Binding>`, `<VectorSize>`, `<Type>`, `<Expression>` elided: I did not read
those sub-parsers closely enough to write them out.)
Statement kinds accepted: `Block, If, Switch, Loop, Break, Continue, Return, Kill,
Barrier, Store, ImageStore, Atomic, WorkGroupUniformLoad, Call, SubgroupBallot,
SubgroupGather, SubgroupCollectiveOperation`. Expression kinds: `Literal,
ZeroValue, Compose, Access, AccessIndex, Splat, Swizzle, <ident kinds:
FunctionArgument | GlobalVariable | LocalVariable | CallResult | Constant |
Override | AtomicResult | WorkGroupUniformLoadResult | SubgroupBallotResult |
SubgroupOperationResult>, Load, ImageSample, ImageLoad, ImageQuery, Unary,
Binary, Select, Relational, Math, As, ArrayLength, Derivative`.

LIMITS of this path today: every `Barrier` becomes `__syncthreads`; the three
`Subgroup*` statements are parsed and then dropped except for reads in their
arguments (1.7); `--subgroup-size` + `.wgsl` is an error (`drf/bin/app.ml:475-478`).

### 4.4 The `--assume` / expression text syntax (the only textual input grammar)

`protocols/parsing/exp_parser.mly` + `exp_lexer.mll`: C precedence; operators
`+ - * / %` with unsigned variants `+u -u *u /u %u`; `& | ^ << >> >>u ~`;
`== != < <= > >=` with `<u <=u >u >=u`; `&& || !`; `c ? a : b`; `int(b)`, `bool(n)`;
calls `f(a, ...)` -> `NCall`; registered predicate names -> `Pred`;
`__is_thread_unif(e)`, `__is_thread_distinct(e)`; identifiers may contain `.` and
`$` (so `blockDim.x` is one identifier). Not expressible: `ReadResult`, `Convert`,
`AtomicResult`, `Distinct`.
Assumption clause (`assumption_parser.ml:1-21`):
```
kernel=k_get_rows,binder=i00,line=16: i00 < ne00
binder=nex_prev: nex_prev >= 0
x < 10
```
Binder-scoped assumptions are rejected for subgroup kernels (`drf/README.md:73-75`).
Idiom rewrite rules use the same expression syntax:
`(__umulhi($n, $fdv.x) +u $n) >>u $fdv.y => $n /u $fdv.z ; $fdv.z >=u 1`
(`imp/lib/idiom_rewrite.ml:270-274`).

---------------------------------------------------------------------------------

## 5. Lines of code and rough complexity

Counts are `wc -l` over `.ml/.mli/.mll/.mly` (comments and blanks included).

| Component | Lines | Notes |
|---|---:|---|
| `stage0/lib` | 2,049 | utilities, JSON/CBOR helpers, state monad, streams |
| `protocols/lib` | 6,189 | Exp, Range, Code, Kernel, Ty (510), Gen_z3 (907), Functions, Predicates |
| `protocols/parsing` | 524 | expression + assumption + tactic parsers |
| `imp/lib` | 5,068 | scoped.ml 924, for.ml 487, inline_calls.ml 439, pointer.ml 414, infer_stmt.ml 405, idiom_rewrite 274, type_tree 246, atomic_seed_read 226 |
| `inference/lib` total | 20,122 | |
|   `c_lang/` | 4,132 | parsers.ml 1,156 (Clang node kinds), def.ml 510, expr.ml 503, stmt.ml 441 |
|   `d_lang.ml` | 2,304 | access hoisting, switch lowering, SignatureDB |
|   `d_to_imp.ml` | 1,730 | types/records/pointers/calls -> Imp |
|   launch (`synthesise_launches` + `host_translate`) | 509 | |
|   other CUDA support (`queries` 796, `lift_lambdas` 261, `j_type`, `asm`, `ptx`, `record`, `decl_expr`, ...) | 1,744 | `queries.ml` is statistics only |
|   `protocol_parser.ml` (driver) | 226 | |
|   `w_lang.ml` + `w_to_imp.ml` + `wgsl_to_json.ml` | 4,624 | whole WGSL front end |
|   `subgroup_source.ml(+mli)` | 4,153 | WarpDRF extractor |
|   `subgroup_matrix.ml(+mli)` | 729 | WarpDRF IR types |
| `inference/bin` | 396 | `c-ast`, `wgsl-ast` dump tools |
| `inference/test` | 5,316 | `test_subgroup_source.ml` 3,208 |
| `delin/lib` | 1,364 | delinearisation of index polynomials (optional pass) |
| `codegen` | 673 | `faial-gen`: Protocols -> CUDA/TOML text |
| `ra/lib` | 1,374 | cost-analysis back ends (Maxima, CoFloCo, KoAT, Absynth); not in the DRF chain |
| `approx` | 165 | CI/DI classification helper |
| `drf/lib` (context) | 12,521 | ordinary chain files 1,978; subgroup files (`memory_event` 999, `subgroup_solver` 1,070, `subgroup_uniformity` 339, `subgroup_uniformity_solver` 132, `subgroup_delinearize` 136) 2,676; `launch_contract*` 5,361; `symbolic_launch_evidence` 1,268 |
| `drf/bin` | 4,222 | `app.ml` 1,146 (routing + orchestration) |

`inference/` = 20,122 (lib) + 396 (bin) + 5,316 (test) = 25,834.

Front-end code needed for a NEW source language, judging by the WGSL precedent:
AST+JSON reader 3,756 + lowering to `Imp` 839 lines, with no subgroup support.
The WarpDRF-specific extraction is 4.9K lines and is written against the C AST.

Complexity notes:
- C_lang/D_lang/D_to_imp: breadth (many C++ shapes), not depth.
- Imp: the subtle parts are loop inference (`for.ml`), pointer unit rescaling
  (`pointer.ml`), assignment scoping (`fix_assigns`), read versioning.
- `subgroup_source.ml`: a flow-sensitive abstract interpreter with eight fact
  kinds, path-sensitive pointer aliases (`required_controls`), helper inlining by
  re-walking callee bodies (`collect_subgroup_helper`, `2553-2603`, recursion is an
  error), template-context scoring for overload choice (`2377-2454`), launch-wrapper
  linking with alpha-renaming, and three fixpoints (subgroup helper closure,
  uniform-preserving calls, numeric-alias invalidation).
