# Verus concurrency reasoning machinery: factual map

Scope: upstream Verus checkout (HEAD `bfffda99`, files dated Nov 2026). All paths below are relative to
its root. Everything here was read from the source tree at that commit.
Nothing was built or run, so statements of the form "this example verifies" are NOT confirmed by execution
(they are inferred from the examples test harness, see section 0.2).

Conventions: `file:line` evidence. "ABSENT" means a grep over the stated scope returned no hits.

Syntax note for readers used to older Verus: this checkout writes the post-state of a `&mut` parameter as
`final(x)` and the pre-state as `old(x)` (e.g. `source/vstd/atomic.rs:182-186`); `&mut` is prophecy-encoded
(`source/vstd/proph.rs:106-145`). Spec functions without a body are `uninterp spec fn`; trusted proof axioms are `axiom fn`.

---

## 0. Orientation

### 0.1 Files in this area and what each is

| File | Lines | Content |
|---|---|---|
| `source/vstd/thread.rs` | 273 | `spawn`, `JoinHandle`, `ThreadId`, `IsThread`, `thread_id`, `ghost_thread_id`, `ThreadShareable` |
| `source/vstd/atomic.rs` | 1276 | permission-based atomics `PAtomic*` + `Permission*`; ALSO the built-in logical-atomicity runtime (`AtomicUpdate`, `Resolution`, `UpdatePredicate`, `try_open_atomic_update!`, ...) |
| `source/vstd/atomic_ghost.rs` | 649 | `AtomicU64<K,G,Pred>` etc. = `PAtomic` + `AtomicInvariant` bundle; `atomic_with_ghost!` |
| `source/vstd/invariant.rs` | 639 | `AtomicInvariant`, `LocalInvariant`, `InvariantPredicate`, `OpenInvariantCredit`, `open_*_invariant!` |
| `source/vstd/rwlock.rs` | 714 | verified spin `RwLock<V, Pred>` built with VerusSync (`RwLockToks`) |
| `source/vstd/logatom.rs` | 140 | HOCAP-style logical atomicity traits (`ReadOperation`, `MutOperation`, `ReadLinearizer`, `MutLinearizer`) |
| `source/vstd/proph.rs` | 295 | `Prophecy<T>`, `ProphecyGhost<T>`, `ProphecySeq<T>` |
| `source/vstd/future.rs` | 82 | specs for `core::future::Future` (`obeys_future_laws`, prophetic `view`, `awaited`), `exec_await` |
| `source/vstd/state_machine_internal.rs` | 572 | helper lemmas with custom error messages used by VerusSync codegen; `SyncSendIfSyncSend`, `NoCopy` |
| `source/vstd/tokens.rs` | 851 | token traits (`ValueToken`, `KeyValueToken`, `CountToken`, ...) and collection tokens (`MapToken`, `SetToken`, `MultisetToken`, I-variants) |
| `source/state_machines_macros/src/*.rs` | ~450 KB | `state_machine!`, `tokenized_state_machine!`, `tokenized_state_machine_vstd!`, `case_on_next!`, `case_on_next_strong!`, `case_on_init!` (`lib.rs:65-99`) |
| `source/vir/src/inv_masks.rs`, `modes.rs`, `ast_to_sst.rs`, `early_exit_cf.rs` | | verifier-side enforcement of invariant masks, atomicity, invariant open/close VCs |
| `source/docs/state_machines/src/*.md` | | VerusSync book (many pages are TODO stubs: `tokenization-reference.md`, `operations.md`, `macro-generated-reference.md`, `refinements-reference.md`, `tokenized-overview.md` are 1 line each) |
| `source/docs/guide/src/concurrency.md` | 10 | only a pointer to the VerusSync book |
| `source/docs/guide/src/invariants.md` | 231 | NOT about concurrency invariants: it is "Devising Loop Invariants" (`SUMMARY.md:54`). The concurrency-invariant docs live in rustdoc of `vstd/invariant.rs` and in `reference-opens-invariants.md` |
| `source/docs/guide/src/logatom{,-spec,-open,-call}.md` | | the new `atomically` feature (marked experimental, `logatom.md:6-7`) |

`vstd::thread` and `vstd::future` are gated on `feature = "std"` (`source/vstd/vstd.rs:54-55, 96-97`); vstd is `no_std`-capable
(`source/vstd/vstd.rs:5`); `atomic`, `atomic_ghost`, `invariant`, `rwlock`, `tokens`, `proph`, `logatom` are unconditional (`vstd.rs:43-98`).

### 0.2 Which examples are exercised by the test suite

`source/rust_verify_test/tests/examples.rs:17-26` enumerates: `examples`, `examples/guide`, `examples/resource`,
`examples/state_machines`, `examples/summer_school`, `examples/state_machines/tutorial`,
`examples/state_machines/reference-examples`, `examples/std_test`, `examples/cuckoo_hash_table`, `examples/iterators`.
A first line `// rust_verify/tests/example.rs <cmd>` selects expect-success / expect-errors / expect-failures / expect-warnings / ignore
(`examples.rs:47-90`); default is expect-success.

- `examples/scache/` is NOT in that list, and `examples/scache/rwlock.rs:1` says `ignore`. Treat it as unmaintained.
- `examples/state_machines/disk_example.rs:1`: `ignore --- old experimental example`.
- `examples/state_machines/flat_combine.rs:1`: `expect-warnings`. `tutorial/fifo.rs:1`: `expect-warnings`.
- All other files cited below default to expect-success.

### 0.3 Guide-level statement of what multi-threading is supported

`source/docs/guide/src/features.md:376-397` ("Multi-threading" table):

| Feature | Status |
|---|---|
| `Mutex`, `RwLock` (from standard library) | Not supported |
| Verified lock implementations | Supported |
| Atomics | vstd alternatives |
| spawn and join | Supported |
| Interior mutability | Supported |

Guarantees (`source/docs/guide/src/verus-guarantees.md:10-13, 27-41`): memory safety/UB-freedom, panic freedom, spec conformance.
NOT guaranteed: termination of exec code; "Proving termination for concurrent programs is even more complex and still requires
significant research and development." `vstd::rwlock::RwLock` doc: "this specification does *not* verify the absence of dead-locks"
(`source/vstd/rwlock.rs:273`).

---

## 1. `vstd::thread`

### 1.1 Verbatim API (`source/vstd/thread.rs`)

```rust
#[verifier::external_body]
#[verifier::reject_recursive_types(Ret)]
pub struct JoinHandle<Ret> {
    handle: std::thread::JoinHandle<Ret>,
}

impl<Ret> JoinHandle<Ret> {
    /// Predicate restricting the possible return values. This is determined by the
    /// postcondition of the closure provided when calling `spawn()`.
    pub uninterp spec fn predicate(&self, ret: Ret) -> bool;

    /// Wait for a thread to complete.
    #[verifier::external_body]
    pub fn join(self) -> (r_result: Result<Ret, ()>)
        ensures
            match r_result {
                Result::Ok(r) => self.predicate(r),
                Result::Err(_) => true,
            },
    { ... }
}
```
(`thread.rs:14-53`)

```rust
#[verifier::external_body]
pub fn spawn<F, Ret>(f: F) -> (handle: JoinHandle<Ret>) where
    F: FnOnce() -> Ret,
    F: Send + 'static,
    Ret: Send + 'static,

    requires
        f.requires(()),
    ensures
        forall|ret: Ret| #[trigger] handle.predicate(ret) ==> f.ensures((), ret),
{ ... std::thread::spawn(move || f()) ... }
```
(`thread.rs:106-133`)

```rust
#[verifier::external_body]
pub struct ThreadId { thread_id: std::thread::ThreadId, }          // thread.rs:142-145, "This is an opaque type."

#[cfg(verus_keep_ghost)]
#[verifier::external_body]
pub tracked struct IsThread {}                                     // thread.rs:148-150
impl !Sync for IsThread {}                                         // thread.rs:152-155
impl !Send for IsThread {}                                         // thread.rs:157-160

impl IsThread {
    pub uninterp spec fn view(&self) -> ThreadId;
    /// Guarantees that any two `IsThread` objects on the same thread will have the same ID.
    pub axiom fn agrees(tracked self, tracked other: IsThread)
        ensures self@ == other@;
}                                                                  // thread.rs:169-178
impl Copy for IsThread {}                                          // thread.rs:193-195

#[verifier::external_body]
pub fn thread_id() -> (res: (ThreadId, Tracked<IsThread>))
    ensures res.1@@ == res.0,                                      // thread.rs:199-207

pub axiom fn ghost_thread_id() -> (tracked res: IsThread);         // thread.rs:210

#[verifier::external_body]
#[verifier::accept_recursive_types(V)]
tracked struct ThreadShareable<V> { phantom: marker::PhantomData<V>, }   // thread.rs:215-219  (NOTE: no `pub`)
unsafe impl<V> Sync for ThreadShareable<V> {}                      // thread.rs:221-224
unsafe impl<V> Send for ThreadShareable<V> {}                      // thread.rs:226-229
impl<V> ThreadShareable<V> {
    pub uninterp spec fn view(&self) -> V;
    pub uninterp spec fn id(&self) -> ThreadId;
    pub axiom fn into(tracked self, tracked is_thread: IsThread) -> (tracked res: V)
        requires self.id() == is_thread@, ensures res == self@;
    pub axiom fn borrow(tracked &self, tracked is_thread: IsThread) -> (tracked res: &V)
        requires self.id() == is_thread@, ensures *res == self@;
}                                                                  // thread.rs:231-251
impl<V: Send> ThreadShareable<V> { pub axiom fn send_into(tracked self) -> (tracked res: V) ensures res == self@; }   // 253-261
impl<V: Sync> ThreadShareable<V> { pub axiom fn sync_borrow(tracked &self) -> (tracked res: &V) ensures *res == self@; } // 263-271
```

Observations on this file:
- `ThreadShareable` is declared WITHOUT `pub` (`thread.rs:217`) and there is no constructor in the file; its methods are `pub`.
  As written it cannot be named or created from outside the module.
- `ThreadId` is opaque (no integer view, no ordering, no "index in 0..N"). The comment says Rust has an unstable `as_u64()`
  but "it seems best to stick with Rust's opaque type here" (`thread.rs:138-141`).

### 1.2 Scoped threads

ABSENT. `grep -rn 'thread::scope\|ScopedJoinHandle\|std::thread::Scope\|spawn_scoped'` over the whole checkout
(excluding build `target*/` directories) returns nothing. The only thread-creation primitive is `spawn`
(a wrapper of `std::thread::spawn` with `F: Send + 'static`, `thread.rs:107-110, 121`). Consequently every existing example shares
state across threads through `Arc` (`examples/state_machines/tutorial/counting_to_n.rs:124,148`;
`examples/state_machines/tutorial/fifo.rs:585-591`; `examples/resource/count_to_two.rs:142,287`), never through borrowed stack data.

Also ABSENT in `source/vstd`, `examples`, `source/docs`: any spec or wrapper for `std::sync::Barrier`, `Condvar`, `Mutex`,
`mpsc`/channels, `thread::park`. (`features.md:379-380`: std `Mutex`/`RwLock` "Not supported".) The only lock in vstd is
`vstd::rwlock::RwLock`, which spins (`rwlock.rs:549-570`, `631-699`).

### 1.3 What crosses the thread boundary

1. The closure itself: anything a `move` closure captures, subject to rustc's `F: Send + 'static` check, and the return value
   subject to `Ret: Send + 'static` (`thread.rs:107-110`).
2. Logical facts cross ONLY through the closure contract:
   parent must prove `f.requires(())` at the spawn site; the child assumes it. The child's `ensures` reaches the parent only via
   `handle.predicate(ret) ==> f.ensures((), ret)` after a successful `join` (`thread.rs:112-115, 28-32`).
   `join` returns `Result<Ret, ()>`; in the `Err` case (child panicked) the parent learns nothing.
3. Ghost state crosses as ordinary captured values:
   - `Ghost<A>` is unconditionally `Send` and `Sync` (`source/builtin/src/lib.rs:723-727`).
   - `Tracked<A>` is `struct Tracked<A> { phantom: PhantomData<A> }` (`source/builtin/src/lib.rs:512-514`), so its auto traits follow `A`.
   - Example of a tracked token moving in and a different tracked token moving out:
     `examples/state_machines/tutorial/counting_to_n.rs:144-170` (captures `unstamped_token`, returns `Tracked<X::stamped_tickets>`).
4. Send/Sync of the ghost containers (decides what may be shared vs. moved):
   - `IsThread`: `!Send`, `!Sync` (`thread.rs:152-160`). `examples/thread.rs:25-28` documents that using the parent's `IsThread`
     inside a spawned closure "isn't allowed: Send error".
   - `AtomicInvariant<K,V,Pred>`: `Send + Sync` iff `V: Send`; `LocalInvariant<K,V,Pred>`: `Send` iff `V: Send`, never `Sync`
     (table at `source/vstd/invariant.rs:75-82`; fields `SyncSendIfSend<V>` / `SendIfSend<V>` at `invariant.rs:123-126, 164-167`;
     explicit `impl !Sync for LocalInvariant` at `invariant.rs:171`).
   - VerusSync `Instance` (and therefore all tokens, which embed it) is `Sync + Send` iff ALL storage-field types are `Sync + Send`
     (`source/state_machines_macros/src/concurrency_tokens.rs:106-118, 139`; marker type `SyncSendIfSyncSend<T>` at
     `source/builtin/src/lib.rs:996-1002`).
   - `AtomicUpdate<X,Y,Pred>`: `Send` iff `X: Send` and `Y: Send`; unconditionally `Sync` (`source/vstd/atomic.rs:712-732`).
5. Exec closures have no way to state an invariant mask: "Right now there is no way to specify an invariant mask on an exec closure
   function. All exec closure funcs are assumed to have mask set 'full'" (`source/vir/src/ast_to_sst.rs:4870-4873`); and
   "Right now all closures are assumed to unwind" (`source/vir/src/sst_to_air.rs:2414`).

### 1.4 What is trusted in `vstd::thread`

- `spawn`, `JoinHandle::join`, `thread_id`: `#[verifier::external_body]` (bodies unverified, specs assumed).
- `IsThread::agrees`, `ghost_thread_id`, `ThreadShareable::{into, borrow, send_into, sync_borrow}`: `axiom fn`.
- `JoinHandle`, `ThreadId`, `IsThread`, `ThreadShareable`: `external_body` types; `JoinHandle::predicate`, `IsThread::view`,
  `ThreadShareable::{view,id}`: uninterpreted.
- Soundness of crossing relies on rustc's `Send`/`Sync` checking plus the hand-written `unsafe impl`s above.
- The guide's TCB vocabulary: `external_body` fns and `axiom fn`s are "assumptions"; `--no-cheating` + `#[verus::trusted]`
  confine them (`source/docs/guide/src/tcb.md:7-15, 49-127`).

### 1.5 Usage examples

- `examples/thread.rs:10-17`: two `thread_id()` calls on one thread agree (`is1.agrees(is2)`).
- 2 threads, distinct closures: `examples/state_machines/tutorial/counting_to_2.rs:132-185`.
- 2 threads, ONE named function parameterized by a ghost thread index: `examples/resource/count_to_two.rs:210-223`:
  ```rust
  pub fn thread_routine(
      shared_state: Arc<CounterSharedState>,
      Tracked(oneshot_thread_half): Tracked<OneShotResource>,
      Ghost(which_thread): Ghost<int>,
  ) -> (return_permission: Tracked<OneShotResource>)
      requires
          which_thread == 0 || which_thread == 1,
          oneshot_thread_half@ is HalfRightToComplete,
          shared_state.wf(),
          oneshot_thread_half.id() == shared_state.get_oneshot_id(which_thread),
      ensures
          return_permission@.id() == shared_state.get_oneshot_id(which_thread),
          return_permission@@ is Complete,
  ```
  called from two closures with `Ghost(0)` / `Ghost(1)` (`count_to_two.rs:288-306`). Inside, the proof branches on
  `which_thread` (`count_to_two.rs:241-246`).
- N threads in a loop: `examples/state_machines/tutorial/counting_to_n.rs:128-206` (quoted in section 3.6). This is the ONLY
  verified loop-spawn in the tree (`grep -rn 'spawn(' source/vstd source/rust_verify_test examples`).

---

## 2. Invariants, masks, atomics, `atomic_ghost`

### 2.1 `vstd::invariant` verbatim (`source/vstd/invariant.rs`)

```rust
pub trait InvariantPredicate<K, V> {
    #[verifier::prophetic]
    spec fn inv(k: K, v: V) -> bool;
}                                                                   // invariant.rs:54-57

pub struct AtomicInvariant<K, V, Pred> {                            // invariant.rs:118-126 (proof, external_body)
    dummy: super::prelude::SyncSendIfSend<V>,
    dummy1: super::prelude::AlwaysSyncSend<(K, Pred, *mut V)>,
}
pub struct LocalInvariant<K, V, Pred> {                             // invariant.rs:159-167
    dummy: super::prelude::SendIfSend<V>,
    dummy1: super::prelude::AlwaysSyncSend<(K, Pred, *mut V)>,
}
impl<K, V, Pred> !Sync for LocalInvariant<K, V, Pred> {}            // invariant.rs:171

// generated for both by declare_invariant_impl! (invariant.rs:173-273)
impl<K, V, Pred> $invariant<K, V, Pred> {
    pub uninterp spec fn constant(&self) -> K;
    pub uninterp spec fn namespace(&self) -> int;
}
impl<K, V, Pred: InvariantPredicate<K, V>> $invariant<K, V, Pred> {
    #[verifier::prophetic]
    pub open spec fn inv(&self, v: V) -> bool { Pred::inv(self.constant(), v) }

    pub axiom fn new(k: K, tracked v: V, ns: int) -> (tracked i: $invariant<K, V, Pred>)
        requires Pred::inv(k, v),
        ensures i.constant() == k, i.namespace() == ns;

    pub axiom fn into_inner(tracked $selfid) -> (tracked v: V)
        ensures $selfid.inv(v),
        $($into_inner_clause)* ;
}
declare_invariant_impl!(AtomicInvariant => self => opens_invariants [ self.namespace() ] );   // invariant.rs:272
declare_invariant_impl!(LocalInvariant => self => );                                          // invariant.rs:273

pub struct OpenInvariantCredit;                                      // invariant.rs:312-315 (proof, external_body, non_exhaustive)
#[verifier::create_open_invariant_credit]
pub axiom fn create_open_invariant_credit() -> (tracked c: OpenInvariantCredit);   // invariant.rs:340-343
```

Design rationale recorded in the source:
- Predicate is fixed at the type level (`Pred`) plus a runtime constant `K`, to avoid `reject_recursive_types` on `V`
  (`invariant.rs:9-48`). "the user can always just set K to be `V -> bool`" (`invariant.rs:45-48`).
- `AtomicInvariant::into_inner` is guarded by the mask system; `LocalInvariant::into_inner` is guarded by lifetimes
  (`InvariantBlockGuard<'a>`), because a mask bound cannot be put on a cross-thread send (`invariant.rs:215-257`).
- Opening an invariant spends an `OpenInvariantCredit` ("later credits", Spies et al.) to avoid the Landin's-knot paradox
  (`invariant.rs:279-308`). Credits can be created in exec code but not in a `proof fn`
  ("error: creating an invariant credit in potentially-unbounded ghost code", `invariant.rs:317-339`; `source/vir/src/modes.rs:936-950`
  lists the unbounded contexts: `Closure`, `AtomicallyLoop`, `ProofFn`).

Macros (`invariant.rs:443-495`, `590-639`):
```rust
open_atomic_invariant!($inv => $id => { ... })                 // exec: credit auto-inserted (invariant.rs:444-453)
open_atomic_invariant_in_proof!($credit => $inv => $id => { ... })   // proof (invariant.rs:455-460)
open_local_invariant!($inv => $id => { ... })                  // invariant.rs:591-599
open_local_invariant_in_proof!($credit => $inv => $id => { ... })
```
Expansion (`invariant.rs:462-474`): a block tagged `#[verifier::invariant_block]` containing
`let (guard, mut $id) = open_atomic_invariant_begin($credit, $inv); $body; open_invariant_end(guard, $id);`.
Inside `verus!`, when the call site is in ghost code, the macro name `open_local_invariant` / `open_atomic_invariant` /
`open_atomic_update` / `peek_atomic_update` / `try_open_atomic_update` is rewritten to its `_in_proof` variant
(`source/builtin_macros/src/syntax.rs:1875-1898`), which is why `examples/helping.rs:439` can write
`open_atomic_invariant!(credit => &inv => token => {...})` inside an `atomically` block.

Semantics as documented (`invariant.rs:520-533`):
```rust
{
    let $id: V = /* an arbitrary value */;
    assume($inv.inv($id));
    /* user code block here */
    assert($inv.inv($id));
    consume($id);
}
```

### 2.2 Opening rules actually enforced by the verifier

VIR node: `ExprX::OpenInvariant(Expr /*credit*/, Expr /*inv*/, VarBinder<Typ>, Expr /*body*/, InvAtomicity)` with
`enum InvAtomicity { Atomic, NonAtomic }` (`source/vir/src/ast.rs:1066-1069, 1268`).

VC generation (`source/vir/src/ast_to_sst.rs:2962-3063`):
1. evaluate credit and `inv`; bind `inv` to a temp so it is constant across the block;
2. havoc the inner value; assert `inv.namespace()` is in the current mask (`MaskQueryKind::OpenInvariant`);
3. body mask := current mask with that namespace removed;
4. `assume(inv.inv(inner))`; translate body; `assert(inv.inv(inner))` with error "cannot show invariant holds at end of block".

Mode/shape rules:
| Rule | Evidence |
|---|---|
| cannot open in spec mode ("cannot open invariant in spec mode") | `source/vir/src/modes.rs:3309-3311` |
| "invariants cannot be opened in spec functions" | `source/vir/src/well_formed.rs:1317` |
| credit and invariant expressions must be proof-mode, non-prophetic | `modes.rs:3315-3343` |
| bound variable is proof-mode (tracked) | `modes.rs:3313, 3346` |
| ATOMIC invariant opened from exec code: body may contain at most ONE call to an exec fn marked `#[verifier::atomic]`, NO non-atomic exec call, NO exec loop | `modes.rs:836-858` (design comment), `861-927` (`AtomicInstCollector::validate`: "cannot contain an `exec` loop", "cannot contain non-atomic operations", "cannot contain more than one atomic operation"), `3348-3385` |
| the "one atomic call" count is syntactic over the whole block, not per branch | `modes.rs:856-858` |
| `create_open_invariant_credit` calls do not count as non-atomic | `modes.rs:2051-2061` |
| nested atomic blocks share the outer collector; no atomicity check when already in proof mode or for `NonAtomic` (local) invariants | `modes.rs:3348-3367` |
| no `return`/`break`/`continue` out of an invariant block ("invariant block might exit early") | `source/vir/src/early_exit_cf.rs:18-27` |
| no unwinding inside an invariant block ("unwinding is not allowed in this invariant block") | `source/vir/src/sst_to_air.rs:1941-1944, 2453-2468` |
| `#[verifier::atomic]` on a user exec fn: body is checked to be atomic unless the fn is also `external_body`, in which case atomicity is assumed | `source/docs/guide/src/reference-attributes.md:63-73`; `modes.rs:4211-4215, 4246-4252` |
| "reading and writing through a `PCell` or a `PPtr` are _not_ atomic operations" | `source/vstd/invariant.rs:426-427` |

### 2.3 Invariant-mask system

- Function clause `opens_invariants any | none | [e1, e2, ...]` (`source/docs/guide/src/reference-opens-invariants.md:8-34`);
  the AST also has a set-expression form: `enum MaskSpec { InvariantOpens(Span, Exprs), InvariantOpensExcept(Span, Exprs), InvariantOpensSet(Expr) }`
  (`source/vir/src/ast.rs:1654-1660`). Set-expression use in the tree: `opens_invariants self.namespaces()`
  (`source/vstd/logatom.rs:86, 95, 127, 136`), and in AU specs `outer_mask ISet::<int>::full().remove(FLAG_INV)` /
  `outer_mask any / [FLAG_INV]` (`examples/helping.rs:142, 177`).
- Defaults: exec fn => `any`; proof fn => `none` (`reference-opens-invariants.md:36-40`; `source/vir/src/ast_util.rs:813-824`).
- Namespaces are plain `int`s chosen by the user at `new(k, v, ns)`; identity of invariants for collision purposes is by namespace
  value only (`source/vstd/invariant.rs:562-567`). "TODO: utility for conveniently creating unique namespaces" (`invariant.rs:6-7`).
- Mask representation and checks: `source/vir/src/inv_masks.rs`.
  `enum MaskSet { Empty, Full, Insert{base,elem}, Remove{base,elem}, Arbitrary{set} }` (`inv_masks.rs:16-23`), lowered to
  `vstd::iset::ISet<int>` operations (`inv_masks.rs:200-236`). "All invariant mask related checks are either subset or membership
  queries" (`inv_masks.rs:49`). Query kinds: `OpenInvariant, FunctionCall, OpenAtomicUpdate, UpdateFunctionCall, AtomicUpdateWellFormed`
  (`inv_masks.rs:30-37`). Error messages: "possible invariant collision", "cannot show invariant namespace is in the mask given by the
  scope", "callee may open invariants disallowed at call-site", "callee may open invariants that caller cannot" (`inv_masks.rs:66-170`).
- Call rule: callee's mask must be a subset of the caller's current mask (`inv_masks.rs:308-372`; `ast_to_sst.rs:1435-1466`).
- All `atomic_ghost` atomics use one fixed namespace: `pub open spec const ATOMIC_NS: int = 0;` (`source/vstd/atomic_ghost.rs:17`),
  `AtomicInvariant::new((k, patomic.id()), pair, 0)` (`atomic_ghost.rs:81-82, 169-170`), `well_formed` requires
  `namespace() == ATOMIC_NS` (`atomic_ghost.rs:62-65`). So two `atomic_ghost` atomics cannot be open at the same time, and a user
  invariant opened inside an `atomic_with_ghost!` ghost block needs a namespace != 0 (see `examples/state_machines/fifo_proph.rs:533, 669, 757`
  where the nested invariant uses namespace 1).

### 2.4 `vstd::atomic`: permission-based atomics

Types (macro-generated, `source/vstd/atomic.rs:51-96, 602-704`):
`PAtomicBool, PAtomicU8, PAtomicU16, PAtomicU32, PAtomicU64, PAtomicUsize, PAtomicI8, PAtomicI16, PAtomicI32, PAtomicI64, PAtomicIsize, PAtomicPtr<T>`
with tracked permissions `PermissionBool, PermissionU8, ..., PermissionPtr<T>` and ghost data
`struct PermissionDataU32 { pub patomic: int, pub value: u32 }`. `pub type AtomicCellId = int;` (`atomic.rs:148`).

```rust
pub uninterp spec fn id(&self) -> int;

#[verifier::external_body]
pub const fn new(i: $value_ty) -> (res: ($at_ident, Tracked<$p_ident>))
    ensures equal(res.1@.view(), $p_data_ident{ patomic: res.0.id(), value: i }),

#[verifier::external_body] #[verifier::atomic]
pub fn load(&self, Tracked(perm): Tracked<&$p_ident>) -> (ret: $value_ty)
    requires equal(self.id(), perm.view().patomic),
    ensures equal(perm.view().value, ret),
    opens_invariants none
    no_unwind
{ self.ato.load(Ordering::SeqCst) }

#[verifier::external_body] #[verifier::atomic]
pub fn store(&self, Tracked(perm): Tracked<&mut $p_ident>, v: $value_ty)
    requires equal(self.id(), old(perm).view().patomic),
    ensures equal(final(perm).view().value, v) && equal(self.id(), final(perm).view().patomic),
    opens_invariants none
    no_unwind

#[verifier::external_body] #[verifier::atomic]
pub fn compare_exchange(&self, Tracked(perm): Tracked<&mut $p_ident>, current: $value_ty, new: $value_ty)
    -> (ret: Result<$value_ty, $value_ty>)
    requires equal(self.id(), old(perm).view().patomic),
    ensures
        equal(self.id(), final(perm).view().patomic)
        && match ret {
            Result::Ok(r) => current == old(perm).view().value
                && equal(final(perm).view().value, new) && equal(r, old(perm).view().value),
            Result::Err(r) => current != old(perm).view().value
                && equal(final(perm).view().value, old(perm).view().value) && equal(r, old(perm).view().value),
        },
    opens_invariants none
    no_unwind
```
(`atomic.rs:154-214`). Also `compare_exchange_weak`, `swap`, `into_inner` (`atomic.rs:216-265`); integers add
`fetch_add_wrapping`, `fetch_sub_wrapping`, `fetch_add`, `fetch_sub` (non-wrapping versions carry no-overflow preconditions),
`fetch_and`, `fetch_or`, `fetch_xor`, `fetch_nand`, `fetch_max`, `fetch_min` (`atomic.rs:271-437`); bool has
`fetch_and/or/xor/nand` (`atomic.rs:439-509`); `from_ptr_store/load/swap` on raw pointers with `PointsTo` (`atomic.rs:511-600`).

Facts: every operation is `Ordering::SeqCst`; every operation is `#[verifier::atomic]`, `opens_invariants none`, `no_unwind`,
`external_body` (trusted). A read needs `&Permission`, a write needs `&mut Permission`: data-race freedom of the logical value is by
exclusive permission ownership, and sharing is obtained by parking the permission in an `AtomicInvariant`.
`core::sync::atomic` itself has `assume_specification`s that give "NO support for reasoning about the values inside the atomics"
(`source/vstd/std_specs/atomic.rs:5-7`).

### 2.5 `vstd::atomic_ghost`

```rust
pub trait AtomicInvariantPredicate<K, V, G> {
    #[verifier::prophetic]
    spec fn atomic_inv(k: K, v: V, g: G) -> bool;
}                                                                  // atomic_ghost.rs:12-15

pub struct $at_ident<K, G, Pred> {                                 // atomic_ghost.rs:47-55
    pub patomic: $patomic_ty,
    pub atomic_inv: Tracked<AtomicInvariant<(K, int), ($perm_ty, G), $atomic_pred_ty<Pred>>>,
}
impl<K, G, Pred> $at_ident<K, G, Pred> {
    pub open spec fn constant(&self) -> K { self.atomic_inv@.constant().0 }
    pub open spec fn well_formed(&self) -> bool {
        self.atomic_inv@.constant().1 == self.patomic.id() && self.atomic_inv@.namespace() == ATOMIC_NS
    }
}
impl<K, G, Pred> $at_ident<K, G, Pred> where Pred: AtomicInvariantPredicate<K, $value_ty, G> {
    pub const fn new(Ghost(k): Ghost<K>, u: $value_ty, Tracked(g): Tracked<G>) -> (t: Self)
        requires Pred::atomic_inv(k, u, g),
        ensures t.well_formed() && t.constant() == k,
    pub fn load(&self) -> $value_ty requires self.well_formed(),
    pub fn into_inner(self) -> (res: ($value_ty, Tracked<G>))
        requires self.well_formed(),
        ensures Pred::atomic_inv(self.constant(), res.0, res.1@),
}                                                                  // atomic_ghost.rs:57-107
```
Declared: `AtomicU64, AtomicU32, AtomicU16, AtomicU8, AtomicUsize, AtomicI64, AtomicI32, AtomicI16, AtomicI8, AtomicIsize, AtomicBool, AtomicPtr<T>`
(`atomic_ghost.rs:201-219`).

`atomic_with_ghost!` (`atomic_ghost.rs:221-341`):
```
let result = atomic_with_ghost!(
    $atomic => $operation_name($operands...);
    update $prev -> $next;         // optional
    returning $ret;                // optional
    ghost $g => { /* proof code with tracked `g: G` */ }
);
```
with implicit `assume(atomic.inv(prev, g))` at block start and `assert(atomic.inv(next, g))` at block end (`atomic_ghost.rs:300-319`).
Operations: `load, store, swap, compare_exchange, compare_exchange_weak, fetch_add, fetch_add_wrapping, fetch_sub, fetch_sub_wrapping,
fetch_or, fetch_and, fetch_xor, fetch_nand, fetch_max, fetch_min, no_op` (table `atomic_ghost.rs:260-277`); `no_op` "is entirely a ghost
operation and doesn't emit any actual instruction" (`atomic_ghost.rs:294-296`).
Expansion is literally `open_atomic_invariant!(atomic.atomic_inv.borrow() => pair => { let tracked (mut perm, mut $g) = pair; <one PAtomic op>; proof { $b } proof { pair = (perm, $g); } })`
(`atomic_ghost.rs:463-481` for `store`). For `fetch_add`/`fetch_sub` the user's proof block runs BEFORE the physical op, because the op
has a no-overflow precondition (`atomic_ghost.rs:591-616`).

`struct_with_invariants!` (docs `source/vstd/pervasive.rs:259-380`; implementation `source/builtin_macros/src/struct_decl_inv.rs`)
fills in the `_` type parameters of `AtomicInvariant<_, V, _>`, `LocalInvariant<_, V, _>`, `AtomicBool<_, G, _>`, ... from
```
invariant on $field_name ( with ($dependencies) )? ( forall | ($ident: $type, )* | )? ( where ($where_expr) )?
    ( specifically ($specifically_expr) )? is ($params) { $bool_expr }
```
(`pervasive.rs:314-326`). Indexed (per-element) use over a `Vec` of atomics: `examples/state_machines/dist_rwlock.rs:310-319`:
```rust
invariant on ref_counts with (inst)
    forall |i: int|
    where (0 <= i < self.ref_counts@.len())
    specifically (self.ref_counts@[i])
    is (v: u64, g: DistRwLock::ref_counts<T>)
{
    g.instance_id() == inst@.id()
    && g.key() == i
    && g.value() == v as int
}
```

### 2.6 Small end-to-end examples

- Raw `AtomicInvariant` + `PAtomicBool` + `PCell` spin lock: `examples/basic_lock1.rs:12-96`.
- Same with `atomic_ghost` + `struct_with_invariants!`: `examples/basic_lock2.rs:10-72`.
- Nested opening of two atomic invariants with distinct namespaces (0 and 1), ghost swap only: `examples/invariants.rs:16-38`.
- `examples/atomics.rs:11-54`: `Lock<T>` over `AtomicBool<_, Option<T>, _>`; the rest of the file is commented out.

---

## 3. VerusSync (`tokenized_state_machine!`)

### 3.1 Entry points and what is generated

Macros: `state_machine!`, `tokenized_state_machine!`, `tokenized_state_machine_vstd!`, `case_on_next!`, `case_on_next_strong!`,
`case_on_init!` (`source/state_machines_macros/src/lib.rs:65-99`).

Output is `pub mod <Name> { ... }` (`to_token_stream.rs:71-84`) containing
- `State` struct, `Step`/`Config` enums, relations `init`, `next`, `next_by`, `invariant`, per-transition `show::<tr>` lemmas
  (`to_token_stream.rs:1-6, 96-104`; usage `examples/state_machines/refinement.rs:71-118`);
- for tokenized machines additionally (`concurrency_tokens.rs:1-6, 344-439`): `Instance` type, one token type per tokenized field
  (named exactly as the field), and one "exchange" proof method on `Instance` per `init!`/`transition!`/`property!`
  (`readonly!` gets none: `concurrency_tokens.rs:404-407`).

Trust boundary:
- Each exchange method is emitted as
  `#[verifier::external_body] pub proof fn <tr>(tracked &self, <spec params>, <tracked tokens>) -> ... requires ... ensures ... { unimplemented!() }`
  (`concurrency_tokens.rs:1069-1081`).
- `Instance::clone`, `Instance::id`, constant accessors, token trait methods (`agree`, `unique`, `join`, `split`, `weaken_shared`,
  `weaken`, `arbitrary`) are `external_body` (`concurrency_tokens.rs:168-180, 330-342, 361-365, 1411-1490`).
- `source/vstd/tokens.rs:8-11`: "the tokenized_state_machine! macro creates trusted implementations of all these traits. Therefore all
  the proof functions in here are trusted. The 'collection types' (MapToken, SetToken, MultisetToken) are verified, but the properties of
  these types is still assumed by the Verus macro, so they're still mostly trusted."
- The justification is a pen-and-paper monoid construction (`source/docs/state_machines/src/monoid-formalism.md:1-45`); the `Instance`
  struct comment says "that formalism is not implemented mechanically in Verus" (`concurrency_tokens.rs:99-104`).
- What IS verified per machine: inductiveness lemmas (`#[inductive(tr)]`) and safety conditions (`assert`s and inherent safety
  conditions) (`safety_conditions.rs:6-28`; `source/docs/state_machines/src/invariants.md:40-98`).

`Instance` is `Clone`/`Copy` and carries `id() -> InstanceId` where `pub type InstanceId = super::resource::Loc;`
(`concurrency_tokens.rs:160-202, 361-365, 422`; `source/vstd/tokens.rs:26`). Every token has `instance_id()`; every exchange requires
all tokens' instance ids to match (`strategy-reference.md:36-45`).

### 3.2 All sharding strategies (21)

Authoritative list: `enum ShardableType` (`source/state_machines_macros/src/ast.rs:63-89`) and the attribute-name parser
(`parse_token_stream.rs:462-482`):

`variable, constant, not_tokenized, option, map, imap, multiset, set, iset, count, bool,
persistent_option, persistent_map, persistent_imap, persistent_set, persistent_iset, persistent_count, persistent_bool,
storage_option, storage_map, storage_imap`.

(The book's strategy list in `SUMMARY.md:47-62` predates `imap`/`iset`/`persistent_imap`/`persistent_iset`/`storage_imap` and has no
pages for `persistent_set`, `persistent_count`.) There is no `storage_set`, `storage_multiset`, or `storage_count`.

| Strategy | Field type | Token(s) generated / trait (`tokens.rs`, `concurrency_tokens.rs:1317-1362`) | DSL statements | Exchange-fn parameter |
|---|---|---|---|---|
| `variable` | any `V` | exactly one token; `UniqueValueToken<V>` (`value()`, `agree`, `unique`) | `init f = e;` `update f = e;` read `pre.f` | `&mut tok` if updated, `&tok` if only read, absent if untouched (`strategy-variable.md:42-59`) |
| `constant` | any `V` | none; accessor `instance.f()` | `init` only; read `pre.f` | none |
| `not_tokenized` | any `V` | none | `init`, `update`; read only via `birds_eye let` | none (birds_eye reads become ghost out-params) |
| `option` | `Option<V>` | 0 or 1 token; `UniqueValueToken<V>` | `remove f -= Some(v);` `have f >= Some(v);` `add f += Some(v);` plus general `(x)` forms on `Option<tok>` | in / `&` / out |
| `map` / `imap` | `Map<K,V>` / `IMap<K,V>` | one token per key; `UniqueKeyValueToken<K,V>` (`key()`, `value()`); collection `MapToken<K,V,tok>` / `IMapToken`, alias `<field>_map` | `remove f -= [k => v];` `have f >= [k => v];` `add f += [k => v];` general `(m)` | in / `&` / out |
| `set` / `iset` | `Set<E>` / `ISet<E>` | one token per element; `UniqueElementToken<E>`; `SetToken` / `ISetToken`, alias `<field>_set` | `remove f -= set {e};` `have f >= set {e};` `add f += set {e};` general `(s)` | in / `&` / out |
| `multiset` | `Multiset<E>` | one token per occurrence; `ElementToken<E>` (not unique, not Copy); `MultisetToken`, alias `<field>_multiset` (`concurrency_tokens.rs:287-296`) | `remove f -= {e};` `have f >= {e};` `add f += {e};` general `(m)` | in / `&` / out |
| `count` | `nat` | fungible tokens summing to field; `CountToken` (`count()`, `join`, `split`, `weaken_shared`) | `remove f -= (n);` `have f >= (n);` `add f += (n);` | in / `&` / out |
| `bool` | `bool` | token exists iff true; `UniqueSimpleToken` | `remove f -= true;` `have f >= true;` `add f += true;` general `(b)` on `Option<tok>` | in / `&` / out |
| `persistent_option` | `Option<V>` | `ValueToken<V> + Copy`; None -> Some once | `have`, `add f (union)= Some(v);` (no `remove`) | `&` / out |
| `persistent_map` / `persistent_imap` | `Map`/`IMap` | `KeyValueToken<K,V> + Copy` | `have`, `add f (union)= [k => v];` | `&` / out |
| `persistent_set` / `persistent_iset` | `Set`/`ISet` | `ElementToken<E> + Copy` | `have`, `add f (union)= set {e};` | `&` / out |
| `persistent_count` | `nat` | `MonotonicCountToken + Copy` (lower bound; `weaken`) | `have`, `add` (composition is `max`) | `&` / out |
| `persistent_bool` | `bool` | `SimpleToken + Copy` | `have f >= true;` `add f (union)= true;` | `&` / out |
| `storage_option` | `Option<Tok>` | none; stores an external tracked object | `deposit f += Some(t);` `withdraw f -= Some(t);` `guard f >= Some(t);` | deposit: input `Tok`; withdraw: output `Tok`; guard: output `&Tok` |
| `storage_map` / `storage_imap` | `Map<K,Tok>` / `IMap<K,Tok>` | none | `deposit f += [k => t];` `withdraw f -= [k => t];` `guard f >= [k => t];` general `(m)` | as above with `Map<K,Tok>` |

Sources for the table: `strategy-reference.md:84-224` (basic collections, composition `a ## b` / `a · b`, command meanings),
`:227-294` (persistent), `strategy-storage-option.md`, `strategy-storage-map.md`, `strategy-count.md`, `strategy-bool.md`,
`strategy-not-tokenized.md`, `strategy-constant.md`; trait docs `source/vstd/tokens.rs:28-251`.

Key semantic rules:
- `remove f -= (x)` means `require f >= x; update f = f - x;` (caller supplies the tokens, so it is an enabling condition);
  `have f >= (x)` means `require f >= x;`; `add f += (x)` means `assert f ## x; update f = f · x;` where the `assert` is an
  "inherent safety condition" the machine author must prove from the invariant (optionally `by { ... }`)
  (`strategy-reference.md:130-137, 296-327`).
- Order within a field is always remove, then have, then add (`strategy-reference.md:139-144`).
- Why collection fields cannot be read with `pre.f`: tokens held by a caller only give a LOWER bound on the field
  ("there might be other tokens elsewhere in the system held on by other threads", `examples/counting-to-n.md:189-203`).
- `withdraw`/`guard` have inherent safety conditions (the object must be stored); `guard` is only allowed in `property!`/`readonly!`
  and yields a shared reference whose lifetime is bounded by the input references (`strategy-storage-option.md`, "Performing a guard";
  `ast.rs:306-308`).
- `birds_eye let x = <expr over pre>;` gives unrestricted reads of `pre` without taking tokens; makes the exchange nondeterministic;
  no `require`/`remove`/`have`/`deposit`/`guard` may depend on a birds-eye value (`birds-eye.md:1-46`; rules 1-5 in
  `check_birds_eye.rs:4-60`).
- Bulk ("general form") operations over whole collections exist for every collection strategy (`strategy-reference.md:167-169`,
  `strategy-map.md:170-194`); they are exercised in tests (`source/rust_verify_test/tests/state_machines.rs:3882-3897, 4152-4167`) but the
  shipped examples only use them for `count` and for `have` on a persistent set (`examples/state_machines/tutorial/counting_to_n.rs:59-78`,
  `examples/state_machines/top_sort_dfs.rs:66, 77`).

Token trait signatures (`source/vstd/tokens.rs`):
```rust
pub trait ValueToken<Value> : Sized {
    spec fn instance_id(&self) -> InstanceId;
    spec fn value(&self) -> Value;
    proof fn agree(tracked &self, tracked other: &Self)
        requires self.instance_id() == other.instance_id(),
        ensures self.value() == other.value();
    proof fn arbitrary() -> (tracked s: Self);
}                                                             // tokens.rs:41-53
pub trait UniqueValueToken<Value> : ValueToken<Value> {
    proof fn unique(tracked &mut self, tracked other: &Self)
        ensures final(self).instance_id() != other.instance_id(), *final(self) == *old(self);
}                                                             // tokens.rs:58-67
pub trait KeyValueToken<Key, Value> : Sized {
    spec fn instance_id(&self) -> InstanceId; spec fn key(&self) -> Key; spec fn value(&self) -> Value;
    proof fn agree(tracked &self, tracked other: &Self)
        requires self.instance_id() == other.instance_id(), self.key() == other.key(),
        ensures self.value() == other.value();
    proof fn arbitrary() -> (tracked s: Self);
}                                                             // tokens.rs:86-100
pub trait UniqueKeyValueToken<Key, Value> : KeyValueToken<Key, Value> {
    proof fn unique(tracked &mut self, tracked other: &Self)
        ensures final(self).instance_id() != other.instance_id() || final(self).key() != other.key(),
                *final(self) == *old(self);
}                                                             // tokens.rs:105-114
pub trait CountToken : Sized {
    spec fn instance_id(&self) -> InstanceId; spec fn count(&self) -> nat;
    proof fn join(tracked &mut self, tracked other: Self)
        requires old(self).instance_id() == other.instance_id(),
        ensures final(self).instance_id() == old(self).instance_id(),
                final(self).count() == old(self).count() + other.count();
    proof fn split(tracked &mut self, count: nat) -> (tracked token: Self)
        requires count <= old(self).count()
        ensures final(self).instance_id() == old(self).instance_id(),
                final(self).count() == old(self).count() - count,
                token.instance_id() == old(self).instance_id(), token.count() == count;
    proof fn weaken_shared(tracked &self, count: nat) -> (tracked s: &Self)
        requires count <= self.count(), ensures s.instance_id() == self.instance_id(), s.count() == count;
    proof fn arbitrary() -> (tracked s: Self);
}                                                             // tokens.rs:126-154
```
Collection tokens: `MapToken<Key, Value, Token>` with `instance_id()`, `map()`, `dom()`, `empty(instance_id)`, `insert(tracked token)`,
`remove(key) -> token`, `into_map()`, `from_map(...)` (`tokens.rs:369-467`); analogous `IMapToken` (254-352), `SetToken` (583-665),
`ISetToken` (484-568), `MultisetToken` (679-800).

### 3.3 Transition language

Operations: `init!{ name(params) { ... } }`, `transition!{...}`, `readonly!{...}`, `property!{...}`
(`components.md:74-99`). Statement grammar (`transition-language.md:18-45`):
```
TransitionStmt := TransitionStmt; TransitionStmt; | if $expr { .. } | if $expr { .. } else { .. }
                | match $expr { ( $pat => { .. } )* } | let $pat = $expr; | SingleStmt
SingleStmt := init $field = $expr; | update $field = $expr; | require $bool_expr; | assert $bool_expr (by { ... })? ;
            | require let $pat = $expr; | assert let $pat = $expr;
            | update $field ([sub_idx] | .subfield)* = $expr;
            | remove ... | have ... | add ... | deposit ... | guard ... | withdraw ...
```
Allowed-in table (`components.md:94-99`): `init` only in `init!`; `update` only in `transition!`; `require` everywhere;
`assert` in `transition!`, `readonly!`, `property!`. No loops, no recursion, no direct access to `post`
(`transition-language.md:51-53`). "Each operation ... is deterministic in its input arguments" (`components.md:87`).
`require` = enabling condition (becomes a precondition of the exchange fn); `assert` = safety condition proved once from the invariant,
then exported as a postcondition (`transition-language.md:150-173`; generated example `examples/counting-to-n.md:222-250`).
`property!` exports invariant-derived facts to thread-local reasoning and is the only place for `guard`
(`properties.md:1-87`).

### 3.4 Inductive invariants

```rust
#[invariant]
pub fn inv_1(&self) -> bool { ... }          // any number; conjoined into `invariant`  (invariants.md:24-38)

#[inductive(init_name)]
fn initialize_inductive(post: Self, ...) { /* proof */ }        // generated: requires init(post, ...); ensures post.invariant()
#[inductive(transition_name)]
fn transition_inductive(pre: Self, post: Self, ...) { /* proof */ }
                                              // generated: requires strong_transition(pre, post, ...) && pre.invariant(); ensures post.invariant()
```
(`invariants.md:49-98`). One lemma is required per `init!` and `transition!` when any invariant is declared; none for
`readonly!`/`property!` (`ast.rs:587-596`). Invariants are arbitrary spec predicates over the whole state, including quantifiers over
participant indices (e.g. `examples/state_machines/flat_combine.rs:131-167`).
A machine may be marked `#![verifier::prophetic]` (first inner attribute), allowing prophetic expressions only in `require`/`assert`
(`ast.rs:19-21`; `disallow_prophecy.rs:1-8`; used at `source/vstd/rwlock.rs:18` and `examples/state_machines/fifo_proph.rs:44`).

### 3.5 How exec code uses tokens

Pattern used by every implementation in the tree:
1. `let tracked (Tracked(instance), Tracked(tok_a), ...) = X::Instance::initialize(args..., storage_inputs...);`
   (`counting_to_n.rs:114-119`; storage fields are INPUTS to init: `tutorial/fifo.rs:566-572`, `rwlock.rs:513-518`).
2. Tokens that mirror shared physical state go inside an `atomic_ghost` atomic (or an `AtomicInvariant`) whose predicate says
   `g.instance_id() == instance@.id() && g.value() == v` (`counting_to_n.rs:94-110`; `rwlock.rs:352-360`).
3. Tokens that are a thread's private ghost state are held in thread-owned structs or moved into the thread's closure
   (`tutorial/fifo.rs:493-497` `producer: Tracked<FifoQueue::producer<T>>`; `counting_to_n.rs:144-155`).
4. Transitions are fired inside the ghost block of `atomic_with_ghost!`, passing `&mut g` for the atomic's token plus thread-local tokens:
   `stamped_token = global_arc.instance.borrow().tr_inc(&mut c, unstamped_token);` (`counting_to_n.rs:159-167`);
   `queue.instance.borrow().produce_start(&head_token, self.producer.borrow_mut())` (`tutorial/fifo.rs:631`).
5. Storage is how non-atomic memory permissions move between threads: `withdraw storage -= [tail => let perm]` hands the caller a
   `cell::PointsTo<T>`; the caller does a plain `PCell::put`/`take` outside any invariant; `deposit storage += [tail => perm]` returns it
   (`tutorial/fifo.rs:211-295, 620-657`). Shared read access comes from `guard` (`rwlock.rs:144-149, 451-455`).
6. A transition that touches only tokens the caller owns needs no invariant opening at all (it is just a `proof` call); the exchange fn
   takes exactly the tokens for fields it reads/writes (`strategy-reference.md:65-69`; `examples/counting-to-2.md:211-212`).

Verified components built this way: `vstd::rwlock::RwLock` (`source/vstd/rwlock.rs:16-714`), `vstd::shared::Shared<T>`
(`source/vstd/shared.rs:9-76`), tutorial `Rc`/`RefCell`/FIFO (`examples/state_machines/tutorial/{rc,ref_cell,fifo}.rs`), `arc.rs`,
`interner.rs`.

### 3.6 Example parameterized over N threads: `examples/state_machines/tutorial/counting_to_n.rs`

State machine (`counting_to_n.rs:16-92`):
```rust
tokenized_state_machine!{
    X {
        fields {
            #[sharding(constant)]
            pub num_threads: nat,

            #[sharding(variable)]
            pub counter: int,

            #[sharding(count)]
            pub unstamped_tickets: nat,

            #[sharding(count)]
            pub stamped_tickets: nat,
        }

        #[invariant]
        pub fn main_inv(&self) -> bool {
            self.counter == self.stamped_tickets
            && self.stamped_tickets + self.unstamped_tickets == self.num_threads
        }

        init!{
            initialize(num_threads: nat) {
                init num_threads = num_threads;
                init counter = 0;
                init unstamped_tickets = num_threads;
                init stamped_tickets = 0;
            }
        }

        transition!{
            tr_inc() {
                remove unstamped_tickets -= (1);
                add stamped_tickets += (1);
                assert(pre.counter < pre.num_threads);
                update counter = pre.counter + 1;
            }
        }

        property!{
            finalize() {
                have stamped_tickets >= (pre.num_threads);
                assert(pre.counter == pre.num_threads);
            }
        }

        #[inductive(initialize)]
        fn initialize_inductive(post: Self, num_threads: nat) { }

        #[inductive(tr_inc)]
        fn tr_inc_preserves(pre: Self, post: Self) { }
    }
}
```
Shared global (`counting_to_n.rs:94-110`):
```rust
struct_with_invariants!{
    pub struct Global {
        pub atomic: AtomicU32<_, X::counter, _>,
        pub instance: Tracked<X::Instance>,
    }
    spec fn wf(&self) -> bool {
        invariant on atomic with (instance) is (v: u32, g: X::counter) {
            g.instance_id() == instance@.id()
            && g.value() == v as int
        }
        predicate { self.instance@.num_threads() < 0x100000000 }
    }
}
```
Spawn loop (`counting_to_n.rs:128-173`):
```rust
let mut join_handles: Vec<JoinHandle<Tracked<X::stamped_tickets>>> = Vec::new();
let mut i = 0;
while i < num_threads
    invariant
        0 <= i,
        i <= num_threads,
        unstamped_tokens.count() + i == num_threads,
        unstamped_tokens.instance_id() == instance.id(),
        join_handles@.len() == i as int,
        forall|j: int, ret|
            0 <= j && j < i ==> join_handles@.index(j).predicate(ret) ==>
                ret@.instance_id() == instance.id()
                && ret@.count() == 1,
        (*global_arc).wf(),
        (*global_arc).instance@ == instance,
{
    let tracked unstamped_token;
    proof { unstamped_token = unstamped_tokens.split(1 as nat); }
    let global_arc = global_arc.clone();
    let join_handle = spawn(
        (move || -> (new_token: Tracked<X::stamped_tickets>)
            ensures
                new_token@.instance_id() == instance.id(),
                new_token@.count() == 1,
            {
                let tracked unstamped_token = unstamped_token;
                let globals = &*global_arc;
                let tracked stamped_token;
                let _ = atomic_with_ghost!(
                        &global_arc.atomic => fetch_add(1);
                        update prev -> next;
                        returning ret;
                        ghost c => {
                            stamped_token =
                                global_arc.instance.borrow().tr_inc(&mut c, unstamped_token);
                        }
                    );
                Tracked(stamped_token)
            }),
    );
    join_handles.push(join_handle);
    i = i + 1;
}
```
Join loop collects `stamped_tokens.join(token.get())` until `count() == num_threads` (`counting_to_n.rs:178-206`), then
`instance.finalize(&c, &stamped_tokens)` inside a `load` proves `x == num_threads` (`counting_to_n.rs:209-216`).

Facts about this example relevant to "N identical threads":
- N is a runtime `u32`; the protocol's `num_threads` is a `constant` field.
- The per-thread closure does NOT use the loop index; threads are interchangeable because `count` tokens are fungible.
- Each thread's postcondition reaches the parent as a quantified fact over `join_handles@.index(j).predicate(ret)`.

Other N-parameterized state machines (protocol level):
- `examples/state_machines/flat_combine.rs:43-63`: `num_clients: nat` (constant), `clients: IMap<nat, Client>` and
  `slots: IMap<nat, bool>` (`imap`: one token per client index), `requests`/`responses: IMap<nat, _>` (`storage_imap`), `combiner`
  (`variable`). Transitions are indexed by participant: `client_send(j: nat, request, cur_slot)`, `client_recv(j: nat)`
  (`flat_combine.rs:189-258`). Invariants quantify over indices (`:69-167`). The file has NO exec implementation (`fn main() {}` at `:461`).
- `examples/state_machines/dist_rwlock.rs:14-40`: `rc_width: int` (constant), `ref_counts: IMap<int, int>` (`imap`), with an exec
  `RwLock::new` that peels one `ref_counts` token per index into a `Vec<AtomicU64<...>>` (`dist_rwlock.rs:323-403`). No acquire/release
  exec code and no thread spawning in the file.
- `examples/state_machines/leader_election_complete.rs:36-180`: `state_machine!` (NOT tokenized) over `ids: Seq<int>`, N nodes in a ring,
  with a two-index safety invariant `forall |i: int, j: int| self.is_leader(i) && self.is_leader(j) ==> i == j` (`:79-83`).
- `examples/scache/rwlock.rs` (unmaintained, see 0.2): `ref_counts: Map<BucketId, nat>`, `RC_WIDTH` buckets, state machine only.

---

## 4. Logical atomicity and prophecy

### 4.1 HOCAP-style traits: `source/vstd/logatom.rs` (whole file is 140 lines)

```rust
pub trait ReadOperation: Sized {
    type Resource;       // tracked resource(s) passed to callback
    type ExecResult;     // executable result returned from operation
    spec fn requires(self, r: Self::Resource, e: Self::ExecResult) -> bool;
    open spec fn peek_requires(self, r: Self::Resource) -> bool { true }
    open spec fn peek_ensures(self, r: Self::Resource) -> bool { true }
}
pub trait MutOperation: Sized {
    type Resource; type ExecResult; type NewState;
    spec fn requires(self, pre: Self::Resource, new_state: Self::NewState, e: Self::ExecResult) -> bool;
    spec fn ensures(self, pre: Self::Resource, post: Self::Resource, new_state: Self::NewState) -> bool;
    open spec fn peek_requires(self, r: Self::Resource) -> bool { true }
    open spec fn peek_ensures(self, r: Self::Resource) -> bool { true }
}
pub trait ReadLinearizer<Op: ReadOperation>: Sized {
    type Completion;
    open spec fn namespaces(self) -> ISet<int> { ISet::empty() }
    open spec fn pre(self, op: Op) -> bool { true }
    open spec fn post(self, op: Op, r: Op::ExecResult, c: Self::Completion) -> bool { true }
    proof fn apply(tracked self, op: Op, tracked r: &Op::Resource, e: &Op::ExecResult) -> (tracked out: Self::Completion)
        requires self.pre(op), op.requires(*r, *e),
        ensures self.post(op, *e, out),
        opens_invariants self.namespaces();
    proof fn peek(tracked &self, op: Op, tracked r: &Op::Resource)
        requires self.pre(op), op.peek_requires(*r),
        ensures op.peek_ensures(*r),
        opens_invariants self.namespaces();
}
pub trait MutLinearizer<Op: MutOperation>: Sized {
    type Completion;
    open spec fn namespaces(self) -> ISet<int> { ISet::empty() }
    open spec fn pre(self, op: Op) -> bool { true }
    open spec fn post(self, op: Op, r: Op::ExecResult, c: Self::Completion) -> bool { true }
    proof fn apply(tracked self, op: Op, tracked r: &mut Op::Resource, new_state: Op::NewState, e: &Op::ExecResult)
        -> (tracked out: Self::Completion)
        requires self.pre(op), op.requires(*old(r), new_state, *e),
        ensures op.ensures(*old(r), *final(r), new_state), self.post(op, *e, out),
        opens_invariants self.namespaces();
    proof fn peek(tracked &self, op: Op, tracked r: &Op::Resource)
        requires self.pre(op), op.peek_requires(*r),
        ensures op.peek_ensures(*r),
        opens_invariants self.namespaces();
}
```
What it provides: a "ghost callback" (the linearizer) that the library invokes once at the linearization point, giving it temporary
access to the library's resource. These are ordinary user-level traits; nothing is built in. Origin: CapybaraKV (`logatom.md:83`).
The guide's assessment (`logatom.md:85-89`): fully verified in Verus but "inherently higher-order and cumbersome", lots of boilerplate,
"only allows ghost state to be updated at the LP". Usage: `examples/logatom_lib.rs:261-355` (`IncrementOp`, generic
`increment<Carrier: logatom::MutLinearizer<IncrementOp>>`), clients at `:370-480`.

### 4.2 Built-in TaDA/Iris-style atomic updates (`source/vstd/atomic.rs:706-1213`, guide `logatom*.md`)

Status: "This feature is experimental." (`logatom.md:6-7`).

Function-side syntax (`logatom-spec.md:6-22`):
```rust
exec fn function(px: PX) -> (py: PY)
    atomically (atomic_update) {
        type PredType,
        (ax: AX) -> (ay: AY),
        requires atomic_pre(px, ax),
        ensures atomic_post(px, ax, ay),
        outer_mask [...],
        inner_mask [...],
    },
    requires private_pre(px),
    ensures private_post(px, ax, ay, py),
```
`ax`, `ay` are always tracked (`logatom-spec.md:26-28`). `AY: UpdateTry` decides commit vs abort; vstd implements it for
`Result<T,E>` (Ok = commit, Err = abort), `Commit<T>` (always commit), `()` (`atomic.rs:961-1008`).

Runtime types:
```rust
#[verifier::reject_recursive_types(X)] #[verifier::reject_recursive_types(Y)] #[verifier::reject_recursive_types(Pred)]
#[verifier::external_body]
pub struct AtomicUpdate<X, Y, Pred> { ... }                                  // atomic.rs:760-768
impl<X, Y, Pred> AtomicUpdate<X, Y, Pred> {
    pub uninterp spec fn pred(self) -> Pred;
    #[verifier::prophetic] pub uninterp spec fn resolves(self) -> bool;
    #[verifier::prophetic] pub uninterp spec fn input(self) -> X;
    #[verifier::prophetic] pub uninterp spec fn output(self) -> Y;
}                                                                            // atomic.rs:770-808
impl<X, Y, Pred: UpdatePredicate<X, Y>> AtomicUpdate<X, Y, Pred> {
    pub open spec fn req(self, x: X) -> bool { self.pred().req(x) }
    pub open spec fn ens(self, x: X, y: Y) -> bool { self.pred().ens(x, y) }
    pub open spec fn outer_mask(self) -> ISet<int> { self.pred().outer_mask() }
    pub open spec fn inner_mask(self) -> ISet<int> { self.pred().inner_mask() }
}                                                                            // atomic.rs:810-830
pub struct Resolution<X, Y, Pred> { _inner: Ghost<AtomicUpdate<X, Y, Pred>>, }   // atomic.rs:845-850
impl<X, Y, Pred> Resolution<X, Y, Pred> {
    pub uninterp spec fn atomic_update(self) -> AtomicUpdate<X, Y, Pred>;
    pub open spec fn is_for(self, atomic_update: AtomicUpdate<X, Y, Pred>) -> bool { self.atomic_update() == atomic_update }
    pub uninterp spec fn input(self) -> X;
    pub uninterp spec fn output(self) -> Y;
    pub axiom fn agree(&self)
        ensures self.atomic_update().resolves() == true,
                self.atomic_update().input() == self.input(),
                self.atomic_update().output() == self.output();
}                                                                            // atomic.rs:852-878
pub trait UpdatePredicate<X, Y>: Sized {
    spec fn req(self, x: X) -> bool;
    spec fn ens(self, x: X, y: Y) -> bool;
    open spec fn outer_mask(self) -> ISet<int> { ISet::empty() }
    open spec fn inner_mask(self) -> ISet<int> { ISet::empty() }
}                                                                            // atomic.rs:916-932
```
The predicate type is generated per function and stores a ghost copy of the function arguments; `au.pred().args(...)` re-asserts them
(`logatom-spec.md:63-94`). "It is currently not possible to use a custom or pre-existing predicate type" (`logatom-spec.md:93-94`).

Library side (`logatom-open.md:6-13`, macros `atomic.rs:1065-1213`):
```rust
let res_au = try_open_atomic_update!(au, mut? ax => {
    // assume atomic pre
    // ...
    // assert atomic post
    Tracked(ay)
})
```
Also `open_atomic_update!`, `peek_atomic_update!` and `_in_proof` variants. Return type per the code:
`Tracked<Result<Resolution<X, Y, P>, AtomicUpdate<X, Y, P>>>` (`atomic.rs:1057-1062`); the guide text says `Result<(), AtomicUpdate<..>>`
(`logatom-open.md:17`) which is stale relative to the code. The body obeys the same "one atomic op" rule as an atomic invariant block when
opened from exec code (`modes.rs:3387-3443`, `ValidateCtx::OpenAtomicUpdate` at `:3439`). Masks: opening requires `au.outer_mask()` to be available;
inside only `au.inner_mask()` may be opened (`logatom-open.md:35-39`; `ast_to_sst.rs:3064-3082`). The function body must establish
`au.resolves()` before returning (`logatom-open.md:21-27`).

Client side (`logatom-call.md:5-16`):
```rust
let py = function(px) atomically loop |update| -> (au)
    invariant ...,
{
    // assert atomic pre
    let ay = update(ax);
    // assume atomic post
    break/continue
}
```
`update` and the block body are proof-mode, so atomic invariants can be opened around `update` (`logatom-call.md:18-22`). `loop` may be
dropped when there is no abort case (`logatom-call.md:38-39`). Generated VCs: `assert(req(au,x)); assume(ens(au,x,y)); if branch_bool(y) { assume(input/output/resolves) }`
(`ast_to_sst.rs:3488-3506`).

Examples: `examples/guide/logatom.rs` (reset/increment, sync and invariant-based clients), `examples/atomic_increment.rs`,
`examples/helping.rs` (AU passed between threads through an `AtomicInvariant`; see 5c).

### 4.3 Prophecy: `source/vstd/proph.rs`

```rust
#[verifier::external_body] #[verifier::accept_recursive_types(T)]
pub struct Prophecy<T> { v: Ghost<T>, }
impl<T> Prophecy<T> where T: Structural {
    pub uninterp spec fn view(self) -> T;                    // NOT marked prophetic
    #[verifier::external_body] pub exec fn new() -> (proph_var: Self)
    #[verifier::external_body] pub exec fn resolve(self, v: &T) ensures self@ == v,
}                                                            // proph.rs:166-192

#[verifier::external_body] #[verifier::accept_recursive_types(T)]
pub tracked struct ProphecyGhost<T> { _t: Ghost<T>, }
impl<T> ProphecyGhost<T> {
    #[verifier::prophetic] pub uninterp spec fn value(&self) -> T;
    pub axiom fn new() -> (tracked proph_var: Self);
    pub axiom fn resolve(tracked self, value: T) ensures self.value() == value;
    pub proof fn resolve_dependent<U>(tracked self, tracked u: &ProphecyGhost<U>, f: spec_fn(U) -> T)
        ensures self.value() == f(u.value())
    pub axiom fn resolve_dependent_2<U, V>(tracked self, tracked u: &ProphecyGhost<U>, tracked v: &ProphecyGhost<V>, f: spec_fn(U, V) -> T)
        ensures self.value() == f(u.value(), v.value());
    pub proof fn resolve_dependent_3<U, V, W>(...) ensures self.value() == f(u.value(), v.value(), w.value())
}                                                            // proph.rs:208-260

pub tracked struct ProphecySeq<T> { tracked var: ProphecyGhost<Seq<T>>, }
impl<T> ProphecySeq<T> {
    #[verifier::prophetic] pub closed spec fn seq(&self) -> Seq<T>
    pub proof fn new() -> (tracked proph_var: Self)
    pub proof fn resolve_cons(tracked &mut self, v: T) ensures old(self).seq() == seq![v] + final(self).seq()
    pub proof fn resolve_nil(tracked self) ensures self.seq() == seq![]
}                                                            // proph.rs:262-293
```
Trade-off table (`proph.rs:17-20`): `Prophecy` = exec-only resolution, no dependent resolution, no prophecy-dependence tracking;
`ProphecyGhost` = ghost resolution allowed, dependent resolution allowed, tracking enforced.
Tracking restrictions on `#[verifier::prophetic]` values (`source/docs/guide/src/reference-attributes.md:166-177`): cannot appear in
`decreases`; cannot be an operand to `Ghost`; cannot influence tracked ghost state. Prophetic data is sound for safety only, not for
termination (`proph.rs:59-104`).
What prophecy provides here: a way for a specification to mention a value that will only be determined later, possibly by another
thread. Existing uses: `&mut` encoding (`proph.rs:106-145`), `AtomicUpdate::{resolves,input,output}` (`atomic.rs:785-807`),
`Future::view`/`awaited` (`future.rs:25-26, 59-66`), and `examples/state_machines/fifo_proph.rs` (5c/5e below).

### 4.4 `source/vstd/future.rs`

External trait spec for `core::future::Future` with `spec fn obeys_future_laws(&self) -> bool`, prophetic `spec fn view(&self) -> Self::Output`,
`poll` ensures clause (`future.rs:13-39`); `FutureAdditionalSpecFns::awaited` (prophetic, `:58-66`); private `exec_await` with
`ensures future.awaited() == true, future.obeys_future_laws() ==> ret == future@, opens_invariants any` (`:69-80`).
Tests for `async fn`/`.await` exist (`source/rust_verify_test/tests/async_functions.rs:6-66`) while `features.md:33-34, 115-121` still
lists async functions/blocks/await as "Not supported" (doc and tests disagree; which is current was not determined). No executor,
task spawning, or cross-task ghost transfer is specified in `future.rs`.

---

## 5. Capability facts

### (a) N threads all running the same function parameterized by a thread id

No single example has all three properties (N, same function, id-parameterized). Closest patterns:
- N threads, same closure, NO id: `examples/state_machines/tutorial/counting_to_n.rs:128-173` (section 3.6).
- Same named function, ghost id parameter, but N fixed at 2: `examples/resource/count_to_two.rs:210-223` (`Ghost(which_thread): Ghost<int>`),
  call sites `:288-306`.
- Per-participant-index ghost state for unbounded N at the protocol level: `imap`/`map` tokens keyed by index
  (`examples/state_machines/flat_combine.rs:49-53, 189-205`; `examples/state_machines/dist_rwlock.rs:26-27, 92-98`), and
  index-quantified atomics invariants (`dist_rwlock.rs:310-319`). Splitting an init-returned `IMapToken` into per-index tokens in a loop:
  `dist_rwlock.rs:368-399` (`ref_counts_tokens.remove(i as int)`).
- Runtime thread identity in vstd is the opaque `ThreadId` (`source/vstd/thread.rs:142-145`), unrelated to a dense index.
UNVERIFIED INFERENCE (no example in the tree, nothing was run): a `move` closure in the spawn loop could capture the loop index
(a `Copy` `u32`) and mention it in its `requires`/`ensures`, since exec closures already carry `ensures` over captured values
(`counting_to_n.rs:150-153` mentions the captured `instance`). `spawn` requires `'static` (`thread.rs:109-110`), so per-thread data must
be moved or `Arc`-shared.

### (b) Barrier: all threads of a group block until all arrive, then ghost permissions are redistributed in a statically known pattern

NOTHING LIKE THIS EXISTS. Evidence: case-insensitive grep for `barrier` over `source/vstd`, `source/docs`, `examples`,
`source/rust_verify_test`, `source/state_machines_macros`, `source/builtin`, `source/builtin_macros` returns no file; no spec for
`std::sync::Barrier`/`Condvar`/`park` (section 1.2). There is no blocking primitive of any kind in vstd; waiting is spin loops under
`#[verifier::exec_allows_no_decreases_clause]` (`source/vstd/rwlock.rs:532, 549-570`).
Nearest existing ingredients (each covers one aspect only):
- "All N have arrived" detected by the PARENT after joining: collect N `count` tokens then `have stamped_tickets >= (pre.num_threads)`
  (`counting_to_n.rs:74-82, 178-216`).
- A protocol phase that visits all N slots before enabling a collective step: `exc_check_count` advances `exc_pending` from `r` to `r + 1`
  while observing `ref_counts[r] == 0`, and `exc_finish` requires `exc_pending == rc_width` (`examples/state_machines/dist_rwlock.rs:67-82`;
  same shape in `examples/state_machines/flat_combine.rs:274-352`, combiner collecting over `j = elems.len()` until `num_clients`).
- Redistribution of permissions between parties through storage keyed by index: `deposit requests += [j => request]` by client j,
  `withdraw requests -= [j => let request]` by the combiner, `deposit responses += [j => response]`, `withdraw responses -= [j => let response]`
  by client j (`flat_combine.rs:201-204, 246-251, 284-288, 374-378`); and cell permissions keyed by ring index in the FIFO
  (`examples/state_machines/tutorial/fifo.rs:236-238, 292`).
- VerusSync exchange functions are invoked by ONE caller with the tokens that caller holds; there is no construct in which N distinct
  owners each contribute a token to one joint transition. Bulk forms (`remove f -= (m)`) take a whole `MapToken` from a single caller
  (`strategy-map.md:170-194`).

### (c) Rendezvous / collective operation: each participant contributes a value and receives a value computed from the others'

NOTHING LIKE AN N-PARTY COLLECTIVE EXISTS. Closest existing patterns:
1. Two-party helping handshake: `examples/helping.rs`. One thread parks its own `AtomicUpdate` in a shared `AtomicInvariant`
   (`Protocol::Offering(Tracked<FlipAU>)`, `helping.rs:17-21, 331-352`); a second thread, in one atomic step, commits BOTH its own AU and
   the parked one and leaves a `Resolution` certificate (`Protocol::Accepted(done)`, `helping.rs:218-248`); the first thread later reads
   the certificate and concludes `au.resolves()` (`helping.rs:381-395`). Ownership of the parked AU is tracked with a
   `GhostVarAuth<Option<FlipAU>>`/`GhostVar` pair (`helping.rs:18, 47-48, 340-347`). The guide describes this as the technique for
   helping: "we can 'send' an atomic update to a different process by placing it into an `AtomicInvariant` on one thread, and taking it
   back out on another" (`logatom.md:70-75`). It is 2-party, mediated by CAS on a shared word, and the "value" exchanged is only the
   logical commit.
2. N clients, one combiner, request/response by index (protocol only, no exec code): `examples/state_machines/flat_combine.rs`.
   Client j deposits a request and later withdraws a response with `assert(response.rid == rid)` (`:234-257`). The response's CONTENT is
   not related to other clients' requests by the protocol; only the request id is matched.
3. One-directional two-party value transfer with a shared prophecy of the whole message sequence:
   `examples/state_machines/fifo_proph.rs` (`new_queue` ensures `pc.0.proph_seq() == pc.1.proph_seq()` at `:613-619`;
   `enqueue` ensures `t == old(self).proph_seq()[0]` at `:699-706`; `dequeue` ensures the same at `:773-780`; `main` asserts the dequeued
   values at `:840-846`).
No example computes a per-participant result as a function of all participants' inputs (shuffle/reduce/ballot shape).

### (d) Per-thread ghost "program point" / control-flow history as a token, and asserting a set of threads agree on it

Program-point tokens exist as a hand-written pattern; automatic control-flow tracking does NOT exist; "N threads agree" has no example.
- Per-thread program point as a `variable` token of an enum, two hard-coded threads, with an invariant relating the two:
  `examples/state_machines/petersons_algorithm.rs:8-13` (`enum ThreadState { Idle, SetFlag, Waiting, Critical }`), `:22-23`
  (`thread_0`, `thread_1`), `:28-38` (invariant, e.g. `!(self.thread_0 == Critical && self.thread_1 == Critical)`), transitions duplicated
  per thread `t0_*` / `t1_*` (`:53-141`). State machine only, no exec code (`:177`).
- Per-role local-state tokens held by exec structs and updated at chosen program points:
  `examples/state_machines/tutorial/fifo.rs:25-34, 63-69, 85-102` (`ProducerState`/`ConsumerState`, invariant `not_overlapping`),
  held at `:493-497, 510-514`, advanced at `:631, 654-655`.
- Per-participant state keyed by index for unbounded N: `clients: IMap<nat, Client>` with `enum Client { Idle, Waiting { rid } }`
  (`examples/state_machines/flat_combine.rs:30-34, 49-50`).
- Ghost HISTORY as a token (history of values, not of control flow): `history: Seq<T>` plus `producer_position`/`consumer_position`
  (`examples/state_machines/fifo_proph.rs:80-87, 215-229, 342-344, 382-384`), stored in an `AtomicInvariant` together with a `ProphecySeq`
  (`:525-526, 550-553`).
- Agreement lemmas that exist are between two HOLDERS OF TOKENS, not between threads' control state:
  `ValueToken::agree` (`source/vstd/tokens.rs:46-48`); `property! read_match(x, y) { have reader >= {x}; have reader >= {y}; assert(equal(x, y)); }`
  (`source/vstd/rwlock.rs:151-157`) exported as `ReadHandle::lemma_readers_match` (`rwlock.rs:458-475`);
  `GhostVarAuth::agree` (`source/vstd/resource/impls/ghost_var.rs:87`).
- `IsThread::agrees` (`thread.rs:174-177`) is about two tokens on the SAME thread.
- Nothing in the verifier records which branch a thread took; exec functions are verified one at a time and path conditions live only
  inside that function's VC. Any program-point or branch-history token has to be advanced by explicit ghost transitions written at each
  point. CONSEQUENCE of 3.5 item 6 (stated as an inference, not shown by an example): a transition touching only caller-owned tokens
  is a free proof step, so a thread can advance its own program-point token at any time unless the transition also `require`s or
  reads a token that lives in shared state (e.g. `petersons_algorithm.rs:70-77` `t0_enter_via_flag` reads `pre.flag_1`).

### (e) Relational statements across threads beyond a shared invariant or state-machine invariant

No relational / hyperproperty / product-program machinery exists. Grep for
`relational|hyperproperty|hypersafety|2-safety|product program|self-composition|noninterference` over `source/` and `examples/` hits only two
URL comments in `source/vstd/resource/` (a Coq file name). Every proof obligation is a unary Hoare-style VC for one function.
The complete list of mechanisms by which a fact about one thread reaches another:
1. Shared invariants: `AtomicInvariant`/`LocalInvariant` predicates and VerusSync `#[invariant]`s (sections 2, 3.4), including multi-index
   invariants like `leader_election_complete.rs:79-83`.
2. Token-level consequences of those invariants: `property!` lemmas, `agree`/`unique` (5d).
3. `JoinHandle::predicate`: child postcondition to the joiner only (`thread.rs:23, 28-32, 115`).
4. Prophecy: both endpoints specified against one prophesied object (`fifo_proph.rs:613-619, 699-706, 773-780`).
5. Passing an `AtomicUpdate`/`Resolution` through an invariant (helping; `helping.rs`).
6. User-defined resource algebras: `vstd::resource::pcm::{PCM, Resource<P>}` with `alloc/join/split/validate/update`
   (`source/vstd/resource/pcm.rs:52-55, 85-104, 159-253`), storage protocols (`source/vstd/resource/storage_protocol.rs:33-62`), and
   ready-made `GhostVar`/`GhostVarAuth` (`source/vstd/resource/impls/ghost_var.rs:10-97`). (Outside the scope of this map; listed
   only because examples in this area depend on them. Trusted core: `source/vstd/resource/trusted/ra.rs:192-355` axioms.)
State-machine refinement (relating two machines by an abstraction function) is supported for non-tokenized `state_machine!` via
`case_on_next!`/`case_on_init!` (`examples/state_machines/refinement.rs:71-118`); the book page is a TODO stub
(`refinements-reference.md`, 1 line). It relates two transition systems, not two threads of one program.

---

## 6. Other facts likely to matter downstream

- Only sequentially consistent atomics are modelled (`atomic.rs:176, 189, 213, ...` all `Ordering::SeqCst`).
- An atomic invariant can be open across exactly one physical atomic step; non-atomic memory (`PCell`, `PPtr`) cannot be accessed
  inside one (`invariant.rs:413-427`). Non-atomic shared memory is therefore handled by moving `PointsTo` permissions out of and back
  into storage/invariants (FIFO, RwLock), i.e. exclusive-or-guarded-shared ownership at the granularity of one permission object.
- A user may declare their own exec function `#[verifier::atomic]`; with `external_body` its atomicity is assumed
  (`reference-attributes.md:63-73`).
- Read-only sharing of a tracked object: `vstd::shared::Shared<T>` (`source/vstd/shared.rs:44-76`: `new(tracked t)`, `clone`,
  `borrow(&self) -> &T`), built from `storage_option` + `guard`; `vstd::modes::tracked_static_ref` (`source/vstd/modes.rs:19-24`).
- `tracked_swap` is the primitive for moving tracked values in and out of invariant-bound variables (`source/vstd/modes.rs:8-13`;
  used at `examples/basic_lock1.rs:73`).
- Loop-related attributes used by nearly every concurrent example: `#[verifier::exec_allows_no_decreases_clause]` and
  `#![verifier::loop_isolation(false)]` (`examples/atomic_increment.rs:1-2`, `examples/helping.rs:1-2`, `logatom-open.md:62-64`).
- Proof-mode closures exist (`source/vstd/function.rs:55-110`, `ProofFnOnce`/`ProofFnMut`/`ProofFn` with `Opens`/`NoOpens` variants and
  `Send`/`Sync` options at `source/builtin/src/lib.rs:2321-2380`); not examined further here.
- Documentation gaps: many VerusSync book pages are stubs or say TODO (section 0.1); the `multiset` strategy page says the alias suffix is
  `_set` while the code generates `_multiset` (`strategy-multiset.md` "Tokens" paragraph vs `concurrency_tokens.rs:287-296`); the
  auto-generated-code listings in `counting-to-2.md:144-304` and `counting-to-n.md:109-146` use an obsolete attribute syntax
  (`#[proof]`, `#[verifier(unforgeable)]`).

---

## 7. What was NOT checked

- Nothing was compiled or verified. Every "this example
  verifies" is inferred from its presence in the examples test list (section 0.2), not observed.
- `source/rust_verify_test/tests/state_machines.rs` (9815 lines, 263 tests) was only grepped, not read.
- `source/state_machines_macros/src/{simplification,to_relation,transitions,parse_transition}.rs` were only skimmed/grepped; the DSL
  description in 3.3 comes from the book plus `ast.rs` and keyword greps (`parse_transition.rs:160-194`).
- `source/builtin_macros/src/struct_decl_inv.rs` and `atomic_ghost.rs` (the proc-macro side of `struct_with_invariants!` /
  `atomic_with_ghost!`) were not read; behaviour is taken from the rustdoc in `vstd/pervasive.rs` and `vstd/atomic_ghost.rs`.
- `vstd::resource`, `vstd::cell`, `vstd::raw_ptr`, proof closures (`vstd/function.rs`) are outside this area and were only touched where
  examples here depend on them.
- Whether `async fn` is currently supported (tests say yes, `features.md` says no) was not resolved.
- Whether `ThreadShareable` being non-`pub` is intentional was not determined.
