# Verus language/automation limits relevant to GPU-kernel-style code

Area: which Rust features and proof automation this Verus checkout supports, and the
expected proof burden of DRF index-arithmetic obligations.

## 0. Scope, method, conventions

- Checkout: upstream Verus, HEAD `bfffda99` (commit date 2026-11-27),
  `rust-toolchain.toml` channel `1.100.0`, vstd version stamp `0.0.0-2026-11-22-0344`
  (`source/vstd/Cargo.toml`).
- All paths below are relative to its root unless absolute.
  `guide/` abbreviates `source/docs/guide/src/`, `tests/` abbreviates
  `source/rust_verify_test/tests/`.
- **Nothing was built or run.** Every statement is from reading docs, tests, vstd and (where the
  docs were silent) the frontend source. Confidence labels:
  - **verified** = the cited doc/test/source line says exactly this.
  - **likely** = inferred from source or from an analogous test; not exercised by an in-tree test.
  - **unverified** = an expectation about solver behaviour or about something outside the tree.
- Tests in `tests/*.rs` are a strong signal: each `test_verify_one_file!` block states its expected
  outcome (`=> Ok(())`, `assert_fails(err, n)`, `assert_vir_error_msg(err, "...")`), and lines
  marked `// FAILS` are the expected failing obligations. I did not run them.
- `guide/features.md:7` says "Last Updated: 2026-05-13", i.e. the feature table is ~6 months older
  than the code. The doc/code mismatches I found are listed in section 5.

---

## 1. Support matrix

Legend: S = supported, P = partial, U = unsupported in verified code (may still be usable
behind `external_body` / `assume_specification`).

| # | Feature | Status | Evidence | Notes |
|---|---------|--------|----------|-------|
| 1 | Fixed-size arrays `[T; N]`: exec index read | S | `guide/features.md:249-250`; `tests/arrays.rs:160-169` | bounds obligation `0 <= i < len`, message "precondition not met: index in bounds for this access" (`source/vir/src/place_preconditions.rs:72-86`) |
| 2 | Arrays: `ar[i] = v`, `ar[i] += 1` through `&mut [T; N]` | S | `tests/arrays.rs:6-24`, `:92-110`; `tests/mut_refs_slices_arrays.rs:181-200` | specs use `old(ar)[i]`, `final(ar)[i]` |
| 3 | Array literals, `[x; N]` fill | P | `guide/features.md:155-156`; `tests/arrays.rs:360-404`, `:441-461` | fill only for `Copy` element expr; "array-fill expression with non-copy type" unsupported (`source/rust_verify/src/rust_to_vir_expr.rs:2782-2819`) |
| 4 | Slices `&[T]` / `&mut [T]`: index, assign, range sub-slices, `split_at_mut` | S | `guide/features.md:245-246`; `tests/slices.rs:6-117`, `:441-494`, `:517-575`; `source/vstd/std_specs/slice.rs:622-671` | writes through `&mut s[1..3]` are written back to the parent view |
| 5 | `get_unchecked`, `get_unchecked_mut`, `split_at_unchecked` | S | `source/vstd/std_specs/slice.rs:371-391`, `:653-671`; `tests/std.rs:2540-2577` | in-bounds becomes a `requires` |
| 6 | `chunks_mut`, `chunks_exact*`, `Iterator::step_by` | U (no spec) | `grep -rn "chunks_mut\|chunks_exact\|step_by\|StepBy" source/vstd` returns nothing; no hits in `tests/` either | only `chunks` has a spec (`source/vstd/std_specs/slice.rs:751-776`) |
| 7 | Raw pointers `*mut T`/`*const T` as values, casts, `addr`, `with_addr` | P | `guide/features.md:253-254`, `:402-403`; `source/vstd/raw_ptr.rs:660-678`; `tests/raw_ptrs.rs:6-191` | ptr-to-ptr and ptr-to-int casts ok; int-to-ptr `as` cast unsupported (`tests/raw_ptrs.rs:353-359`) |
| 8 | Raw pointer dereference `*p` | U | `source/rust_verify/src/rust_to_vir_expr.rs:5017-5024`; `tests/raw_ptrs.rs:384-390` | must use `vstd::raw_ptr::{ptr_mut_write, ptr_mut_read, ptr_ref, ptr_mut_ref}` with a `Tracked<PointsTo<T>>` |
| 9 | `&raw const` / `&raw mut` borrows, `offset_of!` | U | `source/rust_verify/src/rust_to_vir_expr.rs:2949-2954`; `tests/raw_ptrs.rs:372-382` | |
| 10 | `ptr.add`, `ptr.offset`, `slice::from_raw_parts[_mut]`, `as_ptr`/`as_mut_ptr` | U (no spec) | only `core::ptr::null`, `null_mut`, `addr`, `with_addr`, `NonNull::{new,new_unchecked,as_ptr}` have specs: `source/vstd/raw_ptr.rs:393-425`, `:660-678`, `source/vstd/std_specs/ptr.rs:20-37` | pointer arithmetic idiom in tests is `p.with_addr(p.addr() + 4)` (`tests/raw_ptrs.rs:392-416`) |
| 11 | `unsafe { }` blocks, `unsafe fn` | S | `guide/features.md:123-124`; `tests/unsafe.rs:6-19`; `guide/memory-safety.md:30-32` | Verus has no safe/unsafe distinction; what matters is whether each operation inside is supported and its `requires` is proved |
| 12 | `unsafe impl Send/Sync/Drop` | U | `source/rust_verify/src/rust_to_vir_impl.rs:403-422`; `tests/impl.rs:318-336` | must be `#[verifier::external]` |
| 13 | `static` (immutable) | P | `guide/static.md:3-20`; `tests/consts.rs:203-231`, `:301-358` | must be written `exec static`; not readable from spec/proof code |
| 14 | `static mut` | U | `source/rust_verify/src/rust_to_vir.rs:346-348`; `tests/consts.rs:178-182` | error "Verus does not currently support static mut" |
| 15 | `extern "C" { fn f(..); }` declarations | P | `tests/extern_functions.rs:6-31`; `source/rust_verify/src/rust_to_vir_func.rs:3732-3735` | must be `#[verifier::external_body]` with empty spec, or `#[verifier::external]` + `assume_specification`; foreign statics/types unsupported (`source/rust_verify/src/rust_to_vir.rs:402-421`) |
| 16 | `extern "ABI" fn` definitions | S (ABI ignored) | `source/rust_verify/src/rust_to_vir_func.rs:1889-1892` (`abi: _`); `tests/unsafe.rs:37-46` | C-variadic unsupported (`rust_to_vir_func.rs:560`) |
| 17 | `#[no_mangle]`, `#[export_name]`, `#[link_section]`, `#[naked]`, `#[target_feature]`, `#[ffi_const]`, `#[ffi_pure]` | U unless assumed | `source/rust_verify/src/attributes.rs:1792-1812`; `tests/unsafe.rs:28-56` | `#[verifier::assume_unsupported_attributes]` silences; forbidden with `--no-cheating` |
| 18 | Compiler/hardware intrinsics, `core::arch` | U | `guide/features.md:305-306`; only `core::intrinsics::{likely,unlikely}` specified (`source/vstd/std_specs/core.rs:210-218`) | route: `assume_specification` or `external_body` wrapper (`guide/calling-unverified-from-verified.md:47-91`) |
| 19 | Inline asm `asm!` | U | `source/rust_verify/src/rust_to_vir_expr.rs:3971` | `global_asm!` items are silently skipped (`source/rust_verify/src/rust_to_vir.rs:383-387`) |
| 20 | SIMD types (`core::simd`, `core::arch::*::__m256` ...) | U (nothing) | no `simd`/`core::arch` anywhere in `source/vstd`, `source/builtin`, `tests/` | would be opaque external types needing `external_type_specification` |
| 21 | `f32`/`f64` exec arithmetic and comparison | P | `guide/features.md:241-242`; `tests/float.rs:310-446`, `:586-643`; `source/vir/src/ast_to_sst.rs:4060-4064`, `:4271-4292` | no proof obligation; result is nondeterministic, constrained only by uninterpreted `add_ensures(a,b,o)` etc. |
| 22 | `f32`/`f64` unary negation of a non-literal | U | `source/rust_verify/src/rust_to_vir_expr.rs:3023-3044`; `tests/float.rs:298-308` | literal `-3.14` ok |
| 23 | float `as` casts (f32/f64 <-> ints, f32 <-> f64) | S | `source/rust_verify/src/rust_to_vir_expr.rs:2877-2927`; `tests/float.rs:53-151` | f16/f128 casts unsupported (`tests/float.rs:153-196`) |
| 24 | float spec reasoning (IEEE) | P | `source/builtin/src/lib.rs:1757-1869`; `tests/float.rs:241-277`, `:682-705`; `source/vstd/float.rs:6-93` | via `by(bit_vector)`; exec ops are *not* axiomatically tied to IEEE ops |
| 25 | Integer types incl. `usize`; exec overflow checking | S | `guide/integers.md:135-151`; `guide/overflow.md:3-11`; `source/vir/src/ast_to_sst.rs:4123-4137`; `tests/overflow.rs:27-34`, `:100-119` | every exec `+ - *` gets "possible arithmetic underflow/overflow" |
| 26 | Exec `/`, `%` | S | `tests/overflow.rs:59-74`; `source/vir/src/ast_to_sst.rs:4176-4190` | "possible division by zero"; signed adds `(lhs, rhs) != (MIN, -1)` check (`:4138-4173`) |
| 27 | Exec `as` between integer types | P | `guide/integers.md:99-130`; `guide/reference-as.md:25-39`; `guide/features.md:147-148` | out-of-range cast is not an error; value is truncation but that definition is not exported in default mode |
| 28 | Bit ops `& | ^ ! << >>` exec | S | `guide/features.md:210-211`; `tests/overflow.rs:130-191` | exec shift requires `0 <= amount < bitwidth` ("possible bit shift underflow/overflow", `source/vir/src/ast_to_sst.rs:4193-4213`) |
| 29 | `by(bit_vector)` | S | `guide/bitvec.md`; `guide/reference-prover-mode-bit-vector.md`; `tests/bitvector.rs` | details in section 3.3 |
| 30 | `by(nonlinear_arith)`, `vstd::arithmetic` | S | `guide/nonlinear.md`; `tests/nonlinear.rs`; `source/vstd/arithmetic/{mul,div_mod}.rs` | section 3.2 |
| 31 | `by(integer_ring)` | P | `guide/nonlinear.md:90-120`; `guide/install-singular.md:17-19`; `tests/integer_ring.rs:6` | needs Singular 4.3.2 and Verus built with `--features singular`; proof-fn form only |
| 32 | `by(compute)` / `by(compute_only)` | S | `guide/assert_by_compute.md`; `guide/reference-prover-mode-compute.md`; `tests/assert_by_compute.rs:86-129`, `:956-974` | section 3.5 |
| 33 | `while`, `loop` with `invariant`/`decreases` | S | `guide/features.md:103-104`; `guide/while.md`; `tests/loops.rs:400-411` | `decreases` required by default (`guide/exec_termination.md:3`) |
| 34 | `break`, `continue`, labels | S | `guide/features.md:187-188`; `guide/break.md:14-27`; `tests/loops.rs:413-432`, `:514-536`, `:1362-1385` | loops with `break` need `invariant_except_break` + `ensures` |
| 35 | `for x in a..b`, `for x in slice.iter()` | P | `guide/features.md:107-108`; `guide/for.md`; `guide/iterators.md:38-47`; `tests/loops.rs:1299-1360`, `:1439-1566`; `tests/arrays.rs:500-519` | iterator adapters with specs: enumerate, filter, map, rev, skip, take, zip (`source/vstd/std_specs/iter.rs:213-448`) |
| 36 | `for ... in (a..b).step_by(k)` | U (no spec) | see row 6 | rewrite as `while` |
| 37 | `#![no_std]` (and no `alloc`) | S (smoke-tested) | `source/vstd/vstd.rs:5`, `:38-39`, `:54-59`, `:91-97`; `source/vstd/Cargo.toml` `[features]`; `.github/workflows/ci.yml:269-331`; `tests/reserved_crate_names.rs:118-135` | not mentioned anywhere in the guide |
| 38 | Const generics | P | `guide/features.md:68-69`; `tests/generics.rs:6-132`, `:194-210`; `tests/arrays.rs:150-152`, `:383-397` | section 2.10 |
| 39 | Closures | P | `guide/features.md:183-184`, `:273-274`; `guide/exec_closures.md:40-43`; `tests/exec_closures.rs:1299-1311` | no captures by `&mut`; fn pointer types unsupported (`guide/features.md:269-270`, `source/rust_verify/src/rust_to_vir_base.rs:1345`) |
| 40 | Traits / generics | S | `guide/features.md:320-345`; `guide/traits.md` | `dyn` partial, GATs lifetimes only |
| 41 | `MaybeUninit<T>` | S (via vstd) | `source/vstd/std_specs/maybe_uninit.rs:8-74`; `tests/std.rs:2521-2538`, `:2579-2599` | opaque type with `mem_contents()` spec |
| 42 | `UnsafeCell<T>` | U directly; vstd `PCell` | `guide/features.md:414-415`; `source/vstd/cell/pcell.rs:13-52`, `:81-87` | no `external_type_specification` for `UnsafeCell` in vstd |
| 43 | Atomics | S via vstd | `guide/features.md:387-388`; `source/vstd/std_specs/atomic.rs:5-11`; `source/vstd/atomic.rs:158-423`; `tests/consts.rs:322-342`; `tests/atomic_lib.rs:27-58` | section 2.14 |
| 44 | Unions | S | `guide/reference-unions.md`; `guide/features.md:410-411` | field read checked against variant |
| 45 | `transmute` | U | `guide/features.md:406-407` | |

---

## 2. Details per feature

### 2.1 Arrays

`source/vstd/array.rs`:

```rust
pub open spec fn array_view<T, const N: usize>(a: [T; N]) -> Seq<T> {      // :11-13
    Seq::new(N as nat, |i: int| array_index(a, i))
}
impl<T, const N: usize> View for [T; N] { type V = Seq<T>; ... }           // :15-21
impl<T, const N: usize> ArrayAdditionalSpecFns<T> for [T; N] {             // :45-50
    #[verifier::inline]
    open spec fn spec_index(&self, i: int) -> T { self.view().index(i) }
}
pub broadcast axiom fn array_len_matches_n<T, const N: usize>(ar: &[T; N]) // :85-88
    ensures (#[trigger] ar@.len()) == N;
pub exec fn array_index_get<T, const N: usize>(ar: &[T; N], i: usize) -> (out: &T)  // :74-83
    requires 0 <= i < N, ensures *out == ar@.index(i as int)
pub broadcast axiom fn axiom_spec_array_update<T, const N: usize>(array: [T; N], i: int, t: T)  // :162-165
    ensures 0 <= i < N ==> (#[trigger] spec_array_update(array, i, t)@) == array@.update(i, t);
pub fn ref_mut_array_unsizing_coercion<T, const N: usize>(r: &mut [T; N]) -> (out: &mut [T])   // :174-185
    ensures out.view() == old(r).view(), final(out).view() == final(r).view(),
```

Expected-pass test showing mutation through `&mut` (`tests/arrays.rs:6-24`):

```rust
fn test(ar: &mut [usize; 20])
requires old(ar)[0] == 1, old(ar)[2] == 2,
ensures  final(ar)[0] == 2, final(ar)[2] == 3,
{
    ar[0] += 1;
    ar[ar[0]] += 1;
}
```

Out-of-bounds writes/reads are expected failures: `ar2[21] = 1; // FAILS` (`tests/arrays.rs:104-108`),
`let y = ar[20]; // FAILS` (`:167-169`), and a family in `tests/mut_refs_slices_arrays.rs:423-496`.

Const arrays work in both modes: `const MyArray: [u32; 3] = [1, 2, 3];` with
`assert(MyArray[2] == 3)` in proof and `let x = MyArray[1]; assert(x == 2);` in exec
(`tests/consts.rs:360-375`). (A lookup table that specs must see has to be a `const`, not a
`static`; see 2.6.)

Array-to-slice coercion `&[T; N] -> &[T]` and `&mut [T; N] -> &mut [T]` is supported
(`tests/arrays.rs:463-498`, `tests/index.rs:61-66`), but "coercing an array to a slice is not
supported with `--no-vstd`" (`source/rust_verify/src/rust_to_vir_expr.rs:2236`).

### 2.2 Slices

`source/vstd/slice.rs`: `impl<T> View for [T] { type V = Seq<T>; uninterp spec fn view(&self) -> Seq<T>; }`
(`:13-17`); `spec_index` (`:28-40`); `slice_index_get` (`:60-69`); `<[T]>::len` returns
`spec_slice_len(slice)` with `axiom_spec_len` (`:71-88`); `slice_subrange` (`:113-121`).

`source/vstd/std_specs/slice.rs` (all `assume_specification`):

```rust
// usize index (":20-39")
open spec fn in_bounds(&self, slice: &[T]) -> bool { *self < slice@.len() }
open spec fn index_mut_postcondition(&self, old_slice, final_slice, immediate_output: &T, final_output: &T) -> bool {
    &&& *immediate_output == old_slice@[*self as int]
    &&& final_slice@ == old_slice@.update(*self as int, *final_output)
}
// range index_mut postcondition (":66-83") gives prefix/suffix frame and
//   final_slice == old_slice[..start] + final_output + old_slice[end..]
pub assume_specification<T> [ <[T]>::split_at_mut ](slice: &mut [T], mid: usize) -> (ret: (&mut [T], &mut [T]))   // :632-640
    requires 0 <= mid <= slice.len(),
    ensures ret.0@ == old(slice)@[..mid], ret.1@ == old(slice)@[mid..],
            final(slice)@ == final(ret.0)@ + final(ret.1)@,
```

Also specified: `get`, `get_mut`, `index`, `index_mut`, `get_unchecked[_mut]` (`:341-391`),
`contains`, `reverse`, `swap`, `rotate_left/right` (`:446-490`), `iter`, `iter_mut` (`:525-588`),
`first/last[_mut]`, `split_at`, `split_at_checked`, `split_at[_mut]_unchecked`, `split_first[_mut]`
(`:590-690`), `copy_from_slice`, `copy_within` (`:693-748`), `chunks` (`:751-776`), `sort*` (`:869-928`).

Tracked (ghost) slices can be borrowed element-wise in proof code (`source/vstd/slice.rs:239-252`):

```rust
pub axiom fn tracked_borrow<T>(tracked s: &[T], i: int) -> (tracked t: &T)
    requires 0 <= i < s.len(), ensures t == s[i];
pub axiom fn tracked_borrow_mut<T>(tracked s: &mut [T], i: int) -> (tracked t: &mut T)
    requires 0 <= i < s.len(),
    ensures *t == old(s)[i], final(s)@ == old(s)@.update(i, *final(t));
```

### 2.3 Mutable references (encoding that all `&mut` specs rest on)

`guide/reference-types.md:103-126`: `&mut T` uses a RustHorn-style prophecy encoding (changed in the
2026-05-03 release; `guide/reference-types.md:109-111`). Specs use `*old(x)` and `*final(x)`
(`guide/mutable-references.md:39-59`). Loops that hold a live `&mut` across iterations need
`after_borrow(..)`/`final(..)` in invariants (`guide/mutable-references.md:280-323`).
Closures cannot capture by `&mut` (2.11).

### 2.4 Raw pointers and `unsafe`

`guide/memory-safety.md:30-32`: "Verus does not have an 'unsafe/safe' distinction, nor does it have a
notion of unsafe encapsulation. This is because it verifies _both_ memory safety and other forms of
correctness through Verus specifications." and `:75-77`: "If the program verifies, then it is memory
safe ... If the program fails to verify, then all bets are off."

Pointer model (`guide/reference-types.md:207-236`, `source/vstd/raw_ptr.rs:91-95`): a pointer is
`(addr: usize, provenance: Provenance, metadata)`; `*mut T` and `*const T` are identical in spec;
spec equality compares all three, exec `==` only address+metadata (`tests/raw_ptrs.rs:281-296`).

Permissioned access API (`source/vstd/raw_ptr.rs`):

```rust
pub tracked struct PointsTo<T> { ... }                       // :143-148  (T: Sized)
pub ghost enum MemContents<T> { Uninit, Init(T) }            // :161-167
impl<T> PointsTo<T> {
    pub open spec fn ptr(&self) -> *mut T;                   // :238
    pub open spec fn opt_value(&self) -> MemContents<T>;     // :244
    pub axiom fn is_nonnull(tracked &self) ...               // :272
    pub axiom fn is_aligned(tracked &self) ...               // :278
    pub axiom fn is_disjoint<S>(tracked &mut self, tracked other: &PointsTo<S>) ...  // :305
}
pub fn ptr_mut_write<T>(ptr: *mut T, Tracked(perm): Tracked<&mut PointsTo<T>>, v: T)       // :579-591
    requires old(perm).ptr() == ptr,
    ensures final(perm).ptr() == ptr, final(perm).opt_value() == MemContents::Init(v),
pub fn ptr_mut_read<T>(ptr: *const T, Tracked(perm): Tracked<&mut PointsTo<T>>) -> (v: T)  // :602-614
    requires old(perm).ptr() == ptr, old(perm).is_init(),
    ensures final(perm).ptr() == ptr, final(perm).is_uninit(), v == old(perm).value(),
pub fn ptr_ref<T>(ptr: *const T, Tracked(perm): Tracked<&PointsTo<T>>) -> (v: &T)          // :620-630
    requires perm.ptr() == ptr, perm.is_init(), ensures v == perm.value(),
pub fn ptr_mut_ref<T>(ptr: *mut T, Tracked(perm): Tracked<&mut PointsTo<T>>) -> (v: &mut T) // :636-649
pub tracked struct PointsToRaw { ... }                       // :765-769 "Variable-sized uninitialized memory"
    pub uninterp spec fn dom(self) -> Set<int>;              // :778
    pub axiom fn split(tracked self, range: Set<int>) -> (tracked res: (Self, Self))  // :800-808
    pub axiom fn join(tracked self, tracked other: Self) -> (tracked joined: Self)    // :813-819
    pub axiom fn into_typed<V>(tracked self, start: usize) -> (tracked points_to: PointsTo<V>)  // :832-842
        requires start != 0 || size_of::<V>() != 0,
                 start as int % align_of::<V>() as int == 0,
                 self.is_range(start as int, size_of::<V>() as int),
pub fn allocate(size: usize, align: usize) -> ...            // :908 ; deallocate :948
```

Facts:
- `PointsTo<T>` is per-object; `ptr_mut_read` *moves out* and leaves the cell uninit
  (TODO at `raw_ptr.rs:598-599`: "should be able to read a Copy type without destroying it").
- There is no slice/array points-to with an index-split API in `raw_ptr.rs`; the only split is
  `PointsToRaw::split` over address sets. The single in-tree example that builds an indexable array
  from `Tracked<Map<nat, PointsTo<V>>>` + `PointsToRaw` is `examples/verified_vec.rs`, whose first
  line is `// rust_verify/tests/example.rs ignore --- intending to deprecate PPtr, should update this
  to raw_ptr` (it uses the removed `vstd::ptr` module and contains an `assume` about
  `i * size_of::<V>()` at line 75). So there is no currently-verified in-tree example of
  index-addressed raw memory.
- Supported exec pointer operations in tests: `x as *const u8`, `x as *mut u16`,
  `*mut [u64; 16] as *mut [u64]`, `a.addr()`, `a.with_addr(7)`, `core::ptr::null()`
  (`tests/raw_ptrs.rs:11-38`, `:116-178`), `x as usize` (`:213-219`), pointer comparison via a
  user `assume_specification` (`:333-351`).
- `guide/reference-as.md:53-54`: "Verus does not support casting an integer to a pointer using `as`.
  Instead, use a function like `with_addr` or `with_exposed_provenance`."
- Calls to `unsafe fn`s that have specs verify like ordinary calls inside `unsafe {}`:
  `unsafe { s.get_unchecked(i) }`, `unsafe { m.assume_init() }`, `unsafe { MaybeUninit::array_assume_init(a) }`
  (`tests/std.rs:2521-2599`).
- `unsafe` on proof fns is rejected: "`unsafe` only makes sense on exec-mode functions"
  (`tests/unsafe.rs:21-26`).
- Observation (cause unverified): `tests/extern_functions.rs:13-16` calls an `extern "C"` function
  without an `unsafe` block and expects exactly one *verification* failure (the `assert(false)`),
  i.e. the test's expected outcome contains no rustc unsafety error.

Unspecified external functions/types produce (`source/vir/src/well_formed.rs:294-308`, `:361-376`):
"`{path}` is not supported (note: you may be able to add a Verus specification to this function with
`assume_specification`)" / "... to this type with the `external_type_specification` attribute".
There is also `#[verifier::assume(externals_available_without_declaration)]`, which lets a function
or module call `#[verifier::external]` functions with no spec, treating results as arbitrary
values of their type (`tests/verifier_assume_allow.rs:6-66`); rejected under `--no-cheating`
(`guide/tcb.md:56-65`).

### 2.5 Interior mutability: `PCell` (the `UnsafeCell` replacement)

`source/vstd/cell/pcell.rs`:

```rust
pub struct PCell<T: ?Sized> { ucell: ManuallyDrop<UnsafeCell<T>> }          // :81-87 (external_body)
unsafe impl<T: ?Sized> Sync for PCell<T> { }   unsafe impl<T: ?Sized> Send for PCell<T> { }   // :91-94 (external)
pub tracked struct PointsTo<T: ?Sized> { ... }                              // :99-105
    pub uninterp spec fn id(&self) -> CellId;  pub uninterp spec fn value(&self) -> &T;   // :109, :115
    pub axiom fn is_exclusive(tracked &mut self, tracked other: &PointsTo<T>) ensures ..., final(self).id() != other.id();  // :118-122
pub const fn new(v: T) -> (pt: (PCell<T>, Tracked<PointsTo<T>>))            // :141
pub fn borrow<'a>(&'a self, Tracked(perm): Tracked<&'a PointsTo<T>>) -> (v: &'a T)             // :154
pub fn borrow_mut<'a>(&'a self, Tracked(perm): Tracked<&'a mut PointsTo<T>>) -> (v: &'a mut T) // :168
pub fn write(&self, Tracked(perm): Tracked<&mut PointsTo<T>>, in_v: T)      // :218
pub fn read(&self, Tracked(perm): Tracked<&PointsTo<T>>) -> (out_v: T) where T: Copy + Sized   // :232
```

Doc comment (`:50-52`): "`PCell<T>` _always_ implements `Send` and `Sync`, regardless of the type `T`.
Instead, it is `PointsTo<T>` where the marker traits matter." A `PointsTo<[T; N]>` covers the whole
array (used that way in `examples/cuckoo_hash_table/cuckoo.rs:365`, `:407`); there is no built-in
per-element split of a `PointsTo<[T; N]>`.

### 2.6 `static` / `static mut` / `const`

`guide/static.md:3-20`: statics are exec-only and must be written `exec static x: u64 = 0;`.
"Currently, a static item cannot be referenced from a spec expression. This means, for example, that
you can't prove that two uses of the same static item give the same value if those uses are in
different functions."

- `static E: u64 = 0;` -> error "explicitly mark the `static` item as `exec`" (`tests/consts.rs:203-207`).
- reading a static in proof/spec/dual-mode const -> "cannot read static with mode exec" (`:209-239`).
- `exec static X: u32 ensures 2 <= X <= 4 { 3 }` lets exec callers learn `2 <= y <= 4` (`:344-358`).
- `exec static THREAD_COUNT: AtomicUsize = AtomicUsize::new(0);` with `fetch_add`/`load` verifies
  (`:322-342`).
- `static mut x: u64 = 0;` -> "Verus does not currently support static mut" (`:178-182`).
- `const` items: default mode is dual spec+exec (`guide/const.md:3-6`, `:33-44`); generic const
  items unsupported ("const generics" at `source/rust_verify/src/rust_to_vir.rs:335-340`).
- Named constants in arithmetic: `guide/const.md:69-83` warns that the overflow check of
  `pub const G: u8 = BAR_PLUS_ONE * BAR;` needs `#[verifier::nonlinear]` because the product is
  "(seemingly) non-linear" (`examples/guide/const.rs:77-87`). On the other hand the expected-success
  example `examples/cuckoo_hash_table/cuckoo.rs:24-60` uses `pub const HEIGHT: usize = 1048576;` as a
  divisor (`key % HEIGHT as u64`) and proves `h < HEIGHT` and `hash1(key) != hash2(key)` with an
  empty proof body in default mode. So a const with a literal initializer behaves as a constant
  divisor for the default solver in at least that example; consts defined by arithmetic over other
  consts may not (**likely**, not run).

### 2.7 FFI, attributes, intrinsics

- Extern declaration without `external_body` -> "extern function cannot be checked", help text:
  "to tell Verus to trust this function, either mark this function `#[verifier::external_body]` and
  use an empty specification; or mark it `#[verifier::external]` and use `assume_specification` to
  provide a spec" (`source/rust_verify/src/rust_to_vir_func.rs:3732-3735`).
  With `external_body` the result is only type-bounded: `let y = foo(0); assert(0 <= y < 256);`
  passes, `assert(false)` fails (`tests/extern_functions.rs:6-23`).
- `assume_specification` (`guide/reference-assume-specification.md:9-18`): "can be used with any
  `exec`-mode function that Verus would otherwise be unaware of; for example, any function marked
  `external` or which is imported from an external crate." Precedent for an unstable `core`
  intrinsic: `pub assume_specification[ core::intrinsics::likely ](b: bool) -> (c: bool) ensures c == b;`
  (`source/vstd/std_specs/core.rs:210-213`; vstd enables `feature(core_intrinsics)` at
  `source/vstd/vstd.rs:15`).
- Attribute rejection (`source/rust_verify/src/attributes.rs:1792-1812`): `LinkSection`,
  `FfiConst`, `FfiPure`, `ExportName`, `Naked`, `NoMangle`, `TargetFeature` -> "Verus does not
  currently support the `{name}` attribute, which is unsafe" with help "you may be able to silence
  this error with `#[verifier::assume_unsupported_attributes]`, but Verus will not be able to check
  the attribute is used correctly" (`:1774-1783`). `TargetFeature { .. }` is reported under the name
  `force_target_feature`; that it also covers plain `#[target_feature(enable = ..)]` is **likely**
  (no test). Accepted/ignored kinds include `Repr`, `Inline`, `Link`, `LinkName`, `Used`, `NoStd`,
  `NoCore`, `NoMain`, `ThreadLocal`, `Cold` (`:1814-1995`).
- `#[verifier::assume_unsupported_attributes]` + `--no-cheating` -> error (`tests/unsafe.rs:48-56`).
- Any `rustc_*` attribute not in `RUSTC_ATTRS_OK_TO_IGNORE` is an error
  (`source/rust_verify/src/attributes.rs:1687-1746`, message at `:1681`).
- `guide/verus-guarantees.md:61-62`: "Verus does not typically support unstable Rust features. It
  attempts to reject uses of such features, but we cannot guarantee that we will catch them all."
- `guide/reference-global.md:32-35`: "Keep in mind that the Verus verifier gets no information from
  these attributes [`#[repr(C)]`]. Layout information can only be provided to Verus via the `global`
  directive."

### 2.8 Floats

Exec (`source/rust_verify/src/rust_to_vir_expr.rs:4136-4173`): for `f32`/`f64` operands of equal
type, `+ - * /` and `== != <= < >= >` become `BinaryOp::UninterpretedFloat(..)`; if this raw-operator
path is reached in ghost context it raises "floating point operation in ghost code" (`:4137-4139`).
(Spec-level float operators are a separate thing: they denote the IEEE operations, see "Spec side"
below.) Lowering
(`source/vir/src/ast_to_sst.rs:4060-4064`, `:4271-4292`): a fresh `Nondeterministic` temp `x` plus
`assume(add_ensures(e1, e2, x))`; no precondition. vstd (`source/vstd/std_specs/ops.rs:737-741`):

> "we do not assume that floating point types have obeys_*_spec() == true because Rust floating
> point operations are not guaranteed to be deterministic. ... Instead, we ensure an uninterpreted
> function about the result, which can be used to trigger user-supplied axioms."

Tests: `let x = a + b; let y = a + b; assert(add_ensures(a, b, x)); assert(x == y); // FAILS`
(`tests/float.rs:316-327`); same for `- * / == != <= < >= >` (`:329-445`) and `+= -= *= /=`
(`:586-643`). `examples/float.rs:10-22`: "Verus deliberately omits axioms about floating point from
vstd ... projects that want to prove properties of about floating-point numbers may want to define
their own axioms".

Not available: unary `-x` on a float variable (row 22); `%` on floats is not in the mapped operator
list (so **likely** "applying binary operator Rem to types ..." unsupported,
`rust_to_vir_expr.rs:3221-3232`); no vstd `assume_specification` for any inherent float method
(`sqrt`, `abs`, `mul_add`, `to_bits`, `from_bits`, `is_nan`, ...): grep of `source/vstd` for those
names finds only the spec-side `f32_to_bits`/`f64_to_bits` in `source/vstd/float.rs:31`, `:65`.

Spec side: `source/vstd/float.rs:6-25` `FloatBitsProperties` (`to_bits_spec`, `is_nan_spec`,
`is_finite_spec`, `is_infinite_spec`, `is_sign_negative_spec`); `source/builtin/src/lib.rs:1757-1869`
`trait IeeeFloat` (`ieee_add/sub/mul/div/eq/le/ge/lt/gt/neg/floor/ceil/round/round_ties_even/trunc`,
`ieee_is_normal/subnormal/zero/infinite/nan/negative/positive`), with the comment "for float types,
spec-level +, -, *, /, <=, >=, <, > are synonyms for ieee_add, etc." and "rounding modes: RNE unless
otherwise specified". These are discharged with `by(bit_vector)`:
`assert(2.0f32 <= x <= 5.0f32 ==> x + x <= 10.0f32) by(bit_vector);` (`tests/float.rs:241-251`).
Spec `==` on floats is bit-pattern equality (`tests/float.rs:682-683`).

Consequence for DRF-only checking: float data values put no obligations on the verifier; only
index/bounds/overflow obligations remain.

### 2.9 Integers, overflow, casts, shifts

- Exec obligations inserted by `source/vir/src/ast_to_sst.rs:4123-4228`:
  - `+ - *`: result `HasType(range)`, "possible arithmetic underflow/overflow" (`:4128-4137`);
  - `/ %`: "possible division by zero" (`:4176-4190`); signed: "possible overflow case for signed
    division/remainder: cannot prove that (lhs, rhs) != (iN::MIN, -1)" (`:4138-4173`);
  - `<< >>`: `0 <= rhs < bitwidth(lhs type)`, "possible bit shift underflow/overflow" (`:4193-4213`);
  - indexing: `sst_index_bound` (`:4221-4226`).
  Each check is asserted then assumed (`tests/overflow.rs:334-341`).
  Compound assignments share the same lowering (`source/rust_verify/src/rust_to_vir_expr.rs:4050-4070`).
- Ghost arithmetic widens: `guide/spec-arithmetic.md:32-45` (`+`,`-`,`*` on fixed-width types give
  `int`; `nat*nat` gives `nat`; `add/sub/mul(_, _)` truncate). `/` and `%` are Euclidean in spec
  (`:53-70`) and differ from Rust for negative operands (`:72-92`); exec signed `/ %` are modelled by
  `rust_div`/`rust_rem` (`source/vstd/arithmetic/div_mod.rs:20-48`).
- `usize`: "By default, Verus assumes that these types may be either 32 bits or 64 bits wide"
  (`guide/integers.md:30-32`); pin with `global layout usize is size == 8;`
  (`guide/reference-global.md:37-56`; tests also use the spelling `global size_of usize == 4;`,
  `tests/bitvector.rs:318`). SMT side: `arch_size` is `32 or 64` unless configured
  (`source/vir/src/prelude.rs:525-533`). `examples/bitmap.rs:102-104` comments that an index typed
  `u64` fails "due to the possibility of truncation" when cast to `usize`.
- `as`: `guide/reference-as.md:36-39` "The definition of truncation is _not_ exported in Verus's
  default prover mode (i.e., it behaves as if it is unspecified). To reason about truncation, use the
  bit-vector solver or the compute solver." The in-range case is known:
  `(=> (and (<= 0 i) (< i (u_hi bits))) (= i (u_clip bits i)))` (`source/vir/src/prelude.rs:566-577`).
  An out-of-range exec cast only yields a recommends note (`guide/integers.md:108-128`).
- std integer methods with specs (`source/vstd/std_specs/num.rs:98-301`): `wrapping_add/sub/mul/shl/shr`,
  `rotate_left/right`, `checked_add/sub/mul/div/rem[_euclid]`, `saturating_add/sub/mul`,
  `is_multiple_of`, `checked_next_multiple_of`; bit-count family in `source/vstd/std_specs/bits.rs`
  (`trailing_zeros`, `leading_zeros`, `trailing_ones`, `leading_ones`, `reverse_bits`, `count_ones`
  at `:1018-1107`). `CheckedU32` etc. in `source/vstd/arithmetic/overflow.rs` (`guide/overflow.md:36-46`).

### 2.10 Const generics

Supported shapes with expected-pass tests: `fn test5<const N: usize>(ar: [u8; N]) { assert(ar@.len() == N); }`
(`tests/arrays.rs:150-152`); `[a; N]` with `T: Copy` (`:383-397`); `struct Array<A, const N: usize>`,
`spec fn f<const A: usize>() -> int { A as int }`, `g::<7>()` (`tests/generics.rs:6-43`);
`const B: bool` (`:45-82`); all integer kinds as const params, including negative values
(`:84-132`); type-range facts for const params `0 <= N`, `N <= 255` for `const N: u8` (`:194-210`);
traits with const params (`tests/traits.rs:4072-4135`).

Limits: const-generic *arguments* must be a param or a leaf integer/bool value, otherwise "this
const generic argument" is unsupported (`source/rust_verify/src/rust_to_vir_base.rs:1397-1450`);
this is what an expression length like `[T; {N * 2}]` would hit (**likely**, no test). Generic
`const` items are unsupported (`source/rust_verify/src/rust_to_vir.rs:335-340`). Anonymous-const
array lengths are evaluated by rustc and their arithmetic is not verified
(`tests/consts.rs:803-817`, comment "Rust's const evaluator checks arithmetic in anonymous constants;
Verus does not verify it").

### 2.11 Closures, function values, traits

- `guide/exec_closures.md:40-43`: "Verus does not yet support borrowing mutably from the context,
  though it does handle moving and immutable borrows easily. Therefore, Verus has better support for
  `Fn` and `FnOnce`---it does not yet take advantage of the capturing capabilities supported by
  Rust's `FnMut`." Error text: "Verus does not currently support closures capturing a mutable
  reference" (`tests/exec_closures.rs:1299-1468`).
- Closures take `requires`/`ensures`; callers reason with `call_requires`/`call_ensures`
  (`guide/exec_funs_as_values.md:9-20`); generic `F: Fn/FnOnce/FnMut` parameters work
  (`tests/exec_closures.rs:635-715`). "closures only accept exec-mode parameters" (`:1273-1293`).
- User `impl Fn*` blocks unsupported (`source/rust_verify/src/rust_to_vir_impl.rs:394-399`).
- `fn(..) -> ..` pointer types unsupported (`source/rust_verify/src/rust_to_vir_base.rs:1345`).
- Traits with `requires`/`ensures`, spec and proof members, associated types and consts, const
  params: `guide/traits.md:11-83`; impls may strengthen `ensures` but not add `requires` (`:24-30`).

### 2.12 Loops

- `guide/while.md:53-63`: loops are verified in isolation; "the loop does not automatically inherit
  preconditions ... they must be listed explicitly in the loop invariants"; opt out with
  `#[verifier::loop_isolation(false)]` (`:65-73`, `guide/reference-attributes.md:129-142`).
- `guide/exec_termination.md:3`: "by default, Verus still requires that recursive `exec` functions
  and loops in `exec` mode have a `decreases` clause"; disable with
  `#![verifier::exec_allows_no_decreases_clause]`.
- `break`: "`while` loops with a `break`, as well as Rust `loop` expressions (loops with no
  condition), must explicitly specify what is true after the loop exit using `ensures` clauses ...
  invariants that don't hold after a `break` must be marked as `invariant_except_break`"
  (`guide/break.md:22-27`).
- `for x in iter: 0..n invariant ...` with ghost `iter.index()`, `iter.seq()`, `iter.history()`
  (`guide/iterators.md:10-47`; `tests/loops.rs:1260-1297`, `:1439-1566`). `continue` and labeled
  `continue` inside `for` are tested (`:1299-1385`).
- Nonlinear overflow reasoning inside an exec loop, in-tree: `tests/loops.rs:1568-1622`
  (`integer_square_root`) uses four `assert(...) by (nonlinear_arith) requires ...` blocks to justify
  `result * result` bounds.
- Loop over a mutable `Vec` with quantified frame invariants: `examples/vectors.rs:84-103`.

### 2.13 `#![no_std]`

- `source/vstd/vstd.rs:5`: `#![cfg_attr(not(feature = "std"), no_std)]`; `extern crate alloc` only
  under `feature = "alloc"` (`:38-39`); modules gated on `std`: `future`, `hash_map`, `hash_set`,
  `thread`; gated on `alloc`: `simple_pptr` (`:54-59`, `:91-97`).
- `source/vstd/Cargo.toml`: `default = ["std"]`, `std = ["alloc"]`, `alloc = []`.
- CI "check if esoteric conficurations build" matrix includes `no-std` and `no-alloc`
  (`.github/workflows/ci.yml:269-331`): `cargo run -p cargo-verus -- build --manifest-path
  vstd/Cargo.toml --no-default-features [--features alloc]` then a plain `cargo build` of vstd.
- `source/vstd_build/src/main.rs:48-51`, `:69-71`, `:144-151`: `--no-std`, `--no-alloc`
  ("--no-alloc must be specified along with --no-std").
- A `#![no_std]` test crate goes through the verifier (`tests/reserved_crate_names.rs:118-135`).
- These builds are for the host target; nothing in my sources covers a GPU target triple.

### 2.14 Atomics

Three layers:
1. `core::sync::atomic::Atomic*` directly, specs with no value information: "This provides NO
   support for reasoning about the values inside the atomics." (`source/vstd/std_specs/atomic.rs:5-7`;
   methods `:21-133`).
2. `vstd::atomic::PAtomicU32` etc. with a tracked permission token
   (`source/vstd/atomic.rs:158-423`): `new(i) -> (PAtomic, Tracked<Permission>)`,
   `load(&self, Tracked(perm): Tracked<&Perm>)`, `store`, `compare_exchange[_weak]`, `swap`,
   `fetch_add[_wrapping]`, `fetch_sub[_wrapping]`, `fetch_and/or/xor/nand/max/min`; usage in
   `tests/atomic_lib.rs:27-58`. There are also `from_ptr_store/from_ptr_load/from_ptr_swap(ptr: *mut T, ..PointsTo<T>..)`
   (`source/vstd/atomic.rs:546-582`).
3. `vstd::atomic_ghost` (atomics carrying ghost state under an invariant), used in
   `examples/statics.rs:30-58`.

Even constant bit facts need a prover mode in default-mode code:
`assert((9u64 | 2u64) == 11u64) by(bit_vector);` (`tests/atomic_lib.rs:50-53`).

### 2.15 Keeping the executable source as plain Rust (adjacent fact)

- `guide/exec_attr.md:3-24`: `#[verus_spec(requires ... ensures ...)]` attaches a spec to an ordinary
  Rust `fn` outside the `verus!` macro, intended to "preserve native Rust syntax"; proofs go in
  `proof!{}` / `proof_decl!{}`; `:52-53` "When Rust builds the code (without using Verus), the
  `#[verus_spec(...)]` attribute will ensure all proof code is erased."
- `guide/erasure.md:3-4`: "ghost code that exists for verification purposes is removed when building
  the executable artifacts"; `cfg(verus_only)` exists for guarding `use` items (`:32-54`, with a
  soundness caution).
- Items outside `verus!` and without these attributes are external to Verus automatically
  (`guide/reference-attributes.md:92-97`).

---

## 3. Proof automation: what each mode knows

### 3.1 Default mode

- Z3 options (`source/air/src/context.rs:391-400`): `auto_config=false`, `smt.mbqi=false`,
  `smt.arith.solver=2`, **`smt.arith.nl=false`**.
- All `*`, `/`, `%` are emitted as wrapper applications `Mul`, `EucDiv`, `EucMod` with defining
  axioms triggered on the wrapper (`source/vir/src/sst_to_air.rs:1302`, `:1345-1357`;
  `source/vir/src/prelude.rs:773-814`: "With smt.arith.nl=false, Z3 sometimes fails to prove obvious
  formulas that happen to contain *, div, or mod ... So wrap nonlinear occurrences ... in a
  function for better stability").
- The only nonlinear facts built in (`source/vir/src/prelude.rs:851-891`):
  - `0 <= x && 0 <= y ==> 0 <= Mul(x, y)`
  - `0 <= x && 0 < y ==> 0 <= EucDiv(x, y) <= x`
  - `0 <= x && 0 < y ==> 0 <= EucMod(x, y) < y`
  Comment (`:847-849`): "for anything more specific, the user can use the nonlinear_arith solver."
- `guide/nonlinear.md:3-14`: default solver is "excellent at handling _linear_ integer arithmetic.
  Linear arithmetic captures equalities, inequalities, addition, subtraction, and multiplication and
  division by _constants_." Not available by default: `x * y == y * x`,
  `x * (y * z) == (x * y) * z`, `x * (a + b) == x * a + x * b`,
  `0 <= x <= y && 0 <= z <= w ==> x * z <= y * w`. `:16`: "Verus _intentionally_ disables theories of
  nonlinear arithmetic in its default prover mode."
- Bit operators are uninterpreted (`guide/bitvec.md:3-4`: "Even basic facts like `x & y == y & x`
  are not exported by Verus's default solver mode"); declared as `bit_xor/bit_and/bit_or/bit_shr/
  bit_shl/bit_not` over ints (`source/vir/src/prelude.rs:893-911`). The complete list of built-in
  facts about them is: `bit_not(x) == -x - 1` (`:913-919`); "result fits in uN/iN if the operands do"
  for xor/or/and and for shr with non-negative shift (`:921-999`); "Nothing for shl" (`:1001`), whose
  result is only clipped to its type. Default-mode facts that hold in expected-pass tests
  (`tests/bitvector.rs:1403-1477`): result ranges `0 <= (x & y) < 0x1_0000` for `u16`; width
  independence of `& | ^ >>` (`(x | y) == (x as u32) | (y as u32)`). Not known: `x << 2` across
  widths (`:1442-1444`, expected FAILS); any value-level fact such as `x & m <= m`.
- Constant divisor in exec + spec, in-tree: `examples/bitmap.rs:86-134` (`index / 64`,
  `index % 64`, spec `self.bits@[i / 64]`, `[i % 64]`), with bit facts isolated in
  `#[verifier::bit_vector] proof fn set_bit64_proof` (`:47-57`).

### 3.2 `nonlinear_arith` and `vstd::arithmetic`

- Invocation (`guide/reference-assert-by-prover.md:36-44`): `assert(Q) by(nonlinear_arith) requires P;`
  "Proves `P` using the default solver (with full context available); Proves `P ==> Q` using the
  specified solver (in isolation); And finally assumes `Q` for subsequent code." Proof-fn form
  `proof fn f(..) by(nonlinear_arith) requires .. ensures .. { }` (`guide/nonlinear.md:78-88`).
- Context rule (`guide/nonlinear.md:55-60`): no ambient facts other than what is "inferred from a
  variable's type (e.g., the allowed ranges of a `u64` or `nat`), or supplied explicitly."
  Variables used in the body must appear in `requires`/`ensures`: "variable z~6 not mentioned in
  `requires`/`ensures`" (`tests/nonlinear.rs:209-223`). `assert ... by` inside a
  `#[verifier::nonlinear]` function is rejected (`:185-198`).
- Stability warnings: `guide/nonlinear.md:21-25` ("general-purpose, but unfortunately it is somewhat
  unpredictable"); `source/vstd/arithmetic/README.md:8-21` ("these heuristics can lead to unstable
  proofs ... users can instead invoke the lemmas in this library");
  `source/vstd/arithmetic/internals/mul_internals_nonlinear.rs:15-18` ("WARNING: Think three times
  before adding to this file, as nonlinear verification is highly unstable!").
- A known-slow NIA query in-tree: `tests/nonlinear.rs:281-289` is `#[ignore] // Z3 is too slow with
  this test` for `assert(z % x == 0) by(nonlinear_arith) requires x * y == z && x != 0 {}`.
  This is the "symbolic modulus" shape.
- Expected-pass NIA shapes (`tests/nonlinear.rs:10-66`, `:97-167`): `x <= xb && y <= yb && 0 <= x,y
  ==> x*y <= xb*yb`; `x <= y && 0 <= z ==> x*z <= y*z`; `0 <= x && 0 < d ==> 0 <= x/d`;
  `x*z == mul(x,z)` for `u32` under 16-bit bounds; distributivity over `int`.
- vstd lemma signatures used in section 4 (all default-mode callable, all over `int`/`nat`):

  `source/vstd/arithmetic/mul.rs`
  ```rust
  pub broadcast proof fn lemma_mul_is_commutative(x: int, y: int)                 // :134-138
      ensures #[trigger] (x * y) == y * x
  pub broadcast proof fn lemma_mul_inequality(x: int, y: int, z: int)             // :164-172
      requires x <= y, z >= 0, ensures #[trigger] (x * z) <= #[trigger] (y * z)
  pub broadcast proof fn lemma_mul_strict_inequality(x: int, y: int, z: int)      // :175-183
      requires x < y, z > 0, ensures #[trigger] (x * z) < #[trigger] (y * z)
  pub broadcast proof fn lemma_mul_upper_bound(x: int, xbound: int, y: int, ybound: int)   // :188-199
      requires x <= xbound, y <= ybound, 0 <= x, 0 <= y, ensures #[trigger] (x * y) <= #[trigger] (xbound * ybound)
  pub broadcast proof fn lemma_mul_left_inequality(x: int, y: int, z: int)        // :221-230
      requires 0 < x, ensures y <= z ==> #[trigger] (x * y) <= #[trigger] (x * z), y < z ==> x * y < x * z
  pub broadcast proof fn lemma_mul_equality_converse(m: int, x: int, y: int)      // :234-245
      requires m != 0, #[trigger] (m * x) == #[trigger] (m * y), ensures x == y
  pub broadcast proof fn lemma_mul_is_distributive_add(x: int, y: int, z: int)    // :271-276
      ensures #[trigger] (x * (y + z)) == x * y + x * z
  pub broadcast proof fn lemma_mul_is_distributive_add_other_way(x: int, y: int, z: int)   // :280-286
      ensures #[trigger] ((y + z) * x) == y * x + z * x
  pub broadcast group group_mul_properties { ... }                                // :420-431
  ```

  `source/vstd/arithmetic/div_mod.rs`
  ```rust
  pub proof fn lemma_small_mod(x: nat, m: nat)                                    // :393-401
      requires x < m, 0 < m, ensures x % m == x
  pub broadcast proof fn lemma_fundamental_div_mod(x: int, d: int)                // :519-528
      requires d != 0, ensures x == #[trigger] (d * (x / d) + (x % d))
  pub broadcast proof fn lemma_div_multiples_vanish_fancy(x: int, b: int, d: int) // :768-802
      requires 0 < d, 0 <= b < d, ensures (d * x + b) / d == x
  pub broadcast proof fn lemma_mod_multiples_basic(x: int, m: int)                // :1097-1109
      requires m > 0, ensures #[trigger] ((x * m) % m) == 0
  pub broadcast proof fn lemma_mod_add_multiples_vanish(b: int, m: int)           // :1113-1120
      requires 0 < m, ensures (m + b) % m == #[trigger] (b % m)
  pub broadcast proof fn lemma_mod_multiples_vanish(a: int, b: int, m: int)       // :1136-1154
      requires 0 < m, ensures #[trigger] ((m * a + b) % m) == b % m
  pub proof fn lemma_fundamental_div_mod_converse(x: int, d: int, q: int, r: int) // :1370-1381
      requires d != 0, 0 <= r < d, x == q * d + r, ensures r == x % d, q == x / d
  pub broadcast group group_fundamental_div_mod_converse { .._mod, .._div }       // :1383-1386
  pub broadcast proof fn lemma_mod_bound(x: int, m: int)                          // :1402-1409
      requires 0 < m, ensures 0 <= #[trigger] (x % m) < m
  pub broadcast proof fn lemma_mod_equivalence(x: int, y: int, m: int)            // :1470-1478
      requires 0 < m, ensures x % m == y % m <==> (x - y) % m == 0
  ```
  Usage example with five lemma calls for one div/mod fact: `source/vstd/arithmetic/README.md:38-76`.

### 3.3 `bit_vector`

- Supported predicates (`guide/reference-prover-mode-bit-vector.md:35-47`): variables of type `bool`
  or finite-width ints ("All free variables are treated symbolically. Even if a variable is defined
  via a `let` statement declared outside the bitvector assertion, this definition is not visible to
  the solver."); literals; non-truncating `+ - * / %`; truncating `add/sub/mul`; `& | ^ ! << >>`;
  comparisons; boolean ops and conditionals; `usize::BITS`.
- No `int`/`nat` free variables: "expected finite-width integer" (`tests/bitvector.rs:223-229`);
  datatypes rejected (`:231-238`); `&mut` values rejected, `*x` ok, `old`/`final` rejected
  (`:1565-1612`). But int-typed *expressions* over fixed-width variables are fine because "Verus can
  bound the bitwidth" (`guide/reference-prover-mode-bit-vector.md:55-59`).
- No ambient context; pass facts with `requires` (`guide/bitvec.md:22-32`).
- `guide/bitvec.md:6-8`: "great for properties about bitwise operators, and it can also handle some
  bounded integer arithmetic, though for this, its efficacy varies"; `:57-59` "ideal for proofs about
  bitwise operations ... can also be decent at arithmetic (`+`, `-`, `*`, `/`, `%`) over bounded
  integers."
- `usize`: two queries (32- and 64-bit) unless pinned (`guide/bitvec.md:126-132`;
  `tests/bitvector.rs:689-730`).
- Spec fns are inlined; recursion only if statically terminating (`guide/bitvec.md:63-78`).
  Quantifiers allowed: `assert(forall|a: u32, b: u32| #[trigger] (a & b) == b & a) by(bit_vector);`
  (`tests/bitvector.rs:101`); a quantified bit-vector fact still has to be triggered afterwards in
  default mode (`:1541-1544`).
- Signed shift amounts unsupported: "Verus does not currently support bit-shift with possibly
  negative shift" (`tests/bitvector.rs:732-746`).
- Directly relevant expected-pass assertions:
  - `assert(b & 7 == b % 8) by(bit_vector);` (`tests/bitvector.rs:9`)
  - `assert(b >> 1 == b / 2) by(bit_vector);` (`:37`), `assert((x >> 2) == x / 4) by(bit_vector);` (`:937`)
  - `assert(b << 2 == mul(b, 4)) by(bit_vector);` then default `assert(b < 256 ==> b << 2 == b * 4);` (`:33-35`)
  - `assert((a ^ b == a ^ c) ==> (b == c)) by(bit_vector);` (`:81`, `u64`)
  - `assert((n > 0) ==> (n >> 1) < n) by(bit_vector);` (`:446`)
  - symbolic-by-symbolic products at 8 bits: `assert(au == x && bu == y ==> (au * bu) == (x * y)) by(bit_vector);` (`:1162-1179`)
  - single-bit update lemma with a quantified frame: `set_bit64_proof` (`:1518-1527`, `examples/bitmap.rs:47-57`)
- Directly relevant expected-FAIL assertions (gotchas): `assert(b << 2 == b * 4) by(bit_vector); // FAILS`
  (`tests/bitvector.rs:171-177`, `<<` truncates, spec `*` does not);
  `assert((b << 2) >> 2 == b) by(bit_vector); // FAILS` (`:145-151`).
- vstd bridges between bit ops and arithmetic (`source/vstd/bits.rs`, per unsigned type incl. `usize`):
  ```rust
  pub broadcast proof fn lemma_u32_shr_is_div(x: u32, shift: u32)                  // :53-115
      requires 0 <= shift < u32::BITS, ensures #[trigger] (x >> shift) == x as nat / pow2(shift as nat)
  pub broadcast proof fn lemma_u32_shl_is_mul(x: u32, shift: u32)                  // :150-222
      requires 0 <= shift < u32::BITS, x * pow2(shift as nat) <= u32::MAX,
      ensures #[trigger] (x << shift) == x * pow2(shift as nat)
  pub broadcast proof fn lemma_u32_pow2_no_overflow(n: nat)                        // :118-147
      requires 0 <= n < u32::BITS, ensures 0 < #[trigger] pow2(n) < u32::MAX
  pub open spec fn low_bits_mask(n: nat) -> nat { (pow2(n) - 1) as nat }           // :291-293
  pub broadcast proof fn lemma_u32_low_bits_mask_is_mod(x: u32, n: nat)            // :425-527
      requires n < u32::BITS, ensures #[trigger] (x & (low_bits_mask(n) as u32)) == x % (pow2(n) as u32)
  ```
  plus `lemma2_to64` giving `pow2(0..=32)` and `pow2(64)` as literals
  (`source/vstd/arithmetic/power2.rs:190`), `lemma_low_bits_mask_values` (`source/vstd/bits.rs:347-421`).

### 3.4 `integer_ring`

- `guide/nonlinear.md:101-102`: only as `proof fn ... by(integer_ring)`; inline asserts unsupported.
- `guide/nonlinear.md:115-120`: "can be used only with **int** parameters"; "Formulas that involve
  inequalities are not supported"; "Division is not supported"; function calls are uninterpreted;
  divisors of `%` must be non-zero. (The reference page lists `/` among supported operators,
  `guide/reference-prover-mode-integer-ring.md:25-26`; the two pages disagree.)
- `%` is encoded as congruence only; cannot prove `a % b == x` unless `x` is 0
  (`guide/nonlinear.md:122-137`).
- Tests: `u32` params rejected (`tests/integer_ring.rs:186-198`); `>`/`<` rejected (`:269-289`).
- Requires Singular (`guide/install-singular.md:7-19`: version 4.3.2, 4.4.0 "known to be
  incompatible"; Verus must be compiled with `--features singular`); all tests are
  `#[cfg_attr(not(feature = "singular"), ignore)]` (`tests/integer_ring.rs:6-9`).

### 3.5 `compute` / `compute_only`

- `guide/reference-prover-mode-compute.md:27-32`: "The interpreter unfolds function definitions and
  evaluates arithmetic expressions. It is capable of some symbolic manipulation, but it does not
  handle algebraic laws like `a + b == b + a`, and it works best when evaluating constant
  expressions. Note that it will **not** substitute local variables".
- No ambient context (`guide/assert_by_compute.md:51-65`, `:109-110`); time limit is `--rlimit`
  seconds (`:93-98`).
- Evaluates bit ops and Euclidean `/ %` on constants (`tests/assert_by_compute.rs:86-168`).
- Bounded enumeration: `vstd::compute::RangeAll::all_spec` (`source/vstd/compute.rs:7-38`;
  `examples/guide/assert_by_compute.rs:72-87`):
  ```rust
  assert((25..100int).all_spec(|x: int| p(x as usize))) by (compute_only);
  let prop = |x: int| p(x as usize);
  assert(prop(u as int));   // trigger the quantified result
  ```

### 3.6 Quantifiers and triggers (matters as soon as an index fact is stated with `forall`)

- Allowed trigger roots (`source/vir/src/triggers.rs:195-219`): function call, field access,
  bitwise op, index, **arithmetic operator**, clip; otherwise "trigger must be a function call, a
  field access, or arithmetic operator". Not allowed anywhere inside a trigger: `== != && || ==>`
  ("triggers cannot contain boolean operators", `:321-323`), inequalities (`:328`), `if/else`
  (`:351`), array/slice length operator (`:290-292`).
- Automatic trigger inference never picks a term containing arithmetic
  (`source/vir/src/triggers_auto.rs:468-493`: non-bitwise binary ops are marked impure):
  `assume(forall|i: int| f(i / 2) == f(i / 2));` -> "could not automatically infer triggers";
  with `#[trigger] f(i / 2)` it is accepted (`tests/triggers.rs:160-178`). Bitwise terms are
  auto-eligible (`:180-186`).
- Manual arithmetic triggers are accepted: `#[trigger] ((a + b) * c)` (`tests/triggers.rs:65-83`).
- Proof pattern for a quantified arithmetic fact (`tests/triggers.rs:205-228`):
  ```rust
  assert forall|x: int, y: int, z: int| #[trigger] ((x * y) * z) == x * (y * z) by {
      assert((x * y) * z == x * (y * z)) by(nonlinear_arith);
  }
  ```
  (`assert forall ... implies ... by { }` semantics: `guide/reference-assert-forall-by.md:20-31`.)

---

## 4. Proof burden of the DRF index-arithmetic obligations

Everything here is an expectation derived from the sources above. **No sketch below was
type-checked or run.** Sketches are written against the lemma signatures quoted in 3.2/3.3.

### 4.0 Two kinds of obligation per access

For exec code `buf[(tid * stride + j) as usize] = v` Verus generates, before any DRF reasoning:
(a) no-overflow of `tid * stride` and of `.. + j` in the operand type, (b) index-in-bounds.
With symbolic `stride`, (a) and (b) are already nonlinear (`tid * stride + j < n * stride` from
`tid < n`, `j < stride`), so the default mode cannot discharge them alone; the in-tree precedent is
`tests/loops.rs:1592-1617`. The DRF obligations (1)-(4) are spec-level facts over `int` (spec `*`,
`+` widen to `int`, `guide/spec-arithmetic.md:32-45`), independent of (a)/(b).

### 4.1 Obligation (1): `tid1 != tid2`, `0 <= j, k < stride` ==> `tid1*stride + j != tid2*stride + k`

| Mode | Expectation | Basis |
|------|-------------|-------|
| default, `stride` a literal | handled, nothing to write (pure linear integer arithmetic) | `guide/nonlinear.md:3-7`; **likely** |
| default, `stride` a named `const` with literal value | probably handled | `examples/cuckoo_hash_table/cuckoo.rs:24-60` vs. `guide/const.md:69-83`; **likely** |
| default, `stride` symbolic | not provable: `Mul(tid, stride)` is opaque apart from sign | `source/vir/src/prelude.rs:773-860`; **verified** that no relevant axiom exists |
| default + vstd lemmas | provable with 2 lemma calls (sketch below) | signatures in 3.2; **likely** |
| `nonlinear_arith` | one-line `assert ... by(nonlinear_arith) requires ...`; expected to work, with the documented stability caveat | `guide/nonlinear.md:21-25`; shape comparable to `tests/nonlinear.rs:40-52`; **unverified** |
| `bit_vector` | expressible when all five variables are fixed-width (non-truncating `*`, `+`, `!=`); needs a ~64-bit symbolic multiplier, performance unknown | `guide/reference-prover-mode-bit-vector.md:42`, `:55-59`; only 8-bit symbolic products are tested (`tests/bitvector.rs:1162-1179`); **unverified** |
| `integer_ring` | not applicable: hypothesis and goal are inequalities/disequality | `guide/nonlinear.md:117`; **verified** |
| `compute` | only for fully concrete `N`, `stride` via `all_spec` enumeration | `guide/reference-prover-mode-compute.md:27-32`; **likely** |

Sketch A (default mode + vstd; uniqueness of quotient):

```rust
use vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse;

proof fn lemma_strided_slots_disjoint(tid1: int, tid2: int, j: int, k: int, stride: int)
    requires tid1 != tid2, 0 <= j < stride, 0 <= k < stride,
    ensures tid1 * stride + j != tid2 * stride + k,
{
    if tid1 * stride + j == tid2 * stride + k {
        let x = tid1 * stride + j;
        lemma_fundamental_div_mod_converse(x, stride, tid1, j);  // tid1 == x / stride
        lemma_fundamental_div_mod_converse(x, stride, tid2, k);  // tid2 == x / stride
    }
}
```

Sketch A' (single query): `assert(tid1 * stride + j != tid2 * stride + k) by(nonlinear_arith)
requires tid1 != tid2, 0 <= j < stride, 0 <= k < stride;`

Notes: neither form needs `tid < N` or `tid >= 0`. The term must be written `tid * stride`
consistently; `stride * tid` is a different term for the default solver unless
`lemma_mul_is_commutative` is called (`guide/nonlinear.md:9-11`).

Stating (1) as a `forall` (e.g. in a contract): the body has only arithmetic, `!=`, `==>`, so
automatic trigger selection fails (3.6). The user must either wrap the index in a spec fn
(`spec fn slot(t: int, stride: int, j: int) -> int { t * stride + j }` and trigger on `slot(..)`),
or write manual arithmetic triggers, and prove it with
`assert forall|..| .. implies .. by { lemma_strided_slots_disjoint(..); }`.

### 4.2 Obligation (2): injectivity of `tid -> a*tid + b`

| Case | Mode | What to write |
|------|------|---------------|
| `a` literal non-zero | default | nothing (linear); **likely** |
| `a` symbolic, `a != 0`, over `int` | default + vstd | `lemma_mul_equality_converse(a, t1, t2)` (`source/vstd/arithmetic/mul.rs:234-245`); the hypothesis `a * t1 == a * t2` follows linearly from `a*t1 + b == a*t2 + b`; **likely** |
| same | `nonlinear_arith` | `assert(t1 == t2) by(nonlinear_arith) requires a != 0, a * t1 + b == a * t2 + b;`; **unverified** |
| wrapping arithmetic (`wrapping_mul`, `mul(_, _)`) | `bit_vector` only | injectivity holds only for odd `a`; requires a multiplier-inverse argument at full width; **unverified**, expect it to be hard |
| any | `integer_ring` | not applicable: needs cancellation by `a != 0`, which is not a ring identity, and the hypothesis `a != 0` only serves as a divisor side-condition (`guide/reference-prover-mode-integer-ring.md:25-28`); **likely** |

Because exec `+`/`*` carry no-overflow obligations (2.9), verified non-wrapping kernel code only
ever needs the `int` version.

### 4.3 Obligation (3): warp-relative indices

| Expression | Default mode | `bit_vector` | Other |
|------------|--------------|--------------|-------|
| `tid / 32`, `tid % 32` (literal 32) | linear; facts such as `tid == 32*(tid/32) + tid%32`, `tid % 32 < 32`, "same warp and different tid implies different lane" need no annotation; precedent `examples/bitmap.rs:86-134` (**likely**) | also provable, e.g. `tid >> 5 == tid / 32`, `tid & 31 == tid % 32` (cf. `tests/bitvector.rs:9`, `:37`, `:937`) | with a *symbolic* subgroup size `w`: nonlinear; use `lemma_fundamental_div_mod(tid, w)`, `lemma_mod_bound(tid, w)`, `lemma_fundamental_div_mod_converse` |
| `lane ^ 1` | uninterpreted; only `0 <= lane ^ 1 < 2^32` (`tests/bitvector.rs:1463-1475`) | required: `assert(lane < 32 ==> (lane ^ 1) < 32 && (lane ^ 1) != lane) by(bit_vector);` and injectivity as in `tests/bitvector.rs:81`; (**likely**, formulas of this exact shape are not in tests) | `compute_only` + `all_spec` over `0..32` is an alternative for a fixed lane range (`examples/guide/assert_by_compute.rs:72-87`) |
| `lane + (1 << k)` | exec needs `k < 32` for the shift (`source/vir/src/ast_to_sst.rs:4193-4213`) and a bound on `1 << k` for the `+`; neither the value nor a useful bound of `1 << k` is known | `assert(k < 5 ==> (1u32 << k) <= 16) by(bit_vector);` then linear arithmetic; or `lemma_u32_shl_is_mul(1, k)` + `lemma2_to64()` to get `pow2(k)` (`source/vstd/bits.rs:150-222`) | note `x << k == x * 2^k` only without overflow (`tests/bitvector.rs:171-177` expected FAIL) |
| `lane & mask` | uninterpreted; not even `lane & mask <= mask` | `assert(lane & 31 == lane % 32) by(bit_vector);`; general power-of-two masks via `lemma_u32_low_bits_mask_is_mod` (`source/vstd/bits.rs:425-527`) | |

What the user must write, structurally (`guide/bitvec.md:16-41`): each bit fact is a separate
`assert(..) by(bit_vector) requires ..;` (or a `proof fn .. by(bit_vector)`), whose `requires`
re-states every needed bound on the participating variables; variables must be fixed-width
(`u32`/`usize`), not `int`/`nat`; with `usize` each assertion is checked twice unless the word size
is pinned. Facts about arrays/sequences or `int`-indexed spec functions cannot appear inside the
bit-vector assertion (`tests/bitvector.rs:231-238`), so the usual shape is
"bit_vector lemma about scalars, then default-mode reasoning about the buffer", as in
`examples/bitmap.rs:111-134`.

### 4.4 Obligation (4): loop-strided access `i = tid; i < n; i += blockDim`

- Loop form: `step_by` has no spec (matrix row 36), so this is a `while` loop:
  `let mut i = tid; while i < n invariant .. decreases n - i { ..; i = i + block_dim; }`.
- Exec obligations: `i + block_dim` must not overflow (needs e.g. `n + block_dim <= usize::MAX` in
  the invariant, linear); `decreases n - i` needs `block_dim > 0`; index bound `i < a.len()`.
  All linear once the facts are in the invariant; function preconditions must be repeated there
  (`guide/while.md:53-63`).
- Residue invariant, `block_dim` literal: `i % 256 == tid` is linear; default mode maintains it
  (**likely**).
- Residue invariant, `block_dim` symbolic: `i % block_dim == tid` is nonlinear. Establish with
  `lemma_small_mod(tid as nat, block_dim as nat)`; maintain with
  `lemma_mod_add_multiples_vanish(i as int, block_dim as int)`
  (`(m + b) % m == b % m`, `source/vstd/arithmetic/div_mod.rs:1113-1120`). The alternative ghost
  counter invariant `i == tid + k * block_dim` is maintained with
  `lemma_mul_is_distributive_add_other_way(block_dim, k, 1)` or a `by(nonlinear_arith)` step.
  `by(nonlinear_arith)` on `%` with a symbolic modulus is the shape the tree marks as too slow
  (`tests/nonlinear.rs:281-289`), so the lemma route is the documented-safe one.
- Cross-thread disjointness (`t1 != t2`, `0 <= t1, t2 < block_dim` ==> `t1 + k1*block_dim != t2 + k2*block_dim`):
  same lemma as Sketch A with the roles of quotient and remainder swapped:
  `lemma_fundamental_div_mod_converse(x, block_dim, k1, t1)` gives `t1 == x % block_dim`, likewise
  `t2`, contradiction. Two lemma calls in default mode (**likely**); one-line
  `by(nonlinear_arith)` alternative (**unverified**).
- `bit_vector`/`integer_ring`/`compute`: same applicability as in 4.1.

### 4.5 Summary table

| Obligation | default | default + vstd lemmas | `nonlinear_arith` | `bit_vector` | `integer_ring` | `compute` |
|-----------|---------|------------------------|-------------------|--------------|----------------|-----------|
| (1) strided slots disjoint, symbolic stride | no | yes, 2 calls | expected yes, unstable-by-reputation | expressible for fixed-width vars, cost unknown | no | concrete sizes only |
| (1) literal stride | yes | n/a | n/a | yes | no | n/a |
| (2) `a*tid + b` injective, symbolic `a != 0` | no | yes, 1 call | expected yes | hard if wrapping | no | no |
| (3) `tid/32`, `tid%32` | yes | n/a | n/a | yes | no | n/a |
| (3) `lane ^ 1`, `lane & mask`, `1 << k` | no (ranges only) | via `vstd::bits` for shifts/masks | no | yes (intended mode) | no | yes on a fixed finite lane range |
| (4) strided loop, symbolic `blockDim` | no | yes, 1 call per iteration + 2 for disjointness | risky for `%` | expressible, cost unknown | no | concrete sizes only |
| (4) literal `blockDim` | yes | n/a | n/a | n/a | no | n/a |

---

## 5. Doc/code mismatches noticed

1. Triggers: `guide/forall.md:140` says a trigger cannot contain "any basic integer arithmetic
   operator (like `<=` or `+`)" and quotes the error "trigger must be a function call, a field
   access, or a bitwise operator" (`:151`). The code accepts arithmetic operators as triggers and the
   message is now "trigger must be a function call, a field access, or arithmetic operator"
   (`source/vir/src/triggers.rs:209-217`; `tests/triggers.rs:65-83`, `:150-157`). Inequalities and
   `==`/`!=` are still rejected.
2. `integer_ring` and `/`: guide says "Division is not supported" (`guide/nonlinear.md:118`);
   reference lists `/` (`guide/reference-prover-mode-integer-ring.md:25`).
3. `guide/features.md` is dated 2026-05-13 (`:7`); e.g. it lists "Hardware intrinsics: Not
   supported" although `core::intrinsics::{likely, unlikely}` have vstd specs.
4. `source/vstd/arithmetic/internals/mod_internals_nonlinear.rs:20-23` says "A trigger must be fully
   functional or fully mathematical", but vstd itself uses mixed triggers such as
   `#[trigger] (x & (low_bits_mask(n) as $uN))` (`source/vstd/bits.rs:436`). Treat the comment as
   historical (**unverified**).

---

## 6. Open questions (not answerable from my sources)

1. Actual solver behaviour for Sketch A / A' and the 4.3 bit-vector formulas: none were run.
2. Whether a ~64-bit symbolic multiplication under `by(bit_vector)` terminates within the default
   `rlimit` (default 10, "around 2 seconds", `guide/reference-attributes.md:250-258`).
3. Whether a named `const` with a literal value is always treated as linear by the default solver
   (2.6): one supporting example, one cautionary guide paragraph.
4. Whether plain `#[target_feature(enable = ..)]` maps to the rejected `TargetFeature` attribute
   kind (2.7).
5. Whether Verus's rustc 1.100 driver accepts a GPU target triple and GPU-specific ABIs/features
   (`extern "ptx-kernel"`, `core::arch::nvptx`); ABI strings are ignored by the frontend
   (`source/rust_verify/src/rust_to_vir_func.rs:1891`) but nothing in my area exercises a
   non-host target.
6. Whether rustc's unsafety checking is active during verification (2.4 observation).
7. How robust manual arithmetic triggers such as `#![trigger t1 * stride + j, t2 * stride + k]` are
   in practice compared with wrapping the index expression in a spec function.
8. `%` on floats and const-generic expression arguments (`[T; {N * 2}]`): inferred unsupported from
   source, no test.
