# Verus ghost-permission and resource toolkit (vstd) -- factual map

Reader area: `source/vstd/{raw_ptr,cell,cell/*,simple_pptr,tokens,resource/**,shared,modes,array,slice,layout}.rs`,
guide pages `pointers.md`, `memory-safety.md`, `interior_mutability.md`, `complex_ownership.md`,
examples `examples/{cells.rs,resource/*,even_cell.rs,doubly_linked_xor.rs}`.

Checkout: upstream Verus, HEAD `bfffda99` (commit date 2026-11-27), vstd version
`0.0.0-2026-11-22-0344` (`source/vstd/Cargo.toml:8`). All paths below are relative to
its root unless absolute. All line numbers are from this checkout.

Method: every file listed above was read in full except `resource/impls/{map,imap,set,iset}.rs`
(read: headers, struct definitions, all public signatures of `map.rs`; `imap/set/iset` are the
`IMap`/`Set`/`ISet` twins and were only outlined). Nothing was compiled or run, so **every code sketch in section 13 is composed from
signatures and in-tree idioms and is NOT machine-checked** unless it is marked "verbatim from an
in-tree test/example".

Confidence legend used in this file: `[V]` = read in the source at the cited line; `[L]` = follows
from cited source but not exercised by an in-tree test I found; `[U]` = unverified.

--------------------------------------------------------------------------------------------------

## 0. Things that differ from older Verus

* `[V]` The path `source/rust_verify/example` **does not exist** in this tree. Examples live in
  `examples/` (top level) and are run by `source/rust_verify_test/tests/examples.rs:17-26`
  (`examples_in_dir!("../../examples")`, `.../resource`, `.../cuckoo_hash_table`, `.../state_machines/tutorial`, ...).
* `[V]` First-class `&mut T` is always on ("new-mut-ref"); postconditions use `old(x)` / `final(x)`
  (`source/docs/migration-mut-ref.md:1-80`). All permission APIs below are written in that style.
* `[V]` `Set<A>` and `Map<K,V>` are **finite only**; infinite versions are `ISet<A>` / `IMap<K,V>`
  (`source/vstd/set.rs:12-29`, `map.rs:24-25`, `imap.rs:17-18`; commit `bdaaf579`).
  `Set::new(f)` returns `Option<Set<A>>` (`set.rs:133-135`). `Set::range(lo,hi)` exists for
  numeric types via `FiniteRange` (`set_lib.rs:818-820, 845-850`).
* `[V]` The PCM library moved: `vstd::pcm`/`pcm_lib`/`storage_protocol` are now
  `vstd::resource::{algebra, pcm, storage_protocol, trusted::{ra, protocol}}` plus
  `resource::{frac, frac_opt, ghost_var, map, imap, set, iset, seq, agree, auth, exclusive, option, product, sum}`
  (`source/vstd/resource/mod.rs:3-27`).
* `[V]` `vstd::cell::PCell` (the `MaybeUninit` one) is deprecated (`cell.rs:20, 62`); the current
  cells are `vstd::cell::pcell::PCell<T: ?Sized>` and `vstd::cell::pcell_maybe_uninit::PCell<V>`.
* `[V]` `Seq<A>` is now a `tracked struct` implemented as a cons-list (`seq.rs:12-15, 935-937`) with
  verified tracked operations (section 6.3).
* `[V]` vstd is `no_std`-capable: `#![cfg_attr(not(feature = "std"), no_std)]` (`vstd.rs:5`).
  `thread` needs `std` (`vstd.rs:96-97`), `simple_pptr` needs `alloc` (`vstd.rs:91-92`),
  `raw_ptr::allocate` needs `std` (`raw_ptr.rs:906`), `raw_ptr::deallocate` needs `alloc` (`raw_ptr.rs:946`).
  `raw_ptr`, `cell`, `resource`, `tokens`, `layout`, `map`, `seq`, `invariant`, `atomic` have no such gate.

--------------------------------------------------------------------------------------------------

## 1. Mode primitives: `Tracked<A>`, `Ghost<A>`, `modes.rs`

`source/builtin/src/lib.rs`:

```rust
// :505-507
pub struct Ghost<A> { phantom: PhantomData<A>, }
// :512-514
pub struct Tracked<A> { phantom: PhantomData<A>, }

// :647  (proof mode)   pub const fn new(#[verifier::proof] _a: A) -> Tracked<A>
// :672  (proof, returns(proof))  pub const fn get(#[verifier::proof] self) -> A
// :683  (proof, returns(proof))  pub fn borrow(#[verifier::proof] &self) -> &A
// :696  (proof, returns(proof))  pub fn borrow_mut(#[verifier::proof] &mut self) -> &mut A
// :552-570  Deref / DerefMut for Tracked<A> ("returns a reference to a tracked-mode location")

// :712      impl<A> Copy for Ghost<A> {}
// :713-721  impl<A: Copy> Clone/Copy for Tracked<A>
// :724      unsafe impl<A> Send for Ghost<A> {}      // "always Send, since they are spec mode"
// :727      unsafe impl<A> Sync for Ghost<A> {}
// (no Send/Sync impl for Tracked: it inherits auto traits from PhantomData<A>)
```

`source/vstd/modes.rs` (whole file, 42 lines):

```rust
#[verifier::tracked_swap_primitive]
pub axiom fn tracked_swap<V>(tracked a: &mut V, tracked b: &mut V)
    ensures
        *final(a) == *old(b),
        *final(b) == *old(a),
;

/// Make any tracked object permanently shared and get a reference to it.
pub proof fn tracked_static_ref<V>(tracked v: V) -> (tracked res: &'static V)
    ensures
        res == v,
{ tracked_static_mut_ref(v) }

/// Make any tracked object permanently mutably borrowed.
pub axiom fn tracked_static_mut_ref<V>(tracked v: V) -> (tracked res: &'static mut V)
    ensures
        *res == v,
;

#[verifier::external_body]
pub fn forget<T>(t: T) -> Tracked<T>
    returns t,
```

`source/vstd/std_specs/option.rs:29-60, 89-112` (tracked helpers on `Option`):
`tracked_unwrap(tracked self) -> (tracked t: T)` requires `is_Some`;
`tracked_borrow(tracked &self) -> (tracked t: &T)`;
`tracked_take(tracked &mut self) -> (tracked t: T)` ensures `final(self).is_None()`.
`pervasive.rs:191` `pub axiom fn proof_from_false<A>() -> (tracked a: A) requires false`.

Erasure: ghost code is erased for compilation (`source/CODE.md:279-298`: "`Ghost<T>` and `Tracked<T>`
wrapper contents" are ghost; "The result is a normal Rust executable with all verification overhead
removed"). `examples/state_machines/tutorial/pcell_example.rs:48-58` shows the erased form of a
`PCell` program: `let pcell = PCell::<u64>::empty(); pcell.put(5); let x = pcell.take();`.

--------------------------------------------------------------------------------------------------

## 2. Raw pointers: `source/vstd/raw_ptr.rs` (1053 lines, read in full)

### 2.1 Pointer model

```rust
// :62-63
#[verifier::external_body]
pub ghost struct Provenance {}
// :67      pub uninterp spec fn null() -> Self;            (impl Provenance)
// :78      pub type Metadata<T> = <T as core::ptr::Pointee>::Metadata;
// :91-95
pub ghost struct PtrData<T: core::marker::PointeeSized> {
    pub addr: usize,
    pub provenance: Provenance,
    pub metadata: Metadata<T>,
}
// :187-191   impl View for *mut T   { type V = PtrData<T>; uninterp spec fn view }
// :207-214   impl View for *const T { view = (*self as *mut T).view() }
```
Doc (`:7-15`): "A pointer consists of an address (`ptr.addr()` or `ptr as usize`), a provenance
`ptr@.provenance`, and metadata `ptr@.metadata` ... in spec code, pointer equality requires *all 3*
to be equal, whereas runtime equality (eq) only compares addresses and metadata. `*mut T` vs.
`*const T` do not have any semantic difference and Verus treats them as the same."
Provenance is deliberately abstract (`:43-63`): "Our model here ... simply declares `Provenance` as
an abstract type."

Exec `==` on pointers (`:198-204, 221-227`): `res <==> (x@.addr == y@.addr) && (x@.metadata == y@.metadata)`.

Extensionality axioms (`:355-386`, broadcast group `group_raw_ptr_axioms` `:689-693`, part of
`group_vstd_default` `vstd.rs:138`): `axiom_ptr_mut_from_data`, `ptrs_mut_eq`, `ptrs_mut_eq_sized`.

### 2.2 `PointsTo<T>` (typed, possibly-uninitialized memory permission)

```rust
// :143-148
#[verifier::external_body]
#[verifier::accept_recursive_types(T)]
pub tracked struct PointsTo<T> {
    phantom: core::marker::PhantomData<T>,
    no_copy: NoCopy,
}
// :162-167
pub ghost enum MemContents<T> { Uninit, Init(T), }
// :181-184
pub ghost struct PointsToData<T> { pub ptr: *mut T, pub opt_value: MemContents<T>, }
```
Note `T` is implicitly `Sized`: `raw_ptr::PointsTo<[T]>` cannot be formed; `PointsTo<[T; N]>` can.
A byte-level variant is only a comment: `//pub tracked struct PointsToBytes<T> {...}` (`:150-155`).

Spec accessors (`:238-269`): `ptr()`, `opt_value()`, `is_init()`, `is_uninit()`, `value()`.

Proof-mode axioms on `PointsTo<T>` (verbatim):

```rust
// :272-275
pub axiom fn is_nonnull(tracked &self)
    ensures self@.ptr@.addr != 0,
;
// :278-281
pub axiom fn is_aligned(tracked &self)
    ensures self@.ptr@.addr as nat % align_of::<T>() == 0,
;
// :288-292   "it is operationally a no-op in executable code, even on the Rust Abstract Machine"
pub axiom fn leak_contents(tracked &mut self)
    ensures
        final(self).ptr() == old(self).ptr(),
        final(self).is_uninit(),
;
// :305-313
pub axiom fn is_disjoint<S>(tracked &mut self, tracked other: &PointsTo<S>)
    requires
        size_of::<T>() != 0,
        size_of::<S>() != 0,
    ensures
        *old(self) == *final(self),
        final(self).ptr() as int + size_of::<T>() <= other.ptr() as int || other.ptr() as int
            + size_of::<S>() <= final(self).ptr() as int,
;
// :849-855
pub axiom fn into_raw(tracked self) -> (tracked points_to_raw: PointsToRaw)
    requires
        self.is_uninit(),
    ensures
        points_to_raw.is_range(self.ptr().addr() as int, size_of::<V>() as int),
        points_to_raw.provenance() == self.ptr()@.provenance,
;
```
Doc `:97-133`: a `PointsTo` always implies non-null and aligned ("these use-cases [null ZST,
`read_unaligned`] aren't supported because `PointsTo` enforces both non-nullness and alignment").

### 2.3 Exec access through a `PointsTo` (all `#[verifier::external_body]`, i.e. trusted wrappers)

```rust
// :577-591
pub fn ptr_mut_write<T>(ptr: *mut T, Tracked(perm): Tracked<&mut PointsTo<T>>, v: T)
    requires
        old(perm).ptr() == ptr,
    ensures
        final(perm).ptr() == ptr,
        final(perm).opt_value() == MemContents::Init(v),
    opens_invariants none
    no_unwind
{ unsafe { core::ptr::write(ptr, v); } }

// :600-614   "This leaves the data as 'unitialized', i.e., performs a move."
// TODO in source (:598-599): "should be able to read a Copy type without destroying it"
pub fn ptr_mut_read<T>(ptr: *const T, Tracked(perm): Tracked<&mut PointsTo<T>>) -> (v: T)
    requires
        old(perm).ptr() == ptr,
        old(perm).is_init(),
    ensures
        final(perm).ptr() == ptr,
        final(perm).is_uninit(),
        v == old(perm).value(),
    opens_invariants none
    no_unwind
{ unsafe { core::ptr::read(ptr) } }

// :618-630   "Equivalent to `&*ptr`"
pub fn ptr_ref<T>(ptr: *const T, Tracked(perm): Tracked<&PointsTo<T>>) -> (v: &T)
    requires
        perm.ptr() == ptr,
        perm.is_init(),
    ensures
        v == perm.value(),
    opens_invariants none
    no_unwind
{ unsafe { &*ptr } }

// :634-649   "Equivalent to `&mut *X`"
pub fn ptr_mut_ref<T>(ptr: *mut T, Tracked(perm): Tracked<&mut PointsTo<T>>) -> (v: &mut T)
    requires
        old(perm).ptr() == ptr,
        old(perm).is_init(),
    ensures
        final(perm).ptr() == ptr,
        final(perm).is_init(),
        old(perm).value() == *v,
        final(perm).value() == *final(v),
    opens_invariants none
    no_unwind
{ unsafe { &mut *ptr } }
```
The precondition `perm.ptr() == ptr` is full spec equality: address AND provenance AND metadata.
None of these is `#[verifier::atomic]` (the only atomic raw-pointer accessors are in `atomic.rs`, 2.8).

### 2.4 Pointer construction / arithmetic that is specified

* `[V]` `p.addr()` and `p.with_addr(a)` for `*mut T` / `*const T` (`:651-687`, macro `pointer_specs!`):
  ```rust
  pub open spec fn spec_addr<T: PointeeSized>(p: *$mu T) -> usize { p@.addr }
  pub assume_specification<T: PointeeSized>[<*$mu T>::addr](p: *$mu T) -> (addr: usize)
      ensures addr == spec_addr(p)  opens_invariants none  no_unwind;
  pub open spec fn spec_with_addr<T: PointeeSized>(p: *$mu T, addr: usize) -> *$mu T {
      $ptr_from_data(PtrData::<T> { addr: addr, .. p@ })
  }
  pub assume_specification<T: PointeeSized>[<*$mu T>::with_addr](p: *$mu T, addr: usize) -> (q: *$mu T)
      ensures q == spec_with_addr(p, addr)  opens_invariants none  no_unwind;
  ```
* `[V]` `core::ptr::null` / `null_mut` (`:393-429`).
* `[V]` Casts via `as` (translated to these vstd functions, `source/rust_verify/src/rust_to_vir_expr.rs:4879-4940`):
  ptr -> thin ptr (`cast_ptr_to_thin_ptr` `:446`, addr and provenance preserved), `*mut [T;N]` -> `*mut [T]`
  (`cast_array_ptr_to_slice_ptr` `:468`, metadata `N`), slice -> slice (`:492`), slice <-> str (`:516, 540`),
  ptr -> integer (`cast_ptr_to_usize` `:560`, result `ptr@.addr`).
* `[V]` Exposed provenance (`:696-756`):
  ```rust
  pub tracked struct IsExposed {}            // Copy; view = provenance
  pub axiom fn null() -> (tracked exp: IsExposed) ensures exp.provenance() == Provenance::null(),
  pub fn expose_provenance<T: Sized>(m: *mut T) -> (provenance: Tracked<IsExposed>)
      ensures provenance@@ == m@.provenance,
  pub fn with_exposed_provenance<T: Sized>(addr: usize, Tracked(provenance): Tracked<IsExposed>) -> (p: *mut T)
      ensures p == ptr_mut_from_data::<T>(PtrData::<T> { addr: addr, provenance: provenance@, metadata: () }),
  ```
* `[V]` `NonNull::{as_ptr,new_unchecked,new}` (`source/vstd/std_specs/ptr.rs:20-38`).

**Not specified anywhere in the tree** `[V]` (grep over `source/vstd`, `source/rust_verify_test/tests`,
`examples` for `<*mut T>::add|sub|offset|wrapping_add|byte_add|cast|read|write|is_null|offset_from`
returned nothing; the only `assume_specification`s on raw pointers are `PartialEq::eq`, `addr`,
`with_addr`, and the `NonNull` ones): `ptr.add`, `ptr.offset`, `ptr.sub`, `ptr.read`, `ptr.write`,
`<[T]>::as_ptr`, `<[T]>::as_mut_ptr`, `Vec::as_mut_ptr`, `slice::from_raw_parts(_mut)`.

**Rejected by the front end in verified code** `[V]`:
* `*p` on a raw pointer: "Verus does not currently support dereferencing a raw pointer"
  (`rust_to_vir_expr.rs:5017-5023`; test `rust_verify_test/tests/raw_ptrs.rs:384-390`).
* `&raw const x` / `&raw mut x`: "raw borrows" (`rust_to_vir_expr.rs:2949-2951`; test `raw_ptrs.rs:372-382`).
* integer -> pointer `as` cast: "Verus does not currently support this cast" (test `raw_ptrs.rs:353-359`).
* implicit reference -> raw pointer coercion (`Adjust::Borrow(AutoBorrow::RawPtr)`), "dereferencing a
  pointer (here the dereference is implicit)" (`rust_to_vir_expr.rs:2147-2153`); other implicit pointer
  coercions: "casting a pointer (here the cast is implicit)" (`:2351-2353`). `is_ptr_cast`
  (`:4879-4940`) only handles raw-ptr -> raw-ptr and raw-ptr -> integer, so `&mut x as *mut T` is not a
  supported cast `[L]`.

So in verified exec code a raw pointer can only originate from `allocate`, `with_exposed_provenance`,
`null`, `with_addr`, casts of other raw pointers, `NonNull::as_ptr`, or an unverified/external function.

### 2.5 `PointsToRaw` (untyped, uninitialized, splittable by address set)

```rust
// :758-769
/// Variable-sized uninitialized memory.
/// Permission is for an arbitrary set of addresses, not necessarily contiguous,
/// and with a given provenance.
#[verifier::external_body]
pub tracked struct PointsToRaw {
    // TODO implement this as Map<usize, PointsTo<u8>> or something
    no_copy: NoCopy,
}

impl PointsToRaw {
    pub uninterp spec fn provenance(self) -> Provenance;        // :774
    pub uninterp spec fn dom(self) -> Set<int>;                 // :778
    pub open spec fn is_range(self, start: int, len: int) -> bool {          // :781-783
        super::set::Set::range(start, start + len) =~= self.dom()
    }
    pub open spec fn contains_range(self, start: int, len: int) -> bool {    // :786-788
        super::set::Set::range(start, start + len) <= self.dom()
    }
    pub axiom fn empty(provenance: Provenance) -> (tracked points_to_raw: Self)   // :791-795
        ensures
            points_to_raw.dom() == Set::<int>::empty(),
            points_to_raw.provenance() == provenance,
    ;
    pub axiom fn split(tracked self, range: Set<int>) -> (tracked res: (Self, Self))   // :800-808
        requires
            range.subset_of(self.dom()),
        ensures
            res.0.provenance() == self.provenance(),
            res.1.provenance() == self.provenance(),
            res.0.dom() == range,
            res.1.dom() == self.dom().difference(range),
    ;
    pub axiom fn join(tracked self, tracked other: Self) -> (tracked joined: Self)   // :813-819
        requires
            self.provenance() == other.provenance(),
        ensures
            joined.provenance() == self.provenance(),
            joined.dom() == self.dom() + other.dom(),
    ;
    pub axiom fn into_typed<V>(tracked self, start: usize) -> (tracked points_to: PointsTo<V>)   // :832-842
        requires
            start != 0 || size_of::<V>() != 0,
            start as int % align_of::<V>() as int == 0,
            self.is_range(start as int, size_of::<V>() as int),
        ensures
            points_to.ptr() == ptr_mut_from_data::<V>(
                PtrData { addr: start, provenance: self.provenance(), metadata: () },
            ),
            points_to.is_uninit(),
    ;
}
```
Source comment `:762-764`: "reading from uninitialized memory is UB, so we shouldn't give any reading
capabilities to PointsToRaw. Turning a PointsToRaw into a PointsTo should always leave it as 'uninitialized'."
Consequence `[V]`: the only typed<->untyped bridge is `into_typed` (result `Uninit`) and `into_raw`
(requires `Uninit`); a round trip through `PointsToRaw` **forgets initialized contents**.

### 2.6 Allocation (`:858-969`)

```rust
#[cfg(feature = "std")]
#[verifier::external_body]
pub fn allocate(size: usize, align: usize) -> (pt: (*mut u8, Tracked<PointsToRaw>, Tracked<Dealloc>))
    requires
        valid_layout(size, align),
        size != 0,
    ensures
        pt.1@.is_range(pt.0.addr() as int, size as int),
        pt.0.addr() + size <= usize::MAX + 1,
        pt.2@@ == (DeallocData { addr: pt.0.addr(), size: size as nat, align: align as nat,
                                 provenance: pt.1@.provenance() }),
        pt.0.addr() as int % align as int == 0,
        pt.0@.provenance == pt.1@.provenance(),
    opens_invariants none

#[cfg(feature = "alloc")]
#[verifier::external_body]
pub fn deallocate(p: *mut u8, size: usize, align: usize,
                  Tracked(pt): Tracked<PointsToRaw>, Tracked(dealloc): Tracked<Dealloc>)
    requires
        dealloc.addr() == p.addr(), dealloc.size() == size, dealloc.align() == align,
        dealloc.provenance() == pt.provenance(),
        pt.is_range(dealloc.addr() as int, dealloc.size() as int),
        p@.provenance == dealloc.provenance(),
    opens_invariants none
```

### 2.7 `SharedReference<'a, T>` and `ptr_ref2` (`:971-1051`)
"stop-gap" replacement for `&'a T` that also tracks the pointer. `new`/`as_ref`/`as_ptr` are private
(`fn`, no `pub`, `:1000-1021`); public pieces:
```rust
pub axiom fn points_to(tracked self) -> (tracked pt: &'a PointsTo<T>)      // :1023-1028
    ensures pt.ptr() == self.ptr(), pt.is_init(), pt.value() == self.value(),
pub fn ptr_ref2<'a, T>(ptr: *const T, Tracked(perm): Tracked<&'a PointsTo<T>>) -> (v: SharedReference<'a, T>)   // :1038-1051
    requires perm.ptr() == ptr, perm.is_init(),
    ensures v.value() == perm.value(), v.ptr().addr() == ptr.addr(), v.ptr()@.metadata == ptr@.metadata,
```
(provenance of the new reference is NOT the same -- "the pointer gets a new tag", `:1033-1035`).

### 2.8 Atomic access through a raw pointer (`source/vstd/atomic.rs:511-608`, outside my list but permission-relevant)
`PAtomicU{8,16,32,64,size}::from_ptr_store / from_ptr_load / from_ptr_swap(ptr: *mut $v, Tracked<&(mut) raw_ptr::PointsTo<$v>>)`
are `#[verifier::atomic] #[verifier::external_body]` and use `Ordering::SeqCst`. Doc (`:536-542`):
"PointsTo<$value_ty> might be stored in AtomicInvariant ... the implementation is atomic and so we can
mark it as verifier::atomic, and so it can be used in open_atomic_invariant!."

### 2.9 Tests that pin behaviour (`source/rust_verify_test/tests/raw_ptrs.rs`)
* `allocate_in_bounds` (`:392-416`, expected `Ok(())`) -- the in-tree idiom for two typed elements in one
  allocation (reproduced verbatim in 13.v).
* `points_to_move_error` (`:298-311`): using a `PointsTo` twice is the **rustc** error "use of moved value: `pt`".
* `ptr_ref_lifetime_error` (`:313-331`): "cannot move out of `pt` because it is borrowed" (rustc).
* `test_strict_provenance` (`:158-168`): after `let b = a.with_addr(7);` Verus proves `b@.addr == 7`,
  `b@.provenance == a@.provenance`, `b@.metadata == a@.metadata`; `assert(a == b)` is expected to FAIL.
* `test_addr_doesnt_imply_eq` (`:18-21`): equal addresses do not prove pointer equality (provenance);
  `test_view_does_imply_eq` (`:23-26`): equal views do.
* `pointer_exec_eq_is_not_spec_eq` (`:281-296`): exec `x == y` on pointers does not give spec `x == y`.

--------------------------------------------------------------------------------------------------

## 3. Layout: `source/vstd/layout.rs` (393 lines, read in full)

```rust
pub open spec fn valid_layout(size: usize, align: usize) -> bool {            // :13-15
    is_pow2(align as int) && size <= isize::MAX as int - (isize::MAX as int % align as int)
}
pub uninterp spec fn size_of<V>() -> nat;                                      // :20
pub uninterp spec fn align_of<V>() -> nat;                                     // :22
pub uninterp spec fn spec_size_of_val<V: ?Sized>(val: &V) -> nat;              // :26
pub uninterp spec fn spec_align_of_val<V: ?Sized>(val: &V) -> nat;             // :29
pub assume_specification<V>[ core::mem::size_of::<V> ]() -> (u: usize) ensures u as nat == size_of::<V>(),   // :77-82
pub assume_specification<V>[ core::mem::align_of::<V> ]() -> (u: usize) ensures u as nat == align_of::<V>(), // :85-90
pub const exec fn layout_for_type_is_valid<V>()                                 // :116-128 (exec no-op lemma)
    ensures
        valid_layout(size_of::<V>() as usize, align_of::<V>() as usize),
        size_of::<V>() as usize as nat == size_of::<V>(),
        align_of::<V>() as usize as nat == align_of::<V>(),
        align_of::<V>() != 0,
        size_of::<V>() % align_of::<V>() == 0,
pub broadcast axiom fn layout_of_primitives()      // :157-180  size_of u8/i8==1, u16==2, u32==4, u64==8, u128==16, bool==1, char==4,
                                                   //           size_of::<usize>() * 8 == usize::BITS
pub broadcast axiom fn layout_of_slices<T>(x: &[T])    // :226-232
    ensures
        spec_align_of_val::<[T]>(x) == align_of::<T>(),
        spec_size_of_val::<[T]>(x) == x@.len() * size_of::<T>(),
pub broadcast axiom fn align_properties<T>()       // :246-251  size % align == 0, is_pow2(align)
pub broadcast axiom fn layout_of_maybe_uninit<T: Sized>()   // :373-379
pub broadcast group group_layout_axioms { ... }    // :381-391 (in group_vstd_default, vstd.rs:139)
```
* `[V]` Alignment of primitives is NOT axiomatized: "alignment may be platform specific; if you need to
  use alignment, use Verus's global directive" (`:155-156`); tests use
  `global layout u32 is size == 4, align == 4;` (`raw_ptrs.rs:398`).
* `[V]` There is **no axiom for array layout**: grep for `size_of::<[` in `source/vstd` and
  `source/rust_verify_test/tests` returns nothing. Only slices-as-values have `layout_of_slices`.
* `[U]` Whether `global layout [u32; 8] is size == 32, align == 4;` is accepted: `vir/src/layout.rs:7-29`
  lists `TypX::Primitive(_, _)` among supported types for the global directive, but no in-tree test uses
  an array type there.

--------------------------------------------------------------------------------------------------

## 4. `PPtr`: `source/vstd/simple_pptr.rs` (600 lines, read in full)

`pub struct PPtr<V>(pub usize, pub PhantomData<V>);` (`:153`) -- a `usize` address; `Copy`.
```rust
pub tracked struct PointsTo<V> {           // :162-166
    points_to: raw_ptr::PointsTo<V>,
    exposed: raw_ptr::IsExposed,
    dealloc: Option<raw_ptr::Dealloc>,
}
```
Stated simplifications (`:145-150`): "Pointers are only represented by addresses and don't have a
general notion of provenance"; "Pointers are untyped (only `PointsTo` is typed)"; "The `PointsTo` also
encapsulates the permission to free a pointer"; "**`PointsTo` tokens are non-fungible. They can't be
broken up or made variable-sized.**" PPtr is *verified* on top of `raw_ptr` (`:14-17`).

API (all verified except what they call): `PPtr::empty() -> (PPtr<V>, Tracked<PointsTo<V>>)` (`:347`),
`new(v)` (`:397`), `free(self, Tracked<PointsTo<V>>)` requires uninit (`:413`), `into_inner` (`:442`),
`put(self, Tracked<&mut PointsTo<V>>, v)` (`:462`), `take` (`:487`), `replace` (`:508`),
`borrow<'a>(self, Tracked<&'a PointsTo<V>>) -> &'a V` (`:530`), `borrow_mut` (`:548`),
`write` where `V: Copy` (`:568`), `read` where `V: Copy` (`:585`), `from_addr(u: usize)` (`:203`), `addr()` (`:184`).
`PointsTo::{is_nonnull (:275), leak_contents (:285), is_disjoint (:303), is_distinct (:318)}`.
Access rule from the doc (`:44-51`): read with `&PointsTo<V>`, write with `&mut PointsTo<V>`, free with ownership.

--------------------------------------------------------------------------------------------------

## 5. Cells

### 5.1 `vstd::cell::pcell::PCell<T: ?Sized>` -- `source/vstd/cell/pcell.rs` (245 lines, read in full)

```rust
// :81-87
#[verifier::external_body]
#[verifier::accept_recursive_types(T)]
pub struct PCell<T: ?Sized> {
    // Unlike UnsafeCell, a PCell's drop should NOT drop the contents ...
    ucell: ManuallyDrop<UnsafeCell<T>>,
}
// :89-94   "PCell is _always_ safe to Send or Sync. Rather, it is the PointsTo object where Send and Sync matter."
#[verifier::external]
unsafe impl<T: ?Sized> Sync for PCell<T> { }
#[verifier::external]
unsafe impl<T: ?Sized> Send for PCell<T> { }

// :99-105
#[verifier::external_body]
#[verifier::reject_recursive_types_in_ground_variants(T)]
pub tracked struct PointsTo<T: ?Sized> {
    // Through PhantomData we inherit the Send/Sync marker traits
    phantom: PhantomData<T>,
    no_copy: NoCopy,
}

impl<T: ?Sized> PointsTo<T> {
    pub uninterp spec fn id(&self) -> CellId;                    // :109
    pub uninterp spec fn value(&self) -> &T;                     // :115 (returns a reference to support ?Sized)

    /// Guarantees that two permissions can not be associated with the same `CellId`.
    pub axiom fn is_exclusive(tracked &mut self, tracked other: & PointsTo<T>)   // :118-122
    ensures
        *final(self) == *old(self),
        final(self).id() != other.id(),
    ;
    pub axiom fn borrow(tracked &self) -> (tracked t: &T)        // :124-125
        ensures t == self.value();
    pub axiom fn borrow_mut(tracked &mut self) -> (tracked t: &mut T)   // :127-131
        ensures
            &*t == old(self).value(),
            final(self).value() == &*final(t),
            final(self).id() == old(self).id();
}

impl<T: ?Sized> PCell<T> {
    pub uninterp spec fn id(&self) -> CellId;                    // :136

    #[verifier::external_body]
    pub const fn new(v: T) -> (pt: (PCell<T>, Tracked<PointsTo<T>>))     // :141-150
        where T: Sized
        ensures pt.1@.id() == pt.0.id() && pt.1@.value() == v
        opens_invariants none  no_unwind

    #[verifier::external_body]
    pub fn borrow<'a>(&'a self, Tracked(perm): Tracked<&'a PointsTo<T>>) -> (v: &'a T)    // :154-164
        requires self.id() == perm.id(),
        ensures v == perm.value(),
        opens_invariants none  no_unwind

    #[verifier::external_body]
    pub fn borrow_mut<'a>(&'a self, Tracked(perm): Tracked<&'a mut PointsTo<T>>) -> (v: &'a mut T)   // :168-180
        requires self.id() == perm.id(),
        ensures
            &*v == old(perm).value(),
            &*final(v) == final(perm).value(),
            final(perm).id() == self.id(),
        opens_invariants none  no_unwind

    #[verifier::external_body]
    pub fn into_inner(self, Tracked(perm): Tracked<PointsTo<T>>) -> (v: T)   // :184-196
        where T: Sized
        requires self.id() == perm.id(),
        ensures v == *perm.value(),

    ////// Trusted core ends here   (:198)

    pub fn replace(&self, Tracked(perm): Tracked<&mut PointsTo<T>>, in_v: T) -> (out_v: T)   // :201-215  where T: Sized
        requires self.id() == old(perm).id(),
        ensures final(perm).id() == old(perm).id(), *final(perm).value() == in_v, out_v == *old(perm).value(),
    pub fn write(&self, Tracked(perm): Tracked<&mut PointsTo<T>>, in_v: T)    // :218-229  where T: Sized
        requires self.id() == old(perm).id()
        ensures final(perm).id() == old(perm).id(), *final(perm).value() == in_v,
    pub fn read(&self, Tracked(perm): Tracked<&PointsTo<T>>) -> (out_v: T)    // :232-242  where T: Copy + Sized
        requires self.id() == perm.id()
        returns *perm.value()
}
```
Doc facts (`:26-52`): a `PCell` has no fixed address ("`pcell.id()` ... is a unique identifier that is
fixed for a given cell, even when it is moved"); "`CellId` does not support any meangingful 'pointer
arithmetic,' has no concept of a 'null ID', and has no runtime representation"; `PCell<T>` does not drop
its contents.
`CellId` is `#[verifier::external_body] pub struct CellId { id: int }` (`cell.rs:122-125`).

There is **no** operation that turns a `PointsTo<[T; N]>` / `PointsTo<[T]>` into per-element cell
permissions: the complete `PointsTo` API is `id`, `value`, `is_exclusive`, `borrow`, `borrow_mut` `[V]`.

### 5.2 `vstd::cell::pcell_maybe_uninit::PCell<V>` -- `cell/pcell_maybe_uninit.rs` (249 lines)
`pub struct PCell<V>(pc::PCell<MaybeUninit<V>>);` `pub tracked struct PointsTo<V>(pc::PointsTo<MaybeUninit<V>>);`
(`:50, 55`). Verified wrapper (only `assume_init*` calls are in `unsafe`). API: `empty()` (`:107`),
`new(v)` (`:117`), `put` requires `Uninit` (`:127`), `take` (`:141`), `replace` (`:158`),
`borrow<'a>(&'a self, Tracked<&'a PointsTo<V>>) -> &'a V` requires `is_init` (`:175`), `borrow_mut` (`:190`),
`into_inner` (`:208`), `write` (no init requirement, `:222`), `read` where `V: Copy` (`:235`);
`PointsTo::{id, mem_contents, is_init, is_uninit, value, is_exclusive}` (`:59-96`).

### 5.3 `InvCell<T, Pred>` -- `cell/invcell.rs` (168 lines)
`pcell: PCell<T>` + `perm_inv: Tracked<LocalInvariant<(Pred, CellId), PointsTo<T>, InvCellPred>>` (`:72-75`).
`new`, `set`, `replace`, `get` (`T: Copy`), `into_inner` (`:105-165`); reads/writes go through
`open_local_invariant!` (`:133-135, 148-150`). Uses `LocalInvariant`, which is never `Sync` (section 10).

### 5.4 Deprecated `vstd::cell::{PCell, PointsTo, InvCell}` -- `cell.rs:20-391`
Same shape as 5.2 but trusted; marked `deprecated` (`:62, 160, 293, 324`). Still used by
`examples/state_machines/tutorial/fifo.rs` (hence its `expect-warnings` tag, `fifo.rs:1`).

### 5.5 Guide
`source/docs/guide/src/interior_mutability.md:13-24`: "the value taken by a `Cell<T>` in Verus's SMT
encoding must not depend on the cell's contents ... the SMT 'value' of a `Cell<T>` is nothing more than
a unique identifier for the Cell." Section "Tracked ghost state with `PCell`" is `(TODO finish writing
this chapter)` (`:92-94`). `pointers.md` is a one-line include of `reference-pointers-cells.md`, which
only links to the vstd docs for `PCell`, `PPtr`, `raw_ptr` (`reference-pointers-cells.md:1-7`).
`complex_ownership.md` is a 7-line chapter heading. `memory-safety.md:30-32, 75-77`: "Verus does not
have an 'unsafe/safe' distinction ... If the program verifies, then it is memory safe ... If the program
fails to verify, then all bets are off."

--------------------------------------------------------------------------------------------------

## 6. Tracked containers (the "map of per-cell permissions" machinery)

### 6.1 `Map<K, V>` -- `source/vstd/map.rs` (finite map; `pub tracked struct Map<K, V>` `:42-52`, external_body)
All of these are `axiom fn` (trusted, proof mode). Verbatim:

```rust
pub axiom fn tracked_empty() -> (tracked out_v: Self)                              // :126-129
    ensures out_v == Map::<K, V>::empty(),
;
pub axiom fn tracked_insert(tracked &mut self, key: K, tracked value: V)           // :135-138
    ensures *final(self) == Map::insert(*old(self), key, value),
;
pub axiom fn tracked_remove(tracked &mut self, key: K) -> (tracked v: V)           // :143-149
    requires old(self).dom().contains(key),
    ensures
        *final(self) == Map::remove(*old(self), key),
        v == old(self)[key],
;
pub axiom fn tracked_borrow(tracked &self, key: K) -> (tracked v: &V)              // :152-157
    requires self.dom().contains(key),
    ensures *v == self.index(key),
;
pub axiom fn tracked_borrow_mut(tracked &mut self, key: K) -> (tracked v: &mut V)  // :160-166
    requires self.dom().contains(key),
    ensures
        *v == old(self).index(key),
        *final(self) == old(self).insert(key, *final(v))
;
/// Split a mutable borrow of a map into two.
pub axiom fn tracked_borrow_mut_split(tracked &mut self, keys: Set<K>)             // :169-177
    -> (tracked (m1, m2): (&mut Self, &mut Self))
    requires keys <= self.dom(),
    ensures
        *m1 == old(self).restrict(keys),
        *m2 == old(self).remove_keys(keys),
        *final(self) == final(m1).union_prefer_right(*final(m2)),
;
pub axiom fn tracked_map_keys<J>(tracked old_map: Map<K, V>, key_map: Map<J, K>) -> (tracked new_map: Map<J, V>)   // :183-198
    requires
        forall|j| #![auto] key_map.contains_key(j) ==> old_map.contains_key(key_map[j]),
        forall|j1, j2| #![auto] j1 != j2 && key_map.contains_key(j1) && key_map.contains_key(j2)
            ==> key_map[j1] != key_map[j2],
    ensures
        new_map.dom() == key_map.dom(),
        forall|j| key_map.contains_key(j) ==> new_map.contains_key(j) && #[trigger] new_map[j] == old_map[key_map[j]],
;
pub axiom fn tracked_remove_keys(tracked &mut self, keys: Set<K>) -> (tracked out_map: Map<K, V>)   // :203-212
    requires keys.subset_of(old(self).dom()),
    ensures
        *final(self) == old(self).remove_keys(keys),
        out_map == old(self).restrict(keys),
;
pub axiom fn tracked_union_prefer_right(tracked &mut self, tracked right: Self)    // :217-220
    ensures *final(self) == old(self).union_prefer_right(right),
;
pub proof fn tracked_map_keys_in_place(tracked &mut self, key_map: Map<K, K>)      // :476-495 (verified)
```
The `key` argument is a plain spec-mode value (`key: K`, not `tracked`), so it can be any spec
expression, e.g. `tid as int`. Supporting spec fns: `restrict`, `remove_keys`, `union_prefer_right`,
`submap_of`, `agrees` (`map_lib.rs:109-183`).

### 6.2 `IMap<K, V>` -- `source/vstd/imap.rs:113-207`
Same nine operations with `ISet<K>` for key sets (`tracked_empty` `:113`, `tracked_insert` `:122`,
`tracked_remove` `:130`, `tracked_borrow` `:139`, `tracked_borrow_mut` `:147`,
`tracked_borrow_mut_split` `:156`, `tracked_map_keys` `:170`, `tracked_remove_keys` `:190`,
`tracked_union_prefer_right` `:204`), all `axiom fn`.

### 6.3 `Seq<A>` -- `source/vstd/seq.rs:1146-1271` (verified `proof fn`s, not axioms)

```rust
pub proof fn tracked_empty() -> (tracked ret: Self)  ensures ret == Seq::empty(),                  // :1146
pub proof fn tracked_insert(tracked &mut self, i: int, tracked v: A)                               // :1167
    requires 0 <= i <= old(self).len(),
    ensures final(self).len() == old(self).len() + 1, *final(self) == old(self).insert(i, v),
pub proof fn tracked_remove(tracked &mut self, i: int) -> (tracked ret: A)                          // :1178
    requires 0 <= i < old(self).len(),
    ensures ret == old(self)[i], final(self).len() == old(self).len() - 1, *final(self) == old(self).remove(i),
pub proof fn tracked_borrow(tracked &self, i: int) -> (tracked ret: &A)                             // :1190
    requires 0 <= i < self.len(),  ensures *ret == self[i],
pub proof fn tracked_borrow_mut(tracked &mut self, i: int) -> (tracked ret: &mut A)                 // :1200
    requires 0 <= i < old(self).len(),
    ensures *ret == old(self)[i], *final(self) == old(self).update(i, *final(ret)),
pub proof fn tracked_push(tracked &mut self, tracked v: A)                                          // :1211
pub proof fn tracked_push_front(tracked &mut self, tracked v: A)                                    // :1220
pub proof fn tracked_pop(tracked &mut self) -> (tracked ret: A)                                     // :1229
pub proof fn tracked_pop_front(tracked &mut self) -> (tracked ret: A)                               // :1241
/// Split a tracked sequence around an index
pub proof fn tracked_split_at(tracked &mut self, i: int) -> (tracked ret: Self)                     // :1253-1263
    requires 0 <= i <= old(self).len(),
    ensures
        *final(self) == old(self)[0..i],
        ret == old(self)[i..old(self).len()],
        final(self).len() == i,
        ret.len() == old(self).len() - i,
proof fn tracked_add(tracked &mut self, tracked b: Self)                                            // :1265-1271  ** PRIVATE (no `pub`) **
    ensures *final(self) == old(self).add(b), final(self).len() == old(self).len() + b.len(),
```
`[V]` So a tracked `Seq` can be split publicly (`tracked_split_at`) but the inverse concatenation
`tracked_add` is not public; a client must re-join element by element (`tracked_pop_front` + `tracked_push`).
Cost model: the cons-list is ghost; these are proof functions (erased).

### 6.4 Tracked borrows through slices / Vec (commit `1b204453`, 2026-09-08)

```rust
// source/vstd/slice.rs:239-252
pub axiom fn tracked_borrow<T>(tracked s: &[T], i: int) -> (tracked t: &T)
    requires 0 <= i < s.len(),
    ensures t == s[i],
;
pub axiom fn tracked_borrow_mut<T>(tracked s: &mut [T], i: int) -> (tracked t: &mut T)
    requires 0 <= i < s.len(),
    ensures
        *t == old(s)[i],
        final(s)@ == old(s)@.update(i, *final(t)),
;
// source/vstd/slice.rs:224-227
pub axiom fn mut_ref_slice_len_eq<T>(tracked slice: &&mut [T])
    ensures old(*slice).len() == final(*slice).len(),
;
// source/vstd/std_specs/vec.rs:511-518
pub axiom fn tracked_borrow_slice<T, A: Allocator>(tracked vec: &Vec<T, A>) -> (tracked t: &[T])
    ensures t@ == vec@;
pub axiom fn tracked_borrow_mut_slice<T, A: Allocator>(tracked vec: &mut Vec<T, A>) -> (tracked t: &mut [T])
    ensures (*t)@ == old(vec)@, (*t).len() == final(t).len(), final(vec)@ == final(t)@;
```
These give *tracked references to element values* (useful when the element type itself carries ghost
state). They do not manufacture a memory permission for an element of a `PCell<[T]>`.
`[V]` No in-tree use of `slice::tracked_borrow(_mut)` was found (grep over vstd/tests/examples); only
`mut_ref_slice_len_eq` is used (`examples/iterators/slice_iter_mut.rs:245, 344`).

--------------------------------------------------------------------------------------------------

## 7. Shared / read-only wrappers

### 7.1 `Shared<T>` -- `source/vstd/shared.rs` (78 lines, read in full)
Built with VerusSync (`Dupe<T>`: `#[sharding(storage_option)] storage: Option<T>`, `#[sharding(constant)] val: T`,
`property!{ borrow() { guard storage >= Some(pre.val); } }`, `:9-39`).
```rust
/// A `tracked ghost` container that you can put a ghost object in.
/// A `Shared<T>` is duplicable and lets you get a `&T` out.
pub tracked struct Shared<T> { tracked inst: Dupe::Instance<T>, }      // :46-48
pub proof fn new(tracked t: T) -> (tracked s: Self)  ensures s@ == t,              // :55-61
pub proof fn clone(tracked &self) -> (tracked other: Self)  ensures self@ == other@,   // :63-68
pub proof fn borrow(tracked &self) -> (tracked t: &T)  ensures *t == self@,        // :70-75
```
No way to get the `T` back out (permanent sharing). Used in `examples/state_machines/arc.rs:209`,
`tutorial/rc.rs:208`, `tutorial/ref_cell.rs:255`.

### 7.2 `tracked_static_ref` -- `modes.rs:19-24` (section 1). Permanent too. In-tree use:
`examples/statics.rs:136` (`let tracked static_points_to = vstd::modes::tracked_static_ref(points_to);`).
Lifetime soundness test: `rust_verify_test/tests/lifetime.rs:566-575`.

### 7.3 `Frac<T>` -- fractional access to a *tracked resource*, reclaimable
`source/vstd/resource/impls/frac_opt.rs` (362 lines, read in full); exported as `vstd::resource::frac_opt`.
Implemented (verified) on `StorageResource<(), T, FractionalCarrierOpt<T>>`.

```rust
/// Token that maintains fractional access to some resource.
/// This allows multiple clients to obtain shared references to some resource via `borrow`.
pub tracked struct Frac<T> { r: StorageResource<(), T, FractionalCarrierOpt<T>>, }        // :74-76
pub tracked struct Empty<T> { r: StorageResource<(), T, FractionalCarrierOpt<T>>, }       // :80-82

pub closed spec fn id(self) -> Loc          // :90
pub closed spec fn resource(self) -> T      // :94
pub closed spec fn frac(self) -> real       // :98

pub proof fn new(tracked v: T) -> (tracked result: Self)                                   // :108-118
    ensures result.frac() == 1 as real, result.resource() == v,
pub proof fn agree(tracked self: &Self, tracked other: &Self)                              // :121-131
    requires self.id() == other.id(),  ensures self.resource() == other.resource(),
pub proof fn split_to(tracked &mut self, result_frac: real) -> (tracked result: Self)      // :167-180
    requires (0 as real) < result_frac < old(self).frac(),
    ensures
        final(self).id() == old(self).id(), result.id() == old(self).id(),
        final(self).resource() == old(self).resource(), result.resource() == old(self).resource(),
        final(self).frac() == old(self).frac() - result_frac, result.frac() == result_frac,
pub proof fn split(tracked &mut self) -> (tracked result: Self)                            // :185-197 (halves)
pub proof fn combine(tracked &mut self, tracked other: Self)                               // :200-211
    requires old(self).id() == other.id(),
    ensures final(self).id() == old(self).id(), final(self).resource() == old(self).resource(),
            final(self).resource() == other.resource(), final(self).frac() == old(self).frac() + other.frac(),
pub proof fn bounded(tracked &self)  ensures (0 as real) < self.frac() <= (1 as real),     // :240-246
pub proof fn bounded_with(tracked &mut self, tracked other: &Self)                         // :249-259
/// Obtain shared access to the underlying resource.
pub proof fn borrow(tracked &self) -> (tracked ret: &T)                                    // :262-268
    ensures ret == self.resource(),
/// Reclaim full ownership of the underlying resource.
pub proof fn take_resource(tracked self) -> (tracked pair: (T, Empty<T>))                  // :271-304
    requires self.frac() == 1 as real,
    ensures pair.0 == self.resource(), pair.1.id() == self.id(),
// Empty<T>:
pub proof fn new() -> (tracked result: Self)                                               // :318-323
pub proof fn put_resource(tracked self, tracked resource: T) -> (tracked frac: Frac<T>)    // :326-359
    ensures frac.id() == self.id(), frac.resource() == resource, frac.frac() == 1 as real,
```
`[V]` No in-tree client of `Frac<T>` other than a type-invariant visibility test
(`rust_verify_test/tests/user_defined_type_invariants.rs:2796-2807`).

### 7.4 `FracGhost<T>` -- fractional ownership of a *ghost value* (not of a tracked resource)
`source/vstd/resource/combinators/frac.rs:135-344` (exported as `vstd::resource::frac`).
`new(v: T)` (frac 1), `agree`, `take`, `split_to(real)`, `split`, `combine`, `update(v)` requires frac==1,
`update_with(&mut other, v)` requires fractions sum to 1, `bounded`, `bounded_with`, `dummy`.
`GhostVarAuth<T>` / `GhostVar<T>` (two halves) are built on it (`resource/impls/ghost_var.rs:10-119`).

--------------------------------------------------------------------------------------------------

## 8. Resource-algebra stack: `source/vstd/resource/**`

Layering (`resource/mod.rs`):
```
trusted::ra::{RA, Resource<P: RA>, CopyableResource<P>}            <- axioms (trusted/ra.rs, 462 lines)
trusted::protocol::{Protocol<K,V>, StorageResource<K,V,P>, Copyable...}   <- axioms (trusted/protocol.rs, 473 lines)
pcm::{PCM, Resource<P: PCM>, CopyableResource}                     <- verified wrapper (pcm.rs)
algebra::{ResourceAlgebra, Resource<RA>}                           <- verified wrapper, non-unital RAs via Option<RA> (algebra.rs)
storage_protocol::{Protocol, StorageResource, ...}                 <- verified wrapper (storage_protocol.rs)
lib.rs helpers; relations.rs (incl, frame_preserving_update, ...)
combinators: agree, auth, exclusive, frac, option, product, sum
impls: frac_opt, ghost_var, map, imap, set, iset, seq
```
`pub struct Loc(int);` (`resource/mod.rs:33-34`); `tokens::InstanceId = resource::Loc` (`tokens.rs:26`).
`trusted/mod.rs:1-7`: "Primitive rules for monoid-based ghost state, including storage protocols. To
ensures soundness of these interfaces, the definitions and laws should match VerusBelt" (most axioms
carry a "Proved in verus-belt as ..." link; several say "Not yet proved in verus-belt":
`join_shared` `ra.rs:318`, `validate_2` `ra.rs:343`, `into_copyable` `ra.rs:434`,
`protocol.rs:347` `join_shared`, `protocol.rs:445` `into_copyable`).

### 8.1 `trusted::ra` (verbatim axioms)

```rust
pub trait RA: Sized {                                  // ra.rs:92-139
    #[verifier::prophetic] spec fn valid(self) -> bool;
    spec fn op(a: Self, b: Self) -> Self;
    spec fn unit() -> Self;
    proof fn associative(a, b, c) ensures op(a, op(b, c)) == op(op(a, b), c);
    proof fn commutative(a, b)    ensures op(a, b) == op(b, a);
    proof fn valid_op(a, b)       requires op(a, b).valid() ensures a.valid();
    proof fn op_unit(self)        ensures op(self, unit()) == self;
    proof fn unit_valid()         ensures unit().valid();
}
pub open spec fn incl<P: RA>(a: P, b: P) -> bool { exists|c| P::op(a, c) == b }                    // :143
pub open spec fn frame_preserving_update<P: RA>(a: P, b: P) -> bool {                                // :155
    forall|c| #![trigger P::op(a, c), P::op(b, c)] P::op(a, c).valid() ==> P::op(b, c).valid() }

impl<P: RA> Resource<P> {
    pub uninterp spec fn value(self) -> P;      pub uninterp spec fn loc(self) -> Loc;
    pub axiom fn alloc(value: P) -> (tracked out: Self)  requires value.valid(),  ensures out.value() == value,           // :192
    pub axiom fn join(tracked self, tracked other: Self) -> (tracked out: Self)                                           // :204
        requires self.loc() == other.loc(),
        ensures out.loc() == self.loc(), out.value() == P::op(self.value(), other.value()),
    pub axiom fn split(tracked self, left: P, right: P) -> (tracked out: (Self, Self))                                    // :216
        requires self.value() == P::op(left, right),
        ensures out.0.loc() == self.loc(), out.1.loc() == self.loc(), out.0.value() == left, out.1.value() == right,
    pub axiom fn create_unit(loc: Loc) -> (tracked out: Self)  ensures out.value() == P::unit(), out.loc() == loc,        // :229
    pub axiom fn validate(tracked &self)  ensures self.value().valid(),                                                   // :245
    pub axiom fn join_shared<'a>(tracked &'a self, tracked other: &'a Self) -> (tracked out: &'a Self)                    // :319
        requires self.loc() == other.loc(),
        ensures out.loc() == self.loc(), incl(self.value(), out.value()), incl(other.value(), out.value()),
    pub axiom fn weaken<'a>(tracked &'a self, target: P) -> (tracked out: &'a Self)                                       // :332
        requires incl(target, self.value()),  ensures out.loc() == self.loc(), out.value() == target,
    pub axiom fn validate_2(tracked &mut self, tracked other: &Self)                                                      // :344
        requires old(self).loc() == other.loc(),
        ensures *final(self) == *old(self), P::op(final(self).value(), other.value()).valid(),
    pub axiom fn update_nondeterministic_with_shared(tracked self, tracked other: &Self,
            new_values: ISet<P>, f: spec_fn(P) -> P) -> (tracked out: Self)                                               // :355
    pub axiom fn into_copyable(tracked self, p: P) -> (tracked r: CopyableResource<P>)                                    // :435
        requires P::op(P::op(self.value(), self.value()), p) == self.value(),
    // verified on top: update_nondeterministic (:252), update (:287), extract (:302),
    //                  join_shared_to_target (:375), update_with_shared (:394), duplicate_previous (:418)
}
```

### 8.2 `trusted::protocol` (storage protocols, after Leaf) -- verbatim core

```rust
pub tracked struct StorageResource<K, V, P> {                                    // protocol.rs:36-39
    _p: core::marker::PhantomData<(K, V, P)>,
    _send_sync: super::super::super::state_machine_internal::SyncSendIfSyncSend<IMap<K, V>>,
}
pub trait Protocol<K, V>: Sized {                                                // :73-97
    spec fn op(self, other: Self) -> Self;
    #[verifier::prophetic] spec fn rel(self, s: IMap<K, V>) -> bool;      // not closed under inclusion
    spec fn unit() -> Self;
    proof fn commutative / associative / op_unit ...
}
pub open spec fn guards<K, V, P: Protocol<K, V>>(p: P, b: IMap<K, V>) -> bool {                      // :104-106
    forall|q: P, t: IMap<K, V>| #![all_triggers] P::rel(P::op(p, q), t) ==> b.submap_of(t) }
pub open spec fn deposits(p1: P, b1: IMap<K, V>, p2: P) -> bool   // :144-151
pub open spec fn withdraws(p1: P, p2: P, b2: IMap<K, V>) -> bool  // :154-161
pub open spec fn updates(p1: P, p2: P) -> bool                    // :164-168
pub open spec fn exchanges(p1, b1, p2, b2) -> bool                // :109-122

impl<K, V, P: Protocol<K, V>> StorageResource<K, V, P> {
    pub axiom fn alloc(p: P, tracked s: IMap<K, V>) -> (tracked out: Self)  requires P::rel(p, s),  ensures out.value() == p,   // :182
    pub axiom fn join(tracked a: Self, tracked b: Self) -> (tracked out: Self)   // :190
    pub axiom fn split(tracked self, a_value: P, b_value: P) -> (tracked out: (Self, Self))   // :199
    pub axiom fn validate(tracked self: &Self) -> (out: (P, IMap<K, V>))         // :215
    pub axiom fn guard(tracked p: &Self, s_value: IMap<K, V>) -> (tracked s: &IMap<K, V>)    // :339-344
        requires guards(p.value(), s_value),
        ensures s == s_value,
    pub axiom fn join_shared<'a>(...) / weaken<'a>(...) / validate_with_shared(...)           // :348, :359, :368
    pub axiom fn exchange_nondeterministic_with_shared(tracked p: Self, tracked x: &Self, tracked s: IMap<K, V>,
            new_values: ISet<(P, IMap<K, V>)>, f: ...) -> (tracked out: (Self, IMap<K, V>))   // :420-440
    // verified on top:
    pub proof fn exchange(tracked p: Self, tracked s: IMap<K, V>, new_p_value: P, new_s_value: IMap<K, V>)
            -> (tracked out: (Self, IMap<K, V>))   requires exchanges(p.value(), s, new_p_value, new_s_value),   // :245
    pub proof fn deposit(tracked self, tracked base: IMap<K, V>, new_value: P) -> (tracked out: Self)           // :266
        requires deposits(self.value(), base, new_value),
    pub proof fn withdraw(tracked self, new_value: P, new_base: IMap<K, V>) -> (tracked out: (Self, IMap<K, V>)) // :278
        requires withdraws(self.value(), new_value, new_base),
        ensures out.0.loc() == self.loc(), out.0.value() == new_value, out.1 == new_base,
    pub proof fn update(tracked self, new_value: P) -> (tracked out: Self)  requires updates(self.value(), new_value),   // :294
}
```
The stored base is an `IMap<K, V>` of **tracked** `V` (e.g. `V = PointsTo<T>`), keyed by `K`.
Doc (`:11-31`): "The unique feature of a storage protocol is the ability to use `guard` to manipulate
_shared_ references of ghost state"; "I generally advise using the `tokenized_state_machine!` system,
rather than using this interface directly."

### 8.3 Verified wrappers
`pcm.rs`: `pub trait PCM: ResourceAlgebra { spec fn unit(); proof fn op_unit; proof fn unit_valid; }` (`:85-102`),
`impl<P: PCM> trusted::ra::RA for P` (`:105-137`), `Resource<P: PCM>` with the same method set as 8.1
as verified `proof fn`s (`:139-408`).
`algebra.rs`: `pub trait ResourceAlgebra: Sized { valid, op, associative, commutative, valid_op }` (`:31-60`),
`Resource<RA: ResourceAlgebra> { pcm: pcm::Resource<Option<RA>> }` (`:16-18`) with `alloc/join/split/validate/
update(_nondeterministic)/extract/validate_2/update_with_shared/join_shared/weaken/duplicate_previous/
join_shared_to_target` (`:82-340`).
`storage_protocol.rs`: `Protocol<K, V>` (`:62-85`), `StorageResource<K, V, P>` with `alloc/join/split/validate/
exchange/deposit/withdraw/update/exchange_nondeterministic/guard/join_shared/weaken/validate_with_shared/
exchange_with_shared/exchange_nondeterministic_with_shared/into_copyable` (`:185-511`).
`lib.rs` helpers (`pub use lib::*`): `combine_values` (`:15`), `lemma_pcm_properties` (`:31`),
`copy_duplicable_part` (`:70`), `duplicate` (`:86`), `incorporate` (`:97`), `split_mut` (`:112`),
`update_mut` (`:131`), `redistribute` (`:146`), `update_and_redistribute` (`:173`),
`validate_multiple(tracked m: &mut Map<int, Resource<P>>, values: Seq<P>, tracked shared: &Resource<P>)` (`:330`),
`validate_3/4/5` (`:370, 407, 457`).

### 8.4 Combinators (`resource/combinators/*`, all read in full)
`AgreementRA<T> { Agree(T), Invalid }` + `lemma_agree` (`agree.rs:13-59`);
`ExclusiveRA<T> { Exclusive(T), Invalid }` (`exclusive.rs:6-31`);
`FractionRA { Frac(real), Invalid }` (`frac.rs:14-67`) and `lemma_whole_fraction_has_no_frame` (`:69-89`);
`impl ResourceAlgebra + PCM for Option<RA>` (`option.rs:8-65`);
`ProductRA<RA1, RA2> { left, right }` (`product.rs:7-52`); `SumRA<RA1, RA2>` (`sum.rs:6-53`);
`AuthRA<RA> { auth: Option<ExclusiveRA<RA>>, frac: RA }` (`auth.rs:14-91`).
There is **no function-space / pointwise map RA combinator** (`K -> RA`) in `combinators/` `[V]`;
the map-shaped algebra is hand-rolled in `impls/map.rs` (`MapCarrier`, `:94-268`).

### 8.5 Map-shaped ghost resources: `resource/impls/map.rs` (1694 lines) and twins
Values are **ghost (spec) values `V`**, not tracked resources: carrier holds `Map<K, V>` spec maps
(`AuthCarrier::Auth(Map<K, V>)`, `FracCarrier::Frac { owning: Map<K, V>, dup: Map<K, V> }`, `:96-107`).

```rust
pub tracked struct GhostMapAuth<K, V>           { r: Resource<MapCarrier<K, V>> }   // :308   authoritative whole map
pub tracked struct GhostSubmap<K, V>            { r: Resource<MapCarrier<K, V>> }   // :319   ownership of a submap
pub tracked struct GhostPersistentSubmap<K, V>  { r: Resource<MapCarrier<K, V>> }   // :329   duplicable, immutable
pub tracked struct GhostPointsTo<K, V>          { submap: GhostSubmap<K, V> }       // :340   one key
pub tracked struct GhostPersistentPointsTo<K, V>{ submap: GhostPersistentSubmap<K, V> }   // :350

// GhostMapAuth
pub proof fn new(m: Map<K, V>) -> (tracked result: (GhostMapAuth<K, V>, GhostSubmap<K, V>))            // :583
    ensures result.0.id() == result.1.id(), result.0@ == m, result.1@ == m,
pub proof fn insert_map(tracked &mut self, m: Map<K, V>) -> (tracked result: GhostSubmap<K, V>)        // :429
    requires old(self)@.dom().disjoint(m.dom()),
pub proof fn insert(tracked &mut self, k: K, v: V) -> (tracked result: GhostPointsTo<K, V>)            // :487
pub proof fn delete(tracked &mut self, tracked submap: GhostSubmap<K, V>)                              // :514
pub proof fn delete_points_to(tracked &mut self, tracked p: GhostPointsTo<K, V>)                       // :560
// GhostSubmap
pub proof fn agree(tracked self: &GhostSubmap<K, V>, tracked auth: &GhostMapAuth<K, V>)                // :701
    requires self.id() == auth.id(),  ensures self@ <= auth@,
pub proof fn combine(tracked &mut self, tracked other: GhostSubmap<K, V>)                              // :720
    requires old(self).id() == other.id(),
    ensures final(self).id() == old(self).id(), final(self)@ == old(self)@.union_prefer_right(other@),
            old(self)@.dom().disjoint(other@.dom()),
pub proof fn disjoint(tracked &mut self, tracked other: &GhostSubmap<K, V>)                            // :753
/// We can split a GhostSubmap based on a set of keys in its domain.
pub proof fn split(tracked &mut self, s: Set<K>) -> (tracked result: GhostSubmap<K, V>)                // :815-846
    requires s <= old(self)@.dom(),
    ensures
        final(self).id() == old(self).id(), result.id() == final(self).id(),
        old(self)@ == final(self)@.union_prefer_right(result@),
        result@.dom() =~= s,
        final(self)@.dom() =~= old(self)@.dom() - s,
/// We can separate a single key out of a GhostSubmap
pub proof fn split_points_to(tracked &mut self, k: K) -> (tracked result: GhostPointsTo<K, V>)         // :869-883
    requires old(self)@.contains_key(k),
    ensures
        final(self).id() == old(self).id(), result.id() == final(self).id(),
        old(self)@ == final(self)@.insert(result.key(), result.value()),
        result.key() == k,
        final(self)@ == old(self)@.remove(k),
pub proof fn update(tracked &mut self, tracked auth: &mut GhostMapAuth<K, V>, m: Map<K, V>)            // :903
    requires m.dom() <= old(self)@.dom(), old(self).id() == old(auth).id(),
pub proof fn persist(tracked self) -> (tracked r: GhostPersistentSubmap<K, V>)                         // :969
// GhostPointsTo: agree (:1322), combine (:1342), disjoint (:1361), update (:1423), submap (:1447), persist (:1485)
// GhostPersistentSubmap: duplicate (:1058), agree (:1090), combine (:1112), split (:1207), ...
```
Stated intended use (`map.rs:68-73`): "maintaining an invariant between GhostMapAuth<K, V> and some
exec-mode shared state with a map view ... and then handing out a GhostSubmap<K, V> to different clients
that might need to operate on different keys in this map."

`resource/impls/seq.rs` (403 lines, read in full): `GhostSeqAuth<V>` / `GhostSubseq<V>` on top of
`GhostIMapAuth<int, V>` / `GhostISubmap<int, V>`:
```rust
pub proof fn new(s: Seq<V>, off: nat) -> (tracked result: (GhostSeqAuth<V>, GhostSubseq<V>))            // :113
pub proof fn split(tracked self: &mut GhostSubseq<V>, n: int) -> (tracked result: GhostSubseq<V>)        // :314-344
    requires 0 <= n <= old(self)@.len(),
    ensures final(self).id() == old(self).id(), final(self).off() == old(self).off(),
            result.id() == final(self).id(), result.off() == old(self).off() + n,
            final(self)@ =~= old(self)@[0..n], result@ =~= old(self)@[n..old(self)@.len()],
pub proof fn combine(tracked self: &mut GhostSubseq<V>, tracked r: GhostSubseq<V>)                       // :346-364
    requires r.id() == old(self).id(), r.off() == old(self).off() + old(self)@.len(),
    ensures final(self)@ =~= old(self)@ + r@, ...
pub proof fn update(tracked self: &mut GhostSubseq<V>, tracked auth: &mut GhostSeqAuth<V>, v: Seq<V>)     // :257
pub proof fn disjoint(tracked &mut self, tracked other: &GhostSubseq<V>)                                  // :366
pub proof fn agree(...)   // :132, :208
```
Stated use (`seq.rs:53-61`): "handing out a GhostSubseq<V> to different clients that might need to
operate on different subranges of the shared state (e.g., different concurrent transactions that
operate on different parts of the file/disk)."

`resource/impls/set.rs` (`GhostSetAuth/GhostSubset/GhostSingleton/...`, built on `GhostMapAuth<T, ()>`,
`set.rs:83-126`), `imap.rs`, `iset.rs`: `IMap`/`ISet` twins.

--------------------------------------------------------------------------------------------------

## 9. VerusSync tokens: `source/vstd/tokens.rs` (851 lines, read in full)

Header note (`:8-11`): "the tokenized_state_machine! macro creates trusted implementations of all these
traits. Therefore all the proof functions in here are trusted. The 'collection types' (MapToken,
SetToken, MultisetToken) are verified, but the properties of these types is still assumed by the Verus
macro, so they're still mostly trusted."

Traits: `ValueToken<Value>` (`agree`, `arbitrary`; `:41-53`), `UniqueValueToken` (`unique`, `:58-67`),
`KeyValueToken<Key, Value>` (`:86-100`), `UniqueKeyValueToken` (`:105-114`), `CountToken` (`join`, `split(count)`,
`weaken_shared`; `:126-154`), `MonotonicCountToken` (`:164-176`), `ElementToken` (`:198-205`),
`UniqueElementToken` (`:210-219`), `SimpleToken` / `UniqueSimpleToken` (`:231-251`).

Collections of tokens (each wraps a tracked `Map`/`IMap` of tokens):
```rust
pub tracked struct MapToken<Key, Value, Token> where Token: KeyValueToken<Key, Value>   // :369-375
    { ghost _v, ghost inst: InstanceId, tracked m: Map<Key, Token> }
pub proof fn empty(instance_id: InstanceId) -> (tracked s: Self)                         // :412
pub proof fn insert(tracked &mut self, tracked token: Token)                             // :422
    requires old(self).instance_id() == token.instance_id(),
    ensures final(self).instance_id() == old(self).instance_id(),
            final(self).map() == old(self).map().insert(token.key(), token.value()),
pub proof fn remove(tracked &mut self, key: Key) -> (tracked token: Token)               // :434-448
    requires old(self).map().dom().contains(key)
    ensures final(self).instance_id() == old(self).instance_id(),
            final(self).map() == old(self).map().remove(key),
            token.instance_id() == final(self).instance_id(),
            token.key() == key,
            token.value() == old(self).map()[key]
pub proof fn into_map(tracked self) -> (tracked map: Map<Key, Token>)                    // :450
pub proof fn from_map(instance_id: InstanceId, tracked map: Map<Key, Token>) -> (tracked s: Self)   // :467
```
Same shape: `IMapToken` (`:254-366`), `SetToken` (`:583-677`), `ISetToken` (`:484-580`),
`MultisetToken` (`:679-802`). `[V]` `MultisetToken`'s helper lemmas contain `assume(false)`
(`map_values_insert_not_in` `:691-698`, `map_values_remove` `:700-707`, `fresh_is_fresh` `:716-721`,
`get_key_for_value` `:723-729`).

Storage strategies (docs, outside vstd): `source/docs/state_machines/src/strategy-storage-map.md`:
field `#[sharding(storage_map)] pub field: Map<K, Tok>`; "Usually Tok is itself some 'token' type ...
a `PointsTo`" (`:13-18`); operations (`:50-81`):
`deposit field += [ k => tok ];` (input `Tok`), `withdraw field -= [ k => tok ];` (output `Tok`),
`guard field >= [ k => tok ];` (output `&Tok`; `property!` only; "The shared reference has a lifetime
bounded by the lifetimes of the input references", `:166-168`), plus whole-submap variants.
`strategy-storage-option.md`: same for `Option<Tok>`.
Send/Sync of generated tokens: "the Instance should be Sync+Send iff the storage types are all
Sync+Send. Otherwise, the Instance type should have neither"
(`source/state_machines_macros/src/concurrency_tokens.rs:106-110`, field at `:139`).

--------------------------------------------------------------------------------------------------

## 10. Send / Sync (question iv)

### 10.1 Declarations
| Type | How Send/Sync is determined | Evidence |
|---|---|---|
| `Ghost<A>` | unconditionally `Send + Sync` (`unsafe impl`) | `builtin/src/lib.rs:724, 727` |
| `Tracked<A>` | auto traits through `PhantomData<A>`: `Send` iff `A: Send`, `Sync` iff `A: Sync` | `builtin/src/lib.rs:512-514` |
| `raw_ptr::PointsTo<T>` | auto through `PhantomData<T>` (+ `NoCopy`) | `raw_ptr.rs:145-148` |
| `cell::pcell::PointsTo<T>` | auto through `PhantomData<T>` ("Through PhantomData we inherit the Send/Sync marker traits") | `cell/pcell.rs:101-105` |
| `cell::pcell::PCell<T>` | always `Send + Sync` (`#[verifier::external] unsafe impl`) | `cell/pcell.rs:89-94` |
| `Map<K,V>` | auto through `PhantomData<K>`, `PhantomData<V>` | `map.rs:42-52` |
| `trusted::ra::Resource<P>` | auto through `PhantomData<P>` | `resource/trusted/ra.rs:50-52` |
| `StorageResource<K,V,P>` | `SyncSendIfSyncSend<IMap<K,V>>`: both iff stored type is `Send + Sync` | `resource/trusted/protocol.rs:36-39`, `builtin/src/lib.rs:996-1002` |
| `AtomicInvariant<K,V,Pred>` | `SyncSendIfSend<V>`: `Send + Sync` iff `V: Send` | `invariant.rs:123-126`, table `:77-82` |
| `LocalInvariant<K,V,Pred>` | `SendIfSend<V>`; never `Sync` | `invariant.rs:164-171` |
| `thread::IsThread` | `!Send`, `!Sync` | `thread.rs:153-160` |
| VerusSync `Instance` and tokens | both iff all storage types are both | `concurrency_tokens.rs:106-110, 139` |

Helper marker types: `NoCopy`, `NoSyncSend`, `SyncSendIfSyncSend<T>`, `SendIfSend<T>`, `SyncSendIfSend<T>`,
`AlwaysSyncSend<T>` (`builtin/src/lib.rs:974-1060`).

### 10.2 Tests (`source/rust_verify_test/tests/marker_traits.rs`)
`require_sync<T: Sync>` / `require_send<T: Send>` (`:12-13`); failures are asserted as the **rustc**
message "between threads safely" (`:143, 167, 182, 191`).
* `raw_ptr::PointsTo<T>`: both for `T: Send + Sync` (`:262`), Send-only for `T: Send` (`:263-268`),
  Sync-only for `T: Sync` (`:269-274`), neither for unconstrained `T` (`:275`); not `Copy` even for `T: Copy` (`:284-289`).
* `cell::PointsTo<T>`: same pattern (`:293-296`); `pcell::PCell<T>` Send+Sync (`:298`).
* `Tracked<T>`: same pattern (`:416-419`); not `Copy` for unconstrained `T` (`:420`; the impl is
  `impl<A: Copy> Copy for Tracked<A>`, `builtin/src/lib.rs:713-721`); `Ghost<T>` both for any `T` (`:422`).
* `pcm::Resource<Excl>`: Send+Sync, not Copy (`:429-430`); `CopyableResource` is Copy (`:432`).
* `StorageResource<K,V,P>`: both when `V: Send+Sync`; neither when `V: Sync` only or `V: Send` only (`:437-458`).
* `LocalInvariant`: Send (not Sync) when `T: Send` (`:311-329`); `AtomicInvariant`: Send+Sync when `T: Send` (`:350-367`).
Also `rust_verify_test/tests/cell_lib.rs:324-357`: "`Foo` cannot be shared/sent between threads safely".

### 10.3 Who checks it
* `[V]` Send/Sync bounds are **not encoded into VIR/SMT**: `check_generic_bound` returns `Ok(None)` for
  `Unpin`, `Sync`, `Send` with "TODO: when we have full support for auto traits, return Some, not None
  here" (`source/rust_verify/src/rust_to_vir_base.rs:1689-1702`). Enforcement is by rustc's trait solver
  on the ghost-preserving program (the tests above assert rustc errors).
* `[V]` Verified code cannot add marker impls: "Verus does not currently support `unsafe impl` for
  `Send`" / "`Sync`" (`source/rust_verify/src/rust_to_vir_impl.rs:403-415`). vstd's own impls are
  `#[verifier::external]` (ignored by the verifier = trusted). `source/docs/guide/src/tcb.md:38-40`:
  "adding `#[verifier::external]` to a _trait implementation_ requires even more careful consideration,
  as Verus relies on rustc's trait-checking for some things".
* `[V]` Moves/borrows of tracked values are checked by rustc's borrow checker (rustc error messages in
  `raw_ptrs.rs:298-331`, `lifetime.rs:566-598`).

### 10.4 Threads -- `source/vstd/thread.rs` (273 lines, read in full; outside my list, needed for iv)
```rust
#[verifier::external_body]
pub fn spawn<F, Ret>(f: F) -> (handle: JoinHandle<Ret>) where
    F: FnOnce() -> Ret,
    F: Send + 'static,
    Ret: Send + 'static,
    requires f.requires(()),
    ensures forall|ret: Ret| #[trigger] handle.predicate(ret) ==> f.ensures((), ret),      // :106-116

impl<Ret> JoinHandle<Ret> {
    pub uninterp spec fn predicate(&self, ret: Ret) -> bool;
    #[verifier::external_body]
    pub fn join(self) -> (r_result: Result<Ret, ()>)
        ensures match r_result { Result::Ok(r) => self.predicate(r), Result::Err(_) => true },   // :20-33
}
pub tracked struct IsThread {}                                    // :150, !Send !Sync, Copy
pub axiom fn agrees(tracked self, tracked other: IsThread)  ensures self@ == other@,    // :174
pub fn thread_id() -> (res: (ThreadId, Tracked<IsThread>))  ensures res.1@@ == res.0,   // :199-207
pub axiom fn ghost_thread_id() -> (tracked res: IsThread);        // :210
tracked struct ThreadShareable<V> { ... }                         // :217  ** private type (no `pub`) **
```
`ThreadId` is an opaque `external_body` wrapper of `std::thread::ThreadId` (`:142-145`); no arithmetic,
no ordering, no conversion to an integer.
`[V]` No scoped threads: grep for `thread::scope|scoped|rayon|par_iter|crossbeam` over vstd, tests and
examples finds nothing relevant. `spawn` requires `'static`, so a non-`'static` `&PointsTo` borrow
cannot be captured.

### 10.5 Atomic-invariant restriction (relevant to sharing permissions between threads)
`invariant.rs:90-96`: an `AtomicInvariant` "may be shared between threads. However, this means that an
`AtomicInvariant` can be only opened for the duration of a single _sequentially consistent atomic_
operation. Such operations are provided by our `PAtomic` library."
`invariant.rs:411-427` (doc of `open_atomic_invariant!`): "**Atomicity constraint**: The code body of an
`open_atomic_invariant!` block cannot contain any `exec`-mode code with the exception of a _single_
atomic operation. (Of course, the code block can still contain an arbitrary amount of ghost code.) ...
The user can also mark their own functions as 'atomic operations' using `#[verifier::atomic)]`; however,
this is not useful for very much other than defining wrappers around the existing atomic operations
from `PAtomic`. **Note that reading and writing through a `PCell` or a `PPtr` are _not_ atomic
operations.**"
Enforced syntactically (`source/vir/src/modes.rs:851-853, 912-927`): "Any non-atomic call at all is an
error. It's also an error to have >= 2 atomic calls"; messages "open_atomic_invariant cannot contain
non-atomic operations", "... cannot contain more than one atomic operation", "... cannot contain an
`exec` loop". `ptr_ref`, `ptr_mut_write`, `PCell::borrow/write/read`, `PPtr::*` are not
`#[verifier::atomic]` (grep: in vstd the attribute is applied only in `atomic.rs`, 26 occurrences).
Proof-mode steps (e.g. `tracked_remove`, VerusSync transitions) are allowed inside the block.
`LocalInvariant` has no such constraint ("the inner code block may contain arbitrary `exec`-mode code",
`invariant.rs:510-512`) but is never `Sync`.

--------------------------------------------------------------------------------------------------

## 11. `array.rs`, `slice.rs` and the `&mut [T]` specs

`source/vstd/array.rs` (216 lines, read in full): `impl View for [T; N] { type V = Seq<T> }` (`:15-21`),
`array_index_get(ar: &[T; N], i: usize) -> &T` requires `0 <= i < N` (`:76-83`),
`array_as_slice` (`:115-121`), `<[T; N]>::as_slice` (`:123-128`), `spec_array_update` (`:160-165`),
`ref_mut_array_unsizing_coercion<T, const N: usize>(r: &mut [T; N]) -> (out: &mut [T])` ensures
`out.view() == old(r).view(), final(out).view() == final(r).view()` (`:176-185`),
`array_fill_for_copy_types` for `[t; N]` with `t: Copy` (`:146-151`).
No permission-related API.

`source/vstd/slice.rs` (254 lines, read in full): `impl View for [T] { type V = Seq<T>; uninterp }` (`:13-17`),
`slice_index_get` (`:62-69`), `<[T]>::len` (`:83-88`), `slice_subrange(&'a [T], i, j) -> &'a [T]` (`:114-121`),
`ExSliceIndex` trait spec (`:123-174`), plus the tracked borrow axioms of 6.4.

`source/vstd/std_specs/slice.rs` (exec `&mut [T]` splitting; all `assume_specification`):
```rust
pub assume_specification<T> [ <[T]>::split_at_mut ](slice: &mut [T], mid: usize) -> (ret: (&mut [T], &mut [T]))   // :632-640
    requires 0 <= mid <= slice.len(),
    ensures
        ret.0@ == old(slice)@[..mid],
        ret.1@ == old(slice)@[mid..],
        final(slice)@ == final(ret.0)@ + final(ret.1)@,
    no_unwind
pub assume_specification<T> [ <[T]>::split_first_mut ](slice: &mut [T]) -> (ret: Option<(&mut T, &mut [T])>)       // :680-690
pub assume_specification<'a, T>[ <[T]>::iter_mut ](slice: &'a mut [T]) -> (iter: IterMut<'a, T>)                    // :573-588
pub assume_specification<T, I>[ <[T]>::get_unchecked_mut::<I> ](slice: &mut [T], index: I) -> ...                   // :383-391
pub assume_specification<T, I, const N: usize>[ <[T; N]>::index_mut ](array: &mut [T; N], index: I) -> ...          // :409-418
```
`[V]` No spec for `chunks_mut`, `chunks_exact_mut`, `as_mut_ptr`, `as_ptr`, `from_raw_parts(_mut)` (grep).

--------------------------------------------------------------------------------------------------

## 12. In-tree examples index (what each demonstrates)

| File | What it shows | Lines |
|---|---|---|
| `examples/doubly_linked_xor.rs` | `perms: Tracked<Map<nat, PointsTo<Node<V>>>>`; `tracked_insert` at computed key; exec `&mut` access via `Tracked(self.perms.tracked_borrow_mut(idx))`; `tracked_remove(idx)`; `tracked_map_keys_in_place` re-indexing | struct `:40-45`; `:140`, `:172`, `:231`, `:355-360` |
| `examples/doubly_linked.rs` | same pattern (`ghost_state.points_to_map.tracked_borrow_mut(idx)` passed as `Tracked(..)` to `PPtr::borrow_mut`) | `:171, 249, 310, 395, 524` |
| `examples/cuckoo_hash_table/cuckoo.rs` | `matrix: Vec<pc::PCell<[Option<(Key, Value)>; WIDTH]>>` + ghost `IMap<Row, RowStore { pt: pc::PointsTo<[..; WIDTH]>, token }>` behind `RwLock`s; read `self.matrix[h1x].borrow(Tracked(&lock1x.rows.tracked_borrow(h1x as nat).pt))[i]`; write = copy whole row, modify, `write` whole row | `:364-371`, `:407`, `:490-502`, `:743-744`, `:749-764` |
| `examples/state_machines/tutorial/fifo.rs` | `buffer: Vec<PCell<T>>` shared in an `Arc`; `#[sharding(storage_map)] storage: Map<nat, cell::PointsTo<T>>`; `withdraw storage -= [tail => let perm]` inside `atomic_with_ghost!`, non-atomic `put` outside, `deposit` back; producer moved into `vstd::thread::spawn` | `:48-49`, `:236`, `:292`, `:535-555`, `:620-656`, `:739` |
| `examples/statics.rs` | multi-thread read-only sharing: `tracked_static_ref(points_to)` gives `&'static PointsTo<Option<T>>` stored in an atomic's ghost state, copied out by any thread, then `self.cell.borrow(Tracked(...))` outside the atomic block | `:24-28`, `:88-102`, `:134-140` |
| `source/vstd/rwlock.rs` (verified library) | `#[sharding(storage_option)] storage: Option<V>` with `V = un::PointsTo<V>`; readers get `&PointsTo` via `property!{ read_guard(x: V) { ... guard storage >= Some(x); } }` and call `self.rwlock.cell.borrow(Tracked(&perm))` | `:33`, `:144-147`, `:444-455` |
| `examples/resource/count_to_two.rs` | custom PCM (`OneShotResource`), `Arc<CounterSharedState>` with `Tracked<AtomicInvariant<..>>`; `Tracked<OneShotResource>` moved into `spawn(move || ...)` closures with `ensures`, returned via `join()` | `:273-320` |
| `examples/resource/{agreement,log,monotonic_counter,oneshot}.rs` | user-defined `ResourceAlgebra`/`PCM` instances over `vstd::resource::{algebra,pcm}::Resource` | e.g. `agreement.rs:46-89`, `log.rs:61-120` |
| `examples/even_cell.rs` | `PCell<u8>` + `LocalInvariant<CellId, PointsTo<u8>, EvenCell>`; `open_local_invariant!` around `take`/`put` | `:11-39` |
| `examples/cells.rs` | minimal `pcell_maybe_uninit::PCell::empty()` + `put` | `:14-19` |
| `examples/thread.rs` | `IsThread` cannot cross `spawn` ("This isn't allowed: Send error") | `:19-31` |
| `examples/state_machines/tutorial/pcell_example.rs` | PCell walkthrough + erased form | `:15-58` |

--------------------------------------------------------------------------------------------------

## 13. Capability answers with minimal sketches

**All sketches use only APIs cited above. Unless marked "verbatim", they were not compiled or verified.**

### (i) Split a whole-array/slice permission into per-element permissions and join back?

**Fact summary**
1. `[V]` There is **no API** that converts a typed whole-array permission into typed per-element
   permissions or back: not for `raw_ptr::PointsTo<[T; N]>` (no array functions in `raw_ptr.rs`; the
   only occurrence of `PointsTo<[` in the whole repository is `examples/cuckoo_hash_table/cuckoo.rs:365`,
   a `pcell::PointsTo<[..; WIDTH]>` used as one unit), not for `pcell::PointsTo<[T; N]>` /
   `pcell::PointsTo<[T]>` (complete API: `id`, `value`, `is_exclusive`, `borrow`, `borrow_mut`), not for
   `simple_pptr::PointsTo` ("non-fungible", `simple_pptr.rs:150`). `raw_ptr::PointsTo<[T]>` is not even
   a well-formed type (`T: Sized`).
2. `[V]` **Untyped** split/join exists: `PointsToRaw::split(range: Set<int>)` / `join` by address set,
   `PointsToRaw::into_typed::<V>(start)` and `PointsTo::<V>::into_raw()` (`raw_ptr.rs:800-855`). All are
   `axiom fn` = proof mode, erased, trusted. Caveat: `into_typed` yields `Uninit` and `into_raw` requires
   `Uninit`, so going array-shaped -> elements -> array-shaped through raw memory loses the knowledge of
   initialized contents (`leak_contents` is the proof-mode step that forgets them).
3. `[V]` A **map (or seq) of per-element permissions** is fully supported in proof mode:
   `Map::tracked_remove/insert/borrow/borrow_mut/remove_keys/union_prefer_right/borrow_mut_split`
   (`map.rs:126-220`, axioms), `IMap` twins, `Seq::tracked_split_at/remove/insert/borrow/borrow_mut/push/pop`
   (`seq.rs:1146-1263`, verified). `Seq` has no public concatenation (`tracked_add` is private, `seq.rs:1265`).
   vstd provides no ready-made lemma that turns one `PointsToRaw` of `n * size_of::<T>()` bytes into a
   `Map<int, PointsTo<T>>`; the user writes the recursion/loop (pattern: `cuckoo.rs:427-439`, `fifo.rs:535-555`).
4. `[V]` With a whole-array permission one can obtain an **exec** `&mut [T; N]` / `&mut [T]`
   (`PCell::borrow_mut`, `ptr_mut_ref`) and split *that reference* with `<[T]>::split_at_mut`
   (`std_specs/slice.rs:632-640`). This is an exec operation on Rust references, not a ghost split of the
   permission. `split_at_mut` itself is exercised by a passing test:
   `rust_verify_test/tests/mut_refs_slices_arrays.rs:1384-1392`
   (`let (a, b) = v.as_mut_slice().split_at_mut(2); ... a[1] = 20; b[0] = 30; assert(v@ == seq![1, 20, 30]);`).
   The implicit `&mut [T; N]` -> `&mut [T]` unsizing coercion is implemented via
   `vstd::array::ref_mut_array_unsizing_coercion` (`rust_to_vir_expr.rs:2267`, `array.rs:176-185`).

**Sketch A -- untyped split into typed elements (verbatim from test `allocate_in_bounds`, `raw_ptrs.rs:392-416`, expected `Ok(())`)**
```rust
use vstd::raw_ptr::*;
use vstd::layout::layout_for_type_is_valid;
use vstd::prelude::Set;

global layout u32 is size == 4, align == 4;

fn f() {
    layout_for_type_is_valid::<u32>();

    let (block_ptr, Tracked(token), Tracked(dealloc)) = allocate(8, 4);

    let b1_ptr = block_ptr as *mut u32;
    let b2_ptr = block_ptr.with_addr(block_ptr.addr() + 4) as *mut u32;

    let tracked (token1, token2) = token.split(Set::range(block_ptr.addr() as int, (block_ptr.addr() + 4) as int));
    let tracked mut token1 = token1.into_typed::<u32>(b1_ptr as usize);
    let tracked mut token2 = token2.into_typed::<u32>(b2_ptr as usize);

    ptr_mut_write(b1_ptr, Tracked(&mut token1), 9);
    ptr_mut_write(b2_ptr, Tracked(&mut token2), 14);
}
```
Join back (composed from `raw_ptr.rs:288-292, 813-819, 849-855`; not machine-checked):
```rust
    proof {
        token1.leak_contents();                    // Init(9)  -> Uninit   (proof-mode no-op)
        token2.leak_contents();
        let tracked r1 = token1.into_raw();        // requires is_uninit()
        let tracked r2 = token2.into_raw();
        let tracked whole = r1.join(r2);           // requires r1.provenance() == r2.provenance()
        // whole.dom() == r1.dom() + r2.dom()
    }
```

**Sketch B -- map of per-element permissions, proof-mode extract / return (composed from `map.rs:135-149, 203-220`)**
```rust
proof fn take_elem(tracked m: &mut Map<int, PointsTo<u32>>, i: int) -> (tracked p: PointsTo<u32>)
    requires old(m).dom().contains(i),
    ensures *final(m) == old(m).remove(i), p == old(m)[i],
{
    m.tracked_remove(i)
}

proof fn give_back(tracked m: &mut Map<int, PointsTo<u32>>, i: int, tracked p: PointsTo<u32>)
    ensures *final(m) == old(m).insert(i, p),
{
    m.tracked_insert(i, p)
}

// block-wise:  let tracked sub = m.tracked_remove_keys(keys);   // requires keys.subset_of(m.dom())
//              m.tracked_union_prefer_right(sub);
// borrow-wise: let tracked (m1, m2) = m.tracked_borrow_mut_split(keys);   // two disjoint &mut sub-maps
```

**Sketch C -- whole-array permission, exec split of the reference (composed from `pcell.rs:168-180`,
`array.rs:176-185`, `std_specs/slice.rs:632-640`; not machine-checked; whether the array-to-slice
coercion fires at this particular method-call site is `[L]`, not tested in-tree for `PCell<[T; N]>`)**
```rust
use vstd::cell::pcell::{PCell, PointsTo};
fn g(cell: &PCell<[u32; 8]>, Tracked(perm): Tracked<&mut PointsTo<[u32; 8]>>)
    requires cell.id() == old(perm).id(),
{
    let arr: &mut [u32; 8] = cell.borrow_mut(Tracked(perm));
    let (lo, hi) = arr.split_at_mut(4);      // two disjoint exec &mut [u32]
    lo[0] = 1;
    hi[0] = 2;
}
```

### (ii) Many threads sharing read-only access to the same memory?

**Fact summary** -- read access needs only a *shared borrow* of the permission:
`ptr_ref(ptr, Tracked<&PointsTo<T>>) -> &T` (`raw_ptr.rs:620`), `PCell::borrow` / `PCell::read`
(`pcell.rs:154, 232`), `PPtr::borrow` / `read` (`simple_pptr.rs:530, 585`). Ways to give several
threads a `&PointsTo<T>`:

| Mechanism | API | Revocable? | In-tree evidence |
|---|---|---|---|
| permanent `'static` shared ref | `vstd::modes::tracked_static_ref(v) -> &'static V` (`modes.rs:19`) | no | `examples/statics.rs:88-102, 134-140` (multi-thread lazy static) |
| duplicable wrapper | `Shared<T>::{new, clone, borrow}` (`shared.rs:55-75`) | no | `examples/state_machines/arc.rs:209` |
| fractional token over a tracked resource | `resource::frac_opt::Frac<T>::{new, split_to, split, combine, borrow, take_resource}` (`frac_opt.rs:108-304`) | yes, at fraction 1 | none found (only a type-invariant test) |
| storage protocol guard | `StorageResource::guard(&Self, IMap<K,V>) -> &IMap<K,V>` (`trusted/protocol.rs:339`) | protocol-defined | used by `frac_opt.rs:267` |
| VerusSync `guard` on `storage_option`/`storage_map` | `guard field >= Some(tok)` / `[k => tok]` in a `property!` | protocol-defined | verified `vstd::rwlock` (`rwlock.rs:33, 144-147, 444-455`) |
| run-time lock over an exec value | `vstd::rwlock::RwLock::acquire_read() -> ReadHandle`, `ReadHandle::borrow(&self) -> &V` (`rwlock.rs:623, 444`) | yes (`release_read`, `:477`) | `examples/rwlock_vstd.rs:18-32` (two simultaneous read handles) |
| run-time lock over a *tracked* payload (example code, not vstd) | `examples/cuckoo_hash_table/rwlock.rs`: `RwLock::new(Tracked(val): Tracked<V>, Ghost(pred))` (`:489`), `acquire_write(&self) -> (Tracked<V>, WriteHandle)` (`:511`), `acquire_read` (`:599`), `pub proof fn borrow<'b>(tracked &'b self) -> (tracked val: &'b V)` on `ReadHandle` (`:432-442`) | yes | `cuckoo.rs:369-371, 406, 743-744` (payload `LockStore { rows: IMap<Row, RowStore> }` holding row permissions) |
| tracked map shared borrow | `Map::tracked_borrow(tracked &self, key) -> &V` (`map.rs:152`) | by Rust lifetime | `cuckoo.rs:743-744` |
| shared refs to PCM resources | `Resource::join_shared`, `weaken` (`trusted/ra.rs:319, 332`) | by Rust lifetime | `agree.rs:49-59` |

Cross-thread requirements: `&PointsTo<T>: Send` needs `PointsTo<T>: Sync`, i.e. `T: Sync` (10.1);
`spawn` needs `'static` (10.4), so a borrow of a local `Tracked<PointsTo<T>>` cannot be sent to a
spawned thread -- the options are the `'static`/owned-token mechanisms in the table or `Arc`.
A permission stored in an `AtomicInvariant` cannot be used for a non-atomic read while the invariant
is open (10.5); the in-tree pattern is to move/copy a token or a `&'static` reference *out* in proof
mode during an atomic step and do the read afterwards (`statics.rs:88-102`, `fifo.rs:620-656`).

**Sketch D -- permanent read-only sharing (composed from `pcell.rs:141, 232`, `modes.rs:19`, `thread.rs:107`,
`std_specs/smart_ptrs.rs:61-64` (`Arc::new` ensures `*v == t`) and `:130-135` (`Arc::clone` returns `source`);
idiom from `statics.rs:136-140` and `count_to_two.rs:288-296`; not machine-checked)**
```rust
use std::sync::Arc;
use vstd::cell::pcell::{PCell, PointsTo};

fn share() {
    let (cell, Tracked(perm)) = PCell::<u32>::new(5);                                 // perm.id() == cell.id()
    let tracked ro: &'static PointsTo<u32> = vstd::modes::tracked_static_ref(perm);   // irrevocable; ro == perm
    let cell = Arc::new(cell);
    let c1 = cell.clone();
    // obligation inside each closure: (*c1).id() == ro.id()   (precondition of PCell::read)
    let h1 = vstd::thread::spawn(move || { let x = (&*c1).read(Tracked(ro)); });
    let c2 = cell.clone();
    let h2 = vstd::thread::spawn(move || { let x = (&*c2).read(Tracked(ro)); });
}
```
Type-level requirement: the closures must be `Send + 'static`; `&'static PointsTo<u32>: Send` because
`PointsTo<u32>: Sync` (10.1); `Arc<PCell<u32>>: Send` because `PCell<T>: Send + Sync` (5.1).

**Sketch E -- reclaimable fractional sharing (composed from `frac_opt.rs:108-304`; not machine-checked)**
```rust
use vstd::resource::frac_opt::Frac;
proof fn fractions(tracked perm: PointsTo<u32>) -> (tracked out: PointsTo<u32>)
    ensures out == perm,
{
    let tracked mut f = Frac::<PointsTo<u32>>::new(perm);     // frac() == 1
    let tracked f2 = f.split();                               // 1/2 each, same id(), same resource()
    let tracked r1: &PointsTo<u32> = f.borrow();              // each holder can read
    let tracked r2: &PointsTo<u32> = f2.borrow();
    f.combine(f2);                                            // back to 1
    let tracked (p, _empty) = f.take_resource();              // requires frac() == 1
    p
}
```

### (iii) Map-shaped ghost resource from which the owner extracts exactly the entry for a computed key?

**Yes, three in-tree forms**, all proof-mode:
1. `[V]` Plain tracked map: `Map<K, Perm>::tracked_remove(tracked &mut self, key: K) -> (tracked v: V)`
   requires `old(self).dom().contains(key)`, ensures `v == old(self)[key]` and
   `*final(self) == old(self).remove(key)` (`map.rs:143-149`); `key` is an arbitrary spec value.
   Non-consuming forms: `tracked_borrow(key)`, `tracked_borrow_mut(key)` (`map.rs:152-166`).
   In-tree: `doubly_linked_xor.rs:231` (`self.perms.borrow_mut().tracked_remove(idx)`), `:172`
   (`tail_ptr.borrow_mut(Tracked(self.perms.tracked_borrow_mut(idx)))`), `cuckoo.rs:749`
   (`r = lock1x.rows.tracked_remove(h1x as nat);`).
2. `[V]` VerusSync storage: `#[sharding(storage_map)] storage: Map<nat, cell::PointsTo<T>>` with
   `withdraw storage -= [tail => let perm]` (`fifo.rs:48-49, 236`), `deposit storage += [tail => perm]`
   (`fifo.rs:292`); `MapToken::remove(key)` for collections of key/value tokens (`tokens.rs:434-448`).
   The underlying primitive is `StorageResource::withdraw` / `deposit` / `guard` (`trusted/protocol.rs:266-344`).
3. `[V]` Ghost-value maps with per-key ownership: `GhostSubmap::split_points_to(k)` / `split(s: Set<K>)` /
   `combine` and `GhostSubseq::split(n)` / `combine` (`resource/impls/map.rs:815-883`, `seq.rs:314-364`).
   These carry spec values `V`, not tracked permissions; they express "who may update key k of the
   authoritative map", and must be tied to memory by a separate invariant.

`[V]` Key types available for a "thread id": any spec type (`int`, `nat`, a ghost index). The run-time
`vstd::thread::ThreadId` is opaque (no integer view) (`thread.rs:142-145`).

**Sketch F -- exec element access through the entry at a computed key (composed from `map.rs:160-166`,
`pcell.rs:218-229`; idiom `doubly_linked_xor.rs:172`; not machine-checked)**
```rust
use vstd::cell::pcell::{PCell, PointsTo};

fn write_elem(cells: &Vec<PCell<u32>>, i: usize, v: u32,
              Tracked(perms): Tracked<&mut Map<int, PointsTo<u32>>>)
    requires
        i < cells.len(),
        old(perms).dom().contains(i as int),
        old(perms)[i as int].id() == cells[i as int].id(),
    ensures
        final(perms).dom() == old(perms).dom(),
        final(perms)[i as int].id() == old(perms)[i as int].id(),
        *final(perms)[i as int].value() == v,
        forall|j: int| j != i && old(perms).dom().contains(j) ==> final(perms)[j] == old(perms)[j],
{
    cells[i].write(Tracked(perms.tracked_borrow_mut(i as int)), v);
}
```

### (iv) Send/Sync for tracked permissions; can a tracked permission be moved into another thread; verified or trusted?

* `[V]` **Yes, it can be moved**: `Tracked<A>: Send` iff `A: Send` (`builtin/src/lib.rs:512-514`,
  tests `marker_traits.rs:416-419`), `PointsTo<T>: Send` iff `T: Send` (`marker_traits.rs:262-275, 293-296`),
  and `spawn` takes `F: Send + 'static` (`thread.rs:107-110`). In-tree: `count_to_two.rs:288-311`
  (two `Tracked<OneShotResource>` moved into closures and returned through `join()`), `fifo.rs:739`
  (a `Producer` holding `Tracked<...>` tokens moved into a thread).
* `[V]` **The boundary is type-checked, not SMT-verified**: Send/Sync obligations are discharged by
  rustc's trait solver on the ghost-preserving program (tests assert the rustc diagnostic "cannot be
  sent/shared between threads safely"); Verus drops `Send`/`Sync` bounds when building VIR
  (`rust_to_vir_base.rs:1689-1702`).
* `[V]` **What is trusted**: the marker structure of the primitive ghost types (`PhantomData`-based or
  explicit `unsafe impl` under `#[verifier::external]`, e.g. `pcell.rs:89-94`), the helper marker types in
  `builtin` (`lib.rs:974-1060`), and the `#[verifier::external_body]` wrappers `spawn`/`join`
  (`thread.rs:26, 106`). Verified code cannot write `unsafe impl Send/Sync`
  (`rust_to_vir_impl.rs:403-415`).
* `[V]` Thread-confined ghost state exists: `IsThread` is `!Send + !Sync` (`thread.rs:153-160`,
  `examples/thread.rs:19-31`); `LocalInvariant` is never `Sync` (`invariant.rs:171`).

**Sketch G -- move one entry of a permission map into a thread and get it back (composed from
`map.rs:143`, `thread.rs:107, 27`, `pcell.rs:218`; closure/`ensures` idiom from `count_to_two.rs:288-296`;
`&*arc` idiom from `fifo.rs:609`; not machine-checked)**
```rust
// cells: Arc<Vec<PCell<u32>>>,  perms: tracked Map<int, PointsTo<u32>>,  tid: usize  (tid < cells.len())
let tracked my = perms.tracked_remove(tid as int);            // proof-mode extraction at computed key
let cells2 = cells.clone();
let h = vstd::thread::spawn(
    move || -> (ret: Tracked<PointsTo<u32>>)
        ensures ret@.id() == cells2[tid as int].id(),
    {
        let tracked mut p = my;
        let cs = &*cells2;
        cs[tid].write(Tracked(&mut p), 7);
        Tracked(p)
    });
// later:  if let Ok(Tracked(p)) = h.join() { proof { perms.tracked_insert(tid as int, p); } }
```

### (v) Raw-pointer element access and per-element cells

**Raw pointers**
* `[V]` No `ptr.add` / `ptr.offset` / `ptr.sub` specification exists (2.4). The supported, tested idiom
  is strict-provenance address arithmetic: `base.with_addr(base.addr() + off) as *mut T`
  (Sketch A, `raw_ptrs.rs:405-406`); overflow-freedom comes from `allocate`'s
  `pt.0.addr() + size <= usize::MAX + 1` (`raw_ptr.rs:918`).
* `[V]` Provenance is an abstract ghost value carried by the pointer and by `PointsToRaw`; `into_typed`
  produces a `PointsTo` whose `ptr()` has the raw permission's provenance (`raw_ptr.rs:838-840`), and
  `ptr_ref/ptr_mut_write/...` require `perm.ptr() == ptr` including provenance. Exposed provenance:
  `expose_provenance` / `with_exposed_provenance` (`:731-756`).
* `[V]` Reads: `ptr_ref` needs `&PointsTo` and `is_init`; `ptr_mut_read` *moves out* (leaves `Uninit`)
  even for `Copy` types (`raw_ptr.rs:598-614`), so a non-destructive read of a `Copy` element is
  `*ptr_ref(p, Tracked(&perm))`. Writes: `ptr_mut_write` (no init requirement, does not drop).
* `[V]` No array-layout axiom (`size_of::<[T; N]>()`), no bridge from `&mut [T]` / `Vec<T>` to raw
  pointers (`as_mut_ptr`, `from_raw_parts` unspecified), no `&raw`, no `*p`, no int-to-ptr cast (2.4, 3).
* `[V]` Atomic access through a raw pointer with a `raw_ptr::PointsTo`: `PAtomicU32::from_ptr_{store,load,swap}`
  (`atomic.rs:511-608`), usable inside `open_atomic_invariant!`.

**Sketch H -- per-element write through a raw pointer (composed from `raw_ptr.rs:577-591, 651-687`; idiom
from Sketch A; not machine-checked)**
```rust
fn write_at(base: *mut u8, i: usize, v: u32, Tracked(p): Tracked<&mut PointsTo<u32>>)
    requires
        base.addr() + 4 * i + 4 <= usize::MAX + 1,
        old(p).ptr() == (base.with_addr((base.addr() + 4 * i) as usize) as *mut u32),
    ensures
        final(p).ptr() == old(p).ptr(),
        final(p).opt_value() == MemContents::Init(v),
{
    let q = base.with_addr(base.addr() + 4 * i) as *mut u32;
    ptr_mut_write(q, Tracked(p), v);
}
```

**Per-element cells (array of `PCell`)**
* `[V]` Supported and used in-tree: `Vec<PCell<T>>` with one `PointsTo<T>` per cell kept in a ghost
  `Map`/`IMap`/VerusSync storage keyed by index: `fifo.rs:463, 535-555` (`Vec<PCell<T>>`,
  `Map<nat, cell::PointsTo<T>>`), `cuckoo.rs:407, 364-371` (`Vec<pc::PCell<[..; WIDTH]>>`,
  `IMap<Row, RowStore>`). Each cell has its own `CellId`; `PointsTo::is_exclusive` gives distinctness of
  two permissions (`pcell.rs:118-122`). `PCell<T>` is always `Send + Sync`, so `Arc<Vec<PCell<T>>>` /
  `&[PCell<T>]` can be shared across threads; safety rests on who holds which `PointsTo`.
* `[V]` Construction is an exec loop pushing `PCell::new(..)` and inserting the returned permission into
  the ghost map (`fifo.rs:538-555`, `cuckoo.rs:467-508`). `PCell` is not `Copy`, so `[PCell::new(0).0; N]`
  is not available (array-fill requires `Copy`: `array.rs:140-151`,
  `rust_to_vir_expr.rs:2815-2819` "array-fill expression with non-copy type").
* `[V]` `CellId` has no arithmetic (`pcell.rs:33-37`): the relation "cell `i` of the vector has id
  `ids[i]`" must be carried explicitly (e.g. `cuckoo.rs:417`,
  `forall |i| 0 <= i < HEIGHT ==> self.matrix[i].id() == self.consts.cell_ids[i]`).
* `[V]` For a `PCell<[T; N]>` (one cell holding the whole array) element writes in-tree are done by
  copying the row out, modifying, and writing the whole row back (`cuckoo.rs:758-760`); `borrow_mut`
  (`pcell.rs:168`) would give `&mut [T; N]` for in-place element writes.

--------------------------------------------------------------------------------------------------

## 14. Trust classification of what was catalogued

| Item | Kind | Trusted? |
|---|---|---|
| `raw_ptr::PointsTo`/`PointsToRaw` proof rules (`is_nonnull`, `is_aligned`, `leak_contents`, `is_disjoint`, `split`, `join`, `into_typed`, `into_raw`) | `axiom fn` | yes |
| `ptr_mut_write/read/ref/mut_ref`, `allocate`, `deallocate`, `expose_provenance`, `with_exposed_provenance`, casts | `#[verifier::external_body]` exec | yes |
| `simple_pptr::PPtr` and its `PointsTo` | verified on `raw_ptr` | no (beyond the above) |
| `pcell::PCell::{new, borrow, borrow_mut, into_inner}`; `PointsTo::{is_exclusive, borrow, borrow_mut}` | external_body / `axiom fn` ("Trusted core ends here", `pcell.rs:198`) | yes |
| `pcell::PCell::{replace, write, read}`, all of `pcell_maybe_uninit`, `InvCell` | verified | no |
| `Map`/`IMap` `tracked_*` | `axiom fn` | yes |
| `Seq` `tracked_*` | verified `proof fn` | no (uses `tracked_swap` axiom) |
| `slice::tracked_borrow(_mut)`, `vec::tracked_borrow(_mut)_slice` | `axiom fn` | yes |
| `tracked_swap`, `tracked_static_mut_ref` | `axiom fn` | yes |
| `Shared<T>` | verified via VerusSync | macro output is trusted (`tokens.rs:8-11`) |
| `resource::trusted::{ra, protocol}` axioms | `axiom fn` (mostly mirrored in verus-belt) | yes |
| `resource::{pcm, algebra, storage_protocol, lib, combinators, impls}` incl. `Frac`, `FracGhost`, `GhostMap*`, `GhostSeq*`, `GhostVar*` | verified | no |
| VerusSync-generated tokens and exchange functions | generated | yes (`tokens.rs:8-11`) |
| `thread::spawn/join`, `thread_id`, `ghost_thread_id`, `IsThread::agrees` | external_body / axiom | yes |
| `<[T]>::split_at_mut`, `iter_mut`, ... | `assume_specification` | yes |
| Send/Sync marker impls | rustc auto traits + `#[verifier::external] unsafe impl` | yes |

`source/docs/guide/src/tcb.md:7-12` lists `assume`, `axiom fn`, `external_body`, `assume_specification`,
`#[verifier::external]` as the assumption mechanisms; there is a `--no-cheating` policy with
`#[verus::trusted]` (`source/rust_verify/src/no_cheating.rs:1-6`).

--------------------------------------------------------------------------------------------------

## 15. Explicit list of things NOT found in this tree

* No `ptr.add/offset/sub` spec; no `as_ptr/as_mut_ptr/from_raw_parts` spec (2.4).
* No typed array permission split/join (`PointsTo<[T; N]>` <-> N x `PointsTo<T>`), no slice permission
  type for raw pointers, no `PointsToBytes` (commented out, `raw_ptr.rs:150-155`).
* No array layout axiom (`size_of::<[T; N]>()`), no primitive alignment axioms (3).
* No library lemma `PointsToRaw` -> `Map<int, PointsTo<T>>` (user writes the recursion).
* No public `Seq::tracked_add` (6.3).
* No pointwise/function-space RA combinator (`K -> RA`) (8.4).
* No scoped threads / data-parallel primitives (`thread::scope`, rayon); `spawn` is `'static` only (10.4).
* No integer view of `ThreadId` (10.4); `ThreadShareable` is private (`thread.rs:217`).
* No `#[verifier::atomic]` non-atomic-memory accessors; plain `PCell`/raw-pointer reads and writes cannot
  be performed inside `open_atomic_invariant!` (10.5).
* No guide text for PCell/pointers beyond links: `interior_mutability.md:92-94` is a TODO;
  `pointers.md` / `complex_ownership.md` are stubs.
* No in-tree client of `Frac<T>` (7.3), of `slice::tracked_borrow(_mut)` (6.4), of
  `Map::tracked_borrow_mut_split` (grep), or of `Vec<Tracked<..>>` holding permissions (grep).
* `source/rust_verify/example` does not exist (0).

--------------------------------------------------------------------------------------------------

## Appendix A. Verbatim requires/ensures for the remaining permission-taking functions

(Bodies omitted. Copied from the files at the cited lines.)

### A.1 `source/vstd/simple_pptr.rs`

```rust
impl<V> PointsTo<V> {
    pub open spec fn pptr(&self) -> PPtr<V> { PPtr(self.addr(), PhantomData) }            // :222-224
    pub closed spec fn addr(self) -> usize                                                // :226
    pub closed spec fn mem_contents(&self) -> MemContents<V>                              // :246
    pub open spec fn is_init(&self) -> bool / is_uninit / value                           // :257-272

    pub proof fn is_nonnull(tracked &self)                                                // :275-280
        ensures self.addr() != 0,
    pub proof fn leak_contents(tracked &mut self)                                         // :285-292
        ensures
            final(self).pptr() == old(self).pptr(),
            final(self).is_uninit(),
    pub proof fn is_disjoint<S>(tracked &mut self, tracked other: &PointsTo<S>)           // :303-314
        requires
            size_of::<V>() != 0,
            size_of::<S>() != 0,
        ensures
            *old(self) == *final(self),
            final(self).addr() + size_of::<V>() <= other.addr() || other.addr() + size_of::<S>()
                <= final(self).addr(),
    pub proof fn is_distinct<S>(tracked &mut self, tracked other: &PointsTo<S>)           // :318-328
        requires size_of::<V>() != 0, size_of::<S>() != 0,
        ensures *old(self) == *final(self), final(self).addr() != other.addr(),
}

impl<V> PPtr<V> {
    pub fn addr(self) -> (u: usize)  ensures u == self.addr(),                             // :184-189
    pub fn from_addr(u: usize) -> (s: Self)  ensures u == s.addr(),                        // :203-208

    #[cfg(feature = "std")]
    pub fn empty() -> (pt: (PPtr<V>, Tracked<PointsTo<V>>))                                // :347-352
        ensures
            pt.1@.pptr() == pt.0,
            pt.1@.is_uninit(),
        opens_invariants none
    #[cfg(feature = "std")]
    pub fn new(v: V) -> (pt: (PPtr<V>, Tracked<PointsTo<V>>))                              // :397-402
        ensures
            pt.1@.pptr() == pt.0,
            pt.1@.mem_contents() == MemContents::Init(v),
        opens_invariants none
    pub fn free(self, Tracked(perm): Tracked<PointsTo<V>>)                                 // :413-418
        requires
            perm.pptr() == self,
            perm.is_uninit(),
        opens_invariants none
    pub fn into_inner(self, Tracked(perm): Tracked<PointsTo<V>>) -> (v: V)                 // :442-449
        requires
            perm.pptr() == self,
            perm.is_init(),
        ensures
            v == perm.value(),
        opens_invariants none
    pub fn put(self, Tracked(perm): Tracked<&mut PointsTo<V>>, v: V)                       // :462-471
        requires
            old(perm).pptr() == self,
            old(perm).mem_contents() == MemContents::Uninit::<V>,
        ensures
            final(perm).pptr() == old(perm).pptr(),
            final(perm).mem_contents() == MemContents::Init(v),
        opens_invariants none
        no_unwind
    pub fn take(self, Tracked(perm): Tracked<&mut PointsTo<V>>) -> (v: V)                  // :487-497
        requires
            old(perm).pptr() == self,
            old(perm).is_init(),
        ensures
            final(perm).pptr() == old(perm).pptr(),
            final(perm).mem_contents() == MemContents::Uninit::<V>,
            v == old(perm).value(),
        opens_invariants none
        no_unwind
    pub fn replace(self, Tracked(perm): Tracked<&mut PointsTo<V>>, in_v: V) -> (out_v: V)  // :508-518
        requires
            old(perm).pptr() == self,
            old(perm).is_init(),
        ensures
            final(perm).pptr() == old(perm).pptr(),
            final(perm).mem_contents() == MemContents::Init(in_v),
            out_v == old(perm).value(),
        opens_invariants none
        no_unwind
    pub fn borrow<'a>(self, Tracked(perm): Tracked<&'a PointsTo<V>>) -> (v: &'a V)         // :530-538
        requires
            perm.pptr() == self,
            perm.is_init(),
        ensures
            *v == perm.value(),
        opens_invariants none
        no_unwind
    pub fn borrow_mut<'a>(self, Tracked(perm): Tracked<&'a mut PointsTo<V>>) -> (v: &'a mut V)   // :548-559
        requires
            perm.pptr() == self,
            perm.is_init(),
        ensures
            final(perm).pptr() == self,
            final(perm).is_init(),
            *v == old(perm).value(),
            final(perm).value() == *final(v),
        opens_invariants none
        no_unwind
    pub fn write(self, Tracked(perm): Tracked<&mut PointsTo<V>>, in_v: V) where V: Copy     // :568-576
        requires
            old(perm).pptr() == self,
        ensures
            final(perm).pptr() == old(perm).pptr(),
            final(perm).mem_contents() == MemContents::Init(in_v),
        opens_invariants none
        no_unwind
    pub fn read(self, Tracked(perm): Tracked<&PointsTo<V>>) -> (out_v: V) where V: Copy     // :585-593
        requires
            perm.pptr() == self,
            perm.is_init(),
        ensures
            out_v == perm.value(),
        opens_invariants none
        no_unwind
}
```

### A.2 `source/vstd/cell/pcell_maybe_uninit.rs`

```rust
impl<V> PointsTo<V> {
    pub closed spec fn id(&self) -> CellId                                                 // :59-61
    pub closed spec fn mem_contents(&self) -> MemContents<V>                               // :64-66
    pub open spec fn is_init / is_uninit / value                                           // :70-87
    pub proof fn is_exclusive(tracked &mut self, tracked other: &PointsTo<V>)              // :90-96
    ensures
        *final(self) == *old(self),
        final(self).id() != other.id(),
}
impl<V> PCell<V> {
    pub closed spec fn id(&self) -> CellId                                                 // :101-103
    pub const fn empty() -> (pt: (PCell<V>, Tracked<PointsTo<V>>))                         // :107-114
        ensures
            pt.1@.id() == pt.0.id(),
            pt.1@.mem_contents() == MemContents::Uninit,
    pub const fn new(v: V) -> (pt: (PCell<V>, Tracked<PointsTo<V>>))                       // :117-124
        ensures
            pt.1@.id() == pt.0.id(),
            pt.1@.mem_contents() == MemContents::Init(v),
    pub fn put(&self, Tracked(perm): Tracked<&mut PointsTo<V>>, in_v: V)                   // :127-138
        requires
            old(perm).id() == self.id(),
            old(perm).mem_contents() == MemContents::Uninit,
        ensures
            final(perm).id() == self.id(),
            final(perm).mem_contents() == MemContents::Init(in_v),
        opens_invariants none
        no_unwind
    pub fn take(&self, Tracked(perm): Tracked<&mut PointsTo<V>>) -> (out_v: V)             // :141-155
        requires
            self.id() == old(perm).id(),
            old(perm).is_init(),
        ensures
            final(perm).id() == old(perm).id(),
            final(perm).mem_contents() == MemContents::Uninit,
            out_v == old(perm).value(),
        opens_invariants none
        no_unwind
    pub fn replace(&self, Tracked(perm): Tracked<&mut PointsTo<V>>, in_v: V) -> (out_v: V) // :158-172
        requires
            self.id() == old(perm).id(),
            old(perm).is_init(),
        ensures
            final(perm).id() == old(perm).id(),
            final(perm).mem_contents() == MemContents::Init(in_v),
            out_v == old(perm).value(),
        opens_invariants none
        no_unwind
    pub fn borrow<'a>(&'a self, Tracked(perm): Tracked<&'a PointsTo<V>>) -> (v: &'a V)     // :175-187
        requires
            self.id() == perm.id(),
            perm.is_init(),
        ensures
            *v == perm.value(),
        opens_invariants none
        no_unwind
    pub fn borrow_mut<'a>(&'a self, Tracked(perm): Tracked<&'a mut PointsTo<V>>) -> (v: &'a mut V)   // :190-205
        requires
            self.id() == perm.id(),
            perm.is_init(),
        ensures
            *v == old(perm).value(),
            final(perm).is_init(),
            final(perm).value() == *final(v),
            final(perm).id() == self.id(),
        opens_invariants none
        no_unwind
    pub fn into_inner(self, Tracked(perm): Tracked<PointsTo<V>>) -> (v: V)                 // :208-219
        requires
            self.id() == perm.id(),
            perm.is_init(),
        ensures
            v == perm.value(),
        opens_invariants none
        no_unwind
    pub fn write(&self, Tracked(perm): Tracked<&mut PointsTo<V>>, in_v: V)                 // :222-232
        requires
            self.id() == old(perm).id(),
        ensures
            final(perm).id() == old(perm).id(),
            final(perm).mem_contents() == MemContents::Init(in_v),
        opens_invariants none
        no_unwind
    pub fn read(&self, Tracked(perm): Tracked<&PointsTo<V>>) -> (out_v: V)                 // :235-246
        where V: Copy
        requires
            self.id() == perm.id(),
            perm.is_init(),
        returns
            perm.value()
        opens_invariants none
        no_unwind
}
```

### A.3 `source/vstd/cell/invcell.rs`

```rust
pub struct InvCell<T, Pred> {                                                               // :72-75
    pcell: PCell<T>,
    perm_inv: Tracked<LocalInvariant<(Pred, CellId), PointsTo<T>, InvCellPred>>,
}
pub open spec fn inv(&self, val: T) -> bool { self.predicate().predicate(val) }             // :101-103
pub fn new(val: T, Ghost(pred): Ghost<Pred>) -> (cell: Self)                                // :105-110
    requires pred.predicate(val),
    ensures cell.predicate() == pred,
pub fn set(&self, val: T)  requires self.inv(val),                                          // :116-118
pub fn replace(&self, val: T) -> (old_val: T)  requires self.inv(val),  ensures self.inv(old_val),   // :123-127
pub fn get(&self) -> (val: T)  where T: Copy  ensures self.inv(val),                        // :139-142
pub fn into_inner(self) -> (val: T)  ensures self.inv(val),                                 // :155-157
```

### A.4 `source/vstd/tokens.rs` -- token traits (verbatim)

```rust
pub trait ValueToken<Value> : Sized {                                                       // :41-53
    spec fn instance_id(&self) -> InstanceId;
    spec fn value(&self) -> Value;
    proof fn agree(tracked &self, tracked other: &Self)
        requires self.instance_id() == other.instance_id(),
        ensures self.value() == other.value();
    proof fn arbitrary() -> (tracked s: Self);
}
pub trait UniqueValueToken<Value> : ValueToken<Value> {                                     // :58-67
    proof fn unique(tracked &mut self, tracked other: &Self)
        ensures
            final(self).instance_id() != other.instance_id(),
            *final(self) == *old(self);
}
pub trait KeyValueToken<Key, Value> : Sized {                                               // :86-100
    spec fn instance_id(&self) -> InstanceId;
    spec fn key(&self) -> Key;
    spec fn value(&self) -> Value;
    proof fn agree(tracked &self, tracked other: &Self)
        requires self.instance_id() == other.instance_id(),
                 self.key() == other.key(),
        ensures self.value() == other.value();
    proof fn arbitrary() -> (tracked s: Self);
}
pub trait UniqueKeyValueToken<Key, Value> : KeyValueToken<Key, Value> {                     // :105-114
    proof fn unique(tracked &mut self, tracked other: &Self)
        ensures
            final(self).instance_id() != other.instance_id() || final(self).key() != other.key(),
            *final(self) == *old(self);
}
pub trait CountToken : Sized {                                                              // :126-154
    spec fn instance_id(&self) -> InstanceId;
    spec fn count(&self) -> nat;
    proof fn join(tracked &mut self, tracked other: Self)
        requires old(self).instance_id() == other.instance_id(),
        ensures final(self).instance_id() == old(self).instance_id(),
                final(self).count() == old(self).count() + other.count();
    proof fn split(tracked &mut self, count: nat) -> (tracked token: Self)
        requires count <= old(self).count()
        ensures final(self).instance_id() == old(self).instance_id(),
                final(self).count() == old(self).count() - count,
                token.instance_id() == old(self).instance_id(),
                token.count() == count;
    proof fn weaken_shared(tracked &self, count: nat) -> (tracked s: &Self)
        requires count <= self.count(),
        ensures s.instance_id() == self.instance_id(), s.count() == count;
    proof fn arbitrary() -> (tracked s: Self);
}
pub trait MonotonicCountToken : Sized { ... weaken(tracked &self, count: nat) -> (tracked s: Self) ... }   // :164-176
pub trait ElementToken<Element> : Sized { instance_id; element; arbitrary }                 // :198-205
pub trait UniqueElementToken<Element> : ElementToken<Element> {                             // :210-219
    proof fn unique(tracked &mut self, tracked other: &Self)
        ensures
            final(self).instance_id() == other.instance_id() ==> final(self).element() != other.element(),
            *final(self) == *old(self);
}
pub trait SimpleToken : Sized { instance_id; arbitrary }                                    // :231-237
pub trait UniqueSimpleToken : SimpleToken { unique(...) }                                   // :242-251
```
Strategy/trait table from the doc comments (`tokens.rs:31-35, 72-77, 118-120, 181-187, 224-227`):
`variable`/`option` -> `UniqueValueToken<V>`; `persistent_option` -> `ValueToken<V> + Copy`;
`map`/`imap` -> `UniqueKeyValueToken<K, V>`; `persistent_map`/`persistent_imap` -> `KeyValueToken + Copy`;
`count` -> `CountToken`; `persistent_count` -> `MonotonicCountToken + Copy`;
`set`/`iset` -> `UniqueElementToken<V>`; `persistent_set`/`persistent_iset` -> `ElementToken<V> + Copy`;
`multiset` -> `ElementToken<V>`; `bool` -> `UniqueSimpleToken`; `persistent_bool` -> `SimpleToken + Copy`.

### A.5 `source/vstd/invariant.rs` (outside my list; quoted because permissions are stored in invariants)

```rust
pub trait InvariantPredicate<K, V> { #[verifier::prophetic] spec fn inv(k: K, v: V) -> bool; }   // :54-57
// for both AtomicInvariant<K, V, Pred> and LocalInvariant<K, V, Pred>  (macro :173-270)
pub uninterp spec fn constant(&self) -> K;                                                        // :183
pub uninterp spec fn namespace(&self) -> int;                                                     // :187
pub open spec fn inv(&self, v: V) -> bool { Pred::inv(self.constant(), v) }                       // :199-201
pub axiom fn new(k: K, tracked v: V, ns: int) -> (tracked i: $invariant<K, V, Pred>)              // :208-213
    requires Pred::inv(k, v),
    ensures i.constant() == k, i.namespace() == ns;
pub axiom fn into_inner(tracked self) -> (tracked v: V)                                           // :263-265
    ensures self.inv(v),
    // AtomicInvariant only:  opens_invariants [ self.namespace() ]   (:272)
// open_atomic_invariant!(inv => id => { ... })   (:443-453)     open_local_invariant!(...)  (:497-)
```
