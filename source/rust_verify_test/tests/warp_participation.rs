#![feature(rustc_private)]
#[macro_use]
mod common;
use common::*;

// Tests for the structural participation check for SIMT kernels (vir/src/warp_participation.rs).
// The check is structural, so the device model below needs almost no specifications.
const LIB: &str = verus_code_str! {
    #[verifier::warp(primitive)]
    #[verifier::external_body]
    pub fn shfl(x: u32) -> u32 { unimplemented!() }

    #[verifier::warp(primitive)]
    #[verifier::external_body]
    pub fn sync_warp() { unimplemented!() }

    #[verifier::block(primitive)]
    #[verifier::external_body]
    pub fn sync_threads() { unimplemented!() }

    #[verifier::warp(uniform)]
    #[verifier::external_body]
    pub fn warp_uniform(c: bool) -> (r: bool) ensures r == c { unimplemented!() }

    #[verifier::block(uniform)]
    #[verifier::external_body]
    pub fn block_uniform(c: bool) -> (r: bool) ensures r == c { unimplemented!() }

    #[verifier::warp(primitive, uniform)]
    #[verifier::external_body]
    pub fn warp_guard(c: bool) -> (r: bool) ensures r == c { unimplemented!() }

    #[verifier::block(primitive, uniform)]
    #[verifier::external_body]
    pub fn block_guard(c: bool) -> (r: bool) ensures r == c { unimplemented!() }

    #[verifier::external_body]
    pub fn tid() -> u32 { unimplemented!() }
};

const PART_WARP: &str = "may execute with only part of its warp";
const PART_BLOCK: &str = "may execute with only part of its block";

// ---------------------------------------------------------------- accepted

test_verify_one_file! {
    #[test] straight_line LIB.to_string() + verus_code_str! {
        #[verifier::block(convergent)]
        fn k(x: u32) -> u32 {
            let v = shfl(x);
            sync_warp();
            sync_threads();
            shfl(v)
        }
    } => Ok(())
}

test_verify_one_file! {
    #[test] uniform_guards LIB.to_string() + verus_code_str! {
        #[verifier::block(convergent)]
        fn k(x: u32, n: u32) -> u32 {
            let mut v = x;
            if warp_uniform(n > 64) {
                v = shfl(v);
            }
            if block_uniform(n > 64) {
                sync_threads();
                v = shfl(v);
            }
            // a flag that is initialized once from a uniform result, combined with constants
            let g = warp_uniform(n > 32);
            if g && true {
                sync_warp();
            } else {
                v = shfl(v);
            }
            v
        }
    } => Ok(())
}

test_verify_one_file! {
    #[test] divergent_code_between_primitives LIB.to_string() + verus_code_str! {
        #[verifier::block(convergent)]
        fn k(x: u32) -> u32 {
            let mut v = shfl(x);
            // lane-dependent control without primitives; control reconverges after it
            if tid() < 16 {
                v = 1;
            } else {
                v = 2;
            }
            let mut i: u32 = 0;
            while i < tid() % 4
                invariant i <= 4
                decreases 4 - i
            {
                i = i + 1;
            }
            sync_warp();
            sync_threads();
            shfl(v)
        }
    } => Ok(())
}

test_verify_one_file! {
    #[test] uniform_loops LIB.to_string() + verus_code_str! {
        #[verifier::block(convergent)]
        fn k(x: u32, n: u32) -> u32 {
            let mut v = x;
            let mut i: u32 = 0;
            // the guard is evaluated in the loop condition by the threads still in the loop
            while warp_guard(i < n)
                invariant i <= n
                decreases n - i
            {
                v = shfl(v);
                sync_warp();
                i = i + 1;
            }
            let mut j: u32 = 0;
            while block_guard(j < n)
                invariant j <= n
                decreases n - j
            {
                sync_threads();
                v = shfl(v);
                j = j + 1;
            }
            // a `loop` with a uniform break
            let mut m: u32 = 0;
            loop
                invariant m <= n
                decreases n - m
            {
                if block_guard(m >= n) {
                    break;
                }
                sync_threads();
                m = m + 1;
            }
            v
        }
    } => Ok(())
}

test_verify_one_file! {
    #[test] uniform_early_return LIB.to_string() + verus_code_str! {
        #[verifier::block(convergent)]
        fn k(x: u32, n: u32) -> u32 {
            if block_uniform(n == 0) {
                return x;
            }
            sync_threads();
            shfl(x)
        }
    } => Ok(())
}

test_verify_one_file! {
    #[test] helpers LIB.to_string() + verus_code_str! {
        #[verifier::warp(convergent)]
        fn warp_helper(x: u32) -> u32 {
            let v = shfl(x);
            sync_warp();
            v
        }

        #[verifier::block(convergent)]
        fn block_helper() {
            sync_threads();
        }

        // no role: may diverge internally, cannot contain a primitive
        fn plain_helper(x: u32) -> u32 {
            if tid() < 16 {
                return 0;
            }
            x
        }

        #[verifier::block(convergent)]
        fn k(x: u32, n: u32) -> u32 {
            let a = plain_helper(x);
            let b = warp_helper(a);
            block_helper();
            if warp_uniform(n > 3) {
                // a warp-convergent function may be called where only warps differ
                warp_helper(b)
            } else {
                b
            }
        }
    } => Ok(())
}

test_verify_one_file! {
    #[test] trait_method_static_dispatch LIB.to_string() + verus_code_str! {
        trait Kernel {
            #[verifier::block(convergent)]
            fn body(&self, x: u32) -> u32;
        }

        struct K1;

        impl Kernel for K1 {
            fn body(&self, x: u32) -> u32 {
                sync_threads();
                shfl(x)
            }
        }

        // every thread calls the same implementation
        #[verifier::block(convergent)]
        fn run<K: Kernel>(k: &K, x: u32) -> u32 {
            k.body(x)
        }

        #[verifier::block(convergent)]
        fn run_k1(k: &K1, x: u32) -> u32 {
            k.body(x)
        }
    } => Ok(())
}

test_verify_one_file! {
    #[test] labeled_block LIB.to_string() + verus_code_str! {
        // a labeled block is lowered to a loop; it is not one
        #[verifier::block(convergent)]
        fn k(x: u32, n: u32) -> u32 {
            let v = 'a: {
                if block_uniform(n == 0) {
                    break 'a x;
                }
                shfl(x)
            };
            sync_threads();
            v
        }
    } => Ok(())
}

// ---------------------------------------------------------------- rejected: guards (R1)

test_verify_one_file! {
    #[test] primitive_under_lane_dependent_if LIB.to_string() + verus_code_str! {
        #[verifier::block(convergent)]
        fn k(x: u32) -> u32 {
            if tid() < 16 {
                shfl(x)
            } else {
                x
            }
        }
    } => Err(err) => assert_vir_error_msg(err, PART_WARP)
}

test_verify_one_file! {
    #[test] twin_sites LIB.to_string() + verus_code_str! {
        // the same number of events in every lane, but two instances of 16 lanes each
        #[verifier::block(convergent)]
        fn k() {
            if tid() < 16 {
                sync_warp();
            } else {
                sync_warp();
            }
        }
    } => Err(err) => assert_vir_error_msgs(err, &[PART_WARP, PART_WARP])
}

test_verify_one_file! {
    #[test] primitive_in_lane_dependent_loop LIB.to_string() + verus_code_str! {
        #[verifier::block(convergent)]
        fn k(x: u32) -> u32 {
            let bound: u32 = if tid() < 16 { 2 } else { 4 };
            let mut v = x;
            let mut i: u32 = 0;
            while i < bound
                invariant i <= bound
                decreases bound - i
            {
                v = shfl(v);
                i = i + 1;
            }
            v
        }
    } => Err(err) => assert_vir_error_msg(err, PART_WARP)
}

test_verify_one_file! {
    #[test] block_primitive_under_warp_uniform_guard LIB.to_string() + verus_code_str! {
        #[verifier::block(convergent)]
        fn k(n: u32) {
            if warp_uniform(n > 2) {
                sync_warp();
                sync_threads();
            }
        }
    } => Err(err) => assert_vir_error_msg(err, PART_BLOCK)
}

test_verify_one_file! {
    #[test] block_guard_under_warp_uniform_guard LIB.to_string() + verus_code_str! {
        #[verifier::block(convergent)]
        fn k(n: u32) {
            if warp_uniform(n > 2) {
                if block_guard(n > 3) {
                    sync_warp();
                }
            }
        }
    } => Err(err) => assert_vir_error_msg(err, PART_BLOCK)
}

test_verify_one_file! {
    #[test] block_primitive_in_warp_convergent_function LIB.to_string() + verus_code_str! {
        #[verifier::warp(convergent)]
        fn helper() {
            sync_warp();
            sync_threads();
        }
    } => Err(err) => assert_vir_error_msg(err, PART_BLOCK)
}

test_verify_one_file! {
    #[test] uniform_result_obtained_under_divergent_control LIB.to_string() + verus_code_str! {
        #[verifier::block(convergent)]
        fn k(n: u32) {
            let g = if tid() < 16 { warp_uniform(n > 2) } else { warp_uniform(n > 2) };
            if g {
                sync_warp();
            }
        }
    } => Err(err) => assert_vir_error_msg(err, PART_WARP)
}

test_verify_one_file! {
    #[test] deferred_initialization_is_not_uniform LIB.to_string() + verus_code_str! {
        // only a `let` with an initializer makes a uniform variable
        #[verifier::block(convergent)]
        fn k(n: u32) {
            let g;
            if block_uniform(n > 4) {
                g = warp_uniform(n > 2);
            } else {
                g = warp_uniform(n > 3);
            }
            if g {
                sync_warp();
            }
        }
    } => Err(err) => assert_vir_error_msg(err, PART_WARP)
}

test_verify_one_file! {
    #[test] lane_dependent_break_out_of_labeled_block LIB.to_string() + verus_code_str! {
        #[verifier::block(convergent)]
        fn k(x: u32) -> u32 {
            let v = 'a: {
                if tid() < 16 {
                    break 'a x;
                }
                shfl(x)
            };
            v
        }
    } => Err(err) => assert_vir_error_msg(err, PART_WARP)
}

test_verify_one_file! {
    #[test] uniform_result_through_dyn LIB.to_string() + verus_code_str! {
        trait Policy {
            #[verifier::warp(uniform)]
            fn enabled(&self) -> bool;
        }

        struct On;
        struct Off;

        impl Policy for On {
            fn enabled(&self) -> bool { true }
        }

        impl Policy for Off {
            fn enabled(&self) -> bool { false }
        }

        // the lane chooses the callee, so the result is not uniform
        #[verifier::block(convergent)]
        fn k(on: &On, off: &Off) {
            let p: &dyn Policy = if tid() < 16 { on } else { off };
            if p.enabled() {
                sync_warp();
            }
        }
    } => Err(err) => assert_vir_error_msg(err, PART_WARP)
}

test_verify_one_file! {
    #[test] mutable_flag_is_not_uniform LIB.to_string() + verus_code_str! {
        #[verifier::block(convergent)]
        fn k(n: u32) {
            let mut g = warp_uniform(n > 2);
            if tid() < 16 {
                g = !g;
            }
            if g {
                sync_warp();
            }
        }
    } => Err(err) => assert_vir_error_msg(err, PART_WARP)
}

test_verify_one_file! {
    #[test] convergent_function_under_lane_dependent_if LIB.to_string() + verus_code_str! {
        #[verifier::warp(convergent)]
        fn helper() {
            sync_warp();
        }

        #[verifier::block(convergent)]
        fn k() {
            if tid() < 16 {
                helper();
            }
        }
    } => Err(err) => assert_vir_error_msg(err, "warp-convergent function `test_crate::helper` may execute with only part of its warp")
}

test_verify_one_file_with_options! {
    #[test] for_loop_with_primitive ["vstd"] => LIB.to_string() + verus_code_str! {
        use vstd::prelude::*;

        // The exit of a `for` loop depends on an iterator, which the check does not treat as
        // uniform: use `while` with a guard.
        #[verifier::block(convergent)]
        fn k(x: u32) -> u32 {
            let mut v = x;
            for i in 0..4u32 {
                v = shfl(v);
            }
            v
        }
    } => Err(err) => assert_vir_error_msg(err, PART_WARP)
}

// ---------------------------------------------------------------- rejected: early exits (R2)

test_verify_one_file! {
    #[test] primitive_after_lane_dependent_return LIB.to_string() + verus_code_str! {
        #[verifier::block(convergent)]
        fn k(x: u32) -> u32 {
            if tid() >= 16 {
                return x;
            }
            shfl(x)
        }
    } => Err(err) => assert_vir_error_msg(err, PART_WARP)
}

test_verify_one_file! {
    #[test] block_primitive_after_warp_uniform_return LIB.to_string() + verus_code_str! {
        #[verifier::block(convergent)]
        fn k(n: u32) {
            if warp_uniform(n > 2) {
                return;
            }
            sync_warp();
            sync_threads();
        }
    } => Err(err) => assert_vir_error_msg(err, PART_BLOCK)
}

test_verify_one_file! {
    #[test] lane_dependent_break LIB.to_string() + verus_code_str! {
        #[verifier::block(convergent)]
        fn k(x: u32, n: u32) -> u32 {
            let mut v = x;
            let mut i: u32 = 0;
            while warp_guard(i < n)
                invariant i <= n
                decreases n - i
            {
                // lanes that leave here miss the shuffles of the later iterations
                if tid() == i {
                    break;
                }
                v = shfl(v);
                i = i + 1;
            }
            v
        }
    } => Err(err) => assert_any_vir_error_msg(err, PART_WARP)
}

test_verify_one_file! {
    #[test] lane_dependent_continue LIB.to_string() + verus_code_str! {
        #[verifier::block(convergent)]
        fn k(x: u32, n: u32) -> u32 {
            let mut v = x;
            let mut i: u32 = 0;
            while warp_guard(i < n)
                invariant i <= n
                decreases n - i
            {
                i = i + 1;
                if tid() == i {
                    continue;
                }
                v = shfl(v);
            }
            v
        }
    } => Err(err) => assert_any_vir_error_msg(err, PART_WARP)
}

test_verify_one_file! {
    #[test] lane_dependent_break_of_outer_loop LIB.to_string() + verus_code_str! {
        #[verifier::block(convergent)]
        fn k(n: u32) {
            let mut i: u32 = 0;
            'outer: while block_guard(i < n)
                invariant i <= n
                decreases n - i
            {
                sync_threads();
                let mut j: u32 = 0;
                while j < 4
                    invariant j <= 4
                    decreases 4 - j
                {
                    if tid() == j {
                        break 'outer;
                    }
                    j = j + 1;
                }
                i = i + 1;
            }
        }
    } => Err(err) => assert_any_vir_error_msg(err, PART_BLOCK)
}

// ---------------------------------------------------------------- rejected: containment (R0)

test_verify_one_file! {
    #[test] primitive_in_function_without_role LIB.to_string() + verus_code_str! {
        fn helper(x: u32) -> u32 {
            shfl(x)
        }
    } => Err(err) => assert_vir_error_msg(err, "in a function that is not marked")
}

test_verify_one_file_with_options! {
    #[test] primitive_in_closure ["vstd"] => LIB.to_string() + verus_code_str! {
        use vstd::prelude::*;

        #[verifier::block(convergent)]
        fn k() {
            let f = || {
                sync_warp();
            };
            f();
        }
    } => Err(err) => assert_vir_error_msg(err, "inside a closure")
}

test_verify_one_file_with_options! {
    #[test] convergent_function_as_value ["vstd"] => LIB.to_string() + verus_code_str! {
        use vstd::prelude::*;

        #[verifier::warp(convergent)]
        fn helper() {
            sync_warp();
        }

        fn apply<F: Fn() -> ()>(f: F)
            requires f.requires(()),
        {
            f()
        }

        #[verifier::block(convergent)]
        fn k() {
            if tid() < 16 {
                apply(helper);
            }
        }
    } => Err(err) => assert_vir_error_msg(err, "cannot be used as a function value")
}

test_verify_one_file! {
    #[test] trait_method_dyn_dispatch LIB.to_string() + verus_code_str! {
        trait Stage {
            #[verifier::warp(convergent)]
            fn run(&self);
        }

        struct A;
        struct B;

        impl Stage for A {
            fn run(&self) {
                sync_warp();
            }
        }

        impl Stage for B {
            fn run(&self) {
                sync_warp();
            }
        }

        // one call site at top level, but the callee is chosen by the lane
        #[verifier::block(convergent)]
        fn k(a: &A, b: &B) {
            let s: &dyn Stage = if tid() < 16 { a } else { b };
            s.run();
        }
    } => Err(err) => assert_vir_error_msg(err, "through `dyn`")
}

test_verify_one_file! {
    #[test] generic_function_instantiated_with_dyn LIB.to_string() + verus_code_str! {
        trait Stage {
            #[verifier::warp(convergent)]
            fn run(&self);
        }

        struct A;
        struct B;

        impl Stage for A {
            fn run(&self) {
                sync_warp();
            }
        }

        impl Stage for B {
            fn run(&self) {
                sync_warp();
            }
        }

        // the dispatch on `dyn` happens inside `relay`, which only sees a type parameter
        #[verifier::warp(convergent)]
        fn relay<T: Stage + ?Sized>(x: &T) {
            x.run();
        }

        #[verifier::block(convergent)]
        fn k(a: &A, b: &B) {
            let s: &dyn Stage = if tid() < 16 { a } else { b };
            relay(s);
        }
    } => Err(err) => assert_vir_error_msg(err, "through `dyn`")
}

test_verify_one_file! {
    #[test] dyn_behind_associated_type LIB.to_string() + verus_code_str! {
        trait Stage {
            #[verifier::warp(convergent)]
            fn run(&self);
        }

        struct A;
        struct B;

        impl Stage for A {
            fn run(&self) {
                sync_warp();
            }
        }

        impl Stage for B {
            fn run(&self) {
                sync_warp();
            }
        }

        trait Fam {
            type S: Stage + ?Sized;
        }

        struct F;

        impl Fam for F {
            type S = dyn Stage;
        }

        // no `dyn` type appears among the type arguments of any call
        #[verifier::warp(convergent)]
        fn relay<X: Fam>(x: &X::S) {
            x.run();
        }

        #[verifier::block(convergent)]
        fn k(a: &A, b: &B) {
            let s: &dyn Stage = if tid() < 16 { a } else { b };
            relay::<F>(s);
        }
    } => Err(err) => assert_vir_error_msg(err, "with an associated type among its type arguments")
}

test_verify_one_file! {
    #[test] trait_impl_cannot_add_role LIB.to_string() + verus_code_str! {
        trait Stepper {
            fn step(&self);
        }

        struct S;

        impl Stepper for S {
            #[verifier::warp(convergent)]
            fn step(&self) {
                sync_warp();
            }
        }
    } => Err(err) => assert_vir_error_msg(err, "must be declared on the method in the trait")
}

test_verify_one_file! {
    #[test] trait_impl_without_role_cannot_contain_primitive LIB.to_string() + verus_code_str! {
        trait Stepper {
            fn step(&self);
        }

        struct S;

        // a generic caller `fn relay<T: Stepper>(x: &T) { x.step() }` sees no role
        impl Stepper for S {
            fn step(&self) {
                sync_warp();
            }
        }
    } => Err(err) => assert_vir_error_msg(err, "in a function that is not marked")
}

// ---------------------------------------------------------------- attributes

test_verify_one_file! {
    #[test] role_on_spec_function verus_code! {
        #[verifier::warp(uniform)]
        spec fn f(x: int) -> int { x }
    } => Err(err) => assert_vir_error_msg(err, "can be used only on exec functions that are not async")
}

test_verify_one_file! {
    #[test] role_on_proof_function LIB.to_string() + verus_code_str! {
        // a ghost primitive could be called from places the check does not visit
        #[verifier::warp(primitive)]
        proof fn step() {
        }
    } => Err(err) => assert_vir_error_msg(err, "can be used only on exec functions that are not async")
}

test_verify_one_file_with_options! {
    #[test] role_on_async_function ["vstd"] => LIB.to_string() + verus_code_str! {
        use vstd::prelude::*;

        // the body of an async function runs where it is awaited, not where it is called
        #[verifier::warp(convergent)]
        async fn helper() {
            sync_warp();
        }
    } => Err(err) => assert_vir_error_msg(err, "can be used only on exec functions that are not async")
}

test_verify_one_file! {
    #[test] two_role_attributes verus_code! {
        #[verifier::warp(primitive)]
        #[verifier::warp(uniform)]
        #[verifier::external_body]
        fn f() -> bool { unimplemented!() }
    } => Err(err) => assert_vir_error_msg(err, "only one `warp`, `block` or `cluster` role attribute")
}

test_verify_one_file! {
    #[test] role_on_module verus_code! {
        #[verifier::block(convergent)]
        mod m {
            pub fn f() {}
        }
    } => Err(err) => assert_vir_error_msg(err, "can be used only on functions")
}

test_verify_one_file! {
    #[test] unknown_role verus_code! {
        #[verifier::warp(divergent)]
        fn f() {}
    } => Err(err) => assert_vir_error_msg(err, "expected `primitive`, `convergent`, `uniform` or `primitive, uniform` for `warp`")
}

test_verify_one_file! {
    #[test] convergent_cannot_be_combined verus_code! {
        #[verifier::block(convergent, uniform)]
        fn f() {}
    } => Err(err) => assert_vir_error_msg(err, "expected `primitive`, `convergent`, `uniform` or `primitive, uniform` for `block`")
}

test_verify_one_file_with_options! {
    #[test] trusted_roles_no_cheating ["--no-cheating"] => verus_code! {
        // kernel code cannot declare its own guard
        #[verifier::warp(uniform)]
        fn fake_uniform(c: bool) -> (r: bool)
            ensures r == c,
        {
            c
        }
    } => Err(err) => assert_vir_error_msg(err, "are not allowed with `--no-cheating` outside trusted code")
}

test_verify_one_file_with_options! {
    #[test] untrusted_impl_of_uniform_trait_method_no_cheating ["--no-cheating"] => verus_code! {
        #[verus::trusted]
        pub mod gpu {
            #[verifier::warp(primitive)]
            #[verifier::external_body]
            pub fn sync_warp() { unimplemented!() }

            #[verifier::external_body]
            pub fn tid() -> u32 { unimplemented!() }

            pub trait Policy {
                #[verifier::warp(uniform)]
                fn enabled(&self) -> bool;
            }
        }

        pub mod kernel {
            use crate::gpu::*;

            pub struct Mine;

            // the role comes from the trait; this implementation is not trusted
            impl Policy for Mine {
                fn enabled(&self) -> bool {
                    tid() < 16
                }
            }

            #[verifier::block(convergent)]
            pub fn k(m: &Mine) {
                if m.enabled() {
                    sync_warp();
                }
            }
        }
    } => Err(err) => assert_vir_error_msg(err, "are not allowed with `--no-cheating` outside trusted code")
}

test_verify_one_file_with_options! {
    #[test] termination_opt_out_no_cheating ["--no-cheating"] => verus_code! {
        #[verifier::exec_allows_no_decreases_clause]
        fn spin(t: u32) {
            while t < 16 {
            }
        }
    } => Err(err) => assert_vir_error_msg(err, "`#[verifier::exec_allows_no_decreases_clause]` not allowed with `--no-cheating`")
}

test_verify_one_file_with_options! {
    #[test] loop_assume_termination_no_cheating ["--no-cheating"] => verus_code! {
        fn spin(t: u32) {
            #[verifier::assume_termination]
            while t < 16 {
            }
        }
    } => Err(err) => assert_vir_error_msg(err, "`#[verifier::assume_termination]` on a loop not allowed with `--no-cheating`")
}

test_verify_one_file_with_options! {
    #[test] labeled_block_no_cheating ["--no-cheating"] => verus_code! {
        // lowered to a loop whose termination is assumed; not an assumption of the user
        fn f(x: u32) -> u32 {
            'a: {
                if x == 0 {
                    break 'a 1;
                }
                x
            }
        }
    } => Ok(())
}

test_verify_one_file_with_options! {
    #[test] external_trait_impl_no_cheating ["--no-cheating"] => verus_code! {
        trait Hook {
            fn call(&self) -> u32;
        }

        struct H;

        // verified generic code could run this through the trait
        #[verifier::external]
        impl Hook for H {
            fn call(&self) -> u32 {
                1
            }
        }
    } => Err(err) => assert_vir_error_msg(err, "`#[verifier::external]` on a trait implementation is not allowed with `--no-cheating`")
}

test_verify_one_file_with_options! {
    #[test] external_trait_impl_for_external_type_no_cheating ["--no-cheating"] => verus_code! {
        trait Hook {
            fn call(&self) -> u32;
        }

        // Verified code cannot use this type, so it cannot run the impl either.
        #[verifier::external]
        struct E;

        #[verifier::external]
        impl Hook for E {
            fn call(&self) -> u32 {
                1
            }
        }
    } => Ok(())
}

test_verify_one_file_with_options! {
    #[test] convergent_role_allowed_no_cheating ["--no-cheating"] => verus_code! {
        #[verifier::block(convergent)]
        fn k(x: u32) -> u32 {
            x
        }
    } => Ok(())
}

// ---------------------------------------------------------------- crate-level checks

const UNCHECKED_IMPL: &str = "is not checked by Verus";

test_verify_one_file! {
    #[test] external_impl_of_convergent_method LIB.to_string() + verus_code_str! {
        trait Kernel {
            #[verifier::block(convergent)]
            fn body(&self);
        }

        struct K;

        // A caller that is generic over `Kernel` would run this body unchecked.
        #[verifier::external]
        impl Kernel for K {
            fn body(&self) {
                if tid() < 16 {
                    sync_warp();
                } else {
                    sync_warp();
                }
            }
        }

        #[verifier::block(convergent)]
        fn run<T: Kernel>(k: &T) {
            k.body();
        }

        #[verifier::block(convergent)]
        fn go(k: &K) {
            run(k);
        }
    } => Err(err) => assert_vir_error_msg(err, UNCHECKED_IMPL)
}

test_verify_one_file! {
    #[test] impl_of_convergent_method_outside_verus_macro code! {
        use vstd::prelude::*;

        verus! {
            #[verifier::warp(primitive)]
            #[verifier::external_body]
            pub fn sync_warp() { unimplemented!() }

            #[verifier::external_body]
            pub fn tid() -> u32 { unimplemented!() }

            pub trait Kernel {
                #[verifier::block(convergent)]
                fn body(&self);
            }

            pub struct K;

            #[verifier::block(convergent)]
            pub fn run<T: Kernel>(k: &T) {
                k.body();
            }
        }

        impl Kernel for K {
            fn body(&self) {
                if tid() < 16 {
                    sync_warp();
                } else {
                    sync_warp();
                }
            }
        }
    } => Err(err) => assert_vir_error_msg(err, UNCHECKED_IMPL)
}

test_verify_one_file! {
    // `v[i]` on a `Vec` is a call that names no implementation; host code may index.
    #[test] index_of_a_vec_beside_kernel_code LIB.to_string() + verus_code_str! {
        use vstd::prelude::*;

        fn first(v: &Vec<u32>) -> (r: u32)
            requires
                v.len() >= 1,
            ensures
                r == v[0],
        {
            v[0]
        }

        fn of_rows(v: &Vec<Vec<u32>>) -> (r: u32)
            requires
                v.len() >= 2,
                v[1].len() >= 3,
            ensures
                r == v[1][2],
        {
            v[1][2]
        }

        #[verifier::block(convergent)]
        fn k() {
            sync_threads();
        }
    } => Ok(())
}

test_verify_one_file! {
    #[test] termination_switched_off_on_convergent_function LIB.to_string() + verus_code_str! {
        #[verifier::block(convergent)]
        #[verifier::exec_allows_no_decreases_clause]
        fn k() {
            let t = tid();
            // lanes 0..15 never reach the primitive
            while t < 16 {
            }
            sync_threads();
        }
    } => Err(err) => assert_vir_error_msg(err, "termination checking cannot be switched off for")
}

test_verify_one_file! {
    #[test] termination_switched_off_in_inherited_default_method LIB.to_string() + verus_code_str! {
        #[verifier::exec_allows_no_decreases_clause]
        fn spin(t: u32) {
            while t < 16 {
            }
        }

        trait Outer {
            fn go(&self, t: u32) {
                spin(t);
            }
        }

        struct S;

        // runs the default body
        impl Outer for S {
        }

        #[verifier::block(convergent)]
        fn k(s: &S) {
            s.go(tid());
            sync_warp();
        }
    } => Err(err) => assert_vir_error_msg(err, "which is not checked for termination")
}

test_verify_one_file_with_options! {
    #[test] termination_switched_off_behind_function_value ["vstd"] => LIB.to_string() + verus_code_str! {
        use vstd::prelude::*;

        #[verifier::exec_allows_no_decreases_clause]
        fn spin(t: u32) {
            while t < 16 {
            }
        }

        fn apply<F: Fn(u32) -> ()>(f: F, t: u32)
            requires f.requires((t,)),
        {
            f(t)
        }

        #[verifier::block(convergent)]
        fn k() {
            apply(spin, tid());
            sync_warp();
        }
    } => Err(err) => assert_vir_error_msg(err, "which is not checked for termination")
}

test_verify_one_file! {
    #[test] drop_that_may_not_terminate LIB.to_string() + verus_code_str! {
        struct Guard {
            t: u32,
        }

        // a drop is not a call; it can run for some lanes only, anywhere in a kernel
        impl Drop for Guard {
            #[verifier::exec_allows_no_decreases_clause]
            fn drop(&mut self)
                opens_invariants none
                no_unwind
            {
                while self.t < 16 {
                }
            }
        }

        #[verifier::block(convergent)]
        fn k() {
            let g = Guard { t: tid() };
            sync_warp();
        }
    } => Err(err) => assert_vir_error_msg(err, "termination checking cannot be switched off for")
}

test_verify_one_file! {
    #[test] termination_switched_off_in_callee LIB.to_string() + verus_code_str! {
        #[verifier::exec_allows_no_decreases_clause]
        fn spin(t: u32) {
            while t < 16 {
            }
        }

        fn helper(t: u32) {
            spin(t);
        }

        #[verifier::block(convergent)]
        fn k() {
            helper(tid());
            sync_warp();
        }
    } => Err(err) => assert_vir_error_msg(err, "which is not checked for termination")
}

test_verify_one_file! {
    #[test] loop_with_assumed_termination LIB.to_string() + verus_code_str! {
        fn helper(t: u32) {
            #[verifier::assume_termination]
            while t < 16 {
            }
        }

        #[verifier::block(convergent)]
        fn k() {
            helper(tid());
            sync_warp();
        }
    } => Err(err) => assert_vir_error_msg(err, "the termination of this loop is assumed")
}

test_verify_one_file! {
    #[test] termination_switched_off_elsewhere_is_fine LIB.to_string() + verus_code_str! {
        // not reachable from a convergent function
        #[verifier::exec_allows_no_decreases_clause]
        fn server_loop(t: u32) {
            while t < 16 {
            }
        }

        #[verifier::block(convergent)]
        fn k() {
            sync_warp();
        }
    } => Ok(())
}

// ---------------------------------------------------------------- the cluster level
// A cluster of thread blocks is a third group, above the block: `Cluster < Block < Warp`.
// A kernel body that may use the cluster barrier is `cluster(convergent)`.

const CLIB: &str = verus_code_str! {
    #[verifier::cluster(primitive)]
    #[verifier::external_body]
    pub fn sync_cluster() { unimplemented!() }

    #[verifier::cluster(uniform)]
    #[verifier::external_body]
    pub fn cluster_uniform(c: bool) -> (r: bool) ensures r == c { unimplemented!() }

    #[verifier::cluster(primitive, uniform)]
    #[verifier::external_body]
    pub fn cluster_guard(c: bool) -> (r: bool) ensures r == c { unimplemented!() }
};

const PART_CLUSTER: &str = "may execute with only part of its cluster";

test_verify_one_file! {
    #[test] cluster_straight_line LIB.to_string() + CLIB + verus_code_str! {
        #[verifier::cluster(convergent)]
        fn k(x: u32) -> u32 {
            let v = shfl(x);
            sync_warp();
            sync_threads();
            sync_cluster();
            shfl(v)
        }
    } => Ok(())
}

test_verify_one_file! {
    #[test] cluster_uniform_guards LIB.to_string() + CLIB + verus_code_str! {
        #[verifier::cluster(convergent)]
        fn k(x: u32, n: u32) -> u32 {
            let mut v = x;
            if cluster_uniform(n > 64) {
                sync_cluster();
                sync_threads();
                v = shfl(v);
            }
            // the blocks of a cluster may take different paths around block and warp primitives
            if block_uniform(n > 32) {
                sync_threads();
                v = shfl(v);
            }
            if warp_uniform(n > 16) {
                v = shfl(v);
            }
            let g = cluster_uniform(n > 8);
            if g {
                sync_cluster();
            }
            let mut i: u32 = 0;
            while cluster_guard(i < n)
                invariant i <= n
                decreases n - i
            {
                sync_cluster();
                sync_threads();
                i = i + 1;
            }
            v
        }
    } => Ok(())
}

test_verify_one_file! {
    #[test] cluster_uniform_result_under_block_divergence LIB.to_string() + CLIB + verus_code_str! {
        #[verifier::cluster(convergent)]
        fn k(n: u32) {
            if block_uniform(n > 2) {
                // only the blocks that are here evaluate it: the result is the same within
                // each of them
                let g = cluster_uniform(n > 4);
                if g {
                    sync_threads();
                }
            }
            sync_cluster();
        }
    } => Ok(())
}

test_verify_one_file! {
    #[test] blocks_leave_a_loop_at_different_times LIB.to_string() + CLIB + verus_code_str! {
        #[verifier::cluster(convergent)]
        fn k(n: u32) {
            let mut i: u32 = 0;
            while cluster_uniform(i < n)
                invariant i <= n
                decreases n - i
            {
                if block_uniform(i > 3) {
                    break;
                }
                sync_threads();
                i = i + 1;
            }
            // every block has left the loop: the cluster is together again
            sync_cluster();
        }
    } => Ok(())
}

test_verify_one_file! {
    #[test] block_convergent_helper_in_cluster_kernel LIB.to_string() + CLIB + verus_code_str! {
        #[verifier::block(convergent)]
        fn helper(x: u32) -> u32 {
            sync_threads();
            shfl(x)
        }

        #[verifier::cluster(convergent)]
        fn k(x: u32, n: u32) -> u32 {
            let mut v = helper(x);
            if block_uniform(n > 2) {
                v = helper(v);
            }
            sync_cluster();
            v
        }
    } => Ok(())
}

test_verify_one_file! {
    #[test] cluster_trait_method LIB.to_string() + CLIB + verus_code_str! {
        pub trait Kernel {
            #[verifier::cluster(convergent)]
            fn body(&self, n: u32);
        }

        pub struct A {}

        impl Kernel for A {
            fn body(&self, n: u32) {
                sync_cluster();
                if block_uniform(n > 2) {
                    sync_threads();
                }
                sync_cluster();
            }
        }
    } => Ok(())
}

test_verify_one_file! {
    #[test] cluster_primitive_under_block_uniform_guard LIB.to_string() + CLIB + verus_code_str! {
        #[verifier::cluster(convergent)]
        fn k(n: u32) {
            if block_uniform(n > 2) {
                sync_threads();
                sync_cluster();
            }
        }
    } => Err(err) => assert_vir_error_msg(err, PART_CLUSTER)
}

test_verify_one_file! {
    #[test] cluster_primitive_under_warp_uniform_guard LIB.to_string() + CLIB + verus_code_str! {
        #[verifier::cluster(convergent)]
        fn k(n: u32) {
            if warp_uniform(n > 2) {
                sync_cluster();
            }
        }
    } => Err(err) => assert_vir_error_msg(err, PART_CLUSTER)
}

test_verify_one_file! {
    #[test] cluster_primitive_under_thread_guard LIB.to_string() + CLIB + verus_code_str! {
        #[verifier::cluster(convergent)]
        fn k() {
            if tid() < 16 {
                sync_cluster();
            }
        }
    } => Err(err) => assert_vir_error_msg(err, PART_CLUSTER)
}

test_verify_one_file! {
    #[test] cluster_primitive_in_both_branches LIB.to_string() + CLIB + verus_code_str! {
        #[verifier::cluster(convergent)]
        fn k(n: u32) {
            // every block reaches one cluster barrier, but not the same one
            if block_uniform(n > 2) {
                sync_cluster();
            } else {
                sync_cluster();
            }
        }
    } => Err(err) => assert_vir_error_msgs(err, &[PART_CLUSTER, PART_CLUSTER])
}

test_verify_one_file! {
    #[test] cluster_guard_under_block_uniform_guard LIB.to_string() + CLIB + verus_code_str! {
        #[verifier::cluster(convergent)]
        fn k(n: u32) {
            if block_uniform(n > 2) {
                if cluster_guard(n > 4) {
                    sync_threads();
                }
            }
        }
    } => Err(err) => assert_vir_error_msg(err, PART_CLUSTER)
}

test_verify_one_file! {
    #[test] cluster_primitive_in_block_convergent_function LIB.to_string() + CLIB + verus_code_str! {
        #[verifier::block(convergent)]
        fn k() {
            sync_threads();
            sync_cluster();
        }
    } => Err(err) => assert_vir_error_msg(err, PART_CLUSTER)
}

test_verify_one_file! {
    #[test] cluster_primitive_in_warp_convergent_function LIB.to_string() + CLIB + verus_code_str! {
        #[verifier::warp(convergent)]
        fn k() {
            sync_warp();
            sync_cluster();
        }
    } => Err(err) => assert_vir_error_msg(err, PART_CLUSTER)
}

test_verify_one_file! {
    #[test] cluster_primitive_after_block_uniform_exit LIB.to_string() + CLIB + verus_code_str! {
        #[verifier::cluster(convergent)]
        fn k(n: u32) {
            if block_uniform(n > 2) {
                return;
            }
            // the blocks that stay are complete, the cluster is not
            sync_threads();
            sync_cluster();
        }
    } => Err(err) => assert_vir_error_msg(err, PART_CLUSTER)
}

test_verify_one_file! {
    #[test] cluster_primitive_in_block_uniform_loop LIB.to_string() + CLIB + verus_code_str! {
        #[verifier::cluster(convergent)]
        fn k(n: u32) {
            let mut i: u32 = 0;
            while block_guard(i < n)
                invariant i <= n
                decreases n - i
            {
                sync_threads();
                sync_cluster();
                i = i + 1;
            }
        }
    } => Err(err) => assert_vir_error_msg(err, PART_CLUSTER)
}

test_verify_one_file! {
    #[test] cluster_primitive_in_loop_that_blocks_leave_early LIB.to_string() + CLIB + verus_code_str! {
        #[verifier::cluster(convergent)]
        fn k(n: u32) {
            let mut i: u32 = 0;
            while cluster_uniform(i < n)
                invariant i <= n
                decreases n - i
            {
                // in a later iteration some blocks of the cluster are gone
                sync_cluster();
                if block_uniform(i > 3) {
                    break;
                }
                i = i + 1;
            }
        }
    } => Err(err) => assert_vir_error_msg(err, PART_CLUSTER)
}

test_verify_one_file! {
    #[test] cluster_convergent_helper_under_block_uniform_guard LIB.to_string() + CLIB + verus_code_str! {
        #[verifier::cluster(convergent)]
        fn helper() {
            sync_cluster();
        }

        #[verifier::cluster(convergent)]
        fn k(n: u32) {
            if block_uniform(n > 2) {
                helper();
            }
        }
    } => Err(err) => assert_vir_error_msg(err, "cluster-convergent function `test_crate::helper` may execute with only part of its cluster")
}

test_verify_one_file! {
    #[test] cluster_trait_method_impl_diverges LIB.to_string() + CLIB + verus_code_str! {
        pub trait Kernel {
            #[verifier::cluster(convergent)]
            fn body(&self, n: u32);
        }

        pub struct A {}

        impl Kernel for A {
            fn body(&self, n: u32) {
                if block_uniform(n > 2) {
                    sync_cluster();
                }
            }
        }
    } => Err(err) => assert_vir_error_msg(err, PART_CLUSTER)
}

test_verify_one_file! {
    #[test] unknown_role_cluster verus_code! {
        #[verifier::cluster(divergent)]
        fn f() {}
    } => Err(err) => assert_vir_error_msg(err, "expected `primitive`, `convergent`, `uniform` or `primitive, uniform` for `cluster`")
}

test_verify_one_file! {
    #[test] two_role_attributes_of_different_levels verus_code! {
        #[verifier::cluster(primitive)]
        #[verifier::block(uniform)]
        #[verifier::external_body]
        fn f() -> bool { unimplemented!() }
    } => Err(err) => assert_vir_error_msg(err, "only one `warp`, `block` or `cluster` role attribute")
}

test_verify_one_file! {
    #[test] cluster_role_on_spec_function verus_code! {
        #[verifier::cluster(uniform)]
        spec fn f() -> bool { true }
    } => Err(err) => assert_vir_error_msg(err, "can be used only on exec functions that are not async")
}

test_verify_one_file_with_options! {
    #[test] trusted_cluster_roles_no_cheating ["--no-cheating"] => verus_code! {
        // kernel code cannot declare its own cluster barrier
        #[verifier::cluster(primitive)]
        fn fake_barrier() {
        }
    } => Err(err) => assert_vir_error_msg(err, "are not allowed with `--no-cheating` outside trusted code")
}
