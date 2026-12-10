//! `gpu-kernel followed FILE.rs`, run as the program it is: what it prints, where, and its
//! exit status.

use std::path::PathBuf;
use std::process::Command;

/// `gpu-kernel COMMAND` on a file with the content `src`: exit status, stdout, stderr, and
/// the path the tool was given.
fn run(command: &str, file: &str, src: &str) -> (Option<i32>, String, String, String) {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(file);
    std::fs::write(&path, src).expect("the file is written");
    let out = Command::new(env!("CARGO_BIN_EXE_gpu-kernel"))
        .arg(command)
        .arg(&path)
        .output()
        .expect("the tool runs");
    let text = |bytes: Vec<u8>| String::from_utf8(bytes).expect("the tool prints text");
    (out.status.code(), text(out.stdout), text(out.stderr), path.display().to_string())
}

#[test]
fn one_line_for_every_kernel_in_the_order_of_the_file() {
    let src = "\
use vstd::prelude::*;

verus! {

kernel fn copy(x: &Buf, y: &Buf) {
    y[thread_idx()] = x[thread_idx()];
}

mod m {
    kernel fn with_warp_barrier(y: &Buf) {
        y[thread_idx()] = 1;
        sync_warp();
    }
}

kernel fn rounds(n: u32, y: &Buf) {
    for r in 0..n {
        y[thread_idx()] = 1;
        sync_threads();
    }
}

} // verus!

fn main() {}

verus! {

kernel fn fill(y: &Buf) {
    y[thread_idx()] = 7;
}

} // verus!
";
    let (status, stdout, stderr, _) = run("followed", "in_order.rs", src);
    assert_eq!(
        stdout,
        "\
copy followed
with_warp_barrier not-followed warp-barrier: a warp barrier (what a cell holds across one is not derived yet)
rounds followed; underived y barrier-count: a store to `y` in or after a loop with barriers (the number of block barriers is not a constant)
fill followed
"
    );
    assert_eq!(stderr, "");
    assert_eq!(status, Some(0));
}

#[test]
fn an_error_of_the_expansion_is_printed_as_by_expand_and_the_status_is_1() {
    // `contract` is rejected when its launch is written, after the inference (it has a
    // protocol: `emit-protocol` exits with 0 on this file); `uneven` by the inference.
    let src = "\
verus! {

kernel fn fine(y: &Buf) {
    y[thread_idx()] = 1;
}

kernel fn contract(y: &Buf)
    requires
        thread_idx() < 4,
{
    y[thread_idx()] = 1;
}

kernel fn uneven(y: &Buf) {
    if thread_idx() < 16 {
        sync_threads();
    }
}

kernel fn twice(y: &Buf) {
    y[thread_idx()] = 1;
    y[thread_idx()] = 2;
}

} // verus!
";
    let (status, stdout, stderr, path) = run("followed", "errors.rs", src);
    assert_eq!(status, Some(1));
    assert_eq!(
        stderr,
        format!(
            "{path}:9:9: error: the launch contract holds for a whole block; it cannot mention `thread_idx()`\n\
             {path}:15:8: error: this branch contains a barrier or a warp collective, so every thread of the block must take it the same way; its condition depends on the thread index\n"
        )
    );
    // the kernels that have an expansion have their lines
    assert_eq!(stdout, "fine followed\ntwice not-followed several-stores: two stores to `y`\n");

    let (expand_status, _, expand_stderr, _) = run("expand", "errors.rs", src);
    assert_eq!((status, &stderr), (expand_status, &expand_stderr));
}

#[test]
fn a_file_that_does_not_parse_is_status_2_as_for_the_other_commands() {
    let (status, stdout, stderr, path) =
        run("followed", "no_parse.rs", "verus! { kernel fn k(y: &Buf) { y[ } }");
    assert_eq!(status, Some(2));
    assert_eq!(stdout, "");
    assert!(stderr.starts_with(&format!("{path}:1:")) && stderr.contains(": error: "), "{stderr}");
}

#[test]
fn what_expand_rejects_has_no_protocol_either() {
    // the launch contract is rewritten by the expansion; the protocol does not contain it
    let src = "\
verus! {

kernel fn k(y: &Buf)
    requires
        thread_idx() < 4,
{
    y[thread_idx()] = 1;
}

} // verus!
";
    for command in ["expand", "emit-protocol", "followed"] {
        let (status, _, stderr, path) = run(command, "contract_of_a_thread.rs", src);
        assert_eq!(status, Some(1), "{}", command);
        assert_eq!(
            stderr,
            format!(
                "{}:5:9: error: the launch contract holds for a whole block; it cannot mention `thread_idx()`\n",
                path
            ),
            "{}",
            command
        );
    }
}
