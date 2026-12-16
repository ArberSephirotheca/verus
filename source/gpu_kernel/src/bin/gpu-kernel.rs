//! Command-line access to the kernel syntax, for reading what a kernel expands to and for
//! the conformance tools.
//!
//!   gpu-kernel expand FILE.rs          print FILE with every `kernel fn` expanded
//!   gpu-kernel emit-protocol FILE.rs   print the inferred protocols as JSON
//!   gpu-kernel emit-cuda FILE.rs       print every kernel as CUDA C (the twin given to
//!                                      the original faial-subgroup)
//!   gpu-kernel followed FILE.rs        print one line for every kernel, in the order of
//!                                      the file: `NAME followed` if its launch says what
//!                                      the kernel stores, or else
//!                                      `NAME not-followed CODE: SENTENCE`, with the code of
//!                                      the kind of reason (`values::Kind`) and the reason
//!                                      as the documentation of the launch has it. A
//!                                      rejected kernel has no line, and its errors are
//!                                      printed as by `expand`
//!   gpu-kernel capabilities            print what a kernel cannot contain yet, with the
//!                                      name under which each is rejected
//!   gpu-kernel same FILE.rs EXPANDED.rs
//!                                      the erasure check on a given text: for every kernel
//!                                      of FILE, does the executable code that EXPANDED has
//!                                      for it do what its body says? One line a kernel,
//!                                      `NAME same N` with the number of operations of the
//!                                      device that were compared, or the difference as an
//!                                      error. (`expand` runs the same check on what it
//!                                      prints; this is for a text from elsewhere.)
//!   gpu-kernel one-program FILE.rs [HOST.rs]
//!                                      whether FILE, which is compiled for the device and for
//!                                      the host, and HOST, which is compiled for the host, can
//!                                      be another program for one compiler than for the other
//!                                      (`one_program.rs`)
//!   gpu-kernel stores FILE.rs          print where the kernels store to a buffer they are given,
//!                                      as JSON (for `gpu/tools/unnoticed.py`)
//!   gpu-kernel contract FILE.rs        print the contracts of the traits of FILE, as JSON (for the same)
//!
//! Exit status: 0, or 1 if a kernel was rejected, or 2 for a usage or parse error.

use std::process::ExitCode;
use verus_gpu_kernel::{Error, Items, analyse_items, claims, export, preprocess};
use verus_syn::Item;

fn text(items: &[Item]) -> String {
    use quote::ToTokens;
    let mut ts = proc_macro2::TokenStream::new();
    for item in items {
        item.to_tokens(&mut ts);
    }
    verus_gpu_kernel::fmt::pretty(ts)
}

fn report(path: &str, errors: &[Error]) {
    for e in errors {
        let at = e.span.start();
        eprintln!("{}:{}:{}: error: {}", path, at.line, at.column + 1, e.msg);
    }
}

/// The items of every `verus!` block of the file, in order, with the other top-level items.
enum Part {
    Verus(Vec<Item>),
    Other(Item),
}

fn parts(path: &str, src: &str) -> Result<Vec<Part>, String> {
    let file = verus_syn::parse_file(src).map_err(|e| {
        let at = e.span().start();
        format!("{}:{}:{}: error: {}", path, at.line, at.column + 1, e)
    })?;
    let mut out = Vec::new();
    for item in file.items {
        match item {
            Item::Macro(m) if m.mac.path.is_ident("verus") => {
                let tokens = preprocess(m.mac.tokens.clone());
                let items = verus_syn::parse2::<Items>(tokens).map_err(|e| {
                    let at = e.span().start();
                    format!("{}:{}:{}: error: {}", path, at.line, at.column + 1, e)
                })?;
                out.push(Part::Verus(items.0));
            }
            other => out.push(Part::Other(other)),
        }
    }
    Ok(out)
}

/// The items of every `verus!` block of a file. The second value: was it read?
fn verus_items(path: &str) -> Option<Vec<Item>> {
    let src = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{}: {}", path, e);
            return None;
        }
    };
    match parts(path, &src) {
        Ok(parts) => Some(
            parts
                .into_iter()
                .flat_map(|p| match p {
                    Part::Verus(items) => items,
                    Part::Other(_) => Vec::new(),
                })
                .collect(),
        ),
        Err(e) => {
            eprintln!("{}", e);
            None
        }
    }
}

fn same(path: &str, expanded: &str) -> ExitCode {
    let (Some(written), Some(given)) = (verus_items(path), verus_items(expanded)) else {
        return ExitCode::from(2);
    };
    let mut failed = false;
    for k in verus_gpu_kernel::parse_items(&written) {
        match k.and_then(|k| verus_gpu_kernel::erase::check(&k, &given).map(|n| (k, n))) {
            Ok((k, n)) => println!("{} same {}", k.name, n),
            Err(errors) => {
                failed = true;
                report(path, &errors);
            }
        }
    }
    if failed { ExitCode::from(1) } else { ExitCode::SUCCESS }
}

fn one_program(paths: &[String]) -> ExitCode {
    let mut failed = false;
    for (n, path) in paths.iter().enumerate() {
        let tokens = std::fs::read_to_string(path)
            .map_err(|e| e.to_string())
            .and_then(|src| src.parse::<proc_macro2::TokenStream>().map_err(|e| e.to_string()));
        match tokens {
            Ok(tokens) => {
                let errors = verus_gpu_kernel::one_program::check(tokens, n == 0);
                failed |= !errors.is_empty();
                report(path, &errors);
            }
            Err(e) => {
                eprintln!("{}: {}", path, e);
                return ExitCode::from(2);
            }
        }
    }
    if failed { ExitCode::from(1) } else { ExitCode::SUCCESS }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 2 && args[1] == "capabilities" {
        println!(
            "What a kernel cannot contain yet. Each is rejected with an error that names it.\n"
        );
        for m in verus_gpu_kernel::kernel::Missing::ALL {
            println!("{:<22}{}", m.name(), m.what());
        }
        return ExitCode::SUCCESS;
    }
    if args.len() == 4 && args[1] == "same" {
        return same(&args[2], &args[3]);
    }
    if (args.len() == 3 || args.len() == 4) && args[1] == "one-program" {
        return one_program(&args[2..]);
    }
    let commands = ["expand", "emit-protocol", "emit-cuda", "followed", "stores", "contract"];
    if args.len() != 3 || !commands.contains(&args[1].as_str()) {
        eprintln!(
            "usage: gpu-kernel expand FILE.rs\n       gpu-kernel emit-protocol FILE.rs\n       gpu-kernel emit-cuda FILE.rs\n       gpu-kernel followed FILE.rs\n       gpu-kernel same FILE.rs EXPANDED.rs\n       gpu-kernel one-program FILE.rs [HOST.rs]\n       gpu-kernel stores FILE.rs\n       gpu-kernel contract FILE.rs\n       gpu-kernel capabilities"
        );
        return ExitCode::from(2);
    }
    let (cmd, path) = (args[1].as_str(), args[2].as_str());
    let src = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{}: {}", path, e);
            return ExitCode::from(2);
        }
    };
    let parts = match parts(path, &src) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("{}", e);
            return ExitCode::from(2);
        }
    };
    let mut failed = false;
    match cmd {
        "expand" => {
            let mut out = String::new();
            for part in parts {
                match part {
                    Part::Other(item) => {
                        out.push_str(&text(&[item]));
                    }
                    Part::Verus(items) => {
                        let (tokens, errors) = verus_gpu_kernel::expand_stream(items);
                        if !errors.is_empty() {
                            failed = true;
                            report(path, &errors);
                        }
                        out.push_str("\nverus! {\n\n");
                        out.push_str(&verus_gpu_kernel::fmt::pretty(tokens));
                        out.push_str("\n} // verus!\n");
                    }
                }
            }
            print!("{}", out);
        }
        "emit-cuda" => {
            let mut first = true;
            for part in parts {
                if let Part::Verus(items) = part {
                    for k in verus_gpu_kernel::parse_items(&items) {
                        match k.and_then(|k| verus_gpu_kernel::cuda::emit(&k)) {
                            Ok(text) => {
                                if !first {
                                    println!();
                                }
                                first = false;
                                print!("{}", text);
                            }
                            Err(errors) => {
                                failed = true;
                                report(path, &errors);
                            }
                        }
                    }
                }
            }
        }
        "stores" => {
            let mut found = Vec::new();
            for part in parts {
                if let Part::Verus(items) = part {
                    for k in verus_gpu_kernel::parse_items(&items) {
                        match k {
                            Ok(k) => found.extend(claims::stores(&k)),
                            Err(errors) => {
                                failed = true;
                                report(path, &errors);
                            }
                        }
                    }
                }
            }
            print!("{}", claims::stores_json(&found));
        }
        "contract" => {
            let mut found = Vec::new();
            for part in parts {
                if let Part::Verus(items) = part {
                    match claims::methods(&items) {
                        Ok(m) => found.extend(m),
                        Err(e) => {
                            failed = true;
                            eprintln!("{}: {}", path, e);
                        }
                    }
                }
            }
            print!("{}", claims::methods_json(&found));
        }
        "followed" => {
            for part in parts {
                if let Part::Verus(items) = part {
                    for k in verus_gpu_kernel::followed_items(&items) {
                        match k {
                            Ok(line) => println!("{}", line),
                            Err(errors) => {
                                failed = true;
                                report(path, &errors);
                            }
                        }
                    }
                }
            }
        }
        _ => {
            let mut kernels = Vec::new();
            for part in parts {
                if let Part::Verus(items) = part {
                    for a in analyse_items(&items) {
                        match a {
                            Ok(a) => kernels.push(export::kernel(&a.kernel, &a.inferred.protocol)),
                            Err(errors) => {
                                failed = true;
                                report(path, &errors);
                            }
                        }
                    }
                }
            }
            print!("{}", export::document(&kernels));
        }
    }
    if failed { ExitCode::from(1) } else { ExitCode::SUCCESS }
}
