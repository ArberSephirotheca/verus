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
//!
//! Exit status: 0, or 1 if a kernel was rejected, or 2 for a usage or parse error.

use std::process::ExitCode;
use verus_gpu_kernel::{Error, Items, analyse_items, export, preprocess};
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
    let commands = ["expand", "emit-protocol", "emit-cuda", "followed"];
    if args.len() != 3 || !commands.contains(&args[1].as_str()) {
        eprintln!(
            "usage: gpu-kernel expand FILE.rs\n       gpu-kernel emit-protocol FILE.rs\n       gpu-kernel emit-cuda FILE.rs\n       gpu-kernel followed FILE.rs\n       gpu-kernel capabilities"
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
