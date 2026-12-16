//! The inferred protocol as JSON (`gpu-kernel emit-protocol`), format `verus-gpu-protocol`
//! version 1 (read by `gpu/tools/events.py`). Expressions use the node shapes of
//! faial-subgroup's `faial-protocol` export, so that one evaluator reads both.
//! A site of an asynchronous copy has one more field, `until`: the copy is in flight over the
//! block phases `block_phase ..= until`, and its `warp_phase` means nothing.

use crate::infer::{Mode, Protocol, Sched};
use crate::kernel::{Kernel, ParamKind};
use crate::sym::{self, Sym};
use std::fmt::Write;

pub(crate) fn string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn sched(items: &[Sched], p: &Protocol, out: &mut String) {
    let var = |v: usize| p.binders[v].name.clone();
    out.push('[');
    for (n, it) in items.iter().enumerate() {
        if n > 0 {
            out.push_str(", ");
        }
        match it {
            Sched::Ev(ev) => {
                let _ = write!(out, "{{\"kind\": \"{}\"}}", ev.json());
            }
            Sched::If { cond, guarded, then, els } => {
                let _ = write!(
                    out,
                    "{{\"kind\": \"if\", \"guarded\": {}, \"cond\": {}, \"then\": ",
                    guarded,
                    sym::json(cond, &var)
                );
                sched(then, p, out);
                out.push_str(", \"else\": ");
                sched(els, p, out);
                out.push('}');
            }
            Sched::Loop { binder, lo, trips, guarded, per_iter, body } => {
                let _ = write!(
                    out,
                    "{{\"kind\": \"loop\", \"guarded\": {}, \"var\": {}, \"lower\": {}, \"trips\": {}, \"events_per_iteration\": {}, \"body\": ",
                    guarded,
                    string(&p.binders[*binder].name),
                    sym::json(lo, &var),
                    sym::json(trips, &var),
                    per_iter
                );
                sched(body, p, out);
                out.push('}');
            }
        }
    }
    out.push(']');
}

fn opt(s: &Option<Sym>, var: &dyn Fn(usize) -> String) -> String {
    match s {
        Some(s) => sym::json(s, var),
        None => "null".to_string(),
    }
}

/// One kernel entry.
pub fn kernel(k: &Kernel, p: &Protocol) -> String {
    let var = |v: usize| p.binders[v].name.clone();
    let mut out = String::new();
    let _ = write!(out, "{{\n  \"name\": {},\n  \"params\": [", string(&k.name.to_string()));
    let mut first = true;
    for param in &k.params {
        if let ParamKind::Scalar(ty) = &param.kind {
            if !first {
                out.push_str(", ");
            }
            first = false;
            let ty = ty.map(|t| t.name().to_string()).unwrap_or_else(|| "?".to_string());
            let _ = write!(
                out,
                "{{\"name\": {}, \"type\": {}}}",
                string(&param.name.to_string()),
                string(&ty)
            );
        }
    }
    out.push_str("],\n  \"buffers\": [");
    let mut first = true;
    for param in &k.params {
        if param.kind == ParamKind::Buf {
            if !first {
                out.push_str(", ");
            }
            first = false;
            let _ = write!(
                out,
                "{{\"name\": {}, \"shared\": false, \"len\": null}}",
                string(&param.name.to_string())
            );
        }
    }
    for s in &k.shared {
        if !first {
            out.push_str(", ");
        }
        first = false;
        let _ = write!(
            out,
            "{{\"name\": {}, \"shared\": true, \"len\": {}}}",
            string(&s.name.to_string()),
            s.len
        );
    }
    out.push_str("],\n  \"sites\": [");
    for (n, s) in p.sites.iter().enumerate() {
        out.push_str(if n > 0 { ",\n    " } else { "\n    " });
        let _ = write!(
            out,
            "{{\"id\": {}, \"mode\": \"{}\", \"buffer\": {}, \"index\": {}, \"guard\": [",
            s.id,
            if s.mode == Mode::Write { "write" } else { "read" },
            string(&s.buf),
            opt(&s.index, &var)
        );
        for (m, g) in s.guards.iter().enumerate() {
            if m > 0 {
                out.push_str(", ");
            }
            out.push_str(&sym::json(g, &var));
        }
        out.push_str("], \"binders\": [");
        for (m, b) in s.binders.iter().enumerate() {
            if m > 0 {
                out.push_str(", ");
            }
            let binder = &p.binders[*b];
            let _ = write!(
                out,
                "{{\"name\": {}, \"lower\": {}, \"upper\": {}}}",
                string(&binder.name),
                opt(&binder.lo, &var),
                opt(&binder.hi.clone().or(binder.below.clone()), &var)
            );
        }
        let _ = write!(
            out,
            "], \"block_phase\": {}, \"warp_phase\": {}",
            sym::json(&s.bp, &var),
            sym::json(&s.wp, &var)
        );
        if let Some(until) = &s.until {
            let _ = write!(out, ", \"until\": {}", sym::json(until, &var));
        }
        let _ = write!(out, ", \"line\": {}}}", s.span.start().line);
    }
    out.push_str("\n  ],\n  \"block_events\": ");
    sched(&p.block, p, &mut out);
    out.push_str(",\n  \"warp_events\": ");
    sched(&p.warp, p, &mut out);
    out.push_str("\n}");
    out
}

/// The whole document.
pub fn document(kernels: &[String]) -> String {
    format!(
        "{{\"format\": \"verus-gpu-protocol\", \"version\": 1, \"kernels\": [\n{}\n]}}\n",
        kernels.join(",\n")
    )
}
