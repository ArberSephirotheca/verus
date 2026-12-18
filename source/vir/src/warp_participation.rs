//! Structural check for unambiguous participation in SIMT (GPU) kernels: WarpDRF Condition 2
//! in the complete-group configuration, for three nested groups of threads: the cluster of
//! thread blocks, the thread block and the warp.
//!
//! Functions carry roles, given by `#[verifier::warp(...)]` (the group is a warp),
//! `#[verifier::block(...)]` (the group is a thread block) or `#[verifier::cluster(...)]`
//! (the group is a cluster of thread blocks; a launch without clusters has clusters of one
//! block):
//!
//! - `primitive`: a trusted operation that must be executed by the complete group, for
//!   example `__syncwarp` and warp shuffles (`warp`), `__syncthreads` (`block`), or the
//!   cluster barrier (`cluster`);
//! - `convergent`: a function that may call primitives and convergent functions. It must
//!   itself be called by the complete group, and its body starts with that group together
//!   (a kernel body is `cluster(convergent)`: a launch starts all threads at its entry);
//! - `uniform`: a function whose result is the same in the whole group whenever the complete
//!   group calls it. What makes this true is the function's own precondition, so the
//!   obligation reaches the solver as an ordinary precondition check at each call;
//! - `primitive, uniform`: both, for example a guard that also advances shared ghost state.
//!
//! The pass itself proves nothing semantic. It tracks, along the SST of each function body,
//! how far control may have diverged: not at all (the whole cluster is together), between
//! blocks (the threads of each block are together), between warps (the lanes of each warp
//! are together), or between lanes. It checks:
//!
//! - R0 (containment): a call to a `primitive` or `convergent` function appears only in a
//!   `convergent` function, never inside a closure, never with a `dyn` type among its type
//!   arguments (the code that runs could differ between lanes), and such a function is never
//!   used as a function value. For a trait method the role is the one declared in the trait,
//!   so it is known at every call;
//! - R1 (guards): control diverges inside a branch or loop as far as its condition may differ
//!   between threads. A condition is uniform for a group if it is built from constants, pure
//!   operations, spec function calls, and variables that are only ever initialized (never
//!   mutated), under uniform control, from the result of a `uniform` function or from
//!   another uniform expression;
//! - R2 (early exits): after a `return`, `break` or `continue` that only some threads take,
//!   the rest of the enclosing blocks has diverged accordingly, and a loop that some threads
//!   can leave or cut short before others has diverged as a whole (its later iterations run
//!   with part of the group).
//!
//! A `warp` primitive or convergent function may be called where control has not diverged
//! between lanes; a `block` one where it has not diverged between warps; a `cluster` one only
//! where it has not diverged at all. Control reconverges at the end of a branch, after a
//! loop, and when a callee returns.
//!
//! The argument for these rules is an induction along the reference execution of the kernel:
//! at every program point that the pass considers uniform for a group, all threads of the
//! group are at that point in the same dynamic instance, and they agree on every variable the
//! pass considers uniform for the group. A primitive is called only at such points, so each
//! of its dynamic instances is executed by the complete group. The induction uses that every
//! thread terminates, so termination checking must not be switched off for kernel code.

use crate::ast::CallTarget as AstCallTarget;
use crate::ast::{
    CallTargetKind, ExprX, Fun, Function, FunctionKind, ImplPath, Krate, Label, LoopSource, Mode,
    Path, SimtLevel, TraitImpl, Typ, TypX, Typs, VirErr, WarpAttr,
};
use crate::ast_util::{fun_as_friendly_rust_name, path_as_friendly_rust_name};
use crate::ast_visitor::VisitorControlFlow;
use crate::context::Ctx;
use crate::messages::{Span, error};
use crate::sst::{CallTarget, Exp, ExpX, LocalDecl, LocalDeclKind, Stm, StmX, UniqueIdent};
use std::collections::{HashMap, HashSet};

/// How far control (or a value) may differ between the threads of a cluster
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Div {
    /// not at all: the same for every thread of the cluster
    Cluster,
    /// between blocks only: the same for every thread of a block
    Blocks,
    /// between warps only: the same for every lane of a warp
    Warps,
    /// between the lanes of a warp
    Lanes,
}

/// The divergence that a group of the given level tolerates
fn tolerated(level: SimtLevel) -> Div {
    match level {
        SimtLevel::Cluster => Div::Cluster,
        SimtLevel::Block => Div::Blocks,
        SimtLevel::Warp => Div::Warps,
    }
}

fn group_name(level: SimtLevel) -> &'static str {
    match level {
        SimtLevel::Cluster => "cluster",
        SimtLevel::Block => "block",
        SimtLevel::Warp => "warp",
    }
}

/// Why control has diverged at a program point
#[derive(Clone)]
enum Cause {
    /// inside a branch or loop guarded by this condition
    Guard(Span),
    /// after (or in a loop containing) this early exit; `guard` is the condition that makes
    /// only some threads take it
    Exit { exit: Span, guard: Option<Span> },
}

/// Divergence of control at a program point
#[derive(Clone)]
struct Ctl {
    div: Div,
    /// What raised `div` to its present value.
    /// None: this is how the function itself is entered.
    cause: Option<Cause>,
}

impl Ctl {
    fn raise(&self, div: Div, cause: impl FnOnce() -> Cause) -> Ctl {
        if div > self.div { Ctl { div, cause: Some(cause()) } } else { self.clone() }
    }

    fn guard(&self) -> Option<Span> {
        match &self.cause {
            Some(Cause::Guard(guard)) => Some(guard.clone()),
            Some(Cause::Exit { guard, .. }) => guard.clone(),
            None => None,
        }
    }
}

/// What the type arguments of a call leave open about the code the call runs
#[derive(Clone, Copy, PartialEq, Eq)]
enum Dispatch {
    /// nothing: every thread runs the same code
    Static,
    /// a `dyn` type: some call in the callee is dispatched at run time, on a value that may
    /// differ between threads
    Dyn,
    /// an associated type, which may stand for a `dyn` type where it is instantiated
    AssocType,
}

fn dispatch_of(typ_args: &Typs) -> Dispatch {
    let mut found = Dispatch::Static;
    for t in typ_args.iter() {
        let _ = crate::ast_visitor::typ_visitor_check(t, &mut |t: &Typ| -> Result<(), ()> {
            match &**t {
                TypX::Dyn(..) => {
                    found = Dispatch::Dyn;
                    Err(())
                }
                TypX::Projection { .. } => {
                    found = Dispatch::AssocType;
                    Ok(())
                }
                _ => Ok(()),
            }
        });
        if found == Dispatch::Dyn {
            break;
        }
    }
    found
}

/// An early exit that leaves the statement being visited
struct ExitRec {
    /// None: return from the function; Some(l): break or continue of loop l
    target: Option<Label>,
    span: Span,
    /// divergence of control at the exit
    ctl: Ctl,
}

/// The role of a function as seen by its callers:
/// for a method of a trait impl, the role declared in the trait
pub(crate) fn effective_role(
    lookup: &impl Fn(&Fun) -> Option<Function>,
    function: &Function,
) -> Option<WarpAttr> {
    match &function.x.kind {
        FunctionKind::TraitMethodImpl { method, .. }
        | FunctionKind::ForeignTraitMethodImpl { method, .. } => {
            lookup(method).and_then(|m| m.x.attrs.warp)
        }
        FunctionKind::Static | FunctionKind::TraitMethodDecl { .. } => function.x.attrs.warp,
    }
}

struct Checker<'a> {
    ctx: &'a Ctx,
    function: &'a Function,
    /// Some(level) if the function being checked is convergent
    convergent: Option<SimtLevel>,
    /// variables that are never mutated after initialization
    init_only: HashSet<UniqueIdent>,
    /// init-only variables with at least one initialization, all of them uniform so far,
    /// with the greatest divergence among their initializations (never `Div::Lanes`)
    var_div: HashMap<UniqueIdent, Div>,
    /// variables with some initialization or assignment that is not uniform (sticky)
    tainted_vars: HashSet<UniqueIdent>,
    /// loops that some threads may leave or cut short before others (by loop label id)
    loop_div: HashMap<usize, Ctl>,
    changed: bool,
    in_closure: u32,
    errors: Vec<VirErr>,
}

impl<'a> Checker<'a> {
    fn role(&self, fun: &Fun) -> Option<WarpAttr> {
        let lookup = |f: &Fun| self.ctx.func_map.get(f).cloned();
        self.ctx.func_map.get(fun).and_then(|f| effective_role(&lookup, f))
    }

    /// How far the value of a pure expression may differ between threads
    fn exp_div(&self, exp: &Exp) -> Div {
        let all = |es: &mut dyn Iterator<Item = &Exp>| {
            es.map(|e| self.exp_div(e)).max().unwrap_or(Div::Cluster)
        };
        match &exp.x {
            ExpX::Const(_) => Div::Cluster,
            ExpX::Var(x) if !self.tainted_vars.contains(x) => {
                self.var_div.get(x).copied().unwrap_or(Div::Lanes)
            }
            ExpX::Var(_) => Div::Lanes,
            ExpX::Unary(_, e) | ExpX::UnaryOpr(_, e) | ExpX::WithTriggers(_, e) => self.exp_div(e),
            ExpX::Binary(_, e1, e2) | ExpX::BinaryOpr(_, e1, e2) => {
                self.exp_div(e1).max(self.exp_div(e2))
            }
            ExpX::If(e1, e2, e3) => self.exp_div(e1).max(self.exp_div(e2)).max(self.exp_div(e3)),
            // spec functions are pure and deterministic
            ExpX::Call(_, _, es) | ExpX::ArrayLiteral(es) => all(&mut es.iter()),
            ExpX::Ctor(_, _, binders) => all(&mut binders.iter().map(|b| &b.a)),
            ExpX::StaticVar(_)
            | ExpX::VarLoc(_)
            | ExpX::VarAt(..)
            | ExpX::Loc(_)
            | ExpX::Old(..)
            | ExpX::CallLambda(..)
            | ExpX::NullaryOpr(_)
            | ExpX::Bind(..)
            | ExpX::ExecFnByName(_)
            | ExpX::Interp(_)
            | ExpX::FuelConst(_) => Div::Lanes,
        }
    }

    /// Record an initialization or assignment of `dest` with a value that may differ
    /// between threads as far as `div`
    fn init(&mut self, dest: &Exp, is_init: bool, div: Div) {
        match &dest.x {
            ExpX::VarLoc(x) if is_init && div < Div::Lanes && self.init_only.contains(x) => {
                if self.var_div.get(x).map_or(true, |old| div > *old) {
                    self.var_div.insert(x.clone(), div);
                    self.changed = true;
                }
            }
            _ => {
                if self.tainted_vars.insert(crate::sst_vars::get_loc_var(dest)) {
                    self.changed = true;
                }
            }
        }
    }

    fn raise_loop(&mut self, label: &Label, div: Div, cause: Cause) {
        if self.loop_div.get(&label.id).map_or(div > Div::Cluster, |old| div > old.div) {
            self.loop_div.insert(label.id, Ctl { div, cause: Some(cause) });
            self.changed = true;
        }
    }

    fn sensitive_call(
        &mut self,
        span: &Span,
        callee: &Fun,
        attr: &WarpAttr,
        typ_args: &Typs,
        ctl: &Ctl,
    ) {
        let name = fun_as_friendly_rust_name(callee);
        let group = group_name(attr.level);
        let what = if attr.primitive {
            format!("{group} primitive")
        } else {
            format!("{group}-convergent function")
        };
        let Some(own_level) = self.convergent else {
            self.errors.push(
                error(
                    span,
                    format!(
                        "call to {what} `{name}` in a function that is not marked `#[verifier::warp(convergent)]`, `#[verifier::block(convergent)]` or `#[verifier::cluster(convergent)]`"
                    ),
                )
                .secondary_label(&self.function.span, "this function is not marked convergent"),
            );
            return;
        };
        if self.in_closure > 0 {
            self.errors.push(error(span, format!("call to {what} `{name}` inside a closure")));
            return;
        }
        // The type arguments (the receiver type of a trait method, the instantiation of a
        // generic function) must pin down the code that runs.
        match dispatch_of(typ_args) {
            Dispatch::Static => {}
            Dispatch::Dyn => {
                self.errors.push(error(
                    span,
                    format!(
                        "call to {what} `{name}` through `dyn`: the function that is called may differ between threads"
                    ),
                ));
                return;
            }
            Dispatch::AssocType => {
                self.errors.push(error(
                    span,
                    format!(
                        "call to {what} `{name}` with an associated type among its type arguments: it may stand for a `dyn` type, so the function that is called may differ between threads"
                    ),
                ));
                return;
            }
        }
        if ctl.div <= tolerated(attr.level) {
            return;
        }
        // the threads that may be missing
        let missing = match ctl.div {
            Div::Lanes if attr.level == SimtLevel::Warp => "lanes",
            Div::Lanes => "threads",
            Div::Warps => "warps",
            Div::Blocks | Div::Cluster => "blocks",
        };
        let uniform = format!("{group}-uniform");
        let msg = format!("{what} `{name}` may execute with only part of its {group}");
        let err = error(span, msg);
        let err = match &ctl.cause {
            None => err.secondary_label(
                &self.function.span,
                format!(
                    "this function is only {}-convergent: it may be called by one {} at a time",
                    group_name(own_level),
                    group_name(own_level)
                ),
            ),
            Some(Cause::Guard(guard)) => err.secondary_label(
                guard,
                format!("this condition guards the call and is not known to be {uniform}"),
            ),
            Some(Cause::Exit { exit, guard }) => {
                let err = err.secondary_label(
                    exit,
                    format!("some {missing} may leave here before reaching the call"),
                );
                match guard {
                    Some(guard) => err.secondary_label(
                        guard,
                        format!("this condition guards the exit and is not known to be {uniform}"),
                    ),
                    None => err,
                }
            }
        };
        let err = if ctl.cause.is_some() {
            err.help(format!(
                "make the condition the result of a function marked `#[verifier::{group}(uniform)]`, whose precondition proves that the whole {group} agrees on it"
            ))
        } else {
            err
        };
        self.errors.push(err);
    }

    /// Visit a statement that starts with control diverged as far as `ctl`.
    /// Returns the early exits that leave the statement.
    fn visit(&mut self, stm: &Stm, ctl: &Ctl) -> Vec<ExitRec> {
        match &stm.x {
            StmX::Call { fun, resolved_method, typ_args, dest, body, .. } => {
                let mut result_div = Div::Lanes;
                if let CallTarget::Fun(f) = fun {
                    let attr = self
                        .role(f)
                        .or_else(|| resolved_method.as_ref().and_then(|(r, _)| self.role(r)));
                    if let Some(attr) = attr {
                        if attr.primitive || attr.convergent {
                            self.sensitive_call(&stm.span, f, &attr, typ_args, ctl);
                        }
                        // The result is the same for all threads that are together here
                        // and belong to one group of the function's level.
                        // (not if the callee is chosen at run time: two threads could then
                        // run two functions)
                        if attr.uniform
                            && ctl.div < Div::Lanes
                            && dispatch_of(typ_args) == Dispatch::Static
                        {
                            result_div = tolerated(attr.level).max(ctl.div);
                        }
                    }
                }
                // One destination per return value; each gets the divergence of the call.
                for dest in dest.iter() {
                    self.init(&dest.dest, dest.is_init, result_div);
                }
                match body {
                    Some(body) => self.visit(body, ctl),
                    None => vec![],
                }
            }
            StmX::Assign { lhs, rhs } => {
                let div = ctl.div.max(self.exp_div(rhs));
                self.init(&lhs.dest, lhs.is_init, div);
                vec![]
            }
            StmX::Return { .. } => {
                vec![ExitRec { target: None, span: stm.span.clone(), ctl: ctl.clone() }]
            }
            StmX::BreakOrContinue { label, is_break: _ } => {
                // A `continue` is treated like a `break`: threads that take it skip the rest
                // of the iteration, and whether they rejoin the others at the loop head is
                // not assumed.
                vec![ExitRec {
                    target: Some(label.clone()),
                    span: stm.span.clone(),
                    ctl: ctl.clone(),
                }]
            }
            StmX::If(cond, s1, s2) => {
                let inner = ctl.raise(self.exp_div(cond), || Cause::Guard(cond.span.clone()));
                let mut exits = self.visit(s1, &inner);
                if let Some(s2) = s2 {
                    exits.extend(self.visit(s2, &inner));
                }
                exits
            }
            StmX::Loop { label, cond, body, pre_stms, known_no_back_edge, .. } => {
                // statements evaluated once, before the loop
                let (ctl, mut exits) = self.visit_seq(pre_stms, ctl);
                // divergence found so far for the loop as a whole
                let mut inner = match self.loop_div.get(&label.id) {
                    Some(l) if l.div > ctl.div => l.clone(),
                    _ => ctl.clone(),
                };
                let mut inner_exits = vec![];
                if let Some((cond_stm, cond_exp)) = cond {
                    // The condition is evaluated at the head of every iteration by the
                    // threads that are still in the loop.
                    inner_exits.extend(self.visit(cond_stm, &inner));
                    let div = self.exp_div(cond_exp);
                    let cause = Cause::Guard(cond_exp.span.clone());
                    self.raise_loop(label, div, cause.clone());
                    inner = inner.raise(div, || cause);
                }
                inner_exits.extend(self.visit(body, &inner));
                for e in inner_exits.iter() {
                    // A labeled block is lowered to a loop without a back edge. Leaving it
                    // early only skips the rest of the block, which the sequence rule has
                    // already accounted for.
                    if *known_no_back_edge && e.target.as_ref() == Some(label) {
                        continue;
                    }
                    // some threads may leave the loop, or cut an iteration short, here
                    let cause = Cause::Exit { exit: e.span.clone(), guard: e.ctl.guard() };
                    self.raise_loop(label, e.ctl.div, cause);
                }
                // control reconverges after the loop
                inner_exits.retain(|e| e.target.as_ref() != Some(label));
                exits.extend(inner_exits);
                exits
            }
            StmX::Block(stms) => self.visit_seq(stms, ctl).1,
            StmX::OpenInvariant(s) => self.visit(s, ctl),
            // proof-only bodies: their exits do not leave them
            StmX::DeadEnd(s) | StmX::AssertQuery { body: s, .. } => {
                let _ = self.visit(s, ctl);
                vec![]
            }
            StmX::ClosureInner { body, .. } => {
                // a closure may be called anywhere
                self.in_closure += 1;
                let _ = self.visit(body, &Ctl { div: Div::Lanes, cause: None });
                self.in_closure -= 1;
                vec![]
            }
            StmX::Assert(..)
            | StmX::AssertBitVector { .. }
            | StmX::AssertCompute(..)
            | StmX::Assume(_)
            | StmX::Fuel(..)
            | StmX::RevealString(_)
            | StmX::RevealByteString(_)
            | StmX::Air(_) => vec![],
        }
    }

    /// Visit statements in sequence. After an early exit that only some threads take,
    /// the rest of the sequence has diverged accordingly.
    /// Returns the divergence at the end of the sequence and the exits that leave it.
    fn visit_seq(&mut self, stms: &Vec<Stm>, ctl: &Ctl) -> (Ctl, Vec<ExitRec>) {
        let mut ctl = ctl.clone();
        let mut exits = vec![];
        for s in stms.iter() {
            let es = self.visit(s, &ctl);
            for e in es.iter() {
                ctl = ctl.raise(e.ctl.div, || Cause::Exit {
                    exit: e.span.clone(),
                    guard: e.ctl.guard(),
                });
            }
            exits.extend(es);
        }
        (ctl, exits)
    }
}

/// Check one function body. Returns the findings (empty if the function conforms).
pub(crate) fn check_function(
    ctx: &Ctx,
    function: &Function,
    body: &Stm,
    local_decls: &Vec<LocalDecl>,
) -> Vec<VirErr> {
    let mut init_only = HashSet::new();
    for decl in local_decls.iter() {
        match decl.kind {
            LocalDeclKind::StmtLet { mutable: false }
            | LocalDeclKind::TempViaAssign
            | LocalDeclKind::StmCallArg { .. } => {
                init_only.insert(decl.ident.clone());
            }
            _ => {}
        }
    }
    let lookup = |f: &Fun| ctx.func_map.get(f).cloned();
    let convergent = effective_role(&lookup, function).filter(|a| a.convergent).map(|a| a.level);
    // A convergent function is entered by its complete group.
    // Any other function may be called by any subset of the threads.
    let entry = Ctl { div: convergent.map_or(Div::Lanes, tolerated), cause: None };
    let mut checker = Checker {
        ctx,
        function,
        convergent,
        init_only,
        var_div: HashMap::new(),
        tainted_vars: HashSet::new(),
        loop_div: HashMap::new(),
        changed: true,
        in_closure: 0,
        errors: vec![],
    };
    // Iterate until the divergence of loops and variables is stable. All three maps only
    // grow, so this terminates; a loop found divergent at its end makes its whole body
    // divergent on the next pass.
    while checker.changed {
        checker.changed = false;
        checker.errors.clear();
        let _ = checker.visit(body, &entry);
    }
    // R0: a function with a role cannot be used as a first-class value
    // (a call through the value would not be seen by the pass)
    let mut fn_values: Vec<(Span, Fun)> = vec![];
    let _ = crate::sst_visitor::map_exps_in_stm_visitor(body, &mut |e: &Exp| {
        if let ExpX::ExecFnByName(f) = &e.x {
            fn_values.push((e.span.clone(), f.clone()));
        }
        e.clone()
    });
    for (span, f) in fn_values {
        if checker.role(&f).is_some_and(|a| a.primitive || a.convergent) {
            let name = fun_as_friendly_rust_name(&f);
            checker.errors.push(error(
                &span,
                format!(
                    "`{name}` is a warp, block or cluster primitive or a convergent function and cannot be used as a function value"
                ),
            ));
        }
    }
    checker.errors
}

/// Every implementation of a convergent trait method must be code that Verus checks.
/// A caller that is generic over the trait only knows the role declared in the trait, so an
/// implementation that Verus ignores (marked external, or written outside `verus!`) would
/// run unchecked wherever the trait method may be called.
fn check_convergent_impls(krate: &Krate) -> Result<(), VirErr> {
    // convergent methods of each trait
    let mut convergent_methods: HashMap<Path, Vec<Fun>> = HashMap::new();
    for f in krate.functions.iter() {
        if let FunctionKind::TraitMethodDecl { trait_path, .. } = &f.x.kind {
            if f.x.attrs.warp.is_some_and(|a| a.convergent) {
                convergent_methods.entry(trait_path.clone()).or_default().push(f.x.name.clone());
            }
        }
    }
    if convergent_methods.is_empty() {
        return Ok(());
    }
    let mut implemented: HashSet<(Path, Fun)> = HashSet::new();
    for f in krate.functions.iter() {
        if let FunctionKind::TraitMethodImpl { method, impl_path, .. } = &f.x.kind {
            implemented.insert((impl_path.clone(), method.clone()));
        }
    }
    for imp in krate.trait_impls.iter() {
        let Some(methods) = convergent_methods.get(&imp.x.trait_path) else { continue };
        for method in methods.iter() {
            if !implemented.contains(&(imp.x.impl_path.clone(), method.clone())) {
                return Err(error(
                    &imp.span,
                    format!(
                        "this implementation of `{}` is not checked by Verus (it is marked external or written outside `verus!`), but `{}` is a convergent method: every implementation of it must be checked",
                        path_as_friendly_rust_name(&imp.x.trait_path),
                        fun_as_friendly_rust_name(method),
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Everything that a convergent function executes must be checked by Verus, including for
/// termination: the argument for the participation check assumes that every thread reaches
/// every primitive, and that no thread runs code the checks have not seen.
///
/// - Termination checking can be switched off for a function, a module, a crate or a loop;
///   none of these may apply to code reachable from a convergent function.
/// - A call through a trait (generic or `dyn`) may reach any implementation of the trait, so
///   every implementation must be code that Verus checks.
fn check_convergent_reach(krate: &Krate) -> Result<(), VirErr> {
    let funs: HashMap<Fun, Function> =
        krate.functions.iter().map(|f| (f.x.name.clone(), f.clone())).collect();
    let lookup = |f: &Fun| funs.get(f).cloned();
    // implementations of each trait method
    let mut impls: HashMap<Fun, Vec<Fun>> = HashMap::new();
    for f in krate.functions.iter() {
        if let FunctionKind::TraitMethodImpl { method, .. } = &f.x.kind {
            impls.entry(method.clone()).or_default().push(f.x.name.clone());
        }
    }
    // implementations of each trait that Verus should have checked, and what it has checked
    let mut trait_impls: HashMap<Path, Vec<&TraitImpl>> = HashMap::new();
    for imp in krate.trait_impls.iter() {
        // An impl that Verus was told to ignore is usually still recorded here (as
        // `auto_imported`), without functions for its methods.
        let from_rust = imp.x.impl_path.is_rust_std_path() || imp.x.impl_path.is_vstd_path();
        if !from_rust {
            trait_impls.entry(imp.x.trait_path.clone()).or_default().push(imp);
        }
    }
    let mut implemented: HashSet<(Path, Fun)> = HashSet::new();
    // the checked methods of each impl
    let mut impl_methods: HashMap<Path, Vec<Fun>> = HashMap::new();
    for f in krate.functions.iter() {
        if let FunctionKind::TraitMethodImpl { method, impl_path, .. } = &f.x.kind {
            implemented.insert((impl_path.clone(), method.clone()));
            impl_methods.entry(impl_path.clone()).or_default().push(f.x.name.clone());
        }
    }
    // the trait of each recorded impl, and the methods Verus knows of each trait
    let impl_trait: HashMap<&Path, &Path> =
        krate.trait_impls.iter().map(|i| (&i.x.impl_path, &i.x.trait_path)).collect();
    let trait_methods: HashMap<&Path, &Vec<Fun>> =
        krate.traits.iter().map(|t| (&t.x.name, &*t.x.methods)).collect();
    // (function, the convergent function that executes it, the call that reaches it)
    let mut work: Vec<(Fun, Fun, Option<Span>)> = vec![];
    for f in krate.functions.iter() {
        if f.x.mode == Mode::Exec && effective_role(&lookup, f).is_some_and(|a| a.convergent) {
            work.push((f.x.name.clone(), f.x.name.clone(), None));
        }
    }
    if !work.is_empty() {
        // A value can be dropped anywhere in the code of a kernel, and a drop is not a call
        // in VIR: treat every checked `Drop::drop` of a crate with kernels like kernel code.
        for f in krate.functions.iter() {
            if f.x.mode == Mode::Exec && f.x.attrs.is_drop {
                work.push((f.x.name.clone(), f.x.name.clone(), None));
            }
        }
    }
    let mut reached: HashSet<Fun> = HashSet::new();
    while let Some((name, root, call)) = work.pop() {
        if !reached.insert(name.clone()) {
            continue;
        }
        let Some(f) = funs.get(&name) else { continue };
        if f.x.mode != Mode::Exec {
            continue;
        }
        let root_name = fun_as_friendly_rust_name(&root);
        if f.x.attrs.exec_allows_no_decreases_clause || f.x.attrs.exec_assume_termination {
            let what = fun_as_friendly_rust_name(&name);
            return Err(match &call {
                None => error(
                    &f.span,
                    format!(
                        "termination checking cannot be switched off for `{what}`, which is kernel code (a convergent function, or a drop in a crate that has one): every thread must reach every primitive"
                    ),
                ),
                Some(span) => error(
                    span,
                    format!(
                        "call to `{what}`, which is not checked for termination, in code that the kernel code `{root_name}` executes"
                    ),
                )
                .secondary_label(&f.span, "termination checking is switched off for this function"),
            });
        }
        if let FunctionKind::TraitMethodImpl { inherit_body_from: Some(default), .. } = &f.x.kind {
            // an impl that does not override a default method runs the default body
            work.push((default.clone(), root.clone(), call.clone()));
        }
        let Some(body) = &f.x.body else { continue };
        let mut err: Option<VirErr> = None;
        crate::ast_visitor::expr_visitor_walk(body, &mut |e| {
            match &e.x {
                // (a labeled block is lowered to a loop that runs once)
                ExprX::Loop { assume_termination: true, source: LoopSource::Loop, .. }
                    if err.is_none() =>
                {
                    err = Some(error(
                        &e.span,
                        format!(
                            "the termination of this loop is assumed, but the kernel code `{root_name}` executes it: every thread must reach every primitive"
                        ),
                    ));
                }
                ExprX::ExecFnByName(f) => {
                    // a function value may be called wherever it flows
                    work.push((f.clone(), root.clone(), Some(e.span.clone())));
                }
                ExprX::Call {
                    target: AstCallTarget::Fun(kind, callee, _, impl_paths, _), ..
                } => {
                    let call = Some(e.span.clone());
                    // The impls that satisfy the callee's trait bounds may be called by it,
                    // so they must be checked code too.
                    for impl_path in impl_paths.iter() {
                        let ImplPath::TraitImplPath(p) = impl_path else { continue };
                        for m in impl_methods.get(p).into_iter().flatten() {
                            work.push((m.clone(), root.clone(), call.clone()));
                        }
                        if p.is_rust_std_path() || p.is_vstd_path() {
                            continue;
                        }
                        let methods = impl_trait.get(p).and_then(|t| trait_methods.get(*t));
                        for m in methods.into_iter().flat_map(|ms| ms.iter()) {
                            if err.is_none() && !implemented.contains(&(p.clone(), m.clone())) {
                                err = Some(error(
                                    &e.span,
                                    format!(
                                        "this call, in code that the kernel code `{root_name}` executes, relies on the trait implementation `{}`, whose method `{}` is not checked by Verus (the implementation is marked external or written outside `verus!`)",
                                        path_as_friendly_rust_name(p),
                                        fun_as_friendly_rust_name(m),
                                    ),
                                ));
                            }
                        }
                    }
                    match kind {
                        CallTargetKind::DynamicResolved { resolved, .. } => {
                            work.push((resolved.clone(), root.clone(), call));
                        }
                        CallTargetKind::Dynamic => {
                            // any implementation of the trait method may be the callee
                            let callee_kind = funs.get(callee).map(|f| &f.x.kind);
                            if let Some(FunctionKind::TraitMethodDecl { trait_path, .. }) =
                                callee_kind
                            {
                                for imp in trait_impls.get(trait_path).into_iter().flatten() {
                                    let key = (imp.x.impl_path.clone(), callee.clone());
                                    if err.is_none() && !implemented.contains(&key) {
                                        err = Some(
                                            error(
                                                &e.span,
                                                format!(
                                                    "call to trait method `{}` in code that the kernel code `{root_name}` executes, but an implementation of the trait is not checked by Verus (it is marked external or written outside `verus!`)",
                                                    fun_as_friendly_rust_name(callee),
                                                ),
                                            )
                                            .secondary_label(
                                                &imp.span,
                                                "this implementation is not checked by Verus",
                                            ),
                                        );
                                    }
                                }
                            }
                            for i in impls.get(callee).into_iter().flatten() {
                                work.push((i.clone(), root.clone(), call.clone()));
                            }
                            work.push((callee.clone(), root.clone(), call));
                        }
                        CallTargetKind::Static
                        | CallTargetKind::ProofFn(..)
                        | CallTargetKind::ExternalTraitDefault => {
                            work.push((callee.clone(), root.clone(), call));
                        }
                    }
                }
                _ => {}
            }
            VisitorControlFlow::Recurse
        });
        if let Some(err) = err {
            return Err(err);
        }
    }
    Ok(())
}

/// Verus drops some impls that it was told to ignore from its records (for example one
/// whose bounds mention a trait it does not know), although calls can still select them.
/// In a crate that uses the participation check, no call may rely on such an impl.
fn check_recorded_impls(krate: &Krate) -> Result<(), VirErr> {
    if !krate.functions.iter().any(|f| f.x.attrs.warp.is_some()) {
        return Ok(());
    }
    let recorded: HashSet<&Path> = krate.trait_impls.iter().map(|i| &i.x.impl_path).collect();
    // `v[i]` on a `Vec` is a call of vstd's function for it, and Verus gives that call a path
    // that names no implementation (rust_to_vir_expr.rs: "arbitrary impl_path"). No item of a
    // program has this path: it is not an identifier of Rust.
    let no_impl = crate::def::prefix_spec_fn_type(0);
    let index_of_a_vec = [
        crate::fun!(crate::ast::CrateId::Vstd => "std_specs", "vec"; "vec_index"),
        crate::fun!(crate::ast::CrateId::Vstd => "std_specs", "vec"; "vec_index_mut"),
    ];
    for f in krate.functions.iter() {
        let Some(body) = &f.x.body else { continue };
        let mut err: Option<VirErr> = None;
        crate::ast_visitor::expr_visitor_walk(body, &mut |e| {
            if let ExprX::Call { target: AstCallTarget::Fun(_, callee, _, impl_paths, _), .. } =
                &e.x
            {
                for impl_path in impl_paths.iter() {
                    if let ImplPath::TraitImplPath(p) = impl_path {
                        let from_rust = p.is_rust_std_path() || p.is_vstd_path();
                        let indexes_a_vec = *p == no_impl && index_of_a_vec.contains(callee);
                        if err.is_none() && !from_rust && !indexes_a_vec && !recorded.contains(p) {
                            err = Some(error(
                                &e.span,
                                format!(
                                    "this call relies on the trait implementation `{}`, which is not checked by Verus (it is marked external or written outside `verus!`)",
                                    path_as_friendly_rust_name(p),
                                ),
                            ));
                        }
                    }
                }
            }
            VisitorControlFlow::Recurse
        });
        if let Some(err) = err {
            return Err(err);
        }
    }
    Ok(())
}

/// Crate-level part of the participation check, on the VIR of the complete crate
pub(crate) fn check_krate(krate: &Krate) -> Result<(), VirErr> {
    check_convergent_impls(krate)?;
    check_recorded_impls(krate)?;
    check_convergent_reach(krate)
}
