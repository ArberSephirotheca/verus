#!/usr/bin/env python3
"""Run a protocol on a small concrete launch, list its access events, compare two protocols.

usage:
    events.py faial PROTOCOL.json --block-dim B [--grid-dim G] [--param NAME=VALUE ...] [--kernel NAME]
    events.py port  PROTOCOL.json --block-dim B [--grid-dim G] [--param NAME=VALUE ...] [--kernel NAME]
        -> a sorted JSON list of events on stdout
    events.py diff --faial A.json --port B.json --block-dim B [--grid-dim G] [--param NAME=VALUE ...]
                   [--kernel NAME]
        -> {"equal": true, "events": N} and exit status 0, or what each side has alone (at most 20
           events per side) and exit status 1
    events.py --self-test
    further options of the three commands:
        --interpret-calls   faial-protocol: compute the calls min, max and divUp (see below)
        --max-steps N       refuse a run of more than N loop iterations and events (default 2000000)

Exit status 2 is an error (message on stderr): unreadable input, a kernel parameter without a
value, a construct this tool does not handle, a failure of this tool. Warnings go to stderr and
change nothing.

An event is [block, thread, block_phase, buffer, index, mode]:
    block, thread   blockIdx.x and threadIdx.x. Launches are one-dimensional: the y and z indices are
                    0 and blockDim.y = blockDim.z = gridDim.y = gridDim.z = 1.
    block_phase     how many __syncthreads() that thread has executed before the access
    buffer          the array's name
    index           an integer; "?" when the index is not a known value; for an access with several
                    dimensions the components joined by commas ("3,4", "?,0"; "" for none)
    mode            "read" or "write" (faial's third mode, "atomic", is passed through as "atomic")

Two input formats.

faial-protocol version 1: what `faial-drf --export-protocol FILE` writes (faial-subgroup,
documentation/protocol-json.md). The `code` of the kernel entry whose `level` is "block" is
interpreted once per (block, thread), sequentially, with C semantics where the export carries them:
    - an operator with `signed: false` works modulo 2**N, N being the width of its operands (a
      variable's type, a `convert`, a `read`; at least 32 bits). When no operand says its width,
      the result is kept if it is the same under every width (0 <= r < 2**32) and unknown if not.
      A signed operator is not wrapped (overflow is undefined in C); signed `/` and `%` truncate
      towards zero as C does.
    - `convert` wraps to the scalar's width and signedness (bool: 0 or 1; float: unknown).
    - a loop starts at `lower` (`direction` increase) or `upper` (decrease) and adds, multiplies,
      subtracts or divides by the step while the value stays within the inclusive bounds; an
      iteration whose `cond` is false is skipped. `where` is not used to enumerate (for a countdown
      with a stride, and for a multiplicative loop that does not start at a power of the base, it
      describes other values than the C loop takes); a warning is printed when a value the loop
      takes contradicts it.
    - a `read` (the value a load yields) of an array to which the kernel has no write or atomic
      access anywhere is the cell's value in the MEMORY IMAGE of the launch (below); its `version`
      is not looked at. A `read` of any other array is an unknown value, and so is a `read` of
      type float: this tool does not compute with floats.
    - unknown values: a variable bound by `decl`, any other variable that is neither a kernel
      parameter nor a launch variable, a `read` of an array the kernel writes or of type float, a `call`, an
      `atomic_result`, `thread_unif`,
      `pred`, a conversion to float, a division by zero, an out-of-range shift. An index that
      depends on one is "?". A condition that depends on one may hold: both branches of an `if` are
      run and a loop iteration is run. A loop whose bounds or step are unknown runs its body once
      with the loop variable unknown.
      With --interpret-calls the calls min(a, b), max(a, b) and divUp(a, b) are computed instead,
      as faial's own registry defines them (protocols/lib/functions.ml: its analysis rewrites
      them; the export still shows them as calls).
    - a variable is looked up by name: the innermost enclosing `loop` or `decl`, then the launch
      (threadIdx.x, blockDim.x, ...), then --param for a kernel parameter. A kernel parameter that
      is needed and has no --param value is an error that names it.
    - `sync` with `syncthreads: true` is a barrier; other `sync` statements are skipped. A barrier
      under a condition that may or may not hold leaves several possible phases, and an access is
      then listed once per possible phase. A barrier inside a loop whose bounds are unknown is an
      error (the number of barriers has no bound).
    - `pre` is not checked against the launch.
  The export has the launch shape applied (blockDim.x is a number in it, blockIdx.x is 0 when the
  grid has one block), so --block-dim and --grid-dim must be the ones faial-drf was run with; a
  mismatch is an error.

verus-gpu-protocol version 1: what `gpu-kernel emit-protocol` writes (source/gpu_kernel/src/export.rs).
Expressions are over mathematical integers: nodes var, num, binary, unary, if and, for conditions,
bool, rel, and, or, not; no `signed` field and no `convert`; `div` and `mod` are Euclidean; and
{"kind": "call", "name": "wrapping_add" | "wrapping_sub" | "wrapping_mul" | "min" | "max",
"bits": 32 | 64, "args": [a, b]} where the wrapping ones reduce modulo 2**bits; and
{"kind": "load", "array": NAME, "index": e}, the value loaded from a cell of a buffer the kernel
never stores to: the cell's value in the memory image of the launch. A site gives one
event for every assignment of its `binders` (lower <= name < upper, outermost first) under which
every `guard` holds: phase `block_phase`, index `index` ("?" when null). `warp_phase`,
`block_events` and `warp_events` are not read. A site with an `until` is one side of an
asynchronous copy, in flight over the phases `block_phase` to `until`: the other format has
nothing to compare it with, so a document with such a site is an error here.
    - a `load` with a `scope` ("block" or "warp", with `block_phase` and, for "warp", `warp_phase`)
      is the value loaded from a cell that the kernel may store to at another time, named for the
      phase in which it is loaded. It is an unknown value here, as a `read` of an array the kernel
      writes is for the other format, and the rules are the same: an index that depends on one is
      "?"; a guard that depends on one may hold, so the site is listed; a binder whose bounds
      depend on one gives the site once with the binder unknown; and when `block_phase` chooses
      between values by a condition that depends on one, the site is listed once per value. A
      `block_phase` that depends on an unknown value in any other way is an error.
    - floats. {"kind": "float-rel", "op": "lt", "lhs": f, "rhs": f} is the device's comparison of
      two float values and {"kind": "float-bits", "arg": f} is the bits of one, an integer. A float
      value f is {"kind": "float", "form": F, "args": [..]} with F "literal" (and `text`),
      "parameter" (and `name`), "of-bits" (one argument, an integer: the float with these bits) or
      "op" (and `op`, the operation's name in the model; its arguments are floats), or an `if`
      between two of them. This tool does not compute with floats, as for the other format: a
      comparison is a condition that may hold and the bits are an unknown value, by the rules above.
    - 16-bit floats. {"kind": "float-bf16", "arg": f} is the BF16 pattern of a float value, an
      integer that is unknown here like its bits, and the float form "of-bf16" (one argument, an
      integer) is the float that a pattern stands for. {"kind": "pack16", "lhs": a, "rhs": b} is
      the word with two 16-bit elements, `a` in the lower half: it is computed.

The memory image. Both formats can name a value loaded from an array the kernel never writes
(`read`, `load`), and their indices, conditions and loop bounds may depend on it. To compare them
on a concrete launch, such a cell is given a value: memory_image(array, index, block_dim,
grid_dim), a fixed pseudo-random number in 0 .. MEMORY_VALUES-1 that depends on nothing else. It
stands for one arbitrary content of the memory, the same for both sides; the launches of a case
differ in their dimensions and so see different contents.

From Python:
    import events
    config = events.Config(block_dim=4, grid_dim=1, params={"n": 8})   # also: kernel, interpret_calls,
    events.faial_events(doc, config)      # sorted list of tuples      #       max_steps
    events.port_events(doc, config)
    events.diff(faial_doc, port_doc, config)    # {"equal": True, "events": N} or the differences
A plain dict with the same keys works as `config` too, but only a Config shows the warnings (they
are appended to config.warnings). events.EventsError is raised for what the command line reports
as an error.
"""
import argparse
import json
import os
import sys
import zlib

FAIAL_FORMAT = "faial-protocol"
PORT_FORMAT = "verus-gpu-protocol"
VERSION = 1
DEFAULT_MAX_STEPS = 2000000   # loop iterations plus events of one run; a larger launch is refused
DIFF_LISTING_CAP = 20
MEMORY_VALUES = 5             # a cell of the memory image holds 0 .. MEMORY_VALUES-1


def memory_image(array, index, block_dim, grid_dim):
    """The value of cell `index` (a list of integers) of `array` in the memory image of the launch."""
    key = "%s[%s]@%d,%d" % (array, ",".join(str(i) for i in index), block_dim, grid_dim)
    return zlib.crc32(key.encode("utf-8")) % MEMORY_VALUES


def _written_arrays(code, out):
    """The arrays a faial-protocol code tree has a write or atomic access to."""
    if isinstance(code, list):
        for s in code:
            _written_arrays(s, out)
    elif isinstance(code, dict):
        if code.get("kind") == "access" and code.get("mode") != "read":
            out.add(code.get("array"))
        for key in ("then", "else", "body"):
            if key in code:
                _written_arrays(code[key], out)
    return out


class EventsError(Exception):
    """Input this tool cannot run: malformed, unsupported, or missing a parameter value."""


class _Unknown(object):
    def __repr__(self):
        return "?"


UNKNOWN = _Unknown()


class Config(object):
    """A concrete one-dimensional launch: blockDim.x, gridDim.x and the kernel parameters."""

    def __init__(self, block_dim, grid_dim=1, params=None, kernel=None, interpret_calls=False,
                 max_steps=DEFAULT_MAX_STEPS):
        for what, value in (("block_dim", block_dim), ("grid_dim", grid_dim), ("max_steps", max_steps)):
            if not _is_int(value) or value < 1:
                raise EventsError("%s must be a positive integer, not %r" % (what, value))
        self.block_dim = block_dim
        self.grid_dim = grid_dim
        self.params = dict(params or {})
        for name, value in self.params.items():
            if not _is_int(value):
                raise EventsError("parameter '%s' must be an integer, not %r" % (name, value))
            if name in _runtime(1, 1, 0, 0):
                raise EventsError("'%s' is a launch variable: use block_dim / grid_dim" % name)
        self.kernel = kernel
        # False (the default): every `call` of a faial-protocol is an unknown value. True: min, max
        # and divUp with two arguments are computed as faial's own registry defines them
        # (protocols/lib/functions.ml), which is what its analysis does with them.
        self.interpret_calls = bool(interpret_calls)
        self.max_steps = max_steps
        self.warnings = []

    @staticmethod
    def of(config):
        if isinstance(config, Config):
            return config
        try:
            return Config(**dict(config))
        except TypeError as e:
            raise EventsError("bad launch configuration: %s" % e)


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _runtime(block_dim, grid_dim, block, thread):
    return {"threadIdx.x": thread, "threadIdx.y": 0, "threadIdx.z": 0,
            "blockIdx.x": block, "blockIdx.y": 0, "blockIdx.z": 0,
            "blockDim.x": block_dim, "blockDim.y": 1, "blockDim.z": 1,
            "gridDim.x": grid_dim, "gridDim.y": 1, "gridDim.z": 1}


def _field(node, key, what):
    if not isinstance(node, dict):
        raise EventsError("%s: expected an object, found %s" % (what, json.dumps(node)[:60]))
    if key not in node:
        raise EventsError("%s: no '%s' in %s" % (what, key, json.dumps(node)[:120]))
    return node[key]


def _kind(node, what):
    return _field(node, "kind", what)


def _document(doc, fmt):
    if not isinstance(doc, dict) or doc.get("format") != fmt:
        found = doc.get("format") if isinstance(doc, dict) else type(doc).__name__
        raise EventsError("not a %s document (format: %r)" % (fmt, found))
    if doc.get("version") != VERSION:
        raise EventsError("%s version %r is not supported (this tool reads version %d)"
                          % (fmt, doc.get("version"), VERSION))
    kernels = doc.get("kernels")
    if not isinstance(kernels, list):
        raise EventsError("%s document without a list of kernels" % fmt)
    return kernels


def _select(candidates, wanted, fmt, others=""):
    """The one kernel to run: the one called `wanted`, or the only one there is."""
    names = [k.get("name") for k in candidates]
    if wanted is not None:
        chosen = [k for k in candidates if k.get("name") == wanted]
        if len(chosen) == 1:
            return chosen[0]
        problem = "no kernel" if not chosen else "more than one kernel"
        raise EventsError("%s called '%s' in the %s document (it has: %s)%s"
                          % (problem, wanted, fmt, ", ".join(map(repr, names)) or "none", others))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise EventsError("the %s document has no kernel to run%s" % (fmt, others))
    raise EventsError("the %s document has several kernels (%s): choose one with --kernel"
                      % (fmt, ", ".join(map(repr, names))))


def _event_key(event):
    block, thread, phase, buf, index, mode = event
    return (block, thread, phase, buf, (0, index, "") if _is_int(index) else (1, 0, index), mode)


def _render_index(values):
    if len(values) == 1:
        return "?" if values[0] is UNKNOWN else values[0]
    return ",".join("?" if v is UNKNOWN else str(v) for v in values)


class _Budget(object):
    def __init__(self, limit):
        self.limit = limit
        self.used = 0

    def tick(self):
        self.used += 1
        if self.used > self.limit:
            raise EventsError("more than %d loop iterations and events: the launch is too large for "
                              "this tool (use smaller values, or raise --max-steps)" % self.limit)


# ---------------------------------------------------------------------------------------------
# C arithmetic for the faial-protocol reader
#
# A type is None (nothing known: a literal, an unknown call) or (bytes, signed) where bytes may be
# None (an operator said its signedness, no operand said its width).

_INT = (4, True)
_UINT = (4, False)


def _scalar_type(scalar):
    if not isinstance(scalar, dict):
        return None
    kind = scalar.get("kind")
    if kind in ("sint", "uint") and _is_int(scalar.get("bytes")):
        return (scalar["bytes"], kind == "sint")
    if kind == "bool":
        return (1, False)
    return None   # float, or something this tool has no integer reading for


def _promote(ctype):
    """C's integer promotion: what is narrower than int computes as int."""
    if ctype is not None and ctype[0] is not None and ctype[0] < 4:
        return _INT
    return ctype


def _width(*ctypes):
    """The width in bytes of an operation on operands of these types; None when none says."""
    known = [t[0] for t in ctypes if t is not None and t[0] is not None]
    return max(known + [4]) if known else None


def _common(a, b):
    """C's usual arithmetic conversions on two promoted types."""
    if a is None or b is None:
        return a if b is None else b
    width = _width(a, b)
    if a[1] == b[1]:
        return (width, a[1])
    unsigned, signed = (a, b) if not a[1] else (b, a)
    if unsigned[0] is not None and signed[0] is not None and signed[0] > unsigned[0]:
        return (width, True)    # the wider signed type holds every value of the unsigned one
    return (width, False)


def _wrap(value, bits, signed):
    value &= (1 << bits) - 1
    if signed and value >> (bits - 1):
        value -= 1 << bits
    return value


def _unsigned(value, width):
    """`value` as an unsigned integer of `width` bytes; without a width, only if every width agrees."""
    if width is not None:
        return value & ((1 << (8 * width)) - 1)
    return value if 0 <= value < (1 << 32) else UNKNOWN


def _c_div(a, b):
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def _c_mod(a, b):
    return a - b * _c_div(a, b)


def _and(left, right):
    """Three-valued `and`; `right` is a thunk so that C's short circuit is kept."""
    if left is False:
        return False
    r = right()
    if r is False:
        return False
    return True if (left is True and r is True) else UNKNOWN


def _or(left, right):
    if left is True:
        return True
    r = right()
    if r is True:
        return True
    return False if (left is False and r is False) else UNKNOWN


_COMPARE = {"eq": lambda a, b: a == b, "ne": lambda a, b: a != b, "lt": lambda a, b: a < b,
            "le": lambda a, b: a <= b, "gt": lambda a, b: a > b, "ge": lambda a, b: a >= b}
_TRUE = {"kind": "bool", "value": True}


class _Faial(object):
    """The block-level code of one faial-protocol kernel, run for one thread at a time."""

    def __init__(self, kernel, config, budget):
        self.name = kernel.get("name")
        self.config = config
        self.budget = budget
        self.code = _field(kernel, "code", "kernel '%s'" % self.name)
        self.written = _written_arrays(self.code, set())   # a load from any other array has a value
        self.declared = {}   # name -> (var_kind, type), from the kernel's globals and locals
        for group in ("globals", "locals"):
            for p in kernel.get(group) or []:
                var = _field(p, "var", "a %s entry" % group)
                self.declared[_field(var, "name", "a variable")] = (
                    var.get("var_kind"), _scalar_type((p.get("type") or {}).get("scalar")))
        self.warned = set()
        self.events = set()
        self._check_launch(kernel)

    def _check_launch(self, kernel):
        for key, mine, flag in (("block_dim", self.config.block_dim, "--block-dim"),
                                ("grid_dim", self.config.grid_dim, "--grid-dim")):
            fixed = kernel.get(key)
            if fixed is None:
                continue   # exported with --all-dims: the dimension is a variable of the protocol
            if not (isinstance(fixed, list) and len(fixed) == 3 and all(_is_int(d) for d in fixed)):
                raise EventsError("kernel '%s': %s is not [x, y, z]: %r" % (self.name, key, fixed))
            if fixed[1:] != [1, 1]:
                raise EventsError("kernel '%s' was exported for %s %r: only one-dimensional "
                                  "launches are supported" % (self.name, key, fixed))
            if fixed[0] != mine:
                raise EventsError("kernel '%s' was exported for %s %r, which is applied to its "
                                  "expressions, and cannot be run with %s %d: export it again "
                                  "with that launch" % (self.name, key, fixed, flag, mine))

    def run(self, block, thread):
        self.block, self.thread = block, thread
        self.runtime = _runtime(self.config.block_dim, self.config.grid_dim, block, thread)
        self._body(self.code, {}, frozenset([0]))

    def warn(self, key, message):
        if key not in self.warned:
            self.warned.add(key)
            self.config.warnings.append("kernel '%s': %s" % (self.name, message))

    # ----- statements; `phases` is the set of barrier counts the thread may be at

    def _body(self, statements, env, phases):
        if not isinstance(statements, list):
            raise EventsError("kernel '%s': a body is not a list" % self.name)
        for s in statements:
            phases = self._statement(s, env, phases)
        return phases

    def _statement(self, s, env, phases):
        kind = _kind(s, "statement")
        if kind == "access":
            mode = _field(s, "mode", "access")
            if mode not in ("read", "write", "atomic"):
                raise EventsError("access with mode %r" % (mode,))
            index = _render_index([self._num(i, env)[0] for i in _field(s, "index", "access")])
            for phase in phases:
                self.budget.tick()
                self.events.add((self.block, self.thread, phase, _field(s, "array", "access"), index, mode))
            return phases
        if kind == "sync":
            if _field(s, "syncthreads", "sync") is True:
                return frozenset(p + 1 for p in phases)
            return phases
        if kind == "if":
            cond = self._bool(_field(s, "cond", "if"), env)
            then, orelse = _field(s, "then", "if"), _field(s, "else", "if")
            if cond is True:
                return self._body(then, env, phases)
            if cond is False:
                return self._body(orelse, env, phases)
            return self._body(then, env, phases) | self._body(orelse, env, phases)
        if kind == "decl":
            inner = dict(env)
            inner[self._binder(s)] = (UNKNOWN, _scalar_type((s.get("type") or {}).get("scalar")))
            return self._body(_field(s, "body", "decl"), inner, phases)
        if kind == "loop":
            return self._loop(s, env, phases)
        raise EventsError("statement kind '%s' is not handled" % kind)

    def _binder(self, s):
        return _field(_field(s, "var", s["kind"]), "name", "variable")

    def _loop(self, s, env, phases):
        name = self._binder(s)
        ctype = _scalar_type(s.get("type"))
        step = _field(s, "step", "loop")
        op, direction = _field(step, "op", "loop step"), _field(s, "direction", "loop")
        if op not in ("add", "mul") or direction not in ("increase", "decrease"):
            raise EventsError("loop over '%s': step '%s', direction '%s' are not handled"
                              % (name, op, direction))
        lower = self._num(_field(s, "lower", "loop"), env)[0]
        upper = self._num(_field(s, "upper", "loop"), env)[0]
        by = self._num(_field(step, "by", "loop step"), env)[0]
        cond = s.get("cond", _TRUE)
        body = _field(s, "body", "loop")
        if lower is UNKNOWN or upper is UNKNOWN or by is UNKNOWN:
            inner = dict(env)
            inner[name] = (UNKNOWN, ctype)
            if self._bool(cond, inner) is False:
                return phases
            if self._body(body, inner, phases) != phases:
                raise EventsError("kernel '%s': a __syncthreads() inside the loop over '%s', whose "
                                  "bounds are not known values: the phases after it have no bound"
                                  % (self.name, name))
            return phases
        value = lower if direction == "increase" else upper
        while lower <= value <= upper:
            self.budget.tick()
            inner = dict(env)
            inner[name] = (value, ctype)
            holds = self._bool(cond, inner)
            if holds is not False:
                self._check_where(s, name, value, inner)
                after = self._body(body, inner, phases)
                phases = after if holds is True else (phases | after)
            if direction == "increase":
                following = value + by if op == "add" else value * by
                stuck = following <= value
            else:
                following = value - by if op == "add" else (_c_div(value, by) if by else value)
                stuck = following >= value
            if stuck:
                raise EventsError("kernel '%s': the loop over '%s' does not advance from %d (step: "
                                  "%s %d, direction %s)" % (self.name, name, value, op, by, direction))
            value = following
        return phases

    def _check_where(self, s, name, value, inner):
        where = s.get("where")
        if where is None or name in self.warned:
            return
        try:
            holds = self._bool(where, inner)
        except EventsError:
            return
        if holds is False:
            self.warn(name, "the loop over '%s' takes the value %d (from lower, upper, step and "
                      "direction), which its `where` excludes; the events follow the loop, the "
                      "original's verdict may rest on `where`" % (name, value))

    # ----- expressions: _num gives (value, type), _bool gives True, False or UNKNOWN

    def _var(self, e, env):
        var = _field(e, "var", "var")
        name = _field(var, "name", "var")
        if name in env:
            return env[name]
        if name in self.runtime:
            return (self.runtime[name], _UINT)
        # The kind is read where the kernel declares the variable: at a use it can be wrong (a
        # variable of a user's --assume clause is exported with the kind `decl`).
        kind, ctype = self.declared.get(name, (var.get("var_kind"), None))
        if kind in ("kernel-parameter", "launch-parameter"):
            if name in self.config.params:
                return (self.config.params[name], ctype)
            if kind == "kernel-parameter":
                raise EventsError("kernel parameter '%s' of '%s' has no value: pass --param %s=VALUE"
                                  % (name, self.name, name))
        return (UNKNOWN, ctype)

    def _num(self, e, env):
        kind = _kind(e, "expression")
        if kind == "var":
            return self._var(e, env)
        if kind == "num":
            value = _field(e, "value", "num")
            if not _is_int(value):
                raise EventsError("num with value %r" % (value,))
            return (value, None)
        if kind == "binary":
            return self._binary(e, env)
        if kind == "unary":
            value, ctype = self._num(_field(e, "arg", "unary"), env)
            ctype = _promote(ctype)
            op = _field(e, "op", "unary")
            if op not in ("neg", "bit_not"):
                raise EventsError("unary operator '%s' is not handled" % op)
            if value is UNKNOWN:
                return (UNKNOWN, ctype)
            value = -value if op == "neg" else ~value
            if ctype is not None and not ctype[1]:
                value = _unsigned(value, ctype[0])
            return (value, ctype)
        if kind == "convert":
            value = self._num(_field(e, "arg", "convert"), env)[0]
            scalar = _field(e, "type", "convert")
            target = _field(scalar, "kind", "convert type")
            if target == "float":
                return (UNKNOWN, None)          # no integer reading
            ctype = _scalar_type(scalar)
            if ctype is None:
                raise EventsError("convert to %s is not handled" % json.dumps(scalar))
            if value is UNKNOWN:
                return (UNKNOWN, ctype)
            if target == "bool":
                return (1 if value != 0 else 0, ctype)
            return (_wrap(value, 8 * ctype[0], ctype[1]), ctype)
        if kind == "read":
            ctype = _scalar_type(e.get("type"))
            array = _field(e, "array", "read")
            if array in self.written:
                return (UNKNOWN, ctype)
            if isinstance(e.get("type"), dict) and e["type"].get("kind") == "float":
                return (UNKNOWN, None)          # no integer reading, as for a conversion to float
            index = [self._num(a, env)[0] for a in _field(e, "args", "read")]
            if any(i is UNKNOWN for i in index):
                return (UNKNOWN, ctype)
            return (memory_image(array, index, self.config.block_dim, self.config.grid_dim), ctype)
        if kind == "call":
            return self._call(e, env)
        if kind == "if":
            cond = self._bool(_field(e, "cond", "if"), env)
            if cond is True:
                return self._num(_field(e, "then", "if"), env)
            if cond is False:
                return self._num(_field(e, "else", "if"), env)
            a, ta = self._num(_field(e, "then", "if"), env)
            b, tb = self._num(_field(e, "else", "if"), env)
            same = a is not UNKNOWN and b is not UNKNOWN and a == b
            return (a if same else UNKNOWN, _common(_promote(ta), _promote(tb)))
        if kind == "cast_int":
            cond = self._bool(_field(e, "arg", "cast_int"), env)
            return (UNKNOWN if cond is UNKNOWN else int(cond), _INT)
        raise EventsError("expression kind '%s' is not handled" % kind)

    def _call(self, e, env):
        name, args = _field(e, "name", "call"), _field(e, "args", "call")
        if not (self.config.interpret_calls and name in ("min", "max", "divUp") and len(args) == 2):
            return (UNKNOWN, None)
        (a, ta), (b, tb) = self._num(args[0], env), self._num(args[1], env)
        ctype = _common(_promote(ta), _promote(tb))
        if a is UNKNOWN or b is UNKNOWN:
            return (UNKNOWN, ctype)
        if name == "min":       # functions.ml: if a < b then a else b, signed
            return (a if a < b else b, ctype)
        if name == "max":       # if a > b then a else b, signed
            return (a if a > b else b, ctype)
        return (UNKNOWN if b == 0 else _c_div(a + (b - 1), b), ctype)   # divUp: (a + (b - 1)) / b, signed

    def _binary(self, e, env):
        op = _field(e, "op", "binary")
        a, ta = self._num(_field(e, "lhs", "binary"), env)
        b, tb = self._num(_field(e, "rhs", "binary"), env)
        ta, tb = _promote(ta), _promote(tb)
        missing = a is UNKNOWN or b is UNKNOWN
        if op in ("add", "sub", "mul", "div", "mod"):
            signed = self._signed(e, op)
            width = _width(ta, tb)
            ctype = (width, signed)
            if missing:
                return (UNKNOWN, ctype)
            if op in ("add", "sub", "mul"):
                value = a + b if op == "add" else (a - b if op == "sub" else a * b)
                return (value if signed else _unsigned(value, width), ctype)
            if not signed:
                a, b = _unsigned(a, width), _unsigned(b, width)
            if a is UNKNOWN or b is UNKNOWN or b == 0:
                return (UNKNOWN, ctype)        # a division by zero has no value
            return (_c_div(a, b) if op == "div" else _c_mod(a, b), ctype)
        if op in ("shl", "shr"):
            # the result has the type of the promoted left operand; a shift by a negative amount
            # or by the width or more is undefined in C
            if op == "shr":
                ctype = (_width(ta), self._signed(e, op))
            else:
                ctype = ta
            width = ctype[0] if ctype is not None else None
            if missing or b < 0 or b >= (8 * width if width is not None else 64):
                return (UNKNOWN, ctype)
            if op == "shl":
                value = a << b
                if ctype is not None and not ctype[1]:
                    value = _unsigned(value, width)
                return (value, ctype)
            if ctype[1]:
                return (a >> b, ctype)
            a = _unsigned(a, width)
            return (UNKNOWN if a is UNKNOWN else a >> b, ctype)
        if op in ("bit_and", "bit_or", "bit_xor"):
            ctype = _common(ta, tb)
            if missing:
                return (UNKNOWN, ctype)
            value = a & b if op == "bit_and" else (a | b if op == "bit_or" else a ^ b)
            if ctype is not None and not ctype[1]:
                value = _unsigned(value, ctype[0])
            return (value, ctype)
        raise EventsError("binary operator '%s' is not handled" % op)

    def _signed(self, e, op):
        signed = e.get("signed")
        if not isinstance(signed, bool):
            raise EventsError("'%s' without its `signed` flag: %s" % (op, json.dumps(e)[:100]))
        return signed

    def _bool(self, e, env):
        kind = _kind(e, "condition")
        if kind == "bool":
            value = _field(e, "value", "bool")
            if not isinstance(value, bool):
                raise EventsError("bool with value %r" % (value,))
            return value
        if kind == "rel":
            return self._rel(e, env)
        if kind in ("and", "or"):
            left = self._bool(_field(e, "lhs", kind), env)
            return (_and if kind == "and" else _or)(left, lambda: self._bool(_field(e, "rhs", kind), env))
        if kind == "not":
            value = self._bool(_field(e, "arg", "not"), env)
            return UNKNOWN if value is UNKNOWN else (not value)
        if kind == "cast_bool":
            value = self._num(_field(e, "arg", "cast_bool"), env)[0]
            return UNKNOWN if value is UNKNOWN else value != 0
        if kind == "distinct":
            values = [self._num(a, env)[0] for a in _field(e, "args", "distinct")]
            known = [v for v in values if v is not UNKNOWN]
            if len(set(known)) != len(known):
                return False
            return True if len(known) == len(values) else UNKNOWN
        if kind in ("thread_unif", "pred", "atomic_result"):
            return UNKNOWN
        raise EventsError("condition kind '%s' is not handled" % kind)

    def _rel(self, e, env):
        op = _field(e, "op", "rel")
        if op not in _COMPARE:
            raise EventsError("relation '%s' is not handled" % op)
        a, ta = self._num(_field(e, "lhs", "rel"), env)
        b, tb = self._num(_field(e, "rhs", "rel"), env)
        ta, tb = _promote(ta), _promote(tb)
        if op in ("eq", "ne"):
            # no flag: C compares in the common type of the operands
            common = _common(ta, tb)
            unsigned, width = (common is not None and not common[1]), _width(ta, tb)
        else:
            unsigned, width = (not self._signed(e, op)), _width(ta, tb)
        if a is UNKNOWN or b is UNKNOWN:
            return UNKNOWN
        if unsigned:
            a, b = _unsigned(a, width), _unsigned(b, width)
            if a is UNKNOWN or b is UNKNOWN:
                return UNKNOWN
        return _COMPARE[op](a, b)


def _faial_kernel(doc, config):
    kernels = _document(doc, FAIAL_FORMAT)
    block_level = [k for k in kernels if isinstance(k, dict) and k.get("level") == "block"]
    others = ""
    if len(block_level) != len(kernels):
        others = "; entries of another level are not run: " + ", ".join(
            "%r (%s)" % (k.get("name"), k.get("level")) for k in kernels
            if isinstance(k, dict) and k.get("level") != "block")
    return _select(block_level, config.kernel, FAIAL_FORMAT, others)


def _run(reader, config):
    for block in range(config.grid_dim):
        for thread in range(config.block_dim):
            reader.run(block, thread)
    return sorted(reader.events, key=_event_key)


def faial_events(doc, config):
    """The events of a faial-protocol document on the launch `config`: a sorted list of tuples."""
    config = Config.of(config)
    return _run(_Faial(_faial_kernel(doc, config), config, _Budget(config.max_steps)), config)


# ---------------------------------------------------------------------------------------------
# verus-gpu-protocol: mathematical integers; the unknown values are a load with a `scope` and
# whatever is made of floats

def _euclid(a, b):
    """(q, r) with a = q * b + r and 0 <= r < |b|."""
    r = a % abs(b)
    return ((a - r) // b, r)


class _Port(object):
    def __init__(self, kernel, config, budget):
        self.name = kernel.get("name")
        self.config = config
        self.budget = budget
        self.sites = _field(kernel, "sites", "kernel '%s'" % self.name)
        if not isinstance(self.sites, list):
            raise EventsError("kernel '%s': sites is not a list" % self.name)
        self.events = set()

    def run(self, block, thread):
        self.runtime = _runtime(self.config.block_dim, self.config.grid_dim, block, thread)
        for position, site in enumerate(self.sites):
            self.where = "kernel '%s', site %s" % (self.name, site.get("id", "#%d" % position)
                                                   if isinstance(site, dict) else position)
            mode = _field(site, "mode", self.where)
            if mode not in ("read", "write"):
                raise EventsError("%s: mode %r" % (self.where, mode))
            if "until" in site:
                raise EventsError("%s: an asynchronous copy (a site with `until`) is not one event "
                                  "in one phase; this tool does not compare it" % self.where)
            binders = site.get("binders") or []
            for b in binders:
                for key in ("name", "lower", "upper"):
                    _field(b, key, self.where + ", binder")
            self._site(site, mode, binders, 0, {}, block, thread)

    def _site(self, site, mode, binders, depth, env, block, thread):
        if depth < len(binders):
            binder = binders[depth]
            lower, upper = self._num(binder["lower"], env), self._num(binder["upper"], env)
            if lower is UNKNOWN or upper is UNKNOWN:
                # as the other reader runs a loop bounded by data: once, its variable unknown
                inner = dict(env)
                inner[binder["name"]] = UNKNOWN
                self._site(site, mode, binders, depth + 1, inner, block, thread)
                return
            for value in range(lower, upper):
                self.budget.tick()
                inner = dict(env)
                inner[binder["name"]] = value
                self._site(site, mode, binders, depth + 1, inner, block, thread)
            return
        for guard in site.get("guard") or []:
            if self._bool(guard, env) is False:
                return
        phases = self._values(_field(site, "block_phase", self.where), env)
        index = _field(site, "index", self.where)
        index = UNKNOWN if index is None else self._num(index, env)
        index = "?" if index is UNKNOWN else index
        for phase in sorted(phases):
            self.budget.tick()
            self.events.add((block, thread, phase, _field(site, "buffer", self.where), index, mode))

    def _values(self, e, env):
        """The values a phase may have: where it chooses by a condition on an unknown value, both."""
        kind = _kind(e, self.where)
        if kind == "if":
            cond = self._bool(_field(e, "cond", "if"), env)
            if cond is not False:
                values = self._values(_field(e, "then", "if"), env)
                if cond is True:
                    return values
                return values | self._values(_field(e, "else", "if"), env)
            return self._values(_field(e, "else", "if"), env)
        if kind == "binary" and e.get("op") in ("add", "sub", "mul"):
            self._plain(e)
            op = e["op"]
            left = self._values(_field(e, "lhs", "binary"), env)
            right = self._values(_field(e, "rhs", "binary"), env)
            values = set((a + b) if op == "add" else ((a - b) if op == "sub" else a * b)
                         for a in left for b in right)
            if len(values) > 4096:
                raise EventsError("%s: more than 4096 possible phases" % self.where)
            return values
        value = self._num(e, env)
        if value is UNKNOWN:
            raise EventsError("%s: the phase depends on an unknown value (a load from a cell the "
                              "kernel may store to) other than through a condition: the phases "
                              "have no bound" % self.where)
        return set([value])

    def _plain(self, e):
        if "signed" in e:
            raise EventsError("%s: a `signed` field (%s): %s arithmetic is over mathematical "
                              "integers" % (self.where, json.dumps(e)[:80], PORT_FORMAT))

    def _num(self, e, env):
        kind = _kind(e, self.where)
        if kind == "num":
            value = _field(e, "value", "num")
            if not _is_int(value):
                raise EventsError("%s: num with value %r" % (self.where, value))
            return value
        if kind == "var":
            var = _field(e, "var", "var")
            name, var_kind = _field(var, "name", "var"), _field(var, "var_kind", "var")
            if var_kind == "loop-variable":
                if name not in env:
                    raise EventsError("%s: loop variable '%s' is not one of the binders in scope"
                                      % (self.where, name))
                return env[name]        # (UNKNOWN when the binder's bounds are)
            if var_kind == "gpu-runtime":
                if name not in self.runtime:
                    raise EventsError("%s: unknown launch variable '%s'" % (self.where, name))
                return self.runtime[name]
            if var_kind == "kernel-parameter":
                if name not in self.config.params:
                    raise EventsError("kernel parameter '%s' of '%s' has no value: pass --param "
                                      "%s=VALUE" % (name, self.name, name))
                return self.config.params[name]
            raise EventsError("%s: variable '%s' of kind %r" % (self.where, name, var_kind))
        if kind == "binary":
            self._plain(e)
            op = _field(e, "op", "binary")
            a, b = self._num(_field(e, "lhs", "binary"), env), self._num(_field(e, "rhs", "binary"), env)
            if a is UNKNOWN or b is UNKNOWN:
                if op not in ("add", "sub", "mul", "div", "mod", "shl", "shr", "bit_and", "bit_or", "bit_xor"):
                    raise EventsError("%s: binary operator '%s' is not handled" % (self.where, op))
                return UNKNOWN
            if op == "add":
                return a + b
            if op == "sub":
                return a - b
            if op == "mul":
                return a * b
            if op in ("div", "mod"):
                if b == 0:
                    raise EventsError("%s: division by zero (%d %s 0)" % (self.where, a, op))
                return _euclid(a, b)[op == "mod"]
            if op in ("shl", "shr"):
                if b < 0 or b > 4096:
                    raise EventsError("%s: shift by %d" % (self.where, b))
                return a << b if op == "shl" else a >> b
            if op == "bit_and":
                return a & b
            if op == "bit_or":
                return a | b
            if op == "bit_xor":
                return a ^ b
            raise EventsError("%s: binary operator '%s' is not handled" % (self.where, op))
        if kind == "unary":
            op, a = _field(e, "op", "unary"), self._num(_field(e, "arg", "unary"), env)
            if op not in ("neg", "bit_not"):
                raise EventsError("%s: unary operator '%s' is not handled" % (self.where, op))
            if a is UNKNOWN:
                return UNKNOWN
            return -a if op == "neg" else ~a
        if kind == "if":
            cond = self._bool(_field(e, "cond", "if"), env)
            if cond is UNKNOWN:
                a, b = self._num(_field(e, "then", "if"), env), self._num(_field(e, "else", "if"), env)
                return a if (a is not UNKNOWN and b is not UNKNOWN and a == b) else UNKNOWN
            return self._num(_field(e, "then" if cond else "else", "if"), env)
        if kind == "load":
            index = self._num(_field(e, "index", "load"), env)
            if "scope" in e:
                # a cell the kernel may store to at another time: named for a phase, not a value here
                if e["scope"] not in ("block", "warp"):
                    raise EventsError("%s: load with scope %r" % (self.where, e["scope"]))
                _field(e, "block_phase", "load with a scope")
                if e["scope"] == "warp":
                    _field(e, "warp_phase", "load with scope warp")
                return UNKNOWN
            if index is UNKNOWN:
                return UNKNOWN
            return memory_image(_field(e, "array", "load"), [index], self.config.block_dim,
                                self.config.grid_dim)
        if kind == "call":
            name, args, bits = _field(e, "name", "call"), _field(e, "args", "call"), e.get("bits")
            if not isinstance(args, list) or len(args) != 2:
                raise EventsError("%s: call '%s' needs two arguments" % (self.where, name))
            a, b = self._num(args[0], env), self._num(args[1], env)
            wrapping = name in ("wrapping_add", "wrapping_sub", "wrapping_mul")
            if wrapping and (not _is_int(bits) or bits not in (32, 64)):
                raise EventsError("%s: call '%s' with bits %r (32 or 64)" % (self.where, name, bits))
            if not wrapping and name not in ("min", "max"):
                raise EventsError("%s: call '%s' is not handled" % (self.where, name))
            if a is UNKNOWN or b is UNKNOWN:
                return UNKNOWN
            if name == "min":
                return min(a, b)
            if name == "max":
                return max(a, b)
            value = a + b if name == "wrapping_add" else (a - b if name == "wrapping_sub" else a * b)
            return value % (1 << bits)
        if kind in ("float-bits", "float-bf16"):
            self._float(_field(e, "arg", kind), env)
            return UNKNOWN
        if kind == "pack16":
            self._plain(e)
            lo, hi = self._num(_field(e, "lhs", "pack16"), env), self._num(_field(e, "rhs", "pack16"), env)
            if lo is UNKNOWN or hi is UNKNOWN:
                return UNKNOWN
            return (lo & 0xffff) | ((hi & 0xffff) << 16)
        raise EventsError("%s: expression kind '%s' is not part of %s" % (self.where, kind, PORT_FORMAT))

    def _float(self, e, env):
        """A float value: checked for its shape (and its integer parts evaluated), not computed."""
        kind = _kind(e, self.where)
        if kind == "if":
            self._bool(_field(e, "cond", "if"), env)
            self._float(_field(e, "then", "if"), env)
            self._float(_field(e, "else", "if"), env)
            return
        if kind != "float":
            raise EventsError("%s: '%s' where a float value is expected" % (self.where, kind))
        form, args = _field(e, "form", "float"), _field(e, "args", "float")
        arity = {"literal": 0, "parameter": 0, "of-bits": 1, "of-bf16": 1}.get(form)
        if form not in ("literal", "parameter", "of-bits", "of-bf16", "op") or not isinstance(args, list) \
                or (arity is not None and len(args) != arity):
            raise EventsError("%s: float of form %r with %s" % (self.where, form, json.dumps(args)[:60]))
        _field(e, {"literal": "text", "parameter": "name", "op": "op"}.get(form, "form"), "float")
        for a in args:
            if form in ("of-bits", "of-bf16"):
                self._num(a, env)
            else:
                self._float(a, env)

    def _bool(self, e, env):
        kind = _kind(e, self.where)
        if kind == "bool":
            value = _field(e, "value", "bool")
            if not isinstance(value, bool):
                raise EventsError("%s: bool with value %r" % (self.where, value))
            return value
        if kind == "rel":
            self._plain(e)
            op = _field(e, "op", "rel")
            if op not in _COMPARE:
                raise EventsError("%s: relation '%s' is not handled" % (self.where, op))
            a, b = self._num(_field(e, "lhs", "rel"), env), self._num(_field(e, "rhs", "rel"), env)
            if a is UNKNOWN or b is UNKNOWN:
                return UNKNOWN
            return _COMPARE[op](a, b)
        if kind in ("and", "or"):
            left = self._bool(_field(e, "lhs", kind), env)
            return (_and if kind == "and" else _or)(left, lambda: self._bool(_field(e, "rhs", kind), env))
        if kind == "not":
            value = self._bool(_field(e, "arg", kind), env)
            return UNKNOWN if value is UNKNOWN else (not value)
        if kind == "float-rel":
            if _field(e, "op", "float-rel") != "lt":
                raise EventsError("%s: comparison of floats '%s' (the device's is `lt`)" % (self.where, e["op"]))
            self._float(_field(e, "lhs", "float-rel"), env)
            self._float(_field(e, "rhs", "float-rel"), env)
            return UNKNOWN
        raise EventsError("%s: condition kind '%s' is not part of %s" % (self.where, kind, PORT_FORMAT))


def _port_kernel(doc, config):
    kernels = [k for k in _document(doc, PORT_FORMAT) if isinstance(k, dict)]
    return _select(kernels, config.kernel, PORT_FORMAT)


def port_events(doc, config):
    """The events of a verus-gpu-protocol document on the launch `config`: a sorted list of tuples."""
    config = Config.of(config)
    return _run(_Port(_port_kernel(doc, config), config, _Budget(config.max_steps)), config)


def diff(faial_doc, port_doc, config):
    """Compare the two event sets on one launch. An index "?" is a value like any other here: the
    two sides agree on such an event only if both do not know the index."""
    config = Config.of(config)
    names = (_faial_kernel(faial_doc, config).get("name"), _port_kernel(port_doc, config).get("name"))
    if names[0] != names[1]:
        config.warnings.append("comparing kernel %r of the %s document with kernel %r of the %s "
                               "document" % (names[0], FAIAL_FORMAT, names[1], PORT_FORMAT))
    faial, port = set(faial_events(faial_doc, config)), set(port_events(port_doc, config))
    if faial == port:
        return {"equal": True, "events": len(faial)}

    def side(mine, other):
        only = sorted(mine - other, key=_event_key)
        return {"count": len(only), "events": [list(e) for e in only[:DIFF_LISTING_CAP]]}

    def unknown(events):
        return sum(1 for e in events if not _is_int(e[4]) and "?" in e[4])

    return {"equal": False, "faial_events": len(faial), "port_events": len(port),
            "common": len(faial & port), "only_faial": side(faial, port), "only_port": side(port, faial),
            "unknown_index": {"faial": unknown(faial), "port": unknown(port)}}


# ---------------------------------------------------------------------------------------------
# command line

def _load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        raise EventsError("cannot read %s: %s" % (path, e))


def _params(pairs):
    params = {}
    for pair in pairs or []:
        name, eq, text = pair.partition("=")
        try:
            value = int(text, 0)
        except ValueError:
            value = None
        if not name or not eq or value is None:
            raise EventsError("--param takes NAME=INTEGER, not '%s'" % pair)
        if name in params:
            raise EventsError("--param %s is given twice" % name)
        params[name] = value
    return params


def _dump_events(events, out):
    out.write("[\n" + ",\n".join(json.dumps(list(e)) for e in events) + ("\n" if events else "") + "]\n")


def _dump_diff(result, out):
    """The result of diff() as JSON, one event per line."""
    if result["equal"]:
        out.write(json.dumps(result) + "\n")
        return

    def side(key):
        listed = ",".join("\n   " + json.dumps(e) for e in result[key]["events"])
        return ' "%s": {"count": %d, "events": [%s]}' % (key, result[key]["count"], listed)

    out.write('{"equal": false, "faial_events": %d, "port_events": %d, "common": %d,\n%s,\n%s,\n'
              ' "unknown_index": %s}\n' % (result["faial_events"], result["port_events"], result["common"],
                                           side("only_faial"), side("only_port"),
                                           json.dumps(result["unknown_index"])))


def _parser():
    p = argparse.ArgumentParser(
        prog="events.py", description="Run a protocol on a small concrete launch and list or "
        "compare its access events. See the top of this file for the two formats and the rules.")
    p.add_argument("--self-test", action="store_true", help="run the built-in checks and exit")
    sub = p.add_subparsers(dest="command")

    def launch(q):
        q.add_argument("--block-dim", type=int, required=True, metavar="B", help="blockDim.x")
        q.add_argument("--grid-dim", type=int, default=1, metavar="G", help="gridDim.x (default 1)")
        q.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                       help="value of a kernel parameter; may be repeated")
        q.add_argument("--kernel", metavar="NAME", help="the kernel to run, if the file has several")
        q.add_argument("--interpret-calls", action="store_true",
                       help="faial-protocol: compute min, max and divUp calls as faial's analysis "
                       "does, instead of treating every call as an unknown value")
        q.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS, metavar="N",
                       help="refuse a run of more than N loop iterations and events (default %(default)s)")

    for name, text in (("faial", "events of a faial-protocol export (faial-drf --export-protocol)"),
                       ("port", "events of a verus-gpu-protocol export (gpu-kernel emit-protocol)")):
        q = sub.add_parser(name, help=text)
        q.add_argument("protocol", metavar="PROTOCOL.json")
        launch(q)
    q = sub.add_parser("diff", help="compare the events of the two exports of one kernel")
    q.add_argument("--faial", required=True, metavar="A.json", help="the faial-protocol export")
    q.add_argument("--port", required=True, metavar="B.json", help="the verus-gpu-protocol export")
    launch(q)
    return p


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return _self_test()
    if not args.command:
        parser.print_usage(sys.stderr)
        return 2
    config, status, dump, result = None, 2, None, None
    try:
        config = Config(args.block_dim, args.grid_dim, _params(args.param), args.kernel,
                        args.interpret_calls, args.max_steps)
        if args.command == "diff":
            result = diff(_load(args.faial), _load(args.port), config)
            status, dump = (0 if result["equal"] else 1), _dump_diff
        else:
            reader = faial_events if args.command == "faial" else port_events
            result = reader(_load(args.protocol), config)
            status, dump = 0, _dump_events
    except EventsError as e:
        sys.stderr.write("events.py: error: %s\n" % e)
    except Exception:
        # a document this tool trips over, or a bug of this tool: never the status of a difference
        import traceback
        traceback.print_exc()
        sys.stderr.write("events.py: error: unexpected failure (above)\n")
    for w in (config.warnings if config else []):
        sys.stderr.write("events.py: warning: %s\n" % w)
    if dump:
        try:
            dump(result, sys.stdout)
            sys.stdout.flush()
        except BrokenPipeError:
            # whoever read our output went away (`| head`); keep Python from complaining at exit
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    return status


# ---------------------------------------------------------------------------------------------
# self-test
#
# The faial-protocol documents at the end of this file are real exports of faial-drf (the command
# is next to each), reduced without touching `code`: locations, labels, the parameters' bounds,
# the precondition and the variables the code does not mention are dropped, and `where` too where
# noted. What the test expects is written from the C source, not from a run of either tool. The
# verus-gpu-protocol documents are written by hand from the same C sources.

class _Checks(object):
    def __init__(self):
        self.count = 0
        self.failures = []

    def equal(self, what, got, want):
        self.count += 1
        if got != want:
            self.failures.append("%s\n      got  %r\n      want %r" % (what, got, want))

    def error(self, what, fragment, function):
        """`function()` must raise an EventsError whose message contains `fragment`."""
        self.count += 1
        try:
            got = function()
        except EventsError as e:
            if fragment not in str(e):
                self.failures.append("%s\n      the error %r does not mention %r" % (what, str(e), fragment))
            return
        self.failures.append("%s\n      no error, result %r" % (what, got))


def _sorted(events):
    return sorted(set(events), key=_event_key)


# ----- the C kernels of the embedded exports, transcribed

def _c_saxpy(B, G, n):
    # int i = blockIdx.x*blockDim.x + threadIdx.x;  if (i < n) y[i] = a*x[i] + y[i];
    out = []
    for b in range(G):
        for t in range(B):
            i = b * B + t
            if i < n:
                out += [(b, t, 0, "x", i, "read"), (b, t, 0, "y", i, "read"), (b, t, 0, "y", i, "write")]
    return _sorted(out)


def _c_cav21(B, N):
    # for (r < N) { for (i < N) y[t] = a*x[t];  __syncthreads();
    #               for (j < N) x[t] = y[t + j];  __syncthreads(); }
    out = []
    for t in range(B):
        phase = 0
        for _r in range(N):
            for _i in range(N):
                out += [(0, t, phase, "x", t, "read"), (0, t, phase, "y", t, "write")]
            phase += 1
            for j in range(N):
                out += [(0, t, phase, "y", t + j, "read"), (0, t, phase, "x", t, "write")]
            phase += 1
    return _sorted(out)


def _c_strided(B, n):
    # for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = x[i];
    out = []
    for t in range(B):
        i = t
        while i < n:
            out += [(0, t, 0, "x", i, "read"), (0, t, 0, "y", i, "write")]
            i += B
    return _sorted(out)


def _c_wrapguard(B, n):
    # unsigned int t = threadIdx.x;  if (t - 1 < n) y[t - 1] = x[t];        (n is unsigned too)
    out = []
    for t in range(B):
        t1 = (t - 1) % (1 << 32)
        if t1 < n:
            out += [(0, t, 0, "x", t, "read"), (0, t, 0, "y", t1, "write")]
    return _sorted(out)


def _c_reduce(B):
    # s[t] = in[blockIdx.x * blockDim.x + t];  __syncthreads();
    # for (stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    #     if (t < stride) s[t] += s[t + stride];  __syncthreads(); }
    # if (t == 0) out[blockIdx.x] = s[0];                                    (one block)
    out = []
    for t in range(B):
        out += [(0, t, 0, "in", t, "read"), (0, t, 0, "s", t, "write")]
        phase, stride = 1, B // 2
        while stride > 0:
            if t < stride:
                out += [(0, t, phase, "s", t, "read"), (0, t, phase, "s", t + stride, "read"),
                        (0, t, phase, "s", t, "write")]
            phase += 1
            stride >>= 1
        if t == 0:
            out += [(0, t, phase, "s", 0, "read"), (0, t, phase, "out", 0, "write")]
    return _sorted(out)


# ----- node constructors for the tests

def _tv(name, kind="kernel-parameter"):
    return {"kind": "var", "var": {"name": name, "var_kind": kind}}


def _tn(value):
    return {"kind": "num", "value": value}


def _tb(op, lhs, rhs, signed=None):
    node = {"kind": "binary", "op": op, "lhs": lhs, "rhs": rhs}
    if signed is not None:
        node["signed"] = signed
    return node


def _tr(op, lhs, rhs, signed=None):
    node = {"kind": "rel", "op": op, "lhs": lhs, "rhs": rhs}
    if signed is not None:
        node["signed"] = signed
    return node


def _tu(op, arg):
    return {"kind": "unary", "op": op, "arg": arg}


_T_SCALARS = {"int": ("sint", 4), "unsigned int": ("uint", 4), "long": ("sint", 8),
              "unsigned long": ("uint", 8), "char": ("sint", 1), "bool": ("bool", 1), "float": ("float", 4)}


def _tscalar(name):
    return {"name": name, "kind": _T_SCALARS[name][0], "bytes": _T_SCALARS[name][1]}


def _tc(type_name, arg):
    return {"kind": "convert", "type": _tscalar(type_name), "arg": arg}


def _tint(cond):
    return {"kind": "cast_int", "arg": cond}


def _tread(array="A", type_name="int"):
    return {"kind": "read", "array": array, "version": 0, "type": _tscalar(type_name), "address": False,
            "args": [_tn(0)]}


def _ta(array, *index, **options):
    return {"kind": "access", "id": None, "array": array, "index": list(index),
            "mode": options.get("mode", "write")}


def _tif(cond, then, orelse=()):
    return {"kind": "if", "cond": cond, "then": list(then), "else": list(orelse)}


def _tloop(name, lower, upper, body, direction="increase", op="add", by=1, cond=None, where=None):
    node = {"kind": "loop", "var": {"name": name, "var_kind": "loop-variable"}, "type": _tscalar("int"),
            "direction": direction, "lower": lower, "upper": upper, "step": {"op": op, "by": _tn(by)},
            "cond": cond or _TRUE, "body": list(body)}
    if where is not None:
        node["where"] = where
    return node


def _tdecl(name, body):
    return {"kind": "decl", "var": {"name": name, "var_kind": "decl"}, "cond": _TRUE, "body": list(body),
            "type": {"spelling": "int", "scalar": _tscalar("int"), "width": 4}}


_T_TID = _tv("threadIdx.x", "gpu-runtime")
_T_I = _tv("i", "loop-variable")
_T_SYNC = {"kind": "sync", "mode": "arrive_and_wait", "id": _tn(0), "participants": None, "syncthreads": True}


def _tfaial(code, params=(), name="k", level="block", block_dim=None, grid_dim=None):
    """A faial-protocol document of one kernel, as --all-dims exports it (no launch applied)."""
    def declared(var_name, kind, type_name):
        scalar = _tscalar(type_name)
        return {"var": {"name": var_name, "var_kind": kind},
                "type": {"spelling": type_name, "scalar": scalar, "width": scalar["bytes"]}}
    return {"format": FAIAL_FORMAT, "version": 1, "kernels": [{
        "name": name, "level": level, "subgroup": False, "visibility": "__global__",
        "block_dim": block_dim, "grid_dim": grid_dim, "arrays": [],
        "globals": [declared(p, "kernel-parameter", ty) for p, ty in params],
        "locals": [declared("threadIdx.x", "gpu-runtime", "unsigned int")],
        "pre": _TRUE, "code": list(code)}]}


def _tvalue(expression, declare=(), thread=0, **options):
    """What the faial reader makes of `expression`, for the last thread of a block of thread + 1.
    `declare` lists the kernel's parameters as (name, C type); `values` is what --param gives."""
    values = options.pop("values", {})
    doc = _tfaial([_ta("A", expression)], declare)
    found = faial_events(doc, Config(thread + 1, params=values, **options))
    return [e[4] for e in found if e[1] == thread]


def _tthread0(code, declare=(), **config):
    """(phase, buffer, index) of every event of thread 0 of block 0, in the order of the list."""
    config.setdefault("block_dim", 1)
    return [e[2:5] for e in faial_events(_tfaial(code, declare), config) if e[:2] == (0, 0)]


def _psite(mode, buffer, index, guard=(), binders=(), phase=None):
    return {"id": 0, "mode": mode, "buffer": buffer, "index": index, "guard": list(guard),
            "binders": [{"name": n, "lower": lo, "upper": hi} for n, lo, hi in binders],
            "block_phase": _tn(0) if phase is None else phase, "warp_phase": _tn(0), "line": 1}


def _pport(sites, name="k", params=()):
    for position, site in enumerate(sites):
        site["id"] = position
    return {"format": PORT_FORMAT, "version": 1, "kernels": [{
        "name": name, "params": [{"name": p, "type": "u32"} for p in params], "buffers": [],
        "sites": list(sites), "block_events": [{"kind": "sync"}], "warp_events": []}]}


def _pcall(name, a, b, bits=32):
    return {"kind": "call", "name": name, "bits": bits, "args": [a, b]}


def _pvalue(expression, **values):
    """What the port reader makes of `expression` (thread 0 of a block of one)."""
    found = port_events(_pport([_psite("write", "A", expression)]), Config(1, params=values))
    return [e[4] for e in found]


_P_TID, _P_BID = _tv("threadIdx.x", "gpu-runtime"), _tv("blockIdx.x", "gpu-runtime")
_P_BDIM = _tv("blockDim.x", "gpu-runtime")


def _port_saxpy():
    i = _tb("add", _tb("mul", _P_BID, _P_BDIM), _P_TID)
    guard = [_tr("lt", i, _tv("n"))]
    return _pport([_psite("read", "x", i, guard), _psite("read", "y", i, guard),
                   _psite("write", "y", i, guard)], "saxpy", ["n", "a"])


def _port_cav21():
    n = _tv("N")
    r, even = ("r", _tn(0), n), _tb("mul", _tn(2), _tv("r", "loop-variable"))   # two barriers a round
    odd = _tb("add", even, _tn(1))
    inner_i, inner_j = [r, ("i", _tn(0), n)], [r, ("j", _tn(0), n)]
    shifted = _tb("add", _P_TID, _tv("j", "loop-variable"))
    return _pport([_psite("read", "x", _P_TID, binders=inner_i, phase=even),
                   _psite("write", "y", _P_TID, binders=inner_i, phase=even),
                   _psite("read", "y", shifted, binders=inner_j, phase=odd),
                   _psite("write", "x", _P_TID, binders=inner_j, phase=odd)], "saxpy", ["N", "a"])


def _port_strided():
    i = _tv("i", "loop-variable")
    on_stride = [_tr("eq", _tb("mod", _tb("sub", i, _P_TID), _P_BDIM), _tn(0))]
    values = [("i", _P_TID, _tv("n"))]
    return _pport([_psite("read", "x", i, on_stride, values), _psite("write", "y", i, on_stride, values)],
                  "strided", ["n"])


def _port_wrapguard():
    t1 = _pcall("wrapping_sub", _P_TID, _tn(1), 32)
    guard = [_tr("lt", t1, _tv("n"))]
    return _pport([_psite("read", "x", _P_TID, guard), _psite("write", "y", t1, guard)], "wrapguard", ["n"])


def _port_gather():
    i = _tb("add", _tb("mul", _P_BID, _P_BDIM), _P_TID)
    guard = [_tr("lt", i, _tv("n"))]
    loaded = {"kind": "load", "array": "idx", "index": i}     # nobody writes idx
    return _pport([_psite("read", "idx", i, guard), _psite("read", "x", i, guard),
                   _psite("write", "y", loaded, guard)], "gather", ["n"])


def _test_exports(t):
    saxpy = json.loads(_T_SAXPY_B4)
    t.equal("saxpy, block-dim 4, n = 3, written out",
            faial_events(saxpy, Config(4, params={"n": 3})),
            [(0, 0, 0, "x", 0, "read"), (0, 0, 0, "y", 0, "read"), (0, 0, 0, "y", 0, "write"),
             (0, 1, 0, "x", 1, "read"), (0, 1, 0, "y", 1, "read"), (0, 1, 0, "y", 1, "write"),
             (0, 2, 0, "x", 2, "read"), (0, 2, 0, "y", 2, "read"), (0, 2, 0, "y", 2, "write")])
    for n in (0, 1, 4, 9):
        t.equal("saxpy, block-dim 4, n = %d" % n, faial_events(saxpy, {"block_dim": 4, "params": {"n": n}}),
                _c_saxpy(4, 1, n))
    t.error("saxpy without a value for n", "'n'", lambda: faial_events(saxpy, Config(4)))
    t.error("saxpy exported for block-dim 4, run with 8", "block_dim [4, 1, 1]",
            lambda: faial_events(saxpy, Config(8, params={"n": 3})))
    t.error("saxpy exported for one block, run with two", "grid_dim [1, 1, 1]",
            lambda: faial_events(saxpy, Config(4, 2, {"n": 3})))
    alldims = json.loads(_T_SAXPY_ALLDIMS)
    for B in (1, 2, 4):
        for G in (1, 3):
            for n in (0, 5, 40):
                t.equal("saxpy --all-dims, block-dim %d, grid-dim %d, n = %d" % (B, G, n),
                        faial_events(alldims, Config(B, G, {"n": n})), _c_saxpy(B, G, n))

    cav21 = json.loads(_T_CAV21_B4)
    t.equal("cav21, block-dim 4, N = 1, thread 2 written out",
            [e for e in faial_events(cav21, Config(4, params={"N": 1})) if e[1] == 2],
            [(0, 2, 0, "x", 2, "read"), (0, 2, 0, "y", 2, "write"),
             (0, 2, 1, "x", 2, "write"), (0, 2, 1, "y", 2, "read")])
    for N in (0, 1, 2, 3):
        t.equal("cav21, block-dim 4, N = %d" % N, faial_events(cav21, Config(4, params={"N": N})),
                _c_cav21(4, N))

    strided = json.loads(_T_STRIDED_B4)
    for n in (0, 3, 10, 17):
        config = Config(4, params={"n": n})
        t.equal("strided, block-dim 4, n = %d" % n, faial_events(strided, config), _c_strided(4, n))
        t.equal("strided, n = %d: `where` agrees with the loop, no warning" % n, config.warnings, [])

    gather = json.loads(_T_GATHER_B4)       # if (i < n) y[idx[i]] = x[i];
    t.equal("gather, block-dim 4, n = 3: the written index is what the memory image holds in idx",
            faial_events(gather, Config(4, params={"n": 3})),
            _sorted([e for i in range(3) for e in (
                (0, i, 0, "idx", i, "read"), (0, i, 0, "x", i, "read"),
                (0, i, 0, "y", memory_image("idx", [i], 4, 1), "write"))]))

    wrapguard = json.loads(_T_WRAPGUARD_B4)
    t.equal("wrapguard, block-dim 4, n = 2, written out: thread 0 wraps and stays out",
            faial_events(wrapguard, Config(4, params={"n": 2})),
            [(0, 1, 0, "x", 1, "read"), (0, 1, 0, "y", 0, "write"),
             (0, 2, 0, "x", 2, "read"), (0, 2, 0, "y", 1, "write")])
    for n in (0, 1, 9):
        t.equal("wrapguard, block-dim 4, n = %d" % n, faial_events(wrapguard, Config(4, params={"n": n})),
                _c_wrapguard(4, n))

    reduce4 = faial_events(json.loads(_T_REDUCE_B4), Config(4))
    t.equal("reduce, block-dim 4", reduce4, _c_reduce(4))
    t.equal("reduce, block-dim 4, thread 1 written out", [e for e in reduce4 if e[1] == 1],
            [(0, 1, 0, "in", 1, "read"), (0, 1, 0, "s", 1, "write"),
             (0, 1, 1, "s", 1, "read"), (0, 1, 1, "s", 1, "write"), (0, 1, 1, "s", 3, "read")])
    t.equal("reduce: thread 0 reads s[0] and writes out[0] after three barriers",
            [e for e in reduce4 if e[2] == 3], [(0, 0, 3, "out", 0, "write"), (0, 0, 3, "s", 0, "read")])

    # if (flag[t] > 0) y[t] = x[t]; else z[t] = x[t];   for (k = 0; k < flag[t]; k++) z[n + k] = 1;
    branches = faial_events(json.loads(_T_BRANCHES_B4), Config(4, params={"n": 7}))
    flags = [memory_image("flag", [i], 4, 1) for i in range(4)]    # nobody writes flag
    t.equal("branches: a condition and a loop bound on data follow the memory image",
            branches, _sorted([e for i in range(4) for e in (
                [(0, i, 0, "flag", i, "read"), (0, i, 0, "x", i, "read"),
                 (0, i, 0, "y", i, "write") if flags[i] > 0 else (0, i, 0, "z", i, "write")]
                + [(0, i, 0, "z", 7 + k, "write") for k in range(flags[i])])]))
    t.equal("the memory image: values in range, and not all the same",
            (all(0 <= f < MEMORY_VALUES for f in flags), len(set(flags)) > 1), (True, True))

    grid2d = json.loads(_T_GRID2D_B4)       # for (int j = n; j >= 0; j -= 2) m[t][j] = t;
    config = Config(4, params={"n": 4})
    t.equal("grid2d, n = 4: two-dimensional indices", faial_events(grid2d, config),
            _sorted([(0, i, 0, "m", "%d,%d" % (i, j), "write") for i in range(4) for j in (4, 2, 0)]))
    t.equal("grid2d, n = 4: no warning", config.warnings, [])
    config = Config(4, params={"n": 5})
    t.equal("grid2d, n = 5: the countdown visits 5, 3, 1", faial_events(grid2d, config),
            _sorted([(0, i, 0, "m", "%d,%d" % (i, j), "write") for i in range(4) for j in (5, 3, 1)]))
    t.equal("grid2d, n = 5: one warning, `where` says the even values",
            [("`where`" in w, "'j'" in w) for w in config.warnings], [(True, True)])


def _test_c_semantics(t):
    u, z, s = ("u", "unsigned int"), ("z", "unsigned long"), ("s", "int")
    t.equal("-7 / 2 truncates", _tvalue(_tb("div", _tn(-7), _tn(2), True)), [-3])
    t.equal("-7 % 2 has the sign of the dividend", _tvalue(_tb("mod", _tn(-7), _tn(2), True)), [-1])
    t.equal("7 / -2", _tvalue(_tb("div", _tn(7), _tn(-2), True)), [-3])
    t.equal("7 % -2", _tvalue(_tb("mod", _tn(7), _tn(-2), True)), [1])
    t.equal("x / 0 has no value", _tvalue(_tb("div", _tn(7), _tn(0), True)), ["?"])
    t.equal("x % 0 has no value, unsigned", _tvalue(_tb("mod", _T_TID, _tn(0), False)), ["?"])
    t.equal("signed arithmetic is not wrapped", _tvalue(_tb("mul", _tv("s"), _tn(4), True), [s],
                                                        values={"s": 1 << 30}), [1 << 32])
    t.equal("threadIdx.x - 1 at thread 0, unsigned int", _tvalue(_tb("sub", _T_TID, _tn(1), False)),
            [4294967295])
    t.equal("u - 1 at u = 0, unsigned int", _tvalue(_tb("sub", _tv("u"), _tn(1), False), [u],
                                                    values={"u": 0}), [4294967295])
    t.equal("z - 1 at z = 0, unsigned long", _tvalue(_tb("sub", _tv("z"), _tn(1), False), [z],
                                                     values={"z": 0}), [(1 << 64) - 1])
    t.equal("(unsigned long)threadIdx.x - 1: the wider operand decides",
            _tvalue(_tb("sub", _tc("unsigned long", _T_TID), _tn(1), False)), [(1 << 64) - 1])
    t.equal("0 - 1 unsigned, no operand says a width", _tvalue(_tb("sub", _tn(0), _tn(1), False)), ["?"])
    t.equal("3 * 5 unsigned, no width needed", _tvalue(_tb("mul", _tn(3), _tn(5), False)), [15])
    t.equal("u * u wraps at 32 bits", _tvalue(_tb("mul", _tv("u"), _tv("u"), False), [u],
                                              values={"u": 1 << 16}), [0])
    t.equal("unsigned division converts first: (0u - 1) / 2",
            _tvalue(_tb("div", _tb("sub", _T_TID, _tn(1), False), _tn(2), False)), [2147483647])
    t.equal("(int)(threadIdx.x - 1) at thread 0", _tvalue(_tc("int", _tb("sub", _T_TID, _tn(1), False))), [-1])
    t.equal("(char)200", _tvalue(_tc("char", _tn(200))), [-56])
    t.equal("(unsigned int)-1", _tvalue(_tc("unsigned int", _tn(-1))), [4294967295])
    t.equal("(long)(unsigned int)-1", _tvalue(_tc("long", _tc("unsigned int", _tn(-1)))), [4294967295])
    t.equal("(bool)7", _tvalue(_tc("bool", _tn(7))), [1])
    t.equal("(float)3 is not an index", _tvalue(_tc("float", _tn(3))), ["?"])
    t.equal("a read of an int array nobody writes is a value of the memory image",
            _tvalue(_tread("B")), [memory_image("B", [0], 1, 1)])
    t.equal("a read of a float array is not: floats are not computed with",
            _tvalue(_tc("int", _tread("B", "float"))), ["?"])
    t.equal("a comparison of a float read may hold, whatever the image holds",
            _tthread0([_tif(_tr("lt", _tread("B", "float"), _tn(-1), True), [_ta("A", _tn(1))], [_ta("A", _tn(2))])]),
            [(0, "A", 1), (0, "A", 2)])
    t.equal("a char computes as int: (char)100 + (char)100",
            _tvalue(_tb("add", _tc("char", _tn(100)), _tc("char", _tn(100)), True)), [200])
    t.equal("-8 >> 1, signed", _tvalue(_tb("shr", _tn(-8), _tn(1), True)), [-4])
    t.equal("(unsigned int)-8 >> 1", _tvalue(_tb("shr", _tc("unsigned int", _tn(-8)), _tn(1), False)),
            [2147483644])
    t.equal("-8 >> 1 unsigned without a width", _tvalue(_tb("shr", _tn(-8), _tn(1), False)), ["?"])
    t.equal("1 << 40, no type", _tvalue(_tb("shl", _tn(1), _tn(40))), [1 << 40])
    t.equal("(unsigned int)3 << 31 wraps", _tvalue(_tb("shl", _tc("unsigned int", _tn(3)), _tn(31))),
            [2147483648])
    t.equal("a shift by the width is undefined", _tvalue(_tb("shl", _tc("unsigned int", _tn(3)), _tn(32))),
            ["?"])
    t.equal("a shift by a negative amount is undefined", _tvalue(_tb("shr", _tn(8), _tn(-1), True)), ["?"])
    t.equal("13 & 6", _tvalue(_tb("bit_and", _tn(13), _tn(6))), [4])
    t.equal("12 | 3, 12 ^ 5", _tvalue(_tb("add", _tb("bit_or", _tn(12), _tn(3)),
                                           _tb("bit_xor", _tn(12), _tn(5)), True)), [15 + 9])
    t.equal("~threadIdx.x at thread 0", _tvalue(_tu("bit_not", _T_TID)), [4294967295])
    t.equal("~5, signed", _tvalue(_tu("bit_not", _tn(5))), [-6])
    t.equal("-(s), signed", _tvalue(_tu("neg", _tv("s")), [s], values={"s": 3}), [-3])
    t.equal("-(u) at u = 1, unsigned int", _tvalue(_tu("neg", _tv("u")), [u], values={"u": 1}), [4294967295])
    t.error("an arithmetic operator without `signed`", "signed", lambda: _tvalue(_tb("add", _tn(1), _tn(2))))

    wrapped = _tb("sub", _T_TID, _tn(1), False)
    t.equal("threadIdx.x - 1 < 2, unsigned, at threads 0..3",
            [_tvalue(_tint(_tr("lt", wrapped, _tn(2), False)), thread=i) for i in range(4)],
            [[0], [1], [1], [0]])
    t.equal("-1 < 2, signed", _tvalue(_tint(_tr("lt", _tn(-1), _tn(2), True))), [1])
    t.equal("(unsigned int)-1 == -1: compared as unsigned",
            _tvalue(_tint(_tr("eq", _tc("unsigned int", _tn(-1)), _tn(-1)))), [1])
    t.equal("(long)(unsigned int)-1 != -1: long holds the value",
            _tvalue(_tint(_tr("ne", _tc("long", _tc("unsigned int", _tn(-1))), _tn(-1)))), [1])
    t.error("an ordering without `signed`", "signed", lambda: _tvalue(_tint(_tr("lt", _tn(1), _tn(2)))))

    data = _tr("gt", _tread(), _tn(0), True)                       # a condition on what the array holds
    false, true = {"kind": "bool", "value": False}, _TRUE
    t.equal("false && data", _tvalue(_tint({"kind": "and", "lhs": false, "rhs": data})), [0])
    t.equal("data && false", _tvalue(_tint({"kind": "and", "lhs": data, "rhs": false})), [0])
    t.equal("true && data", _tvalue(_tint({"kind": "and", "lhs": true, "rhs": data})), ["?"])
    t.equal("data || true", _tvalue(_tint({"kind": "or", "lhs": data, "rhs": true})), [1])
    t.equal("false || data", _tvalue(_tint({"kind": "or", "lhs": false, "rhs": data})), ["?"])
    t.equal("!data", _tvalue(_tint({"kind": "not", "arg": data})), ["?"])
    t.equal("!(1 < 2)", _tvalue(_tint({"kind": "not", "arg": _tr("lt", _tn(1), _tn(2), True)})), [0])
    t.equal("false && (1 / 0 > 0) is false", _tvalue(_tint({"kind": "and", "lhs": false, "rhs": _tr(
        "gt", _tb("div", _tn(1), _tn(0), True), _tn(0), True)})), [0])
    t.equal("cast_bool", _tvalue(_tint({"kind": "cast_bool", "arg": _tn(5)})), [1])
    t.equal("thread_unif is not known per thread",
            _tvalue(_tint({"kind": "thread_unif", "arg": _T_TID})), ["?"])
    t.equal("pred is not known", _tvalue(_tint({"kind": "pred", "name": "__is_pow2", "args": [_tn(4)]})), ["?"])
    t.equal("distinct(1, 2, 3)", _tvalue(_tint({"kind": "distinct", "args": [_tn(1), _tn(2), _tn(3)]})), [1])
    t.equal("distinct(1, data, 1)",
            _tvalue(_tint({"kind": "distinct", "args": [_tn(1), _tread(), _tn(1)]})), [0])
    t.equal("distinct(1, data)", _tvalue(_tint({"kind": "distinct", "args": [_tn(1), _tread()]})), ["?"])
    choice = {"kind": "if", "cond": data, "then": _tn(4), "else": _tn(4)}
    t.equal("data ? 4 : 4", _tvalue(choice), [4])
    choice = {"kind": "if", "cond": data, "then": _tn(4), "else": _tn(5)}
    t.equal("data ? 4 : 5", _tvalue(choice), ["?"])
    choice = {"kind": "if", "cond": _tr("lt", _T_TID, _tn(1), False), "then": _tn(4), "else": _tread()}
    t.equal("threadIdx.x < 1 ? 4 : data, threads 0 and 1", [_tvalue(choice, thread=i) for i in (0, 1)],
            [[4], ["?"]])
    t.equal("a read, plus one", _tvalue(_tb("add", _tread(), _tn(1), True)), ["?"])

    smaller = {"kind": "call", "name": "min", "args": [_T_TID, _tn(1)]}
    t.equal("a call is unknown", [_tvalue(smaller, thread=i) for i in (0, 2)], [["?"], ["?"]])
    t.equal("min, with interpret_calls", [_tvalue(smaller, thread=i, interpret_calls=True) for i in (0, 2)],
            [[0], [1]])
    t.equal("max, with interpret_calls",
            _tvalue({"kind": "call", "name": "max", "args": [_tn(-3), _tn(2)]}, interpret_calls=True), [2])
    t.equal("divUp(7, 2), with interpret_calls",
            _tvalue({"kind": "call", "name": "divUp", "args": [_tn(7), _tn(2)]}, interpret_calls=True), [4])
    t.equal("another call stays unknown with interpret_calls",
            _tvalue({"kind": "call", "name": "__popc", "args": [_tn(7)]}, interpret_calls=True), ["?"])
    t.error("an expression kind nobody documented", "'sqrt'", lambda: _tvalue({"kind": "sqrt", "arg": _tn(4)}))


def _test_loops_and_phases(t):
    def values(lower, upper, **loop):
        return [e[2] for e in _tthread0([_tloop("i", _tn(lower), _tn(upper), [_ta("A", _T_I)], **loop)])]

    t.equal("2..11 step 3", values(2, 11, by=3), [2, 5, 8, 11])
    t.equal("2..10 step 3", values(2, 10, by=3), [2, 5, 8])
    t.equal("an empty range", values(3, 2), [])
    t.equal("10 down to 0 by 3 starts at the upper bound", values(0, 10, direction="decrease", by=3),
            [1, 4, 7, 10])
    t.equal("1..10 times 2", values(1, 10, op="mul", by=2), [1, 2, 4, 8])
    t.equal("3..20 times 2 starts at 3", values(3, 20, op="mul", by=2), [3, 6, 12])
    t.equal("6 down to 1, halving", values(1, 6, direction="decrease", op="mul", by=2), [1, 3, 6])
    t.equal("a loop of one value", values(5, 5), [5])
    t.error("a step of 0 does not advance", "does not advance", lambda: values(0, 3, by=0))
    t.error("a factor of 1 does not advance", "does not advance", lambda: values(1, 3, op="mul", by=1))
    t.error("halving 0 does not advance", "does not advance",
            lambda: values(0, 4, direction="decrease", op="mul", by=2))
    t.error("a run that is too large", "too large",
            lambda: faial_events(_tfaial([_tloop("i", _tn(0), _tn(10 ** 9), [_ta("A", _T_I)])]),
                                 Config(1, max_steps=1000)))

    own = _tr("eq", _tc("unsigned int", _T_I), _T_TID)             # __assume(i == threadIdx.x) in a loop
    code = [_tloop("i", _tn(0), _tn(5), [_ta("A", _T_I)], cond=own)]
    t.equal("`cond` selects the iterations",
            [e[4] for e in faial_events(_tfaial(code), Config(3)) if e[1] == 2], [2])
    maybe = _tr("gt", _tread(), _tn(0), True)
    # i = 0 may run: A[0] in phase 0, then phase 0 or 1. i = 1 may run: A[1] in either, then 0, 1 or 2.
    code = [_tloop("i", _tn(0), _tn(1), [_ta("A", _T_I), _T_SYNC], cond=maybe), _ta("B", _tn(0))]
    t.equal("an iteration that may run: its barrier may have happened", _tthread0(code),
            [(0, "A", 0), (0, "A", 1), (0, "B", 0), (1, "A", 1), (1, "B", 0), (2, "B", 0)])
    t.equal("nested loops, the inner bound depends on the outer variable",
            [e[2] for e in _tthread0([_tloop("i", _tn(0), _tn(2), [
                _tloop("j", _T_I, _tn(2), [_ta("A", _T_I, _tv("j", "loop-variable"))])])])],
            ["0,0", "0,1", "0,2", "1,1", "1,2", "2,2"])

    unknown_upper = _tb("sub", _tread(), _tn(1), True)
    code = [_tloop("i", _tn(0), unknown_upper, [_ta("A", _tb("add", _T_I, _tn(1), True)), _ta("B", _tn(7))])]
    t.equal("a loop bounded by data: the body once, its variable unknown", _tthread0(code),
            [(0, "A", "?"), (0, "B", 7)])
    code = [_tloop("i", _tn(0), unknown_upper, [_ta("A", _tn(0)), _T_SYNC])]
    t.error("a barrier in a loop bounded by data", "__syncthreads()", lambda: _tthread0(code))
    code = [_tloop("i", _tn(0), unknown_upper, [_ta("A", _tn(0))], cond={"kind": "bool", "value": False})]
    t.equal("a loop bounded by data whose `cond` is false", _tthread0(code), [])

    code = [_ta("A", _tn(0)), _T_SYNC, _ta("A", _tn(1)), dict(_T_SYNC, syncthreads=False), _ta("A", _tn(2)),
            _tloop("i", _tn(0), _tn(2), [_T_SYNC, _ta("B", _T_I)]), _ta("A", _tn(3))]
    t.equal("phases: only __syncthreads() counts, once per iteration", _tthread0(code),
            [(0, "A", 0), (1, "A", 1), (1, "A", 2), (2, "B", 0), (3, "B", 1), (4, "A", 3), (4, "B", 2)])
    code = [_tif(maybe, [_T_SYNC, _ta("A", _tn(1))], [_ta("A", _tn(2))]), _ta("A", _tn(3))]
    t.equal("a barrier under a condition on data: both phases afterwards", _tthread0(code),
            [(0, "A", 2), (0, "A", 3), (1, "A", 1), (1, "A", 3)])
    code = [_tif(maybe, [_T_SYNC], [_T_SYNC]), _ta("A", _tn(3))]
    t.equal("a barrier on both sides: one phase afterwards", _tthread0(code), [(1, "A", 3)])
    code = [_tif(_tr("lt", _T_TID, _tn(1), False), [_ta("A", _tn(1))], [_ta("A", _tn(2))])]
    t.equal("a known condition takes one side, per thread",
            [(e[1], e[4]) for e in faial_events(_tfaial(code), Config(2))], [(0, 1), (1, 2)])

    code = [_ta("A", _tn(5)), _ta("A", _tread()), _ta("A", _tn(10)), _ta("A", _tn(5), mode="read"),
            _ta("M", _tn(1), _tread()), _ta("M"), _ta("C", _tn(0), mode="atomic")]
    t.equal("order of the list: integers, then the rest; several dimensions; no dimension; atomic",
            faial_events(_tfaial(code), Config(1)),
            [(0, 0, 0, "A", 5, "read"), (0, 0, 0, "A", 5, "write"), (0, 0, 0, "A", 10, "write"),
             (0, 0, 0, "A", "?", "write"), (0, 0, 0, "C", 0, "atomic"), (0, 0, 0, "M", "", "write"),
             (0, 0, 0, "M", "1,?", "write")])
    t.error("an access with another mode", "mode", lambda: _tthread0([_ta("A", _tn(0), mode="execute")]))
    t.error("a statement kind nobody documented", "'goto'", lambda: _tthread0([{"kind": "goto"}]))


def _test_variables_and_documents(t):
    n = ("n", "int")
    t.error("a kernel parameter without a value is named", "'n'", lambda: _tvalue(_tv("n"), [n]))
    t.equal("a kernel parameter with a value", _tvalue(_tv("n"), [n], values={"n": 9}), [9])
    t.equal("`decl` hides a parameter of the same name",
            _tthread0([_ta("A", _tv("n")), _tdecl("n", [_ta("B", _tv("n"))])], [n], params={"n": 9}),
            [(0, "A", 9), (0, "B", "?")])
    t.equal("a loop variable hides a parameter of the same name",
            _tthread0([_tloop("n", _tn(1), _tn(2), [_ta("A", _tv("n", "loop-variable"))])], [n]),
            [(0, "A", 1), (0, "A", 2)])
    t.error("a parameter exported with the kind `decl` at its use is still a parameter", "'n'",
            lambda: _tvalue(_tv("n", "decl"), [n]))
    t.equal("threadIdx.x exported with the kind `decl` is still the thread",
            _tvalue(_tv("threadIdx.x", "decl"), thread=3), [3])
    t.equal("a variable nobody declares, of kind `decl`, is unknown", _tvalue(_tv("tmp", "decl")), ["?"])
    t.error("a variable nobody declares, of kind kernel-parameter, needs a value", "'m'",
            lambda: _tvalue(_tv("m")))
    t.equal("--param does not set a variable that is not a parameter",
            _tvalue(_tv("tmp", "decl"), values={"tmp": 4}), ["?"])
    t.equal("the launch: indices of the other axes are 0, dimensions 1",
            _tvalue(_tb("add", _tb("mul", _tv("blockDim.y", "gpu-runtime"), _tn(10), False),
                        _tv("threadIdx.z", "gpu-runtime"), False)), [10])
    t.equal("blockDim.x and gridDim.x",
            [e[4] for e in faial_events(_tfaial([_ta("A", _tb("add", _tb("mul", _tv(
                "gridDim.x", "gpu-runtime"), _tn(100), False), _tv("blockDim.x", "gpu-runtime"), False))]),
                Config(3, 2))][:1], [203])
    t.error("a launch variable as a parameter", "launch variable", lambda: Config(4, params={"blockDim.x": 4}))
    t.error("block_dim 0", "block_dim", lambda: Config(0))
    t.error("a parameter that is not an integer", "integer", lambda: Config(4, params={"n": "3"}))
    t.error("a configuration with an unknown key", "configuration",
            lambda: faial_events(_tfaial([]), {"block_dim": 4, "blocks": 2}))

    doc = _tfaial([_ta("A", _tn(0))])
    t.error("another format", "not a faial-protocol", lambda: faial_events(dict(doc, format="x"), Config(1)))
    t.error("another version", "version 2", lambda: faial_events(dict(doc, version=2), Config(1)))
    t.error("the port's reader on a faial document", "not a verus-gpu-protocol",
            lambda: port_events(doc, Config(1)))
    two = dict(doc, kernels=doc["kernels"] + _tfaial([_ta("B", _tn(1))], name="other")["kernels"])
    t.error("two kernels and no choice", "--kernel", lambda: faial_events(two, Config(1)))
    t.equal("two kernels, one chosen", faial_events(two, Config(1, kernel="other")),
            [(0, 0, 0, "B", 1, "write")])
    t.error("a kernel that is not there", "'nope'", lambda: faial_events(two, Config(1, kernel="nope")))
    levels = dict(doc, kernels=_tfaial([_ta("G", _tn(1))], level="grid")["kernels"] + doc["kernels"])
    t.equal("the grid-level entry of --all-levels is not run", faial_events(levels, Config(1)),
            [(0, 0, 0, "A", 0, "write")])
    t.error("only a grid-level entry", "no kernel to run",
            lambda: faial_events(_tfaial([_ta("G", _tn(1))], level="grid"), Config(1)))
    t.error("no kernel", "no kernel to run", lambda: faial_events(dict(doc, kernels=[]), Config(1)))
    t.error("a two-dimensional block", "one-dimensional",
            lambda: faial_events(_tfaial([], block_dim=[4, 2, 1]), Config(4)))
    t.equal("--param", _params(["n=3", "m=0x10", "k=-2"]), {"n": 3, "m": 16, "k": -2})
    t.error("--param without a value", "NAME=INTEGER", lambda: _params(["n"]))
    t.error("--param twice", "twice", lambda: _params(["n=1", "n=2"]))


def _test_port(t):
    t.equal("div and mod are Euclidean: -7 by 2",
            _pvalue(_tb("add", _tb("mul", _tb("div", _tn(-7), _tn(2)), _tn(100)), _tb("mod", _tn(-7), _tn(2)))),
            [-4 * 100 + 1])
    t.equal("7 div -2, 7 mod -2", _pvalue(_tb("add", _tb("mul", _tb("div", _tn(7), _tn(-2)), _tn(100)),
                                              _tb("mod", _tn(7), _tn(-2)))), [-3 * 100 + 1])
    t.equal("-7 div -2", _pvalue(_tb("div", _tn(-7), _tn(-2))), [4])
    t.equal("17 div 5 * 10 + 17 mod 5", _pvalue(_tb("add", _tb("mul", _tb("div", _tn(17), _tn(5)), _tn(10)),
                                                   _tb("mod", _tn(17), _tn(5)))), [32])
    t.error("a division by zero", "division by zero", lambda: _pvalue(_tb("div", _tn(1), _tn(0))))
    t.equal("no wrap-around: 0 - 1", _pvalue(_tb("sub", _tn(0), _tn(1))), [-1])
    t.equal("wrapping_sub, 32 bits", _pvalue(_pcall("wrapping_sub", _tn(0), _tn(1), 32)), [4294967295])
    t.equal("wrapping_sub, 64 bits", _pvalue(_pcall("wrapping_sub", _tn(0), _tn(1), 64)), [(1 << 64) - 1])
    t.equal("wrapping_add, 32 bits", _pvalue(_pcall("wrapping_add", _tn(4294967295), _tn(2), 32)), [1])
    t.equal("wrapping_mul, 32 bits", _pvalue(_pcall("wrapping_mul", _tn(1 << 16), _tn(1 << 16), 32)), [0])
    t.equal("wrapping_mul, 64 bits", _pvalue(_pcall("wrapping_mul", _tn(1 << 16), _tn(1 << 16), 64)), [1 << 32])
    t.equal("min, max", _pvalue(_tb("add", _tb("mul", _pcall("min", _tn(3), _tn(-2)), _tn(10)),
                                    _pcall("max", _tn(3), _tn(-2)))), [-17])
    t.error("wrapping_add with 16 bits", "bits", lambda: _pvalue(_pcall("wrapping_add", _tn(1), _tn(2), 16)))
    t.error("another call", "'popcount'", lambda: _pvalue(_pcall("popcount", _tn(1), _tn(2))))
    t.equal("shl, shr, bit_and, bit_or, bit_xor, neg, bit_not",
            [_pvalue(e)[0] for e in (_tb("shl", _tn(3), _tn(4)), _tb("shr", _tn(-8), _tn(1)),
                                     _tb("bit_and", _tn(13), _tn(6)), _tb("bit_or", _tn(12), _tn(3)),
                                     _tb("bit_xor", _tn(12), _tn(5)), _tu("neg", _tn(5)),
                                     _tu("bit_not", _tn(5)))],
            [48, -4, 4, 15, 9, -5, -6])
    choice = {"kind": "if", "cond": _tr("lt", _tn(1), _tn(2)), "then": _tn(7), "else": _tn(8)}
    t.equal("if", _pvalue(choice), [7])
    t.equal("a parameter", _pvalue(_tv("n"), n=12), [12])
    t.error("a parameter without a value is named", "'n'", lambda: _pvalue(_tv("n")))
    t.error("a `signed` field", "signed", lambda: _pvalue(_tb("add", _tn(1), _tn(2), False)))
    flagged = _pport([_psite("read", "A", _tn(0), [_tr("lt", _tn(1), _tn(2), True)])])
    t.error("a `signed` field on a relation", "signed", lambda: port_events(flagged, Config(1)))
    t.error("convert", "'convert'", lambda: _pvalue(_tc("int", _tn(1))))
    t.error("a loop variable outside its binder", "'j'", lambda: _pvalue(_tv("j", "loop-variable")))
    t.error("a variable of another kind", "'decl'", lambda: _pvalue(_tv("x", "decl")))
    t.error("a launch variable nobody knows", "'warpIdx'", lambda: _pvalue(_tv("warpIdx", "gpu-runtime")))
    t.error("mode atomic", "mode", lambda: port_events(_pport([_psite("atomic", "A", _tn(0))]), Config(1)))
    t.error("a site without block_phase", "block_phase", lambda: port_events(
        _pport([{"id": 0, "mode": "read", "buffer": "A", "index": _tn(0)}]), Config(1)))
    t.error("a site of an asynchronous copy", "asynchronous copy", lambda: port_events(
        _pport([dict(_psite("write", "A", _tn(0)), until=_tn(1))]), Config(1)))

    i, j = _tv("i", "loop-variable"), _tv("j", "loop-variable")
    pairs = _psite("write", "A", _tb("add", _tb("mul", i, _tn(10)), j),
                   binders=[("i", _tn(0), _tn(3)), ("j", i, _tn(3))], phase=i)
    t.equal("binders: lower <= name < upper, a later bound may use an earlier binder; phase per assignment",
            [(e[2], e[4]) for e in port_events(_pport([pairs]), Config(1))],
            [(0, 0), (0, 1), (0, 2), (1, 11), (1, 12), (2, 22)])
    guarded = _psite("read", "A", _tn(1), [_tr("ne", _tv("n"), _tn(0)),
                                           _tr("gt", _tb("div", _tn(6), _tv("n")), _tn(1))])
    t.equal("guards are read in order: the second is not reached when the first fails",
            [port_events(_pport([guarded]), Config(1, params={"n": v})) for v in (0, 2, 6)],
            [[], [(0, 0, 0, "A", 1, "read")], []])
    t.equal("index null is any cell; threads and blocks",
            port_events(_pport([_psite("write", "A", None, [_tr("eq", _P_TID, _tn(1))], phase=_P_BID)]),
                        Config(2, 2)), [(0, 1, 0, "A", "?", "write"), (1, 1, 1, "A", "?", "write")])
    odd = dict(_port_saxpy())
    odd["kernels"] = [dict(odd["kernels"][0], block_events="not even a list", warp_events=None, extra=1)]
    t.equal("block_events and warp_events are not read", port_events(odd, Config(4, params={"n": 3})),
            _c_saxpy(4, 1, 3))
    t.equal("saxpy from the port, two blocks", port_events(_port_saxpy(), Config(4, 2, {"n": 6})),
            _c_saxpy(4, 2, 6))
    t.equal("cav21 from the port", port_events(_port_cav21(), Config(4, params={"N": 2})), _c_cav21(4, 2))
    t.equal("strided from the port", port_events(_port_strided(), Config(4, params={"n": 10})),
            _c_strided(4, 10))
    t.equal("wrapguard from the port", port_events(_port_wrapguard(), Config(4, params={"n": 2})),
            _c_wrapguard(4, 2))
    t.error("another version", "version 3", lambda: port_events(dict(_port_saxpy(), version=3), Config(1)))

    # a load from a cell the kernel may store to: not a value here, as for the other reader
    scoped = {"kind": "load", "array": "f", "index": _tn(0), "scope": "block", "block_phase": _tn(0)}
    in_warp = dict(scoped, scope="warp", warp_phase=_tn(1))
    maybe = _tr("gt", scoped, _tn(0))
    t.equal("a load with a scope is an unknown index", _pvalue(_tb("add", scoped, _tn(1))), ["?"])
    t.equal("the same for the scope of a warp", _pvalue(in_warp), ["?"])
    t.equal("a load without a scope, from an unknown cell, is unknown too",
            _pvalue({"kind": "load", "array": "a", "index": scoped}), ["?"])
    t.error("a scope nobody documented", "'grid'", lambda: _pvalue(dict(scoped, scope="grid")))
    t.error("a scope without its phase", "block_phase",
            lambda: _pvalue({"kind": "load", "array": "f", "index": _tn(0), "scope": "block"}))
    t.equal("a guard on it may hold: the site is listed",
            port_events(_pport([_psite("write", "A", _tn(3), [maybe])]), Config(1)), [(0, 0, 0, "A", 3, "write")])
    t.equal("a guard that fails beside it: the site is not listed",
            port_events(_pport([_psite("write", "A", _tn(3), [maybe, _tr("lt", _tn(2), _tn(1))])]), Config(1)), [])
    t.equal("and, or, not on it",
            [port_events(_pport([_psite("write", "A", _tn(3), [g])]), Config(1)) != [] for g in (
                {"kind": "and", "lhs": maybe, "rhs": _tr("lt", _tn(2), _tn(1))},
                {"kind": "and", "lhs": maybe, "rhs": _tr("lt", _tn(1), _tn(2))},
                {"kind": "or", "lhs": maybe, "rhs": _tr("lt", _tn(2), _tn(1))},
                {"kind": "not", "arg": maybe})], [False, True, True, True])
    after = _tb("add", {"kind": "if", "cond": maybe, "then": _tn(1), "else": _tn(0)}, _tn(1))
    t.equal("a phase that a condition on it chooses: the site once per phase",
            port_events(_pport([_psite("write", "A", _tn(1), phase=after)]), Config(1)),
            [(0, 0, 1, "A", 1, "write"), (0, 0, 2, "A", 1, "write")])
    same = {"kind": "if", "cond": maybe, "then": _tn(4), "else": _tn(4)}
    t.equal("a choice between equal values is that value", _pvalue(same), [4])
    t.error("a phase that is such a value itself", "phases have no bound",
            lambda: port_events(_pport([_psite("write", "A", _tn(1), phase=scoped)]), Config(1)))
    # floats: a comparison may hold, the bits are an unknown value
    def pfloat(form, *args, **fields):
        return dict({"kind": "float", "form": form, "args": list(args)}, **fields)
    cell = pfloat("of-bits", {"kind": "load", "array": "x", "index": _tn(0)})
    scaled = pfloat("op", cell, pfloat("parameter", name="a"), op="fmul")
    below = {"kind": "float-rel", "op": "lt", "lhs": scaled, "rhs": pfloat("literal", text="0.0f32")}
    t.equal("a comparison of floats may hold: the site is listed",
            port_events(_pport([_psite("write", "A", _tn(3), [below])]), Config(1)), [(0, 0, 0, "A", 3, "write")])
    t.equal("its negation may hold too",
            port_events(_pport([_psite("write", "A", _tn(3), [{"kind": "not", "arg": below}])]), Config(1)),
            [(0, 0, 0, "A", 3, "write")])
    t.equal("a guard that fails beside it: the site is not listed",
            port_events(_pport([_psite("write", "A", _tn(3), [below, _tr("lt", _tn(2), _tn(1))])]), Config(1)), [])
    t.equal("the bits of a float are an unknown index", _pvalue({"kind": "float-bits", "arg": scaled}), ["?"])
    chosen = {"kind": "if", "cond": below, "then": cell, "else": pfloat("literal", text="0.0f32")}
    t.equal("also of a float that a comparison chooses", _pvalue({"kind": "float-bits", "arg": chosen}), ["?"])
    t.error("a comparison of floats other than the device's", "'le'", lambda: port_events(
        _pport([_psite("write", "A", _tn(3), [dict(below, op="le")])]), Config(1)))
    t.error("an integer where a float is expected", "where a float value is expected", lambda: port_events(
        _pport([_psite("write", "A", _tn(3), [dict(below, rhs=_tn(0))])]), Config(1)))
    t.error("a float of a form nobody documented", "'sqrt'", lambda: _pvalue(
        {"kind": "float-bits", "arg": pfloat("sqrt", cell)}))
    t.error("the integer inside a float is evaluated: a parameter without a value", "has no value", lambda: _pvalue(
        {"kind": "float-bits", "arg": pfloat("of-bits", _tv("n"))}))
    # 16-bit floats: a pattern is an unknown value, two packed elements are computed
    pattern = {"kind": "float-bf16", "arg": scaled}
    t.equal("the BF16 pattern of a float is an unknown index", _pvalue(pattern), ["?"])
    t.equal("also of the float that a pattern stands for",
            _pvalue({"kind": "float-bf16", "arg": pfloat("of-bf16", _tn(0x3f80))}), ["?"])
    t.equal("two elements in one word, the first in the lower half",
            _pvalue({"kind": "pack16", "lhs": _tn(3), "rhs": _tn(1)}), [0x10003])
    t.equal("each cut to 16 bits", _pvalue({"kind": "pack16", "lhs": _tn(0x10003), "rhs": _tn(0x20001)}), [0x10003])
    t.equal("a word with a pattern in it is unknown", _pvalue({"kind": "pack16", "lhs": pattern, "rhs": _tn(1)}), ["?"])
    t.error("a float where the pattern is expected", "'float'", lambda: _pvalue(
        {"kind": "float-bf16", "arg": pfloat("of-bf16", scaled)}))
    bounded = _psite("write", "A", _tv("i", "loop-variable"), binders=[("i", _tn(0), scoped)])
    t.equal("a binder bounded by it: the site once, its variable unknown",
            port_events(_pport([bounded, _psite("read", "B", _tn(7))]), Config(1)),
            [(0, 0, 0, "A", "?", "write"), (0, 0, 0, "B", 7, "read")])


def _test_diff(t):
    saxpy = json.loads(_T_SAXPY_B4)
    for n, count in ((0, 0), (3, 9), (9, 12)):
        t.equal("diff: saxpy, n = %d" % n, diff(saxpy, _port_saxpy(), Config(4, params={"n": n})),
                {"equal": True, "events": count})
    alldims = json.loads(_T_SAXPY_ALLDIMS)
    t.equal("diff: saxpy --all-dims, block-dim 3, grid-dim 2, n = 5",
            diff(alldims, _port_saxpy(), Config(3, 2, {"n": 5})), {"equal": True, "events": 15})
    for N in (0, 1, 2, 3):
        t.equal("diff: cav21, N = %d" % N,
                diff(json.loads(_T_CAV21_B4), _port_cav21(), Config(4, params={"N": N}))["equal"], True)
    for n in (0, 3, 10, 17):
        t.equal("diff: strided, n = %d" % n,
                diff(json.loads(_T_STRIDED_B4), _port_strided(), Config(4, params={"n": n}))["equal"], True)
    for n in (0, 2, 9):
        t.equal("diff: wrapguard, n = %d" % n,
                diff(json.loads(_T_WRAPGUARD_B4), _port_wrapguard(), Config(4, params={"n": n}))["equal"], True)
    t.equal("diff: gather, both sides name the loaded index and see one memory image",
            diff(json.loads(_T_GATHER_B4), _port_gather(), Config(4, params={"n": 3})),
            {"equal": True, "events": 9})

    broken = _port_saxpy()                                   # the write goes to y[i + 1]
    site = broken["kernels"][0]["sites"][2]
    site["index"] = _tb("add", site["index"], _tn(1))
    t.equal("diff: one index broken", diff(saxpy, broken, Config(4, params={"n": 3})), {
        "equal": False, "faial_events": 9, "port_events": 9, "common": 6,
        "only_faial": {"count": 3, "events": [[0, 0, 0, "y", 0, "write"], [0, 1, 0, "y", 1, "write"],
                                              [0, 2, 0, "y", 2, "write"]]},
        "only_port": {"count": 3, "events": [[0, 0, 0, "y", 1, "write"], [0, 1, 0, "y", 2, "write"],
                                             [0, 2, 0, "y", 3, "write"]]},
        "unknown_index": {"faial": 0, "port": 0}})
    unknown = _port_gather()                                 # the port does not know where it writes
    unknown["kernels"][0]["sites"][2]["index"] = None
    result = diff(json.loads(_T_GATHER_B4), unknown, Config(4, params={"n": 3}))
    t.equal("diff: an index only one side knows is a difference",
            (result["equal"], result["only_faial"]["count"], result["only_port"]["count"],
             result["unknown_index"]), (False, 3, 3, {"faial": 0, "port": 3}))
    # if (flag[0] > 0) sync; sync; if (tid == 0) flag[1] = 7;  where the kernel stores to flag
    flag0 = dict(_tread("flag"), version=0)
    code = [_ta("flag", _tn(0), mode="read"), _tif(_tr("gt", flag0, _tn(0), True), [_T_SYNC]), _T_SYNC,
            _tif(_tr("eq", _T_TID, _tn(0), False), [_ta("flag", _tn(1))])]
    scoped = {"kind": "load", "array": "flag", "index": _tn(0), "scope": "block", "block_phase": _tn(0)}
    after = _tb("add", {"kind": "if", "cond": _tr("gt", scoped, _tn(0)), "then": _tn(1), "else": _tn(0)},
                _tn(1))
    port = _pport([_psite("read", "flag", _tn(0)),
                   _psite("write", "flag", _tn(1), [_tr("eq", _P_TID, _tn(0))], phase=after)])
    t.equal("diff: a barrier under a value loaded from a buffer the kernel stores to; both sides list "
            "the store in either phase", diff(_tfaial(code), port, Config(2)), {"equal": True, "events": 4})
    many = _pport([_psite("read", "A", _tv("i", "loop-variable"), binders=[("i", _tn(0), _tn(50))])])
    result = diff(_tfaial([_ta("A", _tn(0), mode="read")]), many, Config(1))
    t.equal("diff: at most %d events listed per side" % DIFF_LISTING_CAP,
            (result["only_port"]["count"], len(result["only_port"]["events"]), result["only_faial"]["count"]),
            (49, DIFF_LISTING_CAP, 0))

    class Sink(object):
        def __init__(self):
            self.text = ""

        def write(self, text):
            self.text += text

    out = Sink()
    _dump_diff(result, out)
    t.equal("diff: what is printed is the result, as JSON", json.loads(out.text), result)
    out = Sink()
    _dump_events([(0, 0, 0, "A", "?", "read"), (0, 0, 1, "A", 3, "write")], out)
    t.equal("events: what is printed is the list, as JSON", json.loads(out.text),
            [[0, 0, 0, "A", "?", "read"], [0, 0, 1, "A", 3, "write"]])
    out = Sink()
    _dump_events([], out)
    t.equal("events: an empty list", json.loads(out.text), [])
    config = Config(4, params={"n": 3})
    diff(json.loads(_T_STRIDED_B4), _port_saxpy(), config)
    t.equal("diff: a warning when the two kernels have different names",
            ["'strided'" in w and "'saxpy'" in w for w in config.warnings], [True])


def _self_test():
    t = _Checks()
    for part in (_test_exports, _test_c_semantics, _test_loops_and_phases, _test_variables_and_documents,
                 _test_port, _test_diff):
        try:
            part(t)
        except Exception as e:      # a check that cannot even run is a failure, with the others still reported
            t.count += 1
            t.failures.append("%s stopped: %s: %s" % (part.__name__, type(e).__name__, e))
    for failure in t.failures:
        sys.stdout.write("FAIL " + failure + "\n")
    sys.stdout.write("events.py self-test: %d checks, %s\n"
                     % (t.count, "all passed" if not t.failures else "%d FAILED" % len(t.failures)))
    return 1 if t.failures else 0


# ----- exports of faial-drf (faial-subgroup at commit 3b41f9c1), reduced as described above. Each was
# made with `faial-drf FLAGS --export-protocol OUT.json --stop-at=map FILE.cu`; FLAGS and FILE.cu are
# given. The first two files are in faial-subgroup's examples/drf/; the others were written for this
# test and are quoted in full.

# --block-dim 4   examples/drf/drf-saxpy.cu
#     __global__ void saxpy(int n, float a, float *x, float *y) {
#       __assume(blockDim.y == 1 && blockDim.z == 1);
#       __assume(gridDim.y == 1 && gridDim.z == 1);
#       int i = blockIdx.x*blockDim.x + threadIdx.x;
#       if (i < n) y[i] = a*x[i] + y[i];
#     }
_T_SAXPY_B4 = """
{"format":"faial-protocol","version":1,"kernels":[{"name":"saxpy","level":"block","subgroup":false,
"visibility":"__global__","block_dim":[4,1,1],"grid_dim":[1,1,1],"arrays":[{"name":"x","hierarchy":"global",
"element_type":"float","element_width":4,"size":[]},{"name":"y","hierarchy":"global","element_type":"float",
"element_width":4,"size":[]}],"globals":[{"var":{"name":"n","var_kind":"kernel-parameter"},
"type":{"spelling":"int","scalar":{"name":"int","kind":"sint","bytes":4},"width":4}}],
"locals":[{"var":{"name":"threadIdx.x","var_kind":"gpu-runtime"},"type":{"spelling":"unsigned int",
"scalar":{"name":"unsigned int","kind":"uint","bytes":4},"width":4}}],"pre":{"kind":"bool","value":true},
"code":[{"kind":"if","cond":{"kind":"rel","op":"lt","signed":true,"lhs":{"kind":"convert",
"type":{"name":"int","kind":"sint","bytes":4},"arg":{"kind":"binary","op":"add","signed":false,
"lhs":{"kind":"binary","op":"mul","signed":false,"lhs":{"kind":"num","value":0},"rhs":{"kind":"num",
"value":4}},"rhs":{"kind":"var","var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}}}},
"rhs":{"kind":"var","var":{"name":"n","var_kind":"kernel-parameter"}}},"then":[{"kind":"access","id":0,
"array":"x","index":[{"kind":"convert","type":{"name":"int","kind":"sint","bytes":4},"arg":{"kind":"binary",
"op":"add","signed":false,"lhs":{"kind":"binary","op":"mul","signed":false,"lhs":{"kind":"num","value":0},
"rhs":{"kind":"num","value":4}},"rhs":{"kind":"var","var":{"name":"threadIdx.x",
"var_kind":"gpu-runtime"}}}}],"mode":"read"},{"kind":"access","id":1,"array":"y","index":[{"kind":"convert",
"type":{"name":"int","kind":"sint","bytes":4},"arg":{"kind":"binary","op":"add","signed":false,
"lhs":{"kind":"binary","op":"mul","signed":false,"lhs":{"kind":"num","value":0},"rhs":{"kind":"num",
"value":4}},"rhs":{"kind":"var","var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}}}}],"mode":"read"},
{"kind":"access","id":2,"array":"y","index":[{"kind":"convert","type":{"name":"int","kind":"sint",
"bytes":4},"arg":{"kind":"binary","op":"add","signed":false,"lhs":{"kind":"binary","op":"mul",
"signed":false,"lhs":{"kind":"num","value":0},"rhs":{"kind":"num","value":4}},"rhs":{"kind":"var",
"var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}}}}],"mode":"write","payload":null}],"else":[]}]}]}
"""

# --all-dims   examples/drf/drf-saxpy.cu (blockDim.x and blockIdx.x stay variables)
_T_SAXPY_ALLDIMS = """
{"format":"faial-protocol","version":1,"kernels":[{"name":"saxpy","level":"block","subgroup":false,
"visibility":"__global__","block_dim":null,"grid_dim":null,"arrays":[{"name":"x","hierarchy":"global",
"element_type":"float","element_width":4,"size":[]},{"name":"y","hierarchy":"global","element_type":"float",
"element_width":4,"size":[]}],"globals":[{"var":{"name":"blockDim.x","var_kind":"gpu-runtime"},
"type":{"spelling":"unsigned int","scalar":{"name":"unsigned int","kind":"uint","bytes":4},"width":4}},
{"var":{"name":"blockIdx.x","var_kind":"gpu-runtime"},"type":{"spelling":"unsigned int",
"scalar":{"name":"unsigned int","kind":"uint","bytes":4},"width":4}},{"var":{"name":"n",
"var_kind":"kernel-parameter"},"type":{"spelling":"int","scalar":{"name":"int","kind":"sint","bytes":4},
"width":4}}],"locals":[{"var":{"name":"threadIdx.x","var_kind":"gpu-runtime"},
"type":{"spelling":"unsigned int","scalar":{"name":"unsigned int","kind":"uint","bytes":4},"width":4}}],
"pre":{"kind":"bool","value":true},"code":[{"kind":"if","cond":{"kind":"rel","op":"lt","signed":true,
"lhs":{"kind":"convert","type":{"name":"int","kind":"sint","bytes":4},"arg":{"kind":"binary","op":"add",
"signed":false,"lhs":{"kind":"binary","op":"mul","signed":false,"lhs":{"kind":"var",
"var":{"name":"blockIdx.x","var_kind":"gpu-runtime"}},"rhs":{"kind":"var","var":{"name":"blockDim.x",
"var_kind":"gpu-runtime"}}},"rhs":{"kind":"var","var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}}}},
"rhs":{"kind":"var","var":{"name":"n","var_kind":"kernel-parameter"}}},"then":[{"kind":"access","id":0,
"array":"x","index":[{"kind":"convert","type":{"name":"int","kind":"sint","bytes":4},"arg":{"kind":"binary",
"op":"add","signed":false,"lhs":{"kind":"binary","op":"mul","signed":false,"lhs":{"kind":"var",
"var":{"name":"blockIdx.x","var_kind":"gpu-runtime"}},"rhs":{"kind":"var","var":{"name":"blockDim.x",
"var_kind":"gpu-runtime"}}},"rhs":{"kind":"var","var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}}}}],
"mode":"read"},{"kind":"access","id":1,"array":"y","index":[{"kind":"convert","type":{"name":"int",
"kind":"sint","bytes":4},"arg":{"kind":"binary","op":"add","signed":false,"lhs":{"kind":"binary","op":"mul",
"signed":false,"lhs":{"kind":"var","var":{"name":"blockIdx.x","var_kind":"gpu-runtime"}},
"rhs":{"kind":"var","var":{"name":"blockDim.x","var_kind":"gpu-runtime"}}},"rhs":{"kind":"var",
"var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}}}}],"mode":"read"},{"kind":"access","id":2,
"array":"y","index":[{"kind":"convert","type":{"name":"int","kind":"sint","bytes":4},"arg":{"kind":"binary",
"op":"add","signed":false,"lhs":{"kind":"binary","op":"mul","signed":false,"lhs":{"kind":"var",
"var":{"name":"blockIdx.x","var_kind":"gpu-runtime"}},"rhs":{"kind":"var","var":{"name":"blockDim.x",
"var_kind":"gpu-runtime"}}},"rhs":{"kind":"var","var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}}}}],
"mode":"write","payload":null}],"else":[]}]}]}
"""

# --block-dim 4   examples/drf/drf-cav21.cu   (`where` dropped)
#     __global__ void saxpy(int N, float a, float *x, float *y) {
#       for (int r = 0; r < N; r++) {
#         for (int i = 0; i < N; i++) { y[threadIdx.x] = a*x[threadIdx.x]; }
#         __syncthreads();
#         for (int j = 0; j < N; j++) { x[threadIdx.x] = y[threadIdx.x + j]; }
#         __syncthreads();
#       }
#     }
_T_CAV21_B4 = """
{"format":"faial-protocol","version":1,"kernels":[{"name":"saxpy","level":"block","subgroup":false,
"visibility":"__global__","block_dim":[4,1,1],"grid_dim":[1,1,1],"arrays":[{"name":"x","hierarchy":"global",
"element_type":"float","element_width":4,"size":[]},{"name":"y","hierarchy":"global","element_type":"float",
"element_width":4,"size":[]}],"globals":[{"var":{"name":"N","var_kind":"kernel-parameter"},
"type":{"spelling":"int","scalar":{"name":"int","kind":"sint","bytes":4},"width":4}}],
"locals":[{"var":{"name":"threadIdx.x","var_kind":"gpu-runtime"},"type":{"spelling":"unsigned int",
"scalar":{"name":"unsigned int","kind":"uint","bytes":4},"width":4}}],"pre":{"kind":"bool","value":true},
"code":[{"kind":"loop","var":{"name":"r","var_kind":"loop-variable"},"type":{"name":"int","kind":"sint",
"bytes":4},"direction":"increase","lower":{"kind":"num","value":0},"upper":{"kind":"binary","op":"sub",
"signed":true,"lhs":{"kind":"var","var":{"name":"N","var_kind":"kernel-parameter"}},"rhs":{"kind":"num",
"value":1}},"step":{"op":"add","by":{"kind":"num","value":1}},"cond":{"kind":"bool","value":true},
"body":[{"kind":"loop","var":{"name":"i","var_kind":"loop-variable"},"type":{"name":"int","kind":"sint",
"bytes":4},"direction":"increase","lower":{"kind":"num","value":0},"upper":{"kind":"binary","op":"sub",
"signed":true,"lhs":{"kind":"var","var":{"name":"N","var_kind":"kernel-parameter"}},"rhs":{"kind":"num",
"value":1}},"step":{"op":"add","by":{"kind":"num","value":1}},"cond":{"kind":"bool","value":true},
"body":[{"kind":"access","id":0,"array":"x","index":[{"kind":"var","var":{"name":"threadIdx.x",
"var_kind":"gpu-runtime"}}],"mode":"read"},{"kind":"decl","var":{"name":"@AccessState79","var_kind":"decl"},
"type":{"spelling":"float","scalar":{"name":"float","kind":"float","bytes":4},"width":4},
"cond":{"kind":"bool","value":true},"body":[{"kind":"access","id":1,"array":"y","index":[{"kind":"var",
"var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}}],"mode":"write","payload":null}]}]},{"kind":"sync",
"mode":"arrive_and_wait","id":{"kind":"num","value":0},"participants":null,"syncthreads":true},
{"kind":"loop","var":{"name":"j","var_kind":"loop-variable"},"type":{"name":"int","kind":"sint","bytes":4},
"direction":"increase","lower":{"kind":"num","value":0},"upper":{"kind":"binary","op":"sub","signed":true,
"lhs":{"kind":"var","var":{"name":"N","var_kind":"kernel-parameter"}},"rhs":{"kind":"num","value":1}},
"step":{"op":"add","by":{"kind":"num","value":1}},"cond":{"kind":"bool","value":true},
"body":[{"kind":"access","id":2,"array":"y","index":[{"kind":"binary","op":"add","signed":false,
"lhs":{"kind":"var","var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}},"rhs":{"kind":"convert",
"type":{"name":"unsigned int","kind":"uint","bytes":4},"arg":{"kind":"var","var":{"name":"j",
"var_kind":"loop-variable"}}}}],"mode":"read"},{"kind":"decl","var":{"name":"@AccessState78",
"var_kind":"decl"},"type":{"spelling":"float","scalar":{"name":"float","kind":"float","bytes":4},"width":4},
"cond":{"kind":"bool","value":true},"body":[{"kind":"access","id":3,"array":"x","index":[{"kind":"var",
"var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}}],"mode":"write","payload":null}]}]},{"kind":"sync",
"mode":"arrive_and_wait","id":{"kind":"num","value":0},"participants":null,"syncthreads":true}]}]}]}
"""

# --block-dim 4
#     __global__ void strided(int n, float *x, float *y) {
#       for (int i = threadIdx.x; i < n; i += blockDim.x) { y[i] = x[i]; }
#     }
_T_STRIDED_B4 = """
{"format":"faial-protocol","version":1,"kernels":[{"name":"strided","level":"block","subgroup":false,
"visibility":"__global__","block_dim":[4,1,1],"grid_dim":[1,1,1],"arrays":[{"name":"x","hierarchy":"global",
"element_type":"float","element_width":4,"size":[]},{"name":"y","hierarchy":"global","element_type":"float",
"element_width":4,"size":[]}],"globals":[{"var":{"name":"n","var_kind":"kernel-parameter"},
"type":{"spelling":"int","scalar":{"name":"int","kind":"sint","bytes":4},"width":4}}],
"locals":[{"var":{"name":"threadIdx.x","var_kind":"gpu-runtime"},"type":{"spelling":"unsigned int",
"scalar":{"name":"unsigned int","kind":"uint","bytes":4},"width":4}}],"pre":{"kind":"bool","value":true},
"code":[{"kind":"loop","var":{"name":"i","var_kind":"loop-variable"},"type":{"name":"int","kind":"sint",
"bytes":4},"direction":"increase","lower":{"kind":"convert","type":{"name":"int","kind":"sint","bytes":4},
"arg":{"kind":"var","var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}}},"upper":{"kind":"binary",
"op":"sub","signed":true,"lhs":{"kind":"var","var":{"name":"n","var_kind":"kernel-parameter"}},
"rhs":{"kind":"num","value":1}},"step":{"op":"add","by":{"kind":"num","value":4}},"cond":{"kind":"bool",
"value":true},"where":{"kind":"and","lhs":{"kind":"rel","op":"eq","lhs":{"kind":"binary","op":"mod",
"signed":true,"lhs":{"kind":"binary","op":"sub","signed":true,"lhs":{"kind":"var","var":{"name":"i",
"var_kind":"loop-variable"}},"rhs":{"kind":"convert","type":{"name":"int","kind":"sint","bytes":4},
"arg":{"kind":"var","var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}}}},"rhs":{"kind":"num",
"value":4}},"rhs":{"kind":"num","value":0}},"rhs":{"kind":"and","lhs":{"kind":"rel","op":"le","signed":true,
"lhs":{"kind":"convert","type":{"name":"int","kind":"sint","bytes":4},"arg":{"kind":"var",
"var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}}},"rhs":{"kind":"var","var":{"name":"i",
"var_kind":"loop-variable"}}},"rhs":{"kind":"and","lhs":{"kind":"rel","op":"le","signed":true,
"lhs":{"kind":"var","var":{"name":"i","var_kind":"loop-variable"}},"rhs":{"kind":"binary","op":"sub",
"signed":true,"lhs":{"kind":"var","var":{"name":"n","var_kind":"kernel-parameter"}},"rhs":{"kind":"num",
"value":1}}},"rhs":{"kind":"and","lhs":{"kind":"rel","op":"le","signed":true,"lhs":{"kind":"num",
"value":-2147483648},"rhs":{"kind":"var","var":{"name":"i","var_kind":"loop-variable"}}},
"rhs":{"kind":"rel","op":"le","signed":true,"lhs":{"kind":"var","var":{"name":"i",
"var_kind":"loop-variable"}},"rhs":{"kind":"num","value":2147483647}}}}}},"body":[{"kind":"access","id":0,
"array":"x","index":[{"kind":"var","var":{"name":"i","var_kind":"loop-variable"}}],"mode":"read"},
{"kind":"access","id":1,"array":"y","index":[{"kind":"var","var":{"name":"i","var_kind":"loop-variable"}}],
"mode":"write","payload":null}]}]}]}
"""

# --block-dim 4
#     __global__ void gather(int n, int *idx, float *x, float *y) {
#       int i = blockIdx.x * blockDim.x + threadIdx.x;
#       if (i < n) { y[idx[i]] = x[i]; }
#     }
_T_GATHER_B4 = """
{"format":"faial-protocol","version":1,"kernels":[{"name":"gather","level":"block","subgroup":false,
"visibility":"__global__","block_dim":[4,1,1],"grid_dim":[1,1,1],"arrays":[{"name":"idx",
"hierarchy":"global","element_type":"int","element_width":4,"size":[]},{"name":"x","hierarchy":"global",
"element_type":"float","element_width":4,"size":[]},{"name":"y","hierarchy":"global","element_type":"float",
"element_width":4,"size":[]}],"globals":[{"var":{"name":"n","var_kind":"kernel-parameter"},
"type":{"spelling":"int","scalar":{"name":"int","kind":"sint","bytes":4},"width":4}}],
"locals":[{"var":{"name":"threadIdx.x","var_kind":"gpu-runtime"},"type":{"spelling":"unsigned int",
"scalar":{"name":"unsigned int","kind":"uint","bytes":4},"width":4}}],"pre":{"kind":"bool","value":true},
"code":[{"kind":"if","cond":{"kind":"rel","op":"lt","signed":true,"lhs":{"kind":"convert",
"type":{"name":"int","kind":"sint","bytes":4},"arg":{"kind":"binary","op":"add","signed":false,
"lhs":{"kind":"binary","op":"mul","signed":false,"lhs":{"kind":"num","value":0},"rhs":{"kind":"num",
"value":4}},"rhs":{"kind":"var","var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}}}},
"rhs":{"kind":"var","var":{"name":"n","var_kind":"kernel-parameter"}}},"then":[{"kind":"access","id":0,
"array":"idx","index":[{"kind":"convert","type":{"name":"int","kind":"sint","bytes":4},
"arg":{"kind":"binary","op":"add","signed":false,"lhs":{"kind":"binary","op":"mul","signed":false,
"lhs":{"kind":"num","value":0},"rhs":{"kind":"num","value":4}},"rhs":{"kind":"var",
"var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}}}}],"mode":"read"},{"kind":"access","id":1,
"array":"x","index":[{"kind":"convert","type":{"name":"int","kind":"sint","bytes":4},"arg":{"kind":"binary",
"op":"add","signed":false,"lhs":{"kind":"binary","op":"mul","signed":false,"lhs":{"kind":"num","value":0},
"rhs":{"kind":"num","value":4}},"rhs":{"kind":"var","var":{"name":"threadIdx.x",
"var_kind":"gpu-runtime"}}}}],"mode":"read"},{"kind":"access","id":2,"array":"y","index":[{"kind":"read",
"array":"idx","version":0,"type":{"name":"int","kind":"sint","bytes":4},"address":false,
"args":[{"kind":"convert","type":{"name":"int","kind":"sint","bytes":4},"arg":{"kind":"binary","op":"add",
"signed":false,"lhs":{"kind":"binary","op":"mul","signed":false,"lhs":{"kind":"num","value":0},
"rhs":{"kind":"num","value":4}},"rhs":{"kind":"var","var":{"name":"threadIdx.x",
"var_kind":"gpu-runtime"}}}}]}],"mode":"write","payload":null}],"else":[]}]}]}
"""

# --block-dim 4
#     __global__ void wrapguard(unsigned int n, float *x, float *y) {
#       unsigned int t = threadIdx.x;
#       if (t - 1 < n) { y[t - 1] = x[t]; }
#     }
_T_WRAPGUARD_B4 = """
{"format":"faial-protocol","version":1,"kernels":[{"name":"wrapguard","level":"block","subgroup":false,
"visibility":"__global__","block_dim":[4,1,1],"grid_dim":[1,1,1],"arrays":[{"name":"x","hierarchy":"global",
"element_type":"float","element_width":4,"size":[]},{"name":"y","hierarchy":"global","element_type":"float",
"element_width":4,"size":[]}],"globals":[{"var":{"name":"n","var_kind":"kernel-parameter"},
"type":{"spelling":"unsigned int","scalar":{"name":"unsigned int","kind":"uint","bytes":4},"width":4}}],
"locals":[{"var":{"name":"threadIdx.x","var_kind":"gpu-runtime"},"type":{"spelling":"unsigned int",
"scalar":{"name":"unsigned int","kind":"uint","bytes":4},"width":4}}],"pre":{"kind":"bool","value":true},
"code":[{"kind":"if","cond":{"kind":"rel","op":"lt","signed":false,"lhs":{"kind":"binary","op":"sub",
"signed":false,"lhs":{"kind":"var","var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}},
"rhs":{"kind":"num","value":1}},"rhs":{"kind":"var","var":{"name":"n","var_kind":"kernel-parameter"}}},
"then":[{"kind":"access","id":0,"array":"x","index":[{"kind":"var","var":{"name":"threadIdx.x",
"var_kind":"gpu-runtime"}}],"mode":"read"},{"kind":"access","id":1,"array":"y","index":[{"kind":"binary",
"op":"sub","signed":false,"lhs":{"kind":"var","var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}},
"rhs":{"kind":"num","value":1}}],"mode":"write","payload":null}],"else":[]}]}]}
"""

# --block-dim 4   (`where` dropped)
#     __global__ void reduce(float *in, float *out) {
#       __shared__ float s[64];
#       unsigned int t = threadIdx.x;
#       s[t] = in[blockIdx.x * blockDim.x + t];
#       __syncthreads();
#       for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
#         if (t < stride) { s[t] += s[t + stride]; }
#         __syncthreads();
#       }
#       if (t == 0) out[blockIdx.x] = s[0];
#     }
_T_REDUCE_B4 = """
{"format":"faial-protocol","version":1,"kernels":[{"name":"reduce","level":"block","subgroup":false,
"visibility":"__global__","block_dim":[4,1,1],"grid_dim":[1,1,1],"arrays":[{"name":"in",
"hierarchy":"global","element_type":"float","element_width":4,"size":[]},{"name":"out","hierarchy":"global",
"element_type":"float","element_width":4,"size":[]},{"name":"s","hierarchy":"shared","element_type":"float",
"element_width":4,"size":[64]}],"globals":[],"locals":[{"var":{"name":"threadIdx.x",
"var_kind":"gpu-runtime"},"type":{"spelling":"unsigned int","scalar":{"name":"unsigned int","kind":"uint",
"bytes":4},"width":4}}],"pre":{"kind":"bool","value":true},"code":[{"kind":"access","id":0,"array":"in",
"index":[{"kind":"binary","op":"add","signed":false,"lhs":{"kind":"binary","op":"mul","signed":false,
"lhs":{"kind":"num","value":0},"rhs":{"kind":"num","value":4}},"rhs":{"kind":"var",
"var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}}}],"mode":"read"},{"kind":"access","id":1,"array":"s",
"index":[{"kind":"var","var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}}],"mode":"write",
"payload":null},{"kind":"sync","mode":"arrive_and_wait","id":{"kind":"num","value":0},"participants":null,
"syncthreads":true},{"kind":"loop","var":{"name":"stride","var_kind":"loop-variable"},"type":{"name":"int",
"kind":"sint","bytes":4},"direction":"decrease","lower":{"kind":"binary","op":"add","signed":true,
"lhs":{"kind":"num","value":1},"rhs":{"kind":"num","value":0}},"upper":{"kind":"binary","op":"div",
"signed":false,"lhs":{"kind":"num","value":4},"rhs":{"kind":"num","value":2}},"step":{"op":"mul",
"by":{"kind":"num","value":2}},"cond":{"kind":"bool","value":true},"body":[{"kind":"if",
"cond":{"kind":"rel","op":"lt","signed":false,"lhs":{"kind":"var","var":{"name":"threadIdx.x",
"var_kind":"gpu-runtime"}},"rhs":{"kind":"var","var":{"name":"stride","var_kind":"loop-variable"}}},
"then":[{"kind":"access","id":2,"array":"s","index":[{"kind":"var","var":{"name":"threadIdx.x",
"var_kind":"gpu-runtime"}}],"mode":"read"},{"kind":"decl","var":{"name":"@AccessState79","var_kind":"decl"},
"type":{"spelling":"float","scalar":{"name":"float","kind":"float","bytes":4},"width":4},
"cond":{"kind":"bool","value":true},"body":[{"kind":"access","id":3,"array":"s","index":[{"kind":"binary",
"op":"add","signed":false,"lhs":{"kind":"var","var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}},
"rhs":{"kind":"var","var":{"name":"stride","var_kind":"loop-variable"}}}],"mode":"read"},{"kind":"decl",
"var":{"name":"@AccessState80","var_kind":"decl"},"type":{"spelling":"float","scalar":{"name":"float",
"kind":"float","bytes":4},"width":4},"cond":{"kind":"bool","value":true},"body":[{"kind":"access","id":4,
"array":"s","index":[{"kind":"var","var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}}],"mode":"write",
"payload":null}]}]}],"else":[]},{"kind":"sync","mode":"arrive_and_wait","id":{"kind":"num","value":0},
"participants":null,"syncthreads":true}]},{"kind":"if","cond":{"kind":"rel","op":"eq","lhs":{"kind":"var",
"var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}},"rhs":{"kind":"num","value":0}},
"then":[{"kind":"access","id":5,"array":"s","index":[{"kind":"num","value":0}],"mode":"read"},
{"kind":"access","id":6,"array":"out","index":[{"kind":"num","value":0}],"mode":"write","payload":null}],
"else":[]}]}]}
"""

# --block-dim 4   (`where` dropped)
#     __global__ void branches(int n, int *flag, float *x, float *y, float *z) {
#       int t = threadIdx.x;
#       if (flag[t] > 0) { y[t] = x[t]; } else { z[t] = x[t]; }
#       for (int k = 0; k < flag[t]; k++) { z[n + k] = 1.0f; }
#     }
_T_BRANCHES_B4 = """
{"format":"faial-protocol","version":1,"kernels":[{"name":"branches","level":"block","subgroup":false,
"visibility":"__global__","block_dim":[4,1,1],"grid_dim":[1,1,1],"arrays":[{"name":"flag",
"hierarchy":"global","element_type":"int","element_width":4,"size":[]},{"name":"x","hierarchy":"global",
"element_type":"float","element_width":4,"size":[]},{"name":"y","hierarchy":"global","element_type":"float",
"element_width":4,"size":[]},{"name":"z","hierarchy":"global","element_type":"float","element_width":4,
"size":[]}],"globals":[{"var":{"name":"n","var_kind":"kernel-parameter"},"type":{"spelling":"int",
"scalar":{"name":"int","kind":"sint","bytes":4},"width":4}}],"locals":[{"var":{"name":"threadIdx.x",
"var_kind":"gpu-runtime"},"type":{"spelling":"unsigned int","scalar":{"name":"unsigned int","kind":"uint",
"bytes":4},"width":4}}],"pre":{"kind":"bool","value":true},"code":[{"kind":"access","id":0,"array":"flag",
"index":[{"kind":"convert","type":{"name":"int","kind":"sint","bytes":4},"arg":{"kind":"var",
"var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}}}],"mode":"read"},{"kind":"if","cond":{"kind":"rel",
"op":"gt","signed":true,"lhs":{"kind":"read","array":"flag","version":0,"type":{"name":"int","kind":"sint",
"bytes":4},"address":false,"args":[{"kind":"convert","type":{"name":"int","kind":"sint","bytes":4},
"arg":{"kind":"var","var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}}}]},"rhs":{"kind":"num",
"value":0}},"then":[{"kind":"access","id":1,"array":"x","index":[{"kind":"convert","type":{"name":"int",
"kind":"sint","bytes":4},"arg":{"kind":"var","var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}}}],
"mode":"read"},{"kind":"access","id":2,"array":"y","index":[{"kind":"convert","type":{"name":"int",
"kind":"sint","bytes":4},"arg":{"kind":"var","var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}}}],
"mode":"write","payload":null}],"else":[{"kind":"access","id":3,"array":"x","index":[{"kind":"convert",
"type":{"name":"int","kind":"sint","bytes":4},"arg":{"kind":"var","var":{"name":"threadIdx.x",
"var_kind":"gpu-runtime"}}}],"mode":"read"},{"kind":"access","id":4,"array":"z","index":[{"kind":"convert",
"type":{"name":"int","kind":"sint","bytes":4},"arg":{"kind":"var","var":{"name":"threadIdx.x",
"var_kind":"gpu-runtime"}}}],"mode":"write","payload":null}]},{"kind":"access","id":5,"array":"flag",
"index":[{"kind":"convert","type":{"name":"int","kind":"sint","bytes":4},"arg":{"kind":"var",
"var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}}}],"mode":"read"},{"kind":"loop","var":{"name":"k",
"var_kind":"loop-variable"},"type":{"name":"int","kind":"sint","bytes":4},"direction":"increase",
"lower":{"kind":"num","value":0},"upper":{"kind":"binary","op":"sub","signed":true,"lhs":{"kind":"read",
"array":"flag","version":0,"type":{"name":"int","kind":"sint","bytes":4},"address":false,
"args":[{"kind":"convert","type":{"name":"int","kind":"sint","bytes":4},"arg":{"kind":"var",
"var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}}}]},"rhs":{"kind":"num","value":1}},
"step":{"op":"add","by":{"kind":"num","value":1}},"cond":{"kind":"bool","value":true},
"body":[{"kind":"access","id":6,"array":"z","index":[{"kind":"binary","op":"add","signed":true,
"lhs":{"kind":"var","var":{"name":"n","var_kind":"kernel-parameter"}},"rhs":{"kind":"var","var":{"name":"k",
"var_kind":"loop-variable"}}}],"mode":"write","payload":null},{"kind":"access","id":7,"array":"flag",
"index":[{"kind":"convert","type":{"name":"int","kind":"sint","bytes":4},"arg":{"kind":"var",
"var":{"name":"threadIdx.x","var_kind":"gpu-runtime"}}}],"mode":"read"}]}]}]}
"""

# --block-dim 4
#     __global__ void grid2d(int n) {
#       __shared__ int m[8][8];
#       int t = threadIdx.x;
#       for (int j = n; j >= 0; j -= 2) { m[t][j] = t; }
#     }
_T_GRID2D_B4 = """
{"format":"faial-protocol","version":1,"kernels":[{"name":"grid2d","level":"block","subgroup":false,
"visibility":"__global__","block_dim":[4,1,1],"grid_dim":[1,1,1],"arrays":[{"name":"m","hierarchy":"shared",
"element_type":"int","element_width":4,"size":[8,8]}],"globals":[{"var":{"name":"n",
"var_kind":"kernel-parameter"},"type":{"spelling":"int","scalar":{"name":"int","kind":"sint","bytes":4},
"width":4}}],"locals":[{"var":{"name":"threadIdx.x","var_kind":"gpu-runtime"},
"type":{"spelling":"unsigned int","scalar":{"name":"unsigned int","kind":"uint","bytes":4},"width":4}}],
"pre":{"kind":"bool","value":true},"code":[{"kind":"loop","var":{"name":"j","var_kind":"loop-variable"},
"type":{"name":"int","kind":"sint","bytes":4},"direction":"decrease","lower":{"kind":"num","value":0},
"upper":{"kind":"var","var":{"name":"n","var_kind":"kernel-parameter"}},"step":{"op":"add",
"by":{"kind":"num","value":2}},"cond":{"kind":"bool","value":true},"where":{"kind":"and",
"lhs":{"kind":"rel","op":"eq","lhs":{"kind":"binary","op":"mod","signed":true,"lhs":{"kind":"var",
"var":{"name":"j","var_kind":"loop-variable"}},"rhs":{"kind":"num","value":2}},"rhs":{"kind":"num",
"value":0}},"rhs":{"kind":"and","lhs":{"kind":"rel","op":"le","signed":true,"lhs":{"kind":"num","value":0},
"rhs":{"kind":"var","var":{"name":"j","var_kind":"loop-variable"}}},"rhs":{"kind":"and","lhs":{"kind":"rel",
"op":"le","signed":true,"lhs":{"kind":"var","var":{"name":"j","var_kind":"loop-variable"}},
"rhs":{"kind":"var","var":{"name":"n","var_kind":"kernel-parameter"}}},"rhs":{"kind":"and",
"lhs":{"kind":"rel","op":"le","signed":true,"lhs":{"kind":"num","value":-2147483648},"rhs":{"kind":"var",
"var":{"name":"j","var_kind":"loop-variable"}}},"rhs":{"kind":"rel","op":"le","signed":true,
"lhs":{"kind":"var","var":{"name":"j","var_kind":"loop-variable"}},"rhs":{"kind":"num",
"value":2147483647}}}}}},"body":[{"kind":"access","id":0,"array":"m","index":[{"kind":"convert",
"type":{"name":"int","kind":"sint","bytes":4},"arg":{"kind":"var","var":{"name":"threadIdx.x",
"var_kind":"gpu-runtime"}}},{"kind":"var","var":{"name":"j","var_kind":"loop-variable"}}],"mode":"write",
"payload":null}]}]}]}
"""


if __name__ == "__main__":
    sys.exit(main())
