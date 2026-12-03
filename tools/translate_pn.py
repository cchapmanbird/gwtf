#!/usr/bin/env python
"""
Translate the scalar post-Newtonian expression functions of the legacy (numba)
models into C++ ``GWTF_HD`` (host + device) functions.

The PN series are hundreds of lines of literal coefficients, so hand-porting
them is error-prone. This tool walks the Python AST and emits fully
parenthesised C++ that preserves Python's evaluation order:

* functions are templates on the scalar type ``scalar_t`` (``double`` for the
  phase; the compute precision for quantities that tolerate it, such as
  fdot in the single-precision path). Every numeric literal is emitted as
  ``scalar_t(<double literal>)``, so ``743 / 252`` stays true division and,
  for ``scalar_t = double``, folds exactly as in Python;
* ``x ** n`` with integer ``n`` becomes ``gwtf::ipow<n>(x)`` (multiplications),
  half-integer ``n`` becomes ``ipow<k>(x) * sqrt(x)``;
* ``x ** (k/8)`` or ``x ** (k/4)`` with ``x`` a function argument becomes
  ``ipow<k>(x_r8)`` with ``x_r8 = sqrt(sqrt(sqrt(x)))`` computed once -- the
  TaylorT3 series evaluate a dozen such powers of tau, and double-precision
  ``pow`` dominates the model cost on GPUs (a few ulp, well below the
  phase accuracy of the PN series);
* ``x ** (k/3)`` becomes ``gwtf::pow_third<k>(x)`` (``cbrt`` and multiplications);
* anything else becomes ``pow``;
* ``pi`` and ``gamma_e`` map to ``gwtf::constants``.

Double-precision division and transcendentals are expensive on GPUs (a
division is a reciprocal estimate plus ~10 FP64 refinement instructions, and
the series contain hundreds of them), so the arithmetic is also rewritten:

* division by a constant becomes multiplication by its correctly rounded
  reciprocal (exact for powers of two, otherwise <= 1 ulp per term);
* ``A / x**p`` and negative powers of a function argument ``x`` use
  ``x_inv = 1 / x`` (or ``x_r8_inv``), computed once per function;
* ``log(c * x**n * ...)`` of function arguments becomes
  ``log(c) + n * x_log + ...`` with ``x_log = log(x)`` computed once, and the
  log of a constant is folded to a literal.

These change results by a few ulp, far below the accuracy of the series
(checked against an extended-precision evaluation of the same expressions).
Constant-only subexpressions are left to the compiler, which folds them with
the same IEEE double rounding as Python.

Only straight-line functions made of assignments, ``if``/``else`` and a single
``return`` of a scalar are supported -- which covers every PN helper used by
the built-in models. The generated headers are checked in; re-run this script
if the Python expressions change::

    python tools/translate_pn.py

(requires ``mpmath``, in the ``dev`` extras) and validate with
``pytest tests/test_legacy_parity.py tests/test_core.py`` (which compare the
C++ models against the legacy numba implementation).
"""

import ast
import fractions
import inspect
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEGACY_MODELS = REPO / "src" / "pygwtf" / "legacy" / "models"
OUT_DIR = REPO / "src" / "cpp" / "include" / "gwtf" / "models"

NAME_MAP = {
    "pi": "scalar_t(gwtf::constants::pi)",
    "gamma_e": "scalar_t(gwtf::constants::gamma_e)",
}
FUNC_MAP = {"log": "log", "sqrt": "sqrt", "abs": "fabs", "exp": "exp"}


class TranslationError(RuntimeError):
    pass


def _const_value(node):
    """Evaluate a constant-only expression, or return None."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return fractions.Fraction(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(
        node.op, (ast.USub, ast.UAdd)
    ):
        v = _const_value(node.operand)
        if v is None:
            return None
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)
    ):
        a, b = _const_value(node.left), _const_value(node.right)
        if a is None or b is None:
            return None
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        return a / b
    return None


def _T(value):
    """Numeric literal of the function's scalar type."""
    return f"scalar_t({_literal(value)})"


def _literal(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return f"{value}.0"
    r = repr(float(value))
    if "e" not in r and "." not in r and "inf" not in r:
        r += ".0"
    return r


_NAMED_CONSTANTS = {"pi": "pi", "gamma_e": "euler"}


def _num_value(node):
    """Value of a constant expression that may use pi / gamma_e (mpmath), or None."""
    import mpmath as mp

    if isinstance(node, ast.Name) and node.id in _NAMED_CONSTANTS:
        return getattr(mp.mp, _NAMED_CONSTANTS[node.id])
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return mp.mpf(fractions.Fraction(node.value).numerator) / fractions.Fraction(node.value).denominator
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _num_value(node.operand)
        if v is None:
            return None
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
        a, b = _num_value(node.left), _num_value(node.right)
        if a is None or b is None:
            return None
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        return a / b
    return None


class ExprTranslator:
    def __init__(self, known_functions, bool_names, params=()):
        self.known_functions = known_functions
        self.bool_names = bool_names
        self.params = set(params)
        self.eighth_roots = []  # arguments needing x_r8 = x^(1/8)
        self.inverses = []  # arguments needing x_inv = 1 / x
        self.r8_inverses = []  # arguments needing x_r8_inv = 1 / x_r8
        self.logs = []  # arguments needing x_log = log(x)

    @staticmethod
    def _need(lst, name):
        if name not in lst:
            lst.append(name)

    def hoist(self, node):
        """Per-source hoisting hook (see HoistingTranslator); None: translate inline."""
        return None

    def hoist_recip(self, node):
        """As hoist, for 1 / node."""
        return None

    def is_param(self, node):
        return isinstance(node, ast.Name) and node.id in self.params

    def declarations(self):
        """Per-function hoisted quantities, in dependency order."""
        out = [f"const scalar_t {n}_r8 = sqrt(sqrt(sqrt({n})));" for n in self.eighth_roots]
        out += [f"const scalar_t {n}_r8_inv = scalar_t(1.0) / {n}_r8;" for n in self.r8_inverses]
        out += [f"const scalar_t {n}_inv = scalar_t(1.0) / {n};" for n in self.inverses]
        out += [f"const scalar_t {n}_log = log({n});" for n in self.logs]
        return out

    def denominator_factors(self, node):
        """Reciprocal factors of a product denominator, or None if a factor
        is not a constant or a power of a function argument."""
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            a = self.denominator_factors(node.left)
            b = self.denominator_factors(node.right)
            return None if a is None or b is None else a + b
        recip = self.hoist_recip(node)
        if recip is not None:
            return [recip]
        c = _num_value(node)
        if c is not None:
            if c == 0:
                return None
            exact = _const_value(node)
            return [_T(float(1 / exact) if exact is not None else float(1 / c))]
        if self.is_param(node):
            self._need(self.inverses, node.id)
            return [f"{node.id}_inv"]
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "sqrt"
            and len(node.args) == 1
            and self.is_param(node.args[0])
        ):
            name = node.args[0].id
            self._need(self.inverses, name)
            return [f"sqrt({name}_inv)"]
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Pow)
            and self.is_param(node.left)
            and _const_value(node.right) is not None
        ):
            neg = ast.BinOp(
                left=node.left,
                op=ast.Pow(),
                right=ast.Constant(value=float(-_const_value(node.right))),
            )
            return [self.power(neg)]
        return None

    def log_call(self, arg):
        """log(arg) as log(c) + sum n_i log(x_i) when arg is c * prod x_i**n_i."""
        import mpmath as mp

        def factors(node):
            # -> (constant mpf, {param: Fraction}) or None
            v = _num_value(node)
            if v is not None:
                return v, {}
            if self.is_param(node):
                return mp.mpf(1), {node.id: fractions.Fraction(1)}
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) and self.is_param(node.left):
                e = _const_value(node.right)
                if e is not None:
                    return mp.mpf(1), {node.left.id: e}
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
                a, b = factors(node.left), factors(node.right)
                if a is None or b is None:
                    return None
                sgn = 1 if isinstance(node.op, ast.Mult) else -1
                c = a[0] * b[0] if sgn == 1 else a[0] / b[0]
                d = dict(a[1])
                for k, e in b[1].items():
                    d[k] = d.get(k, 0) + sgn * e
                return c, d
            return None

        f = factors(arg)
        if f is None or f[0] <= 0:
            return None
        c, powers = f
        terms = []
        if c != 1:
            terms.append(_T(float(mp.log(c))))
        for name, e in powers.items():
            if e == 0:
                continue
            self._need(self.logs, name)
            terms.append(f"{name}_log" if e == 1 else f"({_T(float(e))} * {name}_log)")
        if not terms:
            return "scalar_t(0.0)"
        return terms[0] if len(terms) == 1 else "(" + " + ".join(terms) + ")"

    def expr(self, node):
        hoisted = self.hoist(node)
        if hoisted is not None:
            return hoisted
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return _literal(node.value)
            if isinstance(node.value, (int, float)):
                return _T(node.value)
            raise TranslationError(f"unsupported constant {node.value!r}")
        if isinstance(node, ast.Name):
            return NAME_MAP.get(node.id, node.id)
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                return f"(-{self.expr(node.operand)})"
            if isinstance(node.op, ast.UAdd):
                return self.expr(node.operand)
            if isinstance(node.op, ast.Not):
                return f"(!{self.expr(node.operand)})"
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                return self.power(node)
            if isinstance(node.op, ast.Div):
                recip = self.hoist_recip(node.right)
                if recip is not None:
                    return f"({self.expr(node.left)} * {recip})"
            if isinstance(node.op, ast.Div) and _num_value(node.left) is None:
                # A / c  ->  A * (1 / c), correctly rounded. (Constant / constant
                # is left to the compiler, which folds it as Python does.)
                c = _num_value(node.right)
                if c is not None and c != 0:
                    exact = _const_value(node.right)
                    if exact is not None:
                        recip = _T(float(1 / exact))
                    else:
                        recip = _T(float(1 / c))
                    return f"({self.expr(node.left)} * {recip})"
            if isinstance(node.op, ast.Div) and _num_value(node.right) is None:
                # A / (c * x**p * y ...) -> A * (1/c) * x**(-p) * y_inv ... when
                # every factor of the denominator is a constant or a power of a
                # function argument.
                factors = self.denominator_factors(node.right)
                if factors is not None and (
                    len(factors) > 1 or isinstance(node.right, ast.Call)
                ):
                    out = self.expr(node.left)
                    for f in factors:
                        out = f"({out} * {f})"
                    return out
                # A / x**p, A / x  ->  A * x**(-p) via the hoisted inverse.
                r = node.right
                if self.is_param(r):
                    self._need(self.inverses, r.id)
                    return f"({self.expr(node.left)} * {r.id}_inv)"
                if (
                    isinstance(r, ast.BinOp)
                    and isinstance(r.op, ast.Pow)
                    and self.is_param(r.left)
                    and _const_value(r.right) is not None
                ):
                    neg = ast.BinOp(
                        left=r.left,
                        op=ast.Pow(),
                        right=ast.Constant(value=float(-_const_value(r.right))),
                    )
                    return f"({self.expr(node.left)} * {self.power(neg)})"
            ops = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
            op = ops.get(type(node.op))
            if op is None:
                raise TranslationError(f"unsupported operator {node.op}")
            return f"({self.expr(node.left)} {op} {self.expr(node.right)})"
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.keywords:
                raise TranslationError(
                    "only simple positional calls supported"
                )
            name = node.func.id
            if name == "log" and len(node.args) == 1:
                folded = self.log_call(node.args[0])
                if folded is not None:
                    return folded
            args = ", ".join(self.expr(a) for a in node.args)
            if name in FUNC_MAP:
                return f"{FUNC_MAP[name]}({args})"
            if name in self.known_functions:
                return f"{name}({args})"
            raise TranslationError(f"call to unknown function {name}")
        if isinstance(node, ast.Compare):
            if len(node.ops) != 1:
                raise TranslationError("chained comparisons unsupported")
            ops = {
                ast.Lt: "<",
                ast.LtE: "<=",
                ast.Gt: ">",
                ast.GtE: ">=",
                ast.Eq: "==",
                ast.NotEq: "!=",
            }
            return (
                f"({self.expr(node.left)} {ops[type(node.ops[0])]} "
                f"{self.expr(node.comparators[0])})"
            )
        raise TranslationError(f"unsupported expression {ast.dump(node)}")

    def power(self, node):
        base = self.expr(node.left)
        value = _const_value(node.right)
        if value is None:
            return f"pow({base}, {self.expr(node.right)})"
        param = node.left.id if self.is_param(node.left) else None
        if value.denominator == 1:
            n = int(value)
            if n == 0:
                return "scalar_t(1.0)"
            if n > 0:
                return f"gwtf::ipow<{n}>({base})"
            if param:
                self._need(self.inverses, param)
                return f"gwtf::ipow<{-n}>({param}_inv)"
            return f"(scalar_t(1.0) / gwtf::ipow<{-n}>({base}))"
        if value.denominator in (4, 8) and param:
            self._need(self.eighth_roots, param)
            k = int(value * 8)
            if k > 0:
                return f"gwtf::ipow<{k}>({param}_r8)"
            self._need(self.r8_inverses, param)
            return f"gwtf::ipow<{-k}>({param}_r8_inv)"
        if value.denominator == 2:
            k = abs(value.numerator) // 2  # floor(|n|)
            if value < 0 and param:
                self._need(self.inverses, param)
                inv = f"{param}_inv"
                return f"(gwtf::ipow<{k}>({inv}) * sqrt({inv}))" if k > 0 else f"sqrt({inv})"
            term = (
                f"(gwtf::ipow<{k}>({base}) * sqrt({base}))"
                if k > 0
                else f"sqrt({base})"
            )
            return term if value > 0 else f"(scalar_t(1.0) / {term})"
        if value.denominator == 3 and value > 0:
            return f"gwtf::pow_third<{value.numerator}>({base})"
        return f"pow({base}, {self.expr(node.right)})"


def translate_function(func, known_functions):
    src = textwrap.dedent(inspect.getsource(func.py_func))
    fdef = ast.parse(src).body[0]
    params = [a.arg for a in fdef.args.args]
    bool_names = {p for p in params if p.startswith("include_")}
    tr = ExprTranslator(known_functions, bool_names, params)
    declared = set(params)
    lines = []

    def stmt(node, indent):
        pad = "    " * indent
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            return  # docstring
        if isinstance(node, ast.Assign):
            if len(node.targets) != 1 or not isinstance(
                node.targets[0], ast.Name
            ):
                raise TranslationError(
                    "only single-name assignments supported"
                )
            name = node.targets[0].id
            rhs = tr.expr(node.value)
            if name in declared:
                lines.append(f"{pad}{name} = {rhs};")
            else:
                lines.append(f"{pad}scalar_t {name} = {rhs};")
                declared.add(name)
            return
        if isinstance(node, ast.AugAssign):
            ops = {ast.Add: "+=", ast.Sub: "-=", ast.Mult: "*=", ast.Div: "/="}
            lines.append(
                f"{pad}{node.target.id} {ops[type(node.op)]} {tr.expr(node.value)};"
            )
            return
        if isinstance(node, ast.Return):
            lines.append(f"{pad}return {tr.expr(node.value)};")
            return
        if isinstance(node, ast.If):
            # Hoist declarations assigned in either branch so they outlive the if.
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign) and isinstance(
                    sub.targets[0], ast.Name
                ):
                    n = sub.targets[0].id
                    if n not in declared:
                        lines.append(f"{pad}scalar_t {n} = scalar_t(0.0);")
                        declared.add(n)
            lines.append(f"{pad}if ({tr.expr(node.test)}) {{")
            for s in node.body:
                stmt(s, indent + 1)
            if node.orelse:
                lines.append(f"{pad}}} else {{")
                for s in node.orelse:
                    stmt(s, indent + 1)
            lines.append(f"{pad}}}")
            return
        raise TranslationError(f"unsupported statement {ast.dump(node)[:80]}")

    for s in fdef.body:
        stmt(s, 1)

    roots = ["    " + d for d in tr.declarations()]
    sig = ", ".join(
        ("bool " if p in bool_names else "scalar_t ") + p for p in params
    )
    return (
        f"template <typename scalar_t>\nGWTF_HD inline scalar_t {fdef.name}({sig})\n{{\n"
        + "\n".join(roots + lines)
        + "\n}\n"
    )


class HoistSpec:
    """Signature of a function split into ``<name>_coeffs`` / ``<name>_eval``."""

    def __init__(self, name, params, time_params, bool_params, n_coeffs):
        self.name = name
        self.params = params
        self.time_params = [p for p in params if p in time_params]
        self.bool_params = [p for p in params if p in bool_params]
        self.source_params = [
            p for p in params if p not in time_params and p not in bool_params
        ]
        self.n_coeffs = n_coeffs


class HoistingTranslator(ExprTranslator):
    """
    Translator for the per-segment ``_eval`` half of a split function.

    Every maximal non-constant subexpression free of the time arguments
    depends only on per-source quantities: it is translated (by ``src``, the
    ``_coeffs`` context) into a coefficient slot ``c[k]``, computed once per
    source, and read back as ``scalar_t(c[k])``. A per-source denominator is
    stored as its reciprocal. Calls to other split functions with time
    arguments get their own coefficient sub-block.
    """

    def __init__(self, known_functions, bool_names, time_params, src, specs):
        super().__init__(known_functions, bool_names, time_params)
        self.time_names = set(time_params)
        self.src = src
        self.specs = specs
        self.coeff_lines = []  # (indent, line) of the _coeffs body, in order
        self.slots = {}  # (branch path, text) -> slot
        self.n = 0
        self.branch = ()  # enclosing if-branches (slots are not shared across them)
        self.indent = 1

    def uses_time(self, node):
        return any(
            isinstance(x, ast.Name) and x.id in self.time_names
            for x in ast.walk(node)
        )

    def hoistable(self, node):
        if not isinstance(node, (ast.BinOp, ast.UnaryOp, ast.Call, ast.Name)):
            return False
        if isinstance(node, ast.Name) and (
            node.id in self.bool_names or node.id in NAME_MAP
        ):
            return False
        if _num_value(node) is not None:
            return False  # constants stay inline (folded by the compiler)
        return not self.uses_time(node)

    def emit(self, line):
        self.coeff_lines.append((self.indent, line))

    def slot(self, text):
        key = (self.branch, text)
        if key not in self.slots:
            self.slots[key] = self.n
            self.emit(f"c[{self.n}] = {text};")
            self.n += 1
        return f"scalar_t(c[{self.slots[key]}])"

    def hoist(self, node):
        if self.hoistable(node):
            return self.slot(self.src.expr(node))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in self.specs
        ):
            return self.split_call(node)
        return None

    def hoist_recip(self, node):
        if self.hoistable(node):
            return self.slot(f"1.0 / {self.src.expr(node)}")
        return None

    def split_call(self, node):
        spec = self.specs[node.func.id]
        if len(node.args) != len(spec.params) or node.keywords:
            raise TranslationError(f"call to {spec.name}: positional arguments only")
        args = dict(zip(spec.params, node.args))
        for p in spec.source_params:
            if self.uses_time(args[p]):
                raise TranslationError(
                    f"{spec.name}: per-source argument {p} depends on time"
                )
        off = self.n
        self.n += spec.n_coeffs
        bools_c = [self.src.expr(args[p]) for p in spec.bool_params]
        src_args = [self.src.expr(args[p]) for p in spec.source_params]
        self.emit(
            f"{spec.name}_coeffs({', '.join(src_args + bools_c + [f'c + {off}'])});"
        )
        time_args = [self.expr(args[p]) for p in spec.time_params]
        bools_e = [self.expr(args[p]) for p in spec.bool_params]
        return f"{spec.name}_eval({', '.join(time_args + bools_e + [f'c + {off}'])})"


def translate_split_function(func, known_functions, time_params, specs):
    """
    Split a PN function into ``<name>_coeffs`` (per-source coefficients,
    double, written to ``c``) and ``<name>_eval`` (per-segment evaluation from
    the time arguments and ``c``). Returns (C++ text, HoistSpec).
    """
    src_text = textwrap.dedent(inspect.getsource(func.py_func))
    fdef = ast.parse(src_text).body[0]
    params = [a.arg for a in fdef.args.args]
    bool_names = {p for p in params if p.startswith("include_")}
    missing = set(time_params) - set(params)
    if missing:
        raise TranslationError(f"{fdef.name}: unknown time arguments {missing}")
    source_params = [p for p in params if p not in time_params and p not in bool_names]
    src = ExprTranslator(known_functions, bool_names, source_params)
    ev = HoistingTranslator(known_functions, bool_names, time_params, src, specs)

    # Which assigned names depend on time (in statement order).
    def classify(body):
        for node in body:
            if isinstance(node, ast.Assign):
                if ev.uses_time(node.value):
                    ev.time_names.add(node.targets[0].id)
            elif isinstance(node, ast.If):
                classify(node.body)
                classify(node.orelse)

    classify(fdef.body)
    eval_lines = []
    declared_eval = set(params)
    source_locals = []

    def stmt(node, indent):
        pad = "    " * indent
        ev.indent = indent
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            return
        if isinstance(node, ast.Assign):
            if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                raise TranslationError("only single-name assignments supported")
            name = node.targets[0].id
            if name in ev.time_names:
                rhs = ev.expr(node.value)
                if name in declared_eval:
                    eval_lines.append(f"{pad}{name} = {rhs};")
                else:
                    eval_lines.append(f"{pad}scalar_t {name} = {rhs};")
                    declared_eval.add(name)
            else:
                # per-source local: lives in _coeffs only
                if name not in source_locals:
                    source_locals.append(name)
                ev.emit(f"{name} = {src.expr(node.value)};")
            return
        if isinstance(node, ast.Return):
            eval_lines.append(f"{pad}return {ev.expr(node.value)};")
            return
        if isinstance(node, ast.If):
            if ev.uses_time(node.test):
                raise TranslationError("if conditions must not depend on time")
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assign):
                    n = sub.targets[0].id
                    if n in ev.time_names and n not in declared_eval:
                        eval_lines.append(f"{pad}scalar_t {n} = scalar_t(0.0);")
                        declared_eval.add(n)
            cond_e, cond_c = ev.expr(node.test), src.expr(node.test)
            eval_lines.append(f"{pad}if ({cond_e}) {{")
            ev.emit(f"if ({cond_c}) {{")
            outer = ev.branch
            ev.branch = outer + ((id(node), "if"),)
            for sub in node.body:
                stmt(sub, indent + 1)
            if node.orelse:
                ev.indent = indent
                eval_lines.append(f"{pad}}} else {{")
                ev.emit("} else {")
                ev.branch = outer + ((id(node), "else"),)
                for sub in node.orelse:
                    stmt(sub, indent + 1)
            ev.branch = outer
            ev.indent = indent
            eval_lines.append(f"{pad}}}")
            ev.emit("}")
            return
        raise TranslationError(f"unsupported statement {ast.dump(node)[:80]}")

    for node in fdef.body:
        stmt(node, 1)

    name = fdef.name
    spec = HoistSpec(name, params, set(time_params), bool_names, ev.n)
    c_sig = ", ".join(
        [f"double {p}" for p in spec.source_params]
        + [f"bool {p}" for p in spec.bool_params]
        + ["double* c"]
    )
    e_sig = ", ".join(
        [f"scalar_t {p}" for p in spec.time_params]
        + [f"bool {p}" for p in spec.bool_params]
        + ["const double* c"]
    )
    c_body = ["    using scalar_t = double;"]
    c_body += ["    " + d for d in src.declarations()]
    c_body += [f"    double {n} = 0.0;" for n in source_locals]
    c_body += ["    " * ind + line for ind, line in ev.coeff_lines]
    used = {p for p in spec.source_params + spec.bool_params if any(p in l for l in c_body)}
    c_body += [f"    (void){p};" for p in spec.source_params + spec.bool_params if p not in used]
    e_body = ["    " + d for d in ev.declarations()] + eval_lines
    text = (
        f"// {name} split for per-segment evaluation: {name}_coeffs computes the\n"
        f"// {ev.n} subexpressions that depend only on ({', '.join(spec.source_params)})\n"
        f"// once per source; {name}_eval evaluates the rest from"
        f" ({', '.join(spec.time_params)}).\n"
        f"constexpr int {name}_n_coeffs = {ev.n};\n\n"
        f"GWTF_HD inline void {name}_coeffs({c_sig})\n{{\n"
        + "\n".join(c_body)
        + "\n}\n\n"
        f"template <typename scalar_t>\nGWTF_HD inline scalar_t {name}_eval({e_sig})\n{{\n"
        + "\n".join(e_body)
        + "\n}\n"
    )
    return text, spec


HEADER = """\
// AUTO-GENERATED by tools/translate_pn.py from
//   {source}
// Do not edit by hand: change the Python expressions and re-run the tool.
#pragma once

#include "gwtf/math.hpp"

namespace gwtf {{
namespace pn {{
namespace {namespace} {{

using std::log;
using std::pow;
using std::sqrt;
using std::fabs;
using std::exp;

{body}
}} // namespace {namespace}
}} // namespace pn
}} // namespace gwtf
"""


def generate(module, function_names, namespace, out_name, source_rel, split=None):
    """
    Translate ``function_names``; additionally split each function in
    ``split`` (name -> its time arguments) into ``_coeffs`` / ``_eval``
    (in the given order, so nested split functions come first).
    """
    known = set(function_names)
    parts = [
        translate_function(getattr(module, name), known)
        for name in function_names
    ]
    specs = {}
    for name, time_params in (split or {}).items():
        text, spec = translate_split_function(
            getattr(module, name), known, time_params, specs
        )
        specs[name] = spec
        parts.append(text)
    out = OUT_DIR / out_name
    out.write_text(
        HEADER.format(source=source_rel, namespace=namespace, body="\n".join(parts))
    )
    print(
        f"wrote {out.relative_to(REPO)} ({len(function_names)} functions, "
        + ", ".join(f"{n}: {sp.n_coeffs} coefficients" for n, sp in specs.items())
        + ")"
    )


def main():
    from pygwtf.legacy.models.taylort2ecc import common as t2
    from pygwtf.legacy.models.taylort3spin import common as t3

    generate(
        t2,
        [
            "_calculate_T",
            "_Lambda_f_vec",
            "_Xi_ecc_term",
            "_Xi",
            "_dXi_dtheta",
        ],
        "taylort2ecc",
        "taylort2ecc_pn.hpp",
        "src/pygwtf/legacy/models/taylort2ecc/common.py",
        split={
            "_Xi_ecc_term": ["theta"],
            "_Xi": ["theta"],
            "_dXi_dtheta": ["theta"],
            "_Lambda_f_vec": ["v"],
        },
    )
    generate(
        t3,
        [
            "phase",
            "frequency",
            "frequency_derivative",
            "time_to_merger",
            "tau_to_x",
        ],
        "taylort3spin",
        "taylort3spin_pn.hpp",
        "src/pygwtf/legacy/models/taylort3spin/common.py",
        split={
            "phase": ["x"],
            "tau_to_x": ["tau"],
            "frequency_derivative": ["tau"],
        },
    )


if __name__ == "__main__":
    main()
