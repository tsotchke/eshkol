"""Pre-Execution Symbolic & Interval Abstract Interpreter for Eshkol S-Expressions.

Performs fast, zero-compilation static numerical and resource analysis on `.esk`
programs by reusing the Scheme/Eshkol S-expression parser from `emi_mutator.py`:
  - IEEE-754 outward-rounded interval arithmetic `[lo, hi]`
  - Affine / catastrophic cancellation detection (`|a + b| << |a| + |b|`)
  - Condition-number & ULP-loss estimation across `f32`, `sf64`, and `f64`
  - Pre-flight division-by-zero and elementary-function domain-error detection
  - Recursion-depth, TCO classification, and non-termination heuristics
  - Reverse-mode AD tape node growth & memory footprint estimation
  - OALR region-escape and allocation-pressure risk analysis

Copyright (C) tsotchke
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from .emi_mutator import (
    SExpr,
    SExprAtom,
    SExprList,
    SExprParseError,
    SExprQuote,
    SExprString,
    SExprVector,
    parse_sexpr,
    serialize_one,
)


# ---------------------------------------------------------------------------
# IEEE-754 Outward-Rounded Interval Arithmetic
# ---------------------------------------------------------------------------


def _down(x: float) -> float:
    """Round a finite float strictly downward by 1 ULP (outward lower bound)."""
    if math.isnan(x):
        return -math.inf
    if math.isinf(x):
        return x
    return math.nextafter(x, -math.inf)


def _up(x: float) -> float:
    """Round a finite float strictly upward by 1 ULP (outward upper bound)."""
    if math.isnan(x):
        return math.inf
    if math.isinf(x):
        return x
    return math.nextafter(x, math.inf)


def _clamp_finite(x: float) -> Union[float, str]:
    """JSON-safe representation of floats including +/-inf."""
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "+inf" if x > 0 else "-inf"
    return x


@dataclass(frozen=True)
class Interval:
    """Closed interval [lo, hi] over the extended real line."""

    lo: float
    hi: float
    scale: float = 0.0  # tracked affine magnitude scale for cancellation analysis
    cond: float = 1.0  # accumulated local condition number

    def __post_init__(self) -> None:
        if math.isnan(self.lo) or math.isnan(self.hi):
            object.__setattr__(self, "lo", -math.inf)
            object.__setattr__(self, "hi", math.inf)
        elif self.lo > self.hi:
            object.__setattr__(self, "lo", self.hi)
            object.__setattr__(self, "hi", self.lo)
        if self.scale <= 0.0:
            mag = max(abs(self.lo), abs(self.hi))
            if math.isfinite(mag):
                object.__setattr__(self, "scale", mag)

    @classmethod
    def point(cls, value: float) -> "Interval":
        v = float(value)
        return cls(v, v, scale=abs(v) if math.isfinite(v) else math.inf, cond=1.0)

    @classmethod
    def top(cls) -> "Interval":
        return cls(-math.inf, math.inf, scale=math.inf, cond=1.0)

    @property
    def is_finite(self) -> bool:
        return math.isfinite(self.lo) and math.isfinite(self.hi)

    @property
    def is_point(self) -> bool:
        return self.lo == self.hi and math.isfinite(self.lo)

    @property
    def width(self) -> float:
        if not self.is_finite:
            return math.inf
        return self.hi - self.lo

    @property
    def max_abs(self) -> float:
        return max(abs(self.lo), abs(self.hi))

    @property
    def min_abs(self) -> float:
        if self.lo <= 0.0 <= self.hi:
            return 0.0
        return min(abs(self.lo), abs(self.hi))

    def contains_zero(self) -> bool:
        return self.lo <= 0.0 <= self.hi

    def is_strictly_zero(self) -> bool:
        return self.lo == 0.0 and self.hi == 0.0

    def join(self, other: "Interval") -> "Interval":
        return Interval(
            min(self.lo, other.lo),
            max(self.hi, other.hi),
            scale=max(self.scale, other.scale),
            cond=max(self.cond, other.cond),
        )

    def neg(self) -> "Interval":
        return Interval(-self.hi, -self.lo, scale=self.scale, cond=self.cond)

    def add(self, other: "Interval") -> "Interval":
        lo = _down(self.lo + other.lo) if (math.isfinite(self.lo) and math.isfinite(other.lo)) else -math.inf
        hi = _up(self.hi + other.hi) if (math.isfinite(self.hi) and math.isfinite(other.hi)) else math.inf
        scale = max(self.scale, self.max_abs) + max(other.scale, other.max_abs)
        res_min = 0.0 if (lo <= 0.0 <= hi) else min(abs(lo), abs(hi))
        res_max = max(abs(lo), abs(hi))
        denom = max(res_min, res_max * 1e-6, 1e-300)
        local_cond = (scale / denom) if (math.isfinite(scale) and denom > 0.0) else 1.0
        cond = min(max(self.cond, other.cond) * max(1.0, local_cond), 1e30)
        return Interval(lo, hi, scale=scale, cond=cond)

    def sub(self, other: "Interval") -> "Interval":
        return self.add(other.neg())

    def mul(self, other: "Interval") -> "Interval":
        if not (self.is_finite and other.is_finite):
            if self.is_strictly_zero() or other.is_strictly_zero():
                return Interval.point(0.0)
            return Interval(-math.inf, math.inf, scale=math.inf, cond=max(self.cond, other.cond))
        prods = (
            self.lo * other.lo,
            self.lo * other.hi,
            self.hi * other.lo,
            self.hi * other.hi,
        )
        lo = _down(min(prods))
        hi = _up(max(prods))
        cond = min(self.cond + other.cond, 1e30)
        return Interval(lo, hi, scale=max(abs(lo), abs(hi)), cond=cond)

    def div(self, other: "Interval") -> Tuple["Interval", str]:
        """Return (result_interval, div_zero_status) where status in {'none','possible','certain'}."""
        if other.is_strictly_zero():
            return Interval.top(), "certain"
        if other.contains_zero():
            return Interval.top(), "possible"
        if not (self.is_finite and other.is_finite):
            return Interval.top(), "none"
        inv_lo = _down(1.0 / other.hi)
        inv_hi = _up(1.0 / other.lo)
        inv = Interval(inv_lo, inv_hi, scale=max(abs(inv_lo), abs(inv_hi)), cond=other.cond)
        return self.mul(inv), "none"

    def abs_iv(self) -> "Interval":
        if self.lo >= 0.0:
            return self
        if self.hi <= 0.0:
            return self.neg()
        return Interval(0.0, max(-self.lo, self.hi), scale=self.scale, cond=self.cond)

    def sqrt_iv(self) -> Tuple["Interval", str]:
        if self.hi < 0.0:
            return Interval.top(), "certain"
        status = "possible" if self.lo < 0.0 else "none"
        lo_in = max(0.0, self.lo)
        lo = _down(math.sqrt(lo_in)) if math.isfinite(lo_in) else math.inf
        hi = _up(math.sqrt(self.hi)) if math.isfinite(self.hi) else math.inf
        return Interval(max(0.0, lo), hi, scale=hi, cond=max(1.0, 0.5 * self.cond)), status

    def log_iv(self) -> Tuple["Interval", str]:
        if self.hi <= 0.0:
            return Interval.top(), "certain"
        status = "possible" if self.lo <= 0.0 else "none"
        lo = _down(math.log(self.lo)) if (self.lo > 0.0 and math.isfinite(self.lo)) else -math.inf
        hi = _up(math.log(self.hi)) if math.isfinite(self.hi) else math.inf
        # Condition number of log(x) is 1 / |log(x)|
        min_log = 0.0 if (lo <= 0.0 <= hi) else min(abs(lo), abs(hi))
        local_cond = 1.0 / max(min_log, 1e-6)
        cond = min(self.cond * max(1.0, local_cond), 1e30)
        return Interval(lo, hi, scale=max(abs(lo), abs(hi)), cond=cond), status

    def exp_iv(self) -> Tuple["Interval", bool]:
        overflow_f64 = self.hi > 709.78
        lo = 0.0 if self.lo < -745.0 else _down(math.exp(min(self.lo, 709.78)))
        hi = math.inf if overflow_f64 else _up(math.exp(self.hi))
        local_cond = max(1.0, self.max_abs) if math.isfinite(self.max_abs) else 1e6
        cond = min(self.cond * local_cond, 1e30)
        return Interval(max(0.0, lo), hi, scale=hi, cond=cond), overflow_f64

    def sin_iv(self) -> "Interval":
        if self.is_point:
            v = math.sin(self.lo)
            local_cond = abs(self.lo * math.cos(self.lo)) / max(abs(v), 1e-12)
            return Interval(_down(v), _up(v), scale=1.0, cond=min(self.cond * max(1.0, local_cond), 1e30))
        if self.width >= 2.0 * math.pi:
            return Interval(-1.0, 1.0, scale=1.0, cond=min(self.cond * max(1.0, self.max_abs), 1e30))
        samples = [math.sin(self.lo), math.sin(self.hi)]
        # Include critical points pi/2 + k*pi inside [lo, hi]
        k_start = math.floor((self.lo - math.pi / 2.0) / math.pi)
        k_end = math.ceil((self.hi - math.pi / 2.0) / math.pi)
        for k in range(k_start, min(k_end + 1, k_start + 8)):
            pt = math.pi / 2.0 + k * math.pi
            if self.lo <= pt <= self.hi:
                samples.append(math.sin(pt))
        lo = max(-1.0, _down(min(samples)))
        hi = min(1.0, _up(max(samples)))
        return Interval(lo, hi, scale=1.0, cond=min(self.cond * max(1.0, self.max_abs), 1e30))

    def cos_iv(self) -> "Interval":
        if self.is_point:
            v = math.cos(self.lo)
            local_cond = abs(self.lo * math.sin(self.lo)) / max(abs(v), 1e-12)
            return Interval(_down(v), _up(v), scale=1.0, cond=min(self.cond * max(1.0, local_cond), 1e30))
        if self.width >= 2.0 * math.pi:
            return Interval(-1.0, 1.0, scale=1.0, cond=min(self.cond * max(1.0, self.max_abs), 1e30))
        samples = [math.cos(self.lo), math.cos(self.hi)]
        k_start = math.floor(self.lo / math.pi)
        k_end = math.ceil(self.hi / math.pi)
        for k in range(k_start, min(k_end + 1, k_start + 8)):
            pt = k * math.pi
            if self.lo <= pt <= self.hi:
                samples.append(math.cos(pt))
        lo = max(-1.0, _down(min(samples)))
        hi = min(1.0, _up(max(samples)))
        return Interval(lo, hi, scale=1.0, cond=min(self.cond * max(1.0, self.max_abs), 1e30))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "lo": _clamp_finite(self.lo),
            "hi": _clamp_finite(self.hi),
            "finite": self.is_finite,
            "condition_number": round(self.cond, 6) if math.isfinite(self.cond) else "+inf",
        }


# ---------------------------------------------------------------------------
# Precision & ULP-Loss Modeling
# ---------------------------------------------------------------------------

PRECISION_SPECS: Dict[str, Tuple[int, float]] = {
    "f32": (24, 2.0 ** -23),   # IEEE-754 binary32
    "sf64": (53, 2.0 ** -52),  # Software IEEE-754 binary64 (deterministic cross-platform)
    "f64": (53, 2.0 ** -52),   # Hardware IEEE-754 binary64
}


def estimate_ulp_profile(max_cond: float, max_cancellation_bits: float) -> Dict[str, Any]:
    """Estimate ULP loss and remaining precision bits for f32, sf64, and f64."""
    cond_bits = math.log2(max(max_cond, 1.0)) if math.isfinite(max_cond) else 64.0
    effective_loss_bits = max(cond_bits, max_cancellation_bits)

    per_precision: Dict[str, Dict[str, Any]] = {}
    recommended = "f32"
    for mode, (sig_bits, eps) in PRECISION_SPECS.items():
        remaining = max(0.0, float(sig_bits) - effective_loss_bits)
        ulp_loss = 2.0 ** min(effective_loss_bits, float(sig_bits))
        rel_err = min(1.0, eps * max(max_cond, 1.0)) if math.isfinite(max_cond) else 1.0
        safe = remaining >= 10.0 and rel_err < 1e-3
        per_precision[mode] = {
            "significand_bits": sig_bits,
            "estimated_bits_lost": round(effective_loss_bits, 2),
            "remaining_bits": round(remaining, 2),
            "estimated_ulp_loss": round(ulp_loss, 2) if ulp_loss < 1e15 else "+inf",
            "relative_error_bound": rel_err,
            "safe": safe,
        }

    if per_precision["f32"]["safe"]:
        recommended = "f32"
    elif per_precision["f64"]["safe"]:
        recommended = "sf64"  # deterministic f64 when f32 loses too much precision
    else:
        recommended = "higher_precision_or_reformulate"

    return {
        "max_condition_number": round(max_cond, 4) if math.isfinite(max_cond) else "+inf",
        "max_cancellation_bits": round(max_cancellation_bits, 2),
        "precisions": per_precision,
        "recommended_precision": recommended,
    }


# ---------------------------------------------------------------------------
# Diagnostic Structures
# ---------------------------------------------------------------------------


@dataclass
class AbstractFinding:
    kind: str  # "division_by_zero" | "domain_error" | "catastrophic_cancellation" | "overflow" | "non_termination" | "ad_tape_growth" | "oalr_region_escape"
    severity: str  # "high" | "medium" | "low"
    certainty: str  # "certain" | "possible" | "heuristic"
    message: str
    expr: str
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _parse_number(atom: str) -> Optional[float]:
    """Parse an Eshkol numeric literal (int, float, rational a/b, scientific)."""
    if not atom:
        return None
    if atom in ("#t", "#f", "true", "false"):
        return None
    if "/" in atom and not atom.startswith("/") and not atom.endswith("/"):
        parts = atom.split("/")
        if len(parts) == 2:
            try:
                num = float(parts[0])
                den = float(parts[1])
                if den != 0.0:
                    return num / den
            except ValueError:
                return None
    try:
        return float(atom)
    except ValueError:
        return None


def _short_expr(node: SExpr, limit: int = 80) -> str:
    txt = serialize_one(node)
    if len(txt) <= limit:
        return txt
    return txt[: limit - 3] + "..."


# ---------------------------------------------------------------------------
# Abstract Interpreter Engine
# ---------------------------------------------------------------------------

_ALLOCATING_FORMS = frozenset({
    "cons",
    "list",
    "vector",
    "make-vector",
    "make-tensor",
    "tensor",
    "zeros",
    "ones",
    "string-append",
    "make-string",
    "make-bytevector",
    "hash-table",
})

_AD_TRIGGER_FORMS = frozenset({
    "gradient",
    "derivative",
    "jacobian",
    "hessian",
    "reverse-ad",
    "vjp",
    "jvp",
    "ad-tape",
    "with-ad",
    "diff",
})

_DIFF_ELEMENTARY_OPS = frozenset({
    "+", "-", "*", "/", "sqrt", "exp", "log", "ln", "sin", "cos", "tan",
    "expt", "pow", "abs", "tanh", "sigmoid", "relu", "matmul", "dot",
})

_REGION_FORMS = frozenset({"with-region", "with-arena", "region"})


class EshkolAbstractInterpreter:
    """Fast pre-execution symbolic & interval abstract interpreter for `.esk` code."""

    def __init__(
        self,
        env_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
        max_call_depth: int = 12,
    ) -> None:
        self.base_env: Dict[str, Interval] = {}
        if env_bounds:
            for k, v in env_bounds.items():
                if isinstance(v, (list, tuple)) and len(v) == 2:
                    self.base_env[str(k)] = Interval(float(v[0]), float(v[1]))
                else:
                    self.base_env[str(k)] = Interval.point(float(v))  # type: ignore[arg-type]
        self.max_call_depth = max(1, int(max_call_depth))

        self.findings: List[AbstractFinding] = []
        self.functions: Dict[str, Tuple[List[str], List[SExpr]]] = {}
        self.call_graph: Dict[str, Set[str]] = {}
        self.max_cond: float = 1.0
        self.max_cancellation_bits: float = 0.0

        # AD tape estimation counters
        self.ad_scopes_detected: int = 0
        self.ad_tape_nodes_est: int = 0
        self.ad_unbounded_loop: bool = False

        # OALR allocation & region-escape counters
        self.region_depth: int = 0
        self.region_blocks: int = 0
        self.alloc_sites: int = 0
        self.region_escapes: int = 0

        # Recursion tracking
        self.recursive_functions: List[Dict[str, Any]] = []
        self._active_calls: List[str] = []

    def analyze(self, source: str) -> Dict[str, Any]:
        """Parse and abstractly interpret Eshkol source code in milliseconds."""
        t0 = time.perf_counter()
        try:
            forms = parse_sexpr(source)
        except SExprParseError as exc:
            return {
                "ok": False,
                "error": "parse_error",
                "message": str(exc),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
            }

        env = dict(self.base_env)
        # First pass: collect top-level definitions for call graph & recursion analysis
        for form in forms:
            self._collect_definitions(form)

        # Analyze recursion structure across collected definitions
        self._analyze_recursion()

        # Second pass: abstractly evaluate all top-level forms
        form_intervals: List[Dict[str, Any]] = []
        last_iv = Interval.top()
        for form in forms:
            last_iv = self._eval(form, env, in_ad=False)
            form_intervals.append({
                "expr": _short_expr(form),
                "interval": last_iv.to_dict(),
            })

        ulp_profile = estimate_ulp_profile(self.max_cond, self.max_cancellation_bits)

        # Summarize AD tape estimate
        ad_tape_bytes = self.ad_tape_nodes_est * 64
        if self.ad_unbounded_loop:
            self.findings.append(
                AbstractFinding(
                    kind="ad_tape_growth",
                    severity="high",
                    certainty="heuristic",
                    message=(
                        "Reverse-mode AD scope invokes recursive/looping computation; "
                        "tape memory may grow linearly or superlinearly with trip count."
                    ),
                    expr="reverse-ad",
                    metrics={
                        "estimated_nodes_per_step": self.ad_tape_nodes_est,
                        "estimated_bytes_per_step": ad_tape_bytes,
                    },
                )
            )

        # Summarize OALR allocation pressure
        if self.region_escapes > 0:
            oalr_risk = "high"
        elif self.alloc_sites >= 12:
            oalr_risk = "medium"
        else:
            oalr_risk = "low"

        # Compute overall pre-flight verdict
        high_findings = [f for f in self.findings if f.severity == "high"]
        medium_findings = [f for f in self.findings if f.severity == "medium"]
        if any(f.certainty == "certain" and f.severity == "high" for f in self.findings):
            verdict = "FAIL_LIKELY"
        elif high_findings:
            verdict = "HIGH_RISK"
        elif medium_findings:
            verdict = "WARN"
        else:
            verdict = "CLEAN"

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return {
            "ok": True,
            "verdict": verdict,
            "elapsed_ms": elapsed_ms,
            "form_count": len(forms),
            "result_interval": last_iv.to_dict(),
            "form_intervals": form_intervals,
            "findings": [f.to_dict() for f in self.findings],
            "finding_counts": {
                "total": len(self.findings),
                "high": len(high_findings),
                "medium": len(medium_findings),
                "low": len(self.findings) - len(high_findings) - len(medium_findings),
            },
            "ulp_profile": ulp_profile,
            "recursion": {
                "defined_functions": sorted(self.functions.keys()),
                "recursive_functions": self.recursive_functions,
                "max_call_depth_limit": self.max_call_depth,
            },
            "ad_tape_estimate": {
                "ad_scopes_detected": self.ad_scopes_detected,
                "estimated_tape_nodes": self.ad_tape_nodes_est,
                "estimated_tape_bytes": ad_tape_bytes,
                "unbounded_growth_risk": self.ad_unbounded_loop,
            },
            "oalr_pressure": {
                "region_blocks": self.region_blocks,
                "allocation_sites": self.alloc_sites,
                "region_escape_warnings": self.region_escapes,
                "risk": oalr_risk,
            },
        }

    # ------------------------------------------------------------------
    # Definition & Recursion Analysis
    # ------------------------------------------------------------------

    def _collect_definitions(self, node: SExpr) -> None:
        if not isinstance(node, SExprList) or len(node.items) < 3:
            return
        head = node.items[0]
        if not isinstance(head, SExprAtom) or head.value != "define":
            return
        target = node.items[1]
        if isinstance(target, SExprList) and target.items and isinstance(target.items[0], SExprAtom):
            fname = target.items[0].value
            params = [p.value for p in target.items[1:] if isinstance(p, SExprAtom)]
            body = list(node.items[2:])
            self.functions[fname] = (params, body)
            self.call_graph[fname] = self._collect_calls(body)
        elif isinstance(target, SExprAtom) and len(node.items) == 3:
            rhs = node.items[2]
            if (
                isinstance(rhs, SExprList)
                and len(rhs.items) >= 3
                and isinstance(rhs.items[0], SExprAtom)
                and rhs.items[0].value == "lambda"
                and isinstance(rhs.items[1], SExprList)
            ):
                fname = target.value
                params = [p.value for p in rhs.items[1].items if isinstance(p, SExprAtom)]
                body = list(rhs.items[2:])
                self.functions[fname] = (params, body)
                self.call_graph[fname] = self._collect_calls(body)

    def _collect_calls(self, exprs: Sequence[SExpr]) -> Set[str]:
        calls: Set[str] = set()

        def _walk(n: SExpr) -> None:
            if isinstance(n, SExprList) and n.items:
                if isinstance(n.items[0], SExprAtom):
                    calls.add(n.items[0].value)
                for item in n.items:
                    _walk(item)
            elif isinstance(n, SExprVector):
                for item in n.items:
                    _walk(item)

        for e in exprs:
            _walk(e)
        return calls

    def _has_branch_guard(self, exprs: Sequence[SExpr]) -> bool:
        for e in exprs:
            if isinstance(e, SExprList) and e.items and isinstance(e.items[0], SExprAtom):
                if e.items[0].value in ("if", "cond", "when", "unless", "and", "or"):
                    return True
                if self._has_branch_guard(e.items[1:]):
                    return True
        return False

    def _is_tail_recursive(self, fname: str, body: Sequence[SExpr]) -> bool:
        if not body:
            return False
        tail = body[-1]
        return self._expr_calls_only_in_tail(fname, tail)

    def _expr_calls_only_in_tail(self, fname: str, node: SExpr) -> bool:
        if not isinstance(node, SExprList) or not node.items:
            return True
        head = node.items[0]
        if not isinstance(head, SExprAtom):
            return fname not in self._collect_calls([node])
        op = head.value
        if op == fname:
            # Direct tail call: arguments must not themselves call fname
            return fname not in self._collect_calls(node.items[1:])
        if op == "if" and len(node.items) >= 3:
            if fname in self._collect_calls([node.items[1]]):
                return False
            then_ok = self._expr_calls_only_in_tail(fname, node.items[2])
            else_ok = self._expr_calls_only_in_tail(fname, node.items[3]) if len(node.items) > 3 else True
            return then_ok and else_ok
        if op == "begin" and len(node.items) >= 2:
            if fname in self._collect_calls(node.items[1:-1]):
                return False
            return self._expr_calls_only_in_tail(fname, node.items[-1])
        if op == "cond":
            for clause in node.items[1:]:
                if isinstance(clause, SExprList) and clause.items:
                    if fname in self._collect_calls([clause.items[0]]):
                        return False
                    if len(clause.items) >= 2:
                        if fname in self._collect_calls(clause.items[1:-1]):
                            return False
                        if not self._expr_calls_only_in_tail(fname, clause.items[-1]):
                            return False
            return True
        # Any other call wrapping fname means non-tail recursion
        return fname not in self._collect_calls([node])

    def _analyze_recursion(self) -> None:
        for fname, (_params, body) in self.functions.items():
            direct = fname in self.call_graph.get(fname, set())
            # Check mutual recursion via DFS
            visited: Set[str] = set()
            stack = list(self.call_graph.get(fname, set()) - {fname})
            mutual = False
            while stack:
                cur = stack.pop()
                if cur == fname:
                    mutual = True
                    break
                if cur in visited or cur not in self.call_graph:
                    continue
                visited.add(cur)
                stack.extend(self.call_graph[cur])

            if direct or mutual:
                has_guard = self._has_branch_guard(body)
                tail_rec = direct and not mutual and self._is_tail_recursive(fname, body)
                risk = "high" if not has_guard else ("low" if tail_rec else "medium")
                info = {
                    "name": fname,
                    "direct": direct,
                    "mutual": mutual,
                    "has_base_case_guard": has_guard,
                    "tail_recursive": tail_rec,
                    "non_termination_risk": risk,
                }
                self.recursive_functions.append(info)
                if not has_guard:
                    self.findings.append(
                        AbstractFinding(
                            kind="non_termination",
                            severity="high",
                            certainty="heuristic",
                            message=(
                                f"Recursive function '{fname}' has no conditional base-case "
                                "guard (if/cond/when/unless); likely infinite recursion."
                            ),
                            expr=f"(define ({fname} ...) ...)",
                            metrics=info,
                        )
                    )

    # ------------------------------------------------------------------
    # Abstract Evaluation
    # ------------------------------------------------------------------

    def _record_cond(self, iv: Interval) -> None:
        if iv.cond > self.max_cond:
            self.max_cond = iv.cond

    def _check_cancellation(
        self,
        op: str,
        a: Interval,
        b: Interval,
        res: Interval,
        node: SExpr,
    ) -> None:
        if not (a.is_finite and b.is_finite and res.is_finite):
            return
        scale = max(a.scale, a.max_abs) + max(b.scale, b.max_abs)
        if scale <= 1e-15:
            return
        # Effective result magnitude: if result is a point or tight interval much smaller than scale
        res_mag = res.max_abs
        if res_mag < scale * 1e-3:
            ratio = res_mag / scale if res_mag > 0.0 else 1e-16
            bits_lost = min(53.0, max(0.0, -math.log2(max(ratio, 1e-16))))
            if bits_lost > self.max_cancellation_bits:
                self.max_cancellation_bits = bits_lost
            severity = "high" if bits_lost >= 20.0 else "medium"
            self.findings.append(
                AbstractFinding(
                    kind="catastrophic_cancellation",
                    severity=severity,
                    certainty="certain" if (a.is_point and b.is_point) else "possible",
                    message=(
                        f"Catastrophic cancellation in '{op}': operand scale {scale:.3e} "
                        f"cancels to {res_mag:.3e} (~{bits_lost:.1f} bits lost)."
                    ),
                    expr=_short_expr(node),
                    metrics={
                        "operand_scale": scale,
                        "result_magnitude": res_mag,
                        "estimated_bits_lost": round(bits_lost, 2),
                    },
                )
            )

    def _is_allocating_expr(self, node: SExpr) -> bool:
        if isinstance(node, SExprList) and node.items and isinstance(node.items[0], SExprAtom):
            op = node.items[0].value
            return op in _ALLOCATING_FORMS or op == "lambda"
        if isinstance(node, SExprVector):
            return True
        return False

    def _eval(self, node: SExpr, env: Dict[str, Interval], *, in_ad: bool) -> Interval:
        if isinstance(node, SExprAtom):
            num = _parse_number(node.value)
            if num is not None:
                return Interval.point(num)
            if node.value in ("pi", "PI"):
                return Interval(_down(math.pi), _up(math.pi))
            if node.value in ("e", "E"):
                return Interval(_down(math.e), _up(math.e))
            return env.get(node.value, Interval.top())

        if isinstance(node, (SExprString, SExprQuote)):
            return Interval.top()

        if isinstance(node, SExprVector):
            self.alloc_sites += 1
            for item in node.items:
                self._eval(item, env, in_ad=in_ad)
            return Interval.top()

        if not isinstance(node, SExprList) or not node.items:
            return Interval.top()

        head = node.items[0]
        if not isinstance(head, SExprAtom):
            # Evaluate callable and arguments
            for item in node.items:
                self._eval(item, env, in_ad=in_ad)
            return Interval.top()

        op = head.value
        args = node.items[1:]

        # Track allocations
        if op in _ALLOCATING_FORMS:
            self.alloc_sites += 1

        # Track reverse-AD tape node growth
        if op in _AD_TRIGGER_FORMS:
            self.ad_scopes_detected += 1
            last = Interval.top()
            for a in args:
                last = self._eval(a, env, in_ad=True)
            return last

        if in_ad and op in _DIFF_ELEMENTARY_OPS:
            self.ad_tape_nodes_est += max(1, len(args))

        # OALR Region scope analysis
        if op in _REGION_FORMS:
            self.region_blocks += 1
            self.region_depth += 1
            last_iv = Interval.top()
            for a in args:
                last_iv = self._eval(a, env, in_ad=in_ad)
            self.region_depth -= 1
            if args and self._is_allocating_expr(args[-1]):
                self.region_escapes += 1
                self.findings.append(
                    AbstractFinding(
                        kind="oalr_region_escape",
                        severity="high",
                        certainty="possible",
                        message=(
                            f"Region block '{op}' returns an allocating expression or closure; "
                            "potential OALR region-escape or deep-copy promotion."
                        ),
                        expr=_short_expr(node),
                        metrics={"region_op": op, "returned_expr": _short_expr(args[-1])},
                    )
                )
            return last_iv

        # Special forms
        if op == "define" and len(args) >= 2:
            target = args[0]
            if isinstance(target, SExprAtom):
                val = self._eval(args[1], env, in_ad=in_ad)
                env[target.value] = val
                return val
            return Interval.top()

        if op == "begin":
            last_iv = Interval.top()
            for a in args:
                last_iv = self._eval(a, env, in_ad=in_ad)
            return last_iv

        if op in ("let", "let*", "letrec") and len(args) >= 2:
            local_env = dict(env)
            idx = 0
            named_loop: Optional[str] = None
            if isinstance(args[0], SExprAtom):
                named_loop = args[0].value
                idx = 1
            if idx < len(args) and isinstance(args[idx], SExprList):
                for binding in args[idx].items:
                    if isinstance(binding, SExprList) and len(binding.items) == 2 and isinstance(binding.items[0], SExprAtom):
                        b_env = local_env if op in ("let*", "letrec") else env
                        local_env[binding.items[0].value] = self._eval(binding.items[1], b_env, in_ad=in_ad)
                body_exprs = args[idx + 1 :]
            else:
                body_exprs = args[idx:]
            if named_loop and in_ad:
                self.ad_unbounded_loop = True
            last_iv = Interval.top()
            for b in body_exprs:
                last_iv = self._eval(b, local_env, in_ad=in_ad)
            return last_iv

        if op == "lambda" and len(args) >= 2:
            self.alloc_sites += 1
            local_env = dict(env)
            if isinstance(args[0], SExprList):
                for p in args[0].items:
                    if isinstance(p, SExprAtom) and p.value not in local_env:
                        local_env[p.value] = Interval.top()
            for b in args[1:]:
                self._eval(b, local_env, in_ad=in_ad)
            return Interval.top()

        if op == "if" and len(args) >= 2:
            cond_val = self._eval_cond(args[0], env, in_ad=in_ad)
            if cond_val == "true":
                return self._eval(args[1], env, in_ad=in_ad)
            if cond_val == "false":
                return self._eval(args[2], env, in_ad=in_ad) if len(args) >= 3 else Interval.top()
            t_iv = self._eval(args[1], env, in_ad=in_ad)
            e_iv = self._eval(args[2], env, in_ad=in_ad) if len(args) >= 3 else Interval.top()
            return t_iv.join(e_iv)

        if op == "cond":
            joined: Optional[Interval] = None
            for clause in args:
                if isinstance(clause, SExprList) and clause.items:
                    c_iv = Interval.top()
                    for expr in clause.items[1:]:
                        c_iv = self._eval(expr, env, in_ad=in_ad)
                    joined = c_iv if joined is None else joined.join(c_iv)
            return joined if joined is not None else Interval.top()

        # Arithmetic & elementary math operations
        if op == "+":
            if not args:
                return Interval.point(0.0)
            acc = self._eval(args[0], env, in_ad=in_ad)
            for a in args[1:]:
                rhs = self._eval(a, env, in_ad=in_ad)
                nxt = acc.add(rhs)
                self._check_cancellation("+", acc, rhs, nxt, node)
                acc = nxt
            self._record_cond(acc)
            return acc

        if op == "-":
            if not args:
                return Interval.point(0.0)
            first = self._eval(args[0], env, in_ad=in_ad)
            if len(args) == 1:
                return first.neg()
            acc = first
            for a in args[1:]:
                rhs = self._eval(a, env, in_ad=in_ad)
                nxt = acc.sub(rhs)
                self._check_cancellation("-", acc, rhs, nxt, node)
                acc = nxt
            self._record_cond(acc)
            return acc

        if op == "*":
            if not args:
                return Interval.point(1.0)
            acc = self._eval(args[0], env, in_ad=in_ad)
            for a in args[1:]:
                acc = acc.mul(self._eval(a, env, in_ad=in_ad))
            self._record_cond(acc)
            return acc

        if op in ("/", "quotient", "remainder", "modulo"):
            if not args:
                return Interval.top()
            if len(args) == 1 and op == "/":
                num = Interval.point(1.0)
                den = self._eval(args[0], env, in_ad=in_ad)
                res, status = num.div(den)
                self._report_div_zero(op, den, status, node)
                self._record_cond(res)
                return res
            acc = self._eval(args[0], env, in_ad=in_ad)
            for a in args[1:]:
                den = self._eval(a, env, in_ad=in_ad)
                res, status = acc.div(den)
                self._report_div_zero(op, den, status, node)
                acc = res
            self._record_cond(acc)
            return acc

        if op == "abs" and len(args) == 1:
            return self._eval(args[0], env, in_ad=in_ad).abs_iv()

        if op == "sqrt" and len(args) == 1:
            arg_iv = self._eval(args[0], env, in_ad=in_ad)
            res, status = arg_iv.sqrt_iv()
            if status != "none":
                self.findings.append(
                    AbstractFinding(
                        kind="domain_error",
                        severity="high" if status == "certain" else "medium",
                        certainty=status,
                        message=f"sqrt argument interval [{arg_iv.lo}, {arg_iv.hi}] includes negative values.",
                        expr=_short_expr(node),
                        metrics={"op": "sqrt", "arg_interval": arg_iv.to_dict()},
                    )
                )
            self._record_cond(res)
            return res

        if op in ("log", "ln", "log10", "log2") and len(args) >= 1:
            arg_iv = self._eval(args[0], env, in_ad=in_ad)
            res, status = arg_iv.log_iv()
            if status != "none":
                self.findings.append(
                    AbstractFinding(
                        kind="domain_error",
                        severity="high" if status == "certain" else "medium",
                        certainty=status,
                        message=f"{op} argument interval [{arg_iv.lo}, {arg_iv.hi}] includes non-positive values.",
                        expr=_short_expr(node),
                        metrics={"op": op, "arg_interval": arg_iv.to_dict()},
                    )
                )
            self._record_cond(res)
            return res

        if op == "exp" and len(args) == 1:
            arg_iv = self._eval(args[0], env, in_ad=in_ad)
            res, overflow = arg_iv.exp_iv()
            if overflow:
                self.findings.append(
                    AbstractFinding(
                        kind="overflow",
                        severity="high",
                        certainty="certain" if arg_iv.lo > 709.78 else "possible",
                        message=f"exp argument interval [{arg_iv.lo}, {arg_iv.hi}] exceeds f64 overflow threshold (709.78).",
                        expr=_short_expr(node),
                        metrics={"op": "exp", "arg_interval": arg_iv.to_dict()},
                    )
                )
            self._record_cond(res)
            return res

        if op == "sin" and len(args) == 1:
            res = self._eval(args[0], env, in_ad=in_ad).sin_iv()
            self._record_cond(res)
            return res

        if op == "cos" and len(args) == 1:
            res = self._eval(args[0], env, in_ad=in_ad).cos_iv()
            self._record_cond(res)
            return res

        if op in ("min", "max") and args:
            ivs = [self._eval(a, env, in_ad=in_ad) for a in args]
            if op == "min":
                return Interval(min(iv.lo for iv in ivs), min(iv.hi for iv in ivs))
            return Interval(max(iv.lo for iv in ivs), max(iv.hi for iv in ivs))

        if op in ("expt", "pow") and len(args) == 2:
            base = self._eval(args[0], env, in_ad=in_ad)
            exp_iv = self._eval(args[1], env, in_ad=in_ad)
            if base.contains_zero() and exp_iv.lo < 0.0:
                self.findings.append(
                    AbstractFinding(
                        kind="domain_error",
                        severity="high" if (base.is_strictly_zero() and exp_iv.hi < 0.0) else "medium",
                        certainty="certain" if (base.is_strictly_zero() and exp_iv.hi < 0.0) else "possible",
                        message="Zero raised to a negative exponent in expt/pow.",
                        expr=_short_expr(node),
                        metrics={"base": base.to_dict(), "exponent": exp_iv.to_dict()},
                    )
                )
                return Interval.top()
            if base.is_point and exp_iv.is_point:
                try:
                    v = math.pow(base.lo, exp_iv.lo)
                    if math.isfinite(v):
                        return Interval(_down(v), _up(v), cond=max(1.0, abs(exp_iv.lo) * base.cond))
                except (ValueError, OverflowError):
                    return Interval.top()
            return Interval.top()

        # User-defined function call (bounded depth)
        if op in self.functions:
            arg_ivs = [self._eval(a, env, in_ad=in_ad) for a in args]
            if self._active_calls.count(op) >= 2 or len(self._active_calls) >= self.max_call_depth:
                if in_ad:
                    self.ad_unbounded_loop = True
                return Interval.top()
            params, body = self.functions[op]
            call_env = dict(env)
            for p, iv in zip(params, arg_ivs):
                call_env[p] = iv
            self._active_calls.append(op)
            try:
                last_iv = Interval.top()
                for b in body:
                    last_iv = self._eval(b, call_env, in_ad=in_ad)
                return last_iv
            finally:
                self._active_calls.pop()

        # Fallback: evaluate all arguments for side findings
        for a in args:
            self._eval(a, env, in_ad=in_ad)
        return Interval.top()

    def _eval_cond(self, node: SExpr, env: Dict[str, Interval], *, in_ad: bool) -> str:
        if isinstance(node, SExprAtom):
            if node.value in ("#t", "true"):
                return "true"
            if node.value in ("#f", "false"):
                return "false"
            return "unknown"
        if isinstance(node, SExprList) and len(node.items) == 3 and isinstance(node.items[0], SExprAtom):
            op = node.items[0].value
            a = self._eval(node.items[1], env, in_ad=in_ad)
            b = self._eval(node.items[2], env, in_ad=in_ad)
            if op == "<":
                if a.hi < b.lo:
                    return "true"
                if a.lo >= b.hi:
                    return "false"
            elif op == "<=":
                if a.hi <= b.lo:
                    return "true"
                if a.lo > b.hi:
                    return "false"
            elif op == ">":
                if a.lo > b.hi:
                    return "true"
                if a.hi <= b.lo:
                    return "false"
            elif op == ">=":
                if a.lo >= b.hi:
                    return "true"
                if a.hi < b.lo:
                    return "false"
            elif op == "=":
                if a.is_point and b.is_point and a.lo == b.lo:
                    return "true"
                if a.hi < b.lo or b.hi < a.lo:
                    return "false"
        else:
            self._eval(node, env, in_ad=in_ad)
        return "unknown"

    def _report_div_zero(self, op: str, den: Interval, status: str, node: SExpr) -> None:
        if status == "none":
            return
        self.findings.append(
            AbstractFinding(
                kind="division_by_zero",
                severity="high" if status == "certain" else "medium",
                certainty=status,
                message=(
                    f"{'Guaranteed' if status == 'certain' else 'Possible'} division by zero "
                    f"in '{op}' (denominator interval [{den.lo}, {den.hi}])."
                ),
                expr=_short_expr(node),
                metrics={"op": op, "denominator": den.to_dict()},
            )
        )


def abstract_interpret(
    source: str,
    env_bounds: Optional[Mapping[str, Tuple[float, float]]] = None,
    max_call_depth: int = 12,
) -> Dict[str, Any]:
    """Run fast pre-execution symbolic & interval abstract interpretation on `.esk` source."""
    interp = EshkolAbstractInterpreter(env_bounds=env_bounds, max_call_depth=max_call_depth)
    return interp.analyze(source)
