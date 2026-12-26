"""Layer 3: Anytime-Valid Statistical Gating (E-Process, Fishtest GSPRT, Asymmetric Gate, e-BH).

Implements ADR-0071 Layer 3:
  - Waudby-Smith & Ramdas (JRSS-B 2024) hedged capital e-process K_t(m) with
    predictable empirical-Bernstein / Kelly betting fractions and time-uniform
    confidence sequence C_t (Ville's inequality).
  - Stockfish Fishtest paired pentanomial GSPRT LLR and Van den Bergh normalized Elo.
  - Asymmetric simplification gate admitting LOC/complexity reductions within
    bounded non-regression tolerance [-delta_tol, +delta_min].
  - Wang & Ramdas (2022) e-BH procedure for FDR control over M parallel
    candidate patches under arbitrary dependence.

Copyright (C) tsotchke
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union


def _log_add_exp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    hi = max(a, b)
    lo = min(a, b)
    return hi + math.log1p(math.exp(lo - hi))


def _validate_open_unit(value: float, name: str) -> float:
    """Validate that a parameter is finite and strictly inside (0, 1)."""
    val = float(value)
    if not math.isfinite(val) or not (0.0 < val < 1.0):
        raise ValueError(f"{name} must be finite and in (0, 1), got {value}")
    return val


@dataclass(frozen=True)
class EProcessResult:
    n: int
    mean: float
    null_mean: float
    alpha: float
    hedged_capital: float
    one_sided_e_value: float
    log_hedged_capital: float
    log_one_sided_e_value: float
    cs_lower: Optional[float]
    cs_upper: Optional[float]
    reject_null_two_sided: bool
    reject_null_greater: bool
    interval_state: str = "interval"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class HedgedCapitalEProcess:
    """Waudby-Smith & Ramdas (JRSS-B 2024) hedged capital e-process for X_i in [0, 1].

    Maintains a predictable empirical-Bernstein / Kelly betting sequence
    lambda_t in [0, c / m] (upper side) and [0, c / (1 - m)] (lower side),
    guaranteeing that for every m in (0, 1), under H_0: E[X_i | F_{i-1}] = m,
      K_t(m) = theta * prod(1 + lambda_i^+(m)(X_i - m))
             + (1 - theta) * prod(1 - lambda_i^-(m)(X_i - m))
    is a nonnegative martingale with E[K_t(m)] = 1. By Ville's inequality:
      P_{H_0}(exists t >= 1 : K_t(m) >= 1 / alpha) <= alpha.
    """

    def __init__(
        self,
        alpha: float = 0.01,
        theta: float = 0.5,
        c: float = 0.75,
        null_mean: float = 0.5,
    ) -> None:
        self.alpha = _validate_open_unit(alpha, "alpha")
        self.theta = _validate_open_unit(theta, "theta")
        self.c = _validate_open_unit(c, "c")
        self.null_mean = _validate_open_unit(null_mean, "null_mean")
        self._observations: List[float] = []
        self._raw_lambdas: List[float] = []
        self._sum_x: float = 0.0
        self._sum_sq_dev: float = 0.0
        self._running_cs_lower: Optional[float] = 0.0
        self._running_cs_upper: Optional[float] = 1.0
        self._running_cs_state: str = "interval"

    @property
    def n(self) -> int:
        return len(self._observations)

    @property
    def mean(self) -> float:
        if not self._observations:
            return self.null_mean
        return self._sum_x / len(self._observations)

    def update(self, x: float) -> EProcessResult:
        """Observe one bounded sample x in [0, 1] and return updated state."""
        val = float(x)
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            raise ValueError(f"Observation x must be finite and in [0, 1], got {x}")

        t = len(self._observations) + 1
        # Predictable empirical mean and variance using strictly F_{t-1}
        mu_hat_prev = (0.5 + self._sum_x) / float(t)
        var_hat_prev = (0.25 + self._sum_sq_dev) / float(t)

        # Predictable empirical-Bernstein betting magnitude (Waudby-Smith & Ramdas Eq. 14)
        denom = max(var_hat_prev * float(t) * math.log(float(t) + 1.0), 1e-12)
        lam_raw = math.sqrt(2.0 * math.log(2.0 / self.alpha) / denom)
        self._raw_lambdas.append(lam_raw)
        self._observations.append(val)

        # Update running stats for t+1
        self._sum_x += val
        self._sum_sq_dev += (val - mu_hat_prev) ** 2

        # Tighten running time-uniform confidence sequence (intersection preserves Ville validity).
        # Never collapse a disjoint or indeterminate confidence set into a synthetic point.
        lo, hi, inst_state = self._compute_instantaneous_cs()
        if self._running_cs_state == "empty":
            pass
        elif inst_state != "interval" or lo is None or hi is None:
            self._running_cs_state = "indeterminate"
            self._running_cs_lower = None
            self._running_cs_upper = None
        elif self._running_cs_state == "interval":
            assert self._running_cs_lower is not None and self._running_cs_upper is not None
            new_lo = max(self._running_cs_lower, lo)
            new_hi = min(self._running_cs_upper, hi)
            if new_lo > new_hi:
                self._running_cs_state = "empty"
                self._running_cs_lower = None
                self._running_cs_upper = None
            else:
                self._running_cs_lower = new_lo
                self._running_cs_upper = new_hi

        return self.result()

    def update_batch(self, xs: Iterable[float]) -> EProcessResult:
        """Observe a sequence of bounded samples x_i in [0, 1]."""
        for val in xs:
            self.update(val)
        return self.result()

    def log_wealth_components(self, m: float) -> Tuple[float, float, float]:
        """Return (log_K_plus(m), log_K_minus(m), log_K_hedged(m)) for m in (0, 1)."""
        m_val = _validate_open_unit(m, "m")
        if not self._observations:
            return 0.0, 0.0, 0.0

        cap_plus = self.c / m_val
        cap_minus = self.c / (1.0 - m_val)

        log_k_plus = 0.0
        log_k_minus = 0.0
        for x_i, lam_raw in zip(self._observations, self._raw_lambdas):
            diff = x_i - m_val
            lam_p = min(lam_raw, cap_plus)
            lam_m = min(lam_raw, cap_minus)
            factor_p = max(1.0 + lam_p * diff, 1e-300)
            factor_m = max(1.0 - lam_m * diff, 1e-300)
            log_k_plus += math.log(factor_p)
            log_k_minus += math.log(factor_m)

        log_hedged = _log_add_exp(
            math.log(self.theta) + log_k_plus,
            math.log(1.0 - self.theta) + log_k_minus,
        )
        return log_k_plus, log_k_minus, log_hedged

    def log_capital(self, m: float) -> float:
        """Return log K_t(m) for candidate mean m in (0, 1)."""
        return self.log_wealth_components(m)[2]

    def capital(self, m: float) -> float:
        """Return K_t(m) for candidate mean m in (0, 1) (capped at exp(700))."""
        return math.exp(min(self.log_capital(m), 700.0))

    def _compute_instantaneous_cs(self, tol: float = 1e-6) -> Tuple[Optional[float], Optional[float], str]:
        """Compute {m in [0, 1] : K_t(m) < 1 / alpha} via bisection.

        Returns (lower, upper, state) where state is 'interval' when a valid
        accepted anchor is found, or 'indeterminate' when no accepted point is
        found (never fabricating a synthetic point interval).
        """
        if not self._observations:
            return 0.0, 1.0, "interval"

        log_thresh = math.log(1.0 / self.alpha)
        eps = 1e-9
        anchor = min(max(self.mean, eps), 1.0 - eps)

        # If anchor itself is rejected, scan coarse interior grid for any genuinely accepted point
        if self.log_capital(anchor) >= log_thresh:
            best_m: Optional[float] = None
            best_val = log_thresh
            candidates = [eps] + [k / 100.0 for k in range(1, 100)] + [1.0 - eps]
            for cand in candidates:
                v = self.log_capital(cand)
                if v < best_val:
                    best_val = v
                    best_m = cand
            if best_m is None:
                return None, None, "indeterminate"
            anchor = best_m

        # Lower bound in [0, anchor]
        if self.log_capital(eps) < log_thresh:
            lower = 0.0
        else:
            lo, hi = eps, anchor
            for _ in range(40):
                if hi - lo <= tol:
                    break
                mid = 0.5 * (lo + hi)
                if self.log_capital(mid) >= log_thresh:
                    lo = mid
                else:
                    hi = mid
            lower = lo

        # Upper bound in [anchor, 1]
        if self.log_capital(1.0 - eps) < log_thresh:
            upper = 1.0
        else:
            lo, hi = anchor, 1.0 - eps
            for _ in range(40):
                if hi - lo <= tol:
                    break
                mid = 0.5 * (lo + hi)
                if self.log_capital(mid) >= log_thresh:
                    hi = mid
                else:
                    lo = mid
            upper = hi

        return lower, upper, "interval"

    def result(self) -> EProcessResult:
        log_kp, _log_km, log_kh = self.log_wealth_components(self.null_mean)
        log_thresh = math.log(1.0 / self.alpha)
        return EProcessResult(
            n=self.n,
            mean=self.mean,
            null_mean=self.null_mean,
            alpha=self.alpha,
            hedged_capital=math.exp(min(log_kh, 700.0)),
            one_sided_e_value=math.exp(min(log_kp, 700.0)),
            log_hedged_capital=log_kh,
            log_one_sided_e_value=log_kp,
            cs_lower=self._running_cs_lower,
            cs_upper=self._running_cs_upper,
            reject_null_two_sided=(log_kh >= log_thresh),
            reject_null_greater=(log_kp >= log_thresh),
            interval_state=self._running_cs_state,
        )


# ---------------------------------------------------------------------------
# Stockfish Fishtest Paired Pentanomial GSPRT & Normalized Elo
# ---------------------------------------------------------------------------


def elo_to_score(elo: float) -> float:
    """Convert logistic Elo difference to expected score in (0, 1)."""
    return 1.0 / (1.0 + math.pow(10.0, -float(elo) / 400.0))


def score_to_elo(score: float) -> float:
    """Convert expected score in (0, 1) to logistic Elo difference."""
    s = min(max(float(score), 1e-9), 1.0 - 1e-9)
    return -400.0 * math.log10((1.0 / s) - 1.0)


@dataclass(frozen=True)
class FishtestGSPRTResult:
    pairs: int
    pentanomial: Tuple[int, int, int, int, int]
    mean_score: float
    variance: float
    logistic_elo: float
    normalized_elo: float
    llr: float
    lower_bound: float
    upper_bound: float
    elo0: float
    elo1: float
    alpha: float
    beta: float
    verdict: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def fishtest_pentanomial_gsprt(
    pentanomial: Sequence[int],
    elo0: float = 0.0,
    elo1: float = 2.0,
    alpha: float = 0.05,
    beta: float = 0.05,
) -> FishtestGSPRTResult:
    """Compute Stockfish Fishtest paired pentanomial GSPRT LLR & Van den Bergh nElo.

    Args:
        pentanomial: 5-tuple of pair counts (LL, LD, DD_or_WL, WD, WW),
            corresponding to pair scores (0.0, 0.25, 0.5, 0.75, 1.0).
        elo0: Null hypothesis Elo bound (e.g. 0.0 for gain, -1.75 for simplification).
        elo1: Alternative hypothesis Elo bound (e.g. 2.0 for gain, +0.25 for simplification).
        alpha: Type-I error probability.
        beta: Type-II error probability.
    """
    if len(pentanomial) != 5:
        raise ValueError(f"pentanomial must have 5 counts (LL, LD, DD/WL, WD, WW), got {len(pentanomial)}")
    counts = tuple(int(c) for c in pentanomial)
    if any(c < 0 for c in counts):
        raise ValueError(f"pentanomial counts must be non-negative, got {counts}")
    if not (0.0 < alpha < 1.0 and 0.0 < beta < 1.0):
        raise ValueError("alpha and beta must be in (0, 1)")
    if elo1 <= elo0:
        raise ValueError(f"elo1 ({elo1}) must be strictly greater than elo0 ({elo0})")

    n_pairs = sum(counts)
    lower_bound = math.log(beta / (1.0 - alpha))
    upper_bound = math.log((1.0 - beta) / alpha)

    if n_pairs == 0:
        return FishtestGSPRTResult(
            pairs=0,
            pentanomial=counts,
            mean_score=0.5,
            variance=0.0,
            logistic_elo=0.0,
            normalized_elo=0.0,
            llr=0.0,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            elo0=elo0,
            elo1=elo1,
            alpha=alpha,
            beta=beta,
            verdict="CONTINUE",
        )

    scores = (0.0, 0.25, 0.5, 0.75, 1.0)
    probs = [c / float(n_pairs) for c in counts]
    mu = sum(p * s for p, s in zip(probs, scores))
    var = sum(p * ((s - mu) ** 2) for p, s in zip(probs, scores))

    # Logistic Elo & Van den Bergh normalized Elo (nElo)
    l_elo = score_to_elo(mu)
    if var > 1e-15:
        n_elo = (800.0 / math.log(10.0)) * (mu - 0.5) / math.sqrt(2.0 * var)
    else:
        n_elo = 0.0 if abs(mu - 0.5) < 1e-12 else (math.copysign(1000.0, mu - 0.5))

    # Regularized pentanomial GSPRT LLR (Fishtest / Van den Bergh exact form)
    m0 = elo_to_score(elo0)
    m1 = elo_to_score(elo1)
    reg_var = max(var, 1e-12)
    num = reg_var + (mu - m0) ** 2
    den = reg_var + (mu - m1) ** 2
    llr = 0.5 * float(n_pairs) * math.log(num / den)

    if llr >= upper_bound:
        verdict = "H1_ACCEPT"
    elif llr <= lower_bound:
        verdict = "H0_REJECT"
    else:
        verdict = "CONTINUE"

    return FishtestGSPRTResult(
        pairs=n_pairs,
        pentanomial=counts,
        mean_score=mu,
        variance=var,
        logistic_elo=l_elo,
        normalized_elo=n_elo,
        llr=llr,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        elo0=elo0,
        elo1=elo1,
        alpha=alpha,
        beta=beta,
        verdict=verdict,
    )


# ---------------------------------------------------------------------------
# Asymmetric Simplification Gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AsymmetricGateResult:
    mode: str
    verdict: str
    admitted: bool
    loc_delta: int
    complexity_delta: int
    delta_min: float
    delta_tol: float
    e_process: EProcessResult

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["e_process"] = self.e_process.to_dict()
        return d


def evaluate_asymmetric_gate(
    observations: Sequence[float],
    loc_delta: int = 0,
    complexity_delta: int = 0,
    alpha: float = 0.01,
    delta_min: float = 0.02,
    delta_tol: float = 0.015,
    null_mean: float = 0.5,
) -> AsymmetricGateResult:
    """Evaluate a candidate patch under the Fishtest-inspired asymmetric gate.

    - Standard Gain Patch (loc_delta >= 0 and complexity_delta >= 0):
      Admits iff time-uniform lower CS bound inf(C_t) > null_mean + delta_min.
      Rejects if sup(C_t) < null_mean.
    - Simplification / Refactoring Patch (loc_delta < 0 or complexity_delta < 0):
      Admits iff inf(C_t) > null_mean - delta_tol (bounded non-regression).
      Rejects if sup(C_t) < null_mean - delta_tol.
    """
    ep = HedgedCapitalEProcess(alpha=alpha, null_mean=null_mean)
    ep_res = ep.update_batch(observations)
    is_simplification = (int(loc_delta) < 0) or (int(complexity_delta) < 0)

    has_valid_interval = (
        ep_res.interval_state == "interval"
        and ep_res.cs_lower is not None
        and ep_res.cs_upper is not None
    )

    if is_simplification:
        mode = "simplification"
        floor = null_mean - float(delta_tol)
        if has_valid_interval and ep_res.n > 0 and ep_res.cs_lower > floor:
            verdict = "ADMIT_SIMPLIFICATION"
            admitted = True
        elif has_valid_interval and ep_res.n > 0 and ep_res.cs_upper < floor:
            verdict = "REJECT_REGRESSION"
            admitted = False
        else:
            verdict = "CONTINUE"
            admitted = False
    else:
        mode = "gain"
        bar = null_mean + float(delta_min)
        if has_valid_interval and ep_res.n > 0 and ep_res.cs_lower > bar:
            verdict = "ADMIT_GAIN"
            admitted = True
        elif has_valid_interval and ep_res.n > 0 and ep_res.cs_upper < null_mean:
            verdict = "REJECT_NO_GAIN"
            admitted = False
        else:
            verdict = "CONTINUE"
            admitted = False

    return AsymmetricGateResult(
        mode=mode,
        verdict=verdict,
        admitted=admitted,
        loc_delta=int(loc_delta),
        complexity_delta=int(complexity_delta),
        delta_min=float(delta_min),
        delta_tol=float(delta_tol),
        e_process=ep_res,
    )


# ---------------------------------------------------------------------------
# e-BH FDR Control (Wang & Ramdas 2022)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EBHResult:
    alpha: float
    total_candidates: int
    admitted_count: int
    admitted_ids: List[str]
    rejected_ids: List[str]
    threshold_e_value: Optional[float]
    ranked: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def ebh_select(
    candidate_e_values: Union[Mapping[str, float], Sequence[Tuple[str, float]]],
    alpha: float = 0.05,
) -> EBHResult:
    """Wang & Ramdas (2022) e-BH procedure for FDR <= alpha under arbitrary dependence.

    Given M parallel candidate patches with e-values e_1, ..., e_M >= 0:
      Sort descending e_(1) >= ... >= e_(M).
      Let k* = max {k in 1..M : e_(k) >= M / (alpha * k)} (or 0 if none).
      Admit the top k* candidates.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    if isinstance(candidate_e_values, Mapping):
        items = [(str(k), float(v)) for k, v in candidate_e_values.items()]
    else:
        items = [(str(k), float(v)) for k, v in candidate_e_values]

    for cid, ev in items:
        if not math.isfinite(ev) or ev < 0.0:
            raise ValueError(f"e-value for '{cid}' must be finite and >= 0, got {ev}")

    m = len(items)
    if m == 0:
        return EBHResult(
            alpha=alpha,
            total_candidates=0,
            admitted_count=0,
            admitted_ids=[],
            rejected_ids=[],
            threshold_e_value=None,
            ranked=[],
        )

    sorted_items = sorted(items, key=lambda kv: (-kv[1], kv[0]))
    k_star = 0
    for rank_idx, (_cid, ev) in enumerate(sorted_items, start=1):
        req = float(m) / (alpha * float(rank_idx))
        if ev >= req:
            k_star = rank_idx

    admitted_ids = [cid for cid, _ in sorted_items[:k_star]]
    rejected_ids = [cid for cid, _ in sorted_items[k_star:]]
    thresh = (float(m) / (alpha * float(k_star))) if k_star > 0 else None

    ranked: List[Dict[str, Any]] = []
    for rank_idx, (cid, ev) in enumerate(sorted_items, start=1):
        ranked.append(
            {
                "rank": rank_idx,
                "candidate_id": cid,
                "e_value": ev,
                "required_threshold": float(m) / (alpha * float(rank_idx)),
                "admitted": rank_idx <= k_star,
            }
        )

    return EBHResult(
        alpha=alpha,
        total_candidates=m,
        admitted_count=k_star,
        admitted_ids=admitted_ids,
        rejected_ids=rejected_ids,
        threshold_e_value=thresh,
        ranked=ranked,
    )
