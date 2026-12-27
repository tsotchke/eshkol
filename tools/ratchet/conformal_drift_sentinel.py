"""Layer 5: Conformal Risk-Drift Sentinel (Podkopaev-Ramdas, CRC, Conformal PID).

Implements ADR-0071 Layer 5:
  - Podkopaev & Ramdas (ICLR 2022) sequential excess-risk confidence sequence
    comparing in-distribution benchmark residuals against held-out / EMI
    residuals. Emits HALT_DRIFT whenever the time-uniform lower confidence
    bound on excess risk exceeds eps_tol.
  - Conformal Risk Control (Angelopoulos et al., ICLR 2024) monotone loss
    threshold calibration guaranteeing E[loss(lambda_hat)] <= alpha.
  - Conformal PID Controller (Angelopoulos et al., NeurIPS 2023) online
    error-rate tracker for adaptive quantile calibration under distribution shift.

Copyright (C) tsotchke
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .e_process_gate import HedgedCapitalEProcess


@dataclass(frozen=True)
class DriftVerdict:
    n: int
    mean_in_dist: float
    mean_held_out: float
    mean_excess_risk: float
    excess_risk_lcb: float
    excess_risk_ucb: float
    eps_tol: float
    alpha: float
    verdict: str
    halt: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SequentialDriftSentinel:
    """Podkopaev & Ramdas (ICLR 2022) sequential excess-risk drift sentinel.

    Monitors paired bounded losses (l_in, l_ood) in [0, 1]^2 where:
      D_t = l_ood,t - l_in,t in [-1, 1]
      Y_t = (D_t + 1) / 2 in [0, 1]
    Uses a time-uniform hedged capital confidence sequence on Y_t to obtain
    [LCB_t, UCB_t] = [2 * L_{Y,t} - 1, 2 * U_{Y,t} - 1] for E[R_ood - R_in].

    Emits verdict='HALT_DRIFT' (halt=True) whenever LCB_t > eps_tol.
    """

    def __init__(
        self,
        eps_tol: float = 0.05,
        alpha: float = 0.01,
    ) -> None:
        eps_val = float(eps_tol)
        alpha_val = float(alpha)
        if not (math.isfinite(eps_val) and -1.0 < eps_val < 1.0):
            raise ValueError(f"eps_tol must be finite and in (-1, 1), got {eps_tol}")
        if not (math.isfinite(alpha_val) and 0.0 < alpha_val < 1.0):
            raise ValueError(f"alpha must be finite and in (0, 1), got {alpha}")

        self.eps_tol = eps_val
        self.alpha = alpha_val
        self._eproc = HedgedCapitalEProcess(alpha=alpha, null_mean=0.5)
        self._sum_in: float = 0.0
        self._sum_ood: float = 0.0
        self._n: int = 0

    def update(self, in_dist_loss: float, held_out_loss: float) -> DriftVerdict:
        """Observe one pair of bounded residuals (in_dist_loss, held_out_loss) in [0, 1]."""
        lin = float(in_dist_loss)
        lood = float(held_out_loss)
        if not (math.isfinite(lin) and 0.0 <= lin <= 1.0):
            raise ValueError(f"in_dist_loss must be in [0, 1], got {in_dist_loss}")
        if not (math.isfinite(lood) and 0.0 <= lood <= 1.0):
            raise ValueError(f"held_out_loss must be in [0, 1], got {held_out_loss}")

        diff = lood - lin  # in [-1, 1]
        y = 0.5 * (diff + 1.0)  # in [0, 1]
        self._eproc.update(y)
        self._sum_in += lin
        self._sum_ood += lood
        self._n += 1
        return self.verdict()

    def update_batch(
        self,
        in_dist_losses: Sequence[float],
        held_out_losses: Sequence[float],
    ) -> DriftVerdict:
        """Observe paired sequences of in-distribution and held-out losses."""
        if len(in_dist_losses) != len(held_out_losses):
            raise ValueError(
                f"Length mismatch: in_dist_losses ({len(in_dist_losses)}) != "
                f"held_out_losses ({len(held_out_losses)})"
            )
        for lin, lood in zip(in_dist_losses, held_out_losses):
            self.update(lin, lood)
        return self.verdict()

    def verdict(self) -> DriftVerdict:
        if self._n == 0:
            return DriftVerdict(
                n=0,
                mean_in_dist=0.0,
                mean_held_out=0.0,
                mean_excess_risk=0.0,
                excess_risk_lcb=-1.0,
                excess_risk_ucb=1.0,
                eps_tol=self.eps_tol,
                alpha=self.alpha,
                verdict="OK",
                halt=False,
            )

        ep_res = self._eproc.result()
        mean_in = self._sum_in / float(self._n)
        mean_ood = self._sum_ood / float(self._n)
        mean_excess = mean_ood - mean_in
        if (
            ep_res.interval_state == "interval"
            and ep_res.cs_lower is not None
            and ep_res.cs_upper is not None
        ):
            lcb = 2.0 * ep_res.cs_lower - 1.0
            ucb = 2.0 * ep_res.cs_upper - 1.0
        else:
            lcb = -1.0
            ucb = 1.0

        if (
            ep_res.interval_state == "interval"
            and lcb > self.eps_tol
        ):
            verdict = "HALT_DRIFT"
            halt = True
        elif mean_excess > self.eps_tol:
            verdict = "WARN_DRIFT"
            halt = False
        else:
            verdict = "OK"
            halt = False

        return DriftVerdict(
            n=self._n,
            mean_in_dist=mean_in,
            mean_held_out=mean_ood,
            mean_excess_risk=mean_excess,
            excess_risk_lcb=lcb,
            excess_risk_ucb=ucb,
            eps_tol=self.eps_tol,
            alpha=self.alpha,
            verdict=verdict,
            halt=halt,
        )


# ---------------------------------------------------------------------------
# Conformal Risk Control (Angelopoulos et al., ICLR 2024)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConformalRiskCalibration:
    selected_lambda: float
    empirical_risk: float
    finite_sample_bound: float
    alpha: float
    loss_upper_bound: float
    n_calibration: int
    feasible: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def conformal_risk_control_calibrate(
    lambdas: Sequence[float],
    calibration_loss_matrix: Sequence[Sequence[float]],
    alpha: float = 0.05,
    loss_upper_bound: float = 1.0,
) -> ConformalRiskCalibration:
    """Conformal Risk Control (ICLR 2024) monotone threshold calibration.

    Args:
        lambdas: Ascending sequence of candidate thresholds [lam_0, ..., lam_{K-1}].
        calibration_loss_matrix: N x K matrix where row i contains non-increasing
            bounded losses l_i(lam_j) in [0, B] for calibration point i.
        alpha: Target risk level in (0, B).
        loss_upper_bound: Known upper bound B on loss values (default 1.0).

    Selects the smallest lambda_hat such that:
        (n / (n + 1)) * R_hat_n(lambda_hat) + B / (n + 1) <= alpha.
    """
    if not lambdas:
        raise ValueError("lambdas must be non-empty")
    if not calibration_loss_matrix:
        raise ValueError("calibration_loss_matrix must be non-empty")
    b_val = float(loss_upper_bound)
    a_val = float(alpha)
    if not math.isfinite(b_val) or b_val <= 0.0:
        raise ValueError(f"loss_upper_bound must be finite and > 0, got {loss_upper_bound}")
    if not math.isfinite(a_val) or not (0.0 < a_val < b_val):
        raise ValueError(f"alpha ({alpha}) must be finite and in (0, {b_val})")

    lam_vals: List[float] = []
    for idx, raw_lam in enumerate(lambdas):
        lv = float(raw_lam)
        if not math.isfinite(lv):
            raise ValueError(f"lambdas[{idx}] must be finite, got {raw_lam}")
        if idx > 0 and lv < lam_vals[-1]:
            raise ValueError(
                f"lambdas must be sorted in ascending order: lambdas[{idx - 1}]={lam_vals[-1]} > lambdas[{idx}]={lv}"
            )
        lam_vals.append(lv)

    k = len(lam_vals)
    n = len(calibration_loss_matrix)
    validated_rows: List[List[float]] = []
    for idx, row in enumerate(calibration_loss_matrix):
        if len(row) != k:
            raise ValueError(f"Row {idx} length {len(row)} != len(lambdas) {k}")
        vals: List[float] = []
        for j, raw_loss in enumerate(row):
            lv = float(raw_loss)
            if not math.isfinite(lv) or lv < 0.0 or lv > b_val:
                raise ValueError(
                    f"calibration_loss_matrix[{idx}][{j}] must be finite and in [0, {b_val}], got {raw_loss}"
                )
            if j > 0 and lv > vals[-1] + 1e-12:
                raise ValueError(
                    f"calibration_loss_matrix[{idx}] violates non-increasing monotonicity at col {j}: "
                    f"{vals[-1]} -> {lv}"
                )
            vals.append(lv)
        validated_rows.append(vals)

    # Evaluate CRC upper bound for each lambda in ascending order
    last_emp = 0.0
    last_bound = b_val
    for j, lam in enumerate(lam_vals):
        emp_risk = sum(row[j] for row in validated_rows) / float(n)
        fs_bound = (float(n) / float(n + 1)) * emp_risk + b_val / float(n + 1)
        last_emp = emp_risk
        last_bound = fs_bound
        if fs_bound <= a_val:
            return ConformalRiskCalibration(
                selected_lambda=lam,
                empirical_risk=emp_risk,
                finite_sample_bound=fs_bound,
                alpha=a_val,
                loss_upper_bound=b_val,
                n_calibration=n,
                feasible=True,
            )

    # Fallback: largest lambda if no threshold achieved <= alpha
    return ConformalRiskCalibration(
        selected_lambda=lam_vals[-1],
        empirical_risk=last_emp,
        finite_sample_bound=last_bound,
        alpha=a_val,
        loss_upper_bound=b_val,
        n_calibration=n,
        feasible=False,
    )


# ---------------------------------------------------------------------------
# Conformal PID Controller (Angelopoulos et al., NeurIPS 2023)
# ---------------------------------------------------------------------------


class ConformalPIDTracker:
    """Conformal PID (NeurIPS 2023) online error-rate & quantile tracker.

    Adapts threshold q_t online under distribution shift:
      err_t = 1 if score_t > q_t else 0
      e_t = err_t - alpha
      q_{t+1} = q_t + kp * e_t + ki * tanh(integral_error) + kd * (e_t - e_{t-1})
    """

    def __init__(
        self,
        alpha: float = 0.1,
        kp: float = 0.1,
        ki: float = 0.02,
        kd: float = 0.05,
        q_init: float = 0.5,
        q_min: float = 0.0,
        q_max: float = 10.0,
        integral_drift_limit: float = 5.0,
    ) -> None:
        a_val = float(alpha)
        kp_val = float(kp)
        ki_val = float(ki)
        kd_val = float(kd)
        qi_val = float(q_init)
        qmin_val = float(q_min)
        qmax_val = float(q_max)
        idl_val = float(integral_drift_limit)

        for name, val in (
            ("alpha", a_val),
            ("kp", kp_val),
            ("ki", ki_val),
            ("kd", kd_val),
            ("q_init", qi_val),
            ("q_min", qmin_val),
            ("q_max", qmax_val),
            ("integral_drift_limit", idl_val),
        ):
            if not math.isfinite(val):
                raise ValueError(f"{name} must be finite, got {val}")
        if not (0.0 < a_val < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if qmin_val > qmax_val:
            raise ValueError(f"q_min ({qmin_val}) must be <= q_max ({qmax_val})")
        if not (qmin_val <= qi_val <= qmax_val):
            raise ValueError(f"q_init ({qi_val}) must be within [q_min, q_max] ([{qmin_val}, {qmax_val}])")
        if idl_val <= 0.0:
            raise ValueError(f"integral_drift_limit must be > 0, got {integral_drift_limit}")

        self.alpha = a_val
        self.kp = kp_val
        self.ki = ki_val
        self.kd = kd_val
        self.q = qi_val
        self.q_min = qmin_val
        self.q_max = qmax_val
        self.integral_drift_limit = idl_val

        self._steps: int = 0
        self._miscoverages: int = 0
        self._integral_err: float = 0.0
        self._prev_err: float = 0.0
        # Separate regime-local tracking from cumulative calibration stats.
        self._regime_id: int = 0
        self._regime_steps: int = 0
        self._regime_miscoverages: int = 0

    def reset_regime(self) -> None:
        """Start a new distribution regime without erasing cumulative calibration history."""
        self._regime_id += 1
        self._regime_steps = 0
        self._regime_miscoverages = 0
        self._integral_err = 0.0
        self._prev_err = 0.0

    def step(self, score: float) -> Dict[str, Any]:
        """Observe one finite nonconformity score and update threshold q_t."""
        s = float(score)
        if math.isnan(s) or not math.isfinite(s):
            raise ValueError(f"Nonconformity score must be finite (NaN/Inf cannot be covered), got {score}")
        q_used = self.q
        miscovered = 1.0 if s > q_used else 0.0
        err = miscovered - self.alpha

        self._steps += 1
        self._regime_steps += 1
        if miscovered > 0.5:
            self._miscoverages += 1
            self._regime_miscoverages += 1
        self._integral_err += err
        deriv = err - self._prev_err
        self._prev_err = err

        delta_q = (
            self.kp * err
            + self.ki * math.tanh(self._integral_err / max(self.integral_drift_limit, 1e-6))
            + self.kd * deriv
        )
        self.q = min(max(self.q + delta_q, self.q_min), self.q_max)

        emp_rate = self._miscoverages / float(self._steps)
        regime_rate = self._regime_miscoverages / float(self._regime_steps)
        drift_alert = abs(self._integral_err) >= self.integral_drift_limit
        return {
            "step": self._steps,
            "score": s,
            "q_used": q_used,
            "q_next": self.q,
            "miscovered": bool(miscovered > 0.5),
            "error": err,
            "integral_error": self._integral_err,
            "empirical_miscoverage_rate": emp_rate,
            "regime_id": self._regime_id,
            "regime_steps": self._regime_steps,
            "regime_miscoverage_rate": regime_rate,
            "target_alpha": self.alpha,
            "drift_alert": drift_alert,
        }

    def run(self, scores: Iterable[float]) -> Dict[str, Any]:
        """Process a stream of nonconformity scores and return summary."""
        last: Dict[str, Any] = {
            "step": self._steps,
            "q_next": self.q,
            "integral_error": self._integral_err,
            "empirical_miscoverage_rate": (
                self._miscoverages / float(self._steps) if self._steps else 0.0
            ),
            "regime_id": self._regime_id,
            "regime_steps": self._regime_steps,
            "regime_miscoverage_rate": (
                self._regime_miscoverages / float(self._regime_steps) if self._regime_steps else 0.0
            ),
            "target_alpha": self.alpha,
            "drift_alert": abs(self._integral_err) >= self.integral_drift_limit,
        }
        for sc in scores:
            last = self.step(sc)
        return last
