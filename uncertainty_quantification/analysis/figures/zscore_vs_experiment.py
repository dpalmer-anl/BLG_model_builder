"""
Twist-angle model vs experiment scores.

At each experimental twist angle θᵢ inside the model's computed θ range,

    zᵢ = |μ_model(θᵢ) − μ_expt(θᵢ)| / √(σ_model(θᵢ)² + σ_expt(θᵢ)²)

where μ_model and σ_model are linearly interpolated from the model's discrete
(θ, μ, σ) curves.  Experimental points outside [θ_model_min, θ_model_max] are
excluded.  The overall score is ⟨z⟩ = mean of the included zᵢ.

Average difference (sampling)
-----------------------------
Additionally, for each in-range θᵢ we draw paired samples

    X_model ~ 𝒩(μ_model, σ_model²),   X_expt ~ 𝒩(μ_expt, σ_expt²)

and form Δ = X_model − X_expt.  Report the sample mean and sample std of Δ at
each θ, then the averages over twist angles ⟨Δ⟩ and ⟨σ_Δ⟩.

For asymmetric experimental error bars, σ_expt = ½ (δ_lo + δ_hi).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

DEFAULT_DIFF_N_SAMPLES = 100_000
DEFAULT_DIFF_SEED = 0


@dataclass(frozen=True)
class ZScorePoint:
    """Per-experimental-angle z-score and sampled model−expt difference."""

    theta_deg: float
    z: float
    mu_model: float
    sigma_model: float
    mu_expt: float
    sigma_expt: float
    diff_mean: float = float("nan")
    diff_std: float = float("nan")


@dataclass
class ZScoreResult:
    """zᵢ / Δᵢ at each in-range experimental θ, plus twist averages."""

    metric: str
    points: list[ZScorePoint] = field(default_factory=list)
    n_excluded_oor: int = 0
    n_exp_total: int = 0

    @property
    def z_mean(self) -> float:
        if not self.points:
            return float("nan")
        vals = np.asarray([p.z for p in self.points], dtype=float)
        finite = vals[np.isfinite(vals)]
        if finite.size == 0:
            return float("nan")
        return float(np.mean(finite))

    @property
    def diff_mean_over_theta(self) -> float:
        """⟨Δ⟩ = mean over θ of the per-θ sample-mean difference."""
        if not self.points:
            return float("nan")
        vals = np.asarray([p.diff_mean for p in self.points], dtype=float)
        finite = vals[np.isfinite(vals)]
        if finite.size == 0:
            return float("nan")
        return float(np.mean(finite))

    @property
    def diff_std_over_theta(self) -> float:
        """⟨σ_Δ⟩ = mean over θ of the per-θ sample-std of the difference."""
        if not self.points:
            return float("nan")
        vals = np.asarray([p.diff_std for p in self.points], dtype=float)
        finite = vals[np.isfinite(vals)]
        if finite.size == 0:
            return float("nan")
        return float(np.mean(finite))


def asymmetric_sigma(err_lo: float, err_hi: float) -> float:
    """Symmetric σ from asymmetric half-widths: ½(δ_lo + δ_hi)."""
    lo = float(err_lo)
    hi = float(err_hi)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return float("nan")
    return 0.5 * (max(0.0, lo) + max(0.0, hi))


def _z_one(mu_m: float, sig_m: float, mu_e: float, sig_e: float) -> float:
    denom = float(np.sqrt(sig_m * sig_m + sig_e * sig_e))
    num = abs(float(mu_m) - float(mu_e))
    if denom <= 0.0:
        return 0.0 if num <= 0.0 else float("inf")
    return num / denom


def sample_model_expt_difference(
    mu_model: float,
    sigma_model: float,
    mu_expt: float,
    sigma_expt: float,
    *,
    n_samples: int = DEFAULT_DIFF_N_SAMPLES,
    rng: Optional[np.random.Generator] = None,
    seed: int = DEFAULT_DIFF_SEED,
) -> tuple[float, float]:
    """
    Sample Δ = X_model − X_expt from independent Gaussians.

    Returns
    -------
    (diff_mean, diff_std)
        Sample mean and sample standard deviation (ddof=1) of Δ.
    """
    mu_m = float(mu_model)
    sig_m = max(0.0, float(sigma_model))
    mu_e = float(mu_expt)
    sig_e = max(0.0, float(sigma_expt))
    n = int(n_samples)
    if n < 2 or not all(np.isfinite(v) for v in (mu_m, sig_m, mu_e, sig_e)):
        return float("nan"), float("nan")

    if rng is None:
        rng = np.random.default_rng(int(seed))
    x_m = rng.normal(loc=mu_m, scale=sig_m, size=n)
    x_e = rng.normal(loc=mu_e, scale=sig_e, size=n)
    d = x_m - x_e
    return float(np.mean(d)), float(np.std(d, ddof=1))


def compute_zscores(
    theta_model: Sequence[float],
    mu_model: Sequence[float],
    sigma_model: Sequence[float],
    theta_exp: Sequence[float],
    mu_exp: Sequence[float],
    sigma_exp: Sequence[float],
    *,
    metric: str = "quantity",
    scale: float = 1.0,
    n_diff_samples: int = DEFAULT_DIFF_N_SAMPLES,
    diff_seed: int = DEFAULT_DIFF_SEED,
) -> ZScoreResult:
    """
    Interpolate model μ, σ onto experimental twist angles; compute zᵢ and Δᵢ.

    Parameters
    ----------
    theta_model, mu_model, sigma_model
        Model ensemble mean ± std vs twist (same length).  ``scale`` multiplies
        μ and σ (e.g. 100 to convert fractional γ_max to %).
    theta_exp, mu_exp, sigma_exp
        Experimental points (already in the same units as scaled model).
    n_diff_samples, diff_seed
        Monte Carlo samples / seed for the model−experiment difference.
    """
    t_m = np.asarray(theta_model, dtype=float).ravel()
    mu_m = float(scale) * np.asarray(mu_model, dtype=float).ravel()
    sig_m = float(scale) * np.asarray(sigma_model, dtype=float).ravel()
    t_e = np.asarray(theta_exp, dtype=float).ravel()
    mu_e = np.asarray(mu_exp, dtype=float).ravel()
    sig_e = np.asarray(sigma_exp, dtype=float).ravel()

    n_exp = int(t_e.size)
    if not (mu_e.size == n_exp and sig_e.size == n_exp):
        raise ValueError("theta_exp, mu_exp, sigma_exp must have equal length")
    if not (t_m.size == mu_m.size == sig_m.size):
        raise ValueError("theta_model, mu_model, sigma_model must have equal length")

    result = ZScoreResult(metric=metric, n_exp_total=n_exp)
    ok_m = np.isfinite(t_m) & np.isfinite(mu_m) & np.isfinite(sig_m)
    t_m, mu_m, sig_m = t_m[ok_m], mu_m[ok_m], np.maximum(sig_m[ok_m], 0.0)
    if t_m.size == 0 or n_exp == 0:
        result.n_excluded_oor = n_exp
        return result

    order = np.argsort(t_m)
    t_m, mu_m, sig_m = t_m[order], mu_m[order], sig_m[order]
    # Drop duplicate twist knots (keep first) so np.interp is well-defined.
    _, uniq = np.unique(t_m, return_index=True)
    t_m, mu_m, sig_m = t_m[uniq], mu_m[uniq], sig_m[uniq]
    t_lo = float(t_m[0])
    t_hi = float(t_m[-1])

    # One RNG stream; per-θ draws are sequential for reproducibility.
    rng = np.random.default_rng(int(diff_seed))

    for te, me, se in zip(t_e, mu_e, sig_e):
        if not (np.isfinite(te) and np.isfinite(me) and np.isfinite(se)):
            result.n_excluded_oor += 1
            continue
        if te < t_lo or te > t_hi:
            result.n_excluded_oor += 1
            continue
        if t_m.size == 1:
            mu_i = float(mu_m[0])
            sig_i = float(sig_m[0])
        else:
            mu_i = float(np.interp(te, t_m, mu_m))
            sig_i = float(np.interp(te, t_m, sig_m))
        sig_i = max(0.0, sig_i)
        se_c = max(0.0, float(se))
        d_mean, d_std = sample_model_expt_difference(
            mu_i, sig_i, float(me), se_c,
            n_samples=n_diff_samples,
            rng=rng,
        )
        result.points.append(
            ZScorePoint(
                theta_deg=float(te),
                z=_z_one(mu_i, sig_i, float(me), se_c),
                mu_model=mu_i,
                sigma_model=sig_i,
                mu_expt=float(me),
                sigma_expt=se_c,
                diff_mean=d_mean,
                diff_std=d_std,
            )
        )
    return result


def print_zscore_report(result: ZScoreResult, *, indent: str = "  ") -> None:
    """Print per-θ zᵢ / Δᵢ and twist averages ⟨z⟩, ⟨Δ⟩, ⟨σ_Δ⟩."""
    n_used = len(result.points)
    print(
        f"{indent}Z-score / Δ [{result.metric}]: "
        f"{n_used}/{result.n_exp_total} exp θ in model range"
        + (
            f" ({result.n_excluded_oor} excluded OOR/invalid)"
            if result.n_excluded_oor
            else ""
        ),
        flush=True,
    )
    if n_used == 0:
        print(
            f"{indent}  ⟨z⟩ = nan,  ⟨Δ⟩ = nan ± nan  "
            f"(no in-range experimental points)",
            flush=True,
        )
        return
    for p in result.points:
        z_str = f"{p.z:.4g}" if np.isfinite(p.z) else "inf"
        d_m = f"{p.diff_mean:.6g}" if np.isfinite(p.diff_mean) else "nan"
        d_s = f"{p.diff_std:.6g}" if np.isfinite(p.diff_std) else "nan"
        print(
            f"{indent}  θ={p.theta_deg:g}°  z={z_str}  "
            f"Δ={d_m}±{d_s}  "
            f"μ_model={p.mu_model:.6g}±{p.sigma_model:.6g}  "
            f"μ_expt={p.mu_expt:.6g}±{p.sigma_expt:.6g}",
            flush=True,
        )
    z_avg = result.z_mean
    d_avg = result.diff_mean_over_theta
    d_sig = result.diff_std_over_theta
    z_avg_str = f"{z_avg:.4g}" if np.isfinite(z_avg) else "nan"
    d_avg_str = f"{d_avg:.6g}" if np.isfinite(d_avg) else "nan"
    d_sig_str = f"{d_sig:.6g}" if np.isfinite(d_sig) else "nan"
    print(
        f"{indent}  ⟨z⟩ = {z_avg_str}  (mean over {n_used} θ)",
        flush=True,
    )
    print(
        f"{indent}  ⟨Δ⟩ = {d_avg_str} ± {d_sig_str}  "
        f"(mean over {n_used} θ of sample mean / sample std of "
        f"X_model−X_expt)",
        flush=True,
    )


def zscore_arrays(result: ZScoreResult) -> dict[str, np.ndarray]:
    """Pack a :class:`ZScoreResult` into arrays suitable for ``np.savez``."""
    n = len(result.points)
    theta = np.empty(n, dtype=float)
    z = np.empty(n, dtype=float)
    mu_m = np.empty(n, dtype=float)
    sig_m = np.empty(n, dtype=float)
    mu_e = np.empty(n, dtype=float)
    sig_e = np.empty(n, dtype=float)
    d_mean = np.empty(n, dtype=float)
    d_std = np.empty(n, dtype=float)
    for i, p in enumerate(result.points):
        theta[i] = p.theta_deg
        z[i] = p.z
        mu_m[i] = p.mu_model
        sig_m[i] = p.sigma_model
        mu_e[i] = p.mu_expt
        sig_e[i] = p.sigma_expt
        d_mean[i] = p.diff_mean
        d_std[i] = p.diff_std
    return {
        "zscore_theta_deg": theta,
        "zscore_z": z,
        "zscore_mu_model": mu_m,
        "zscore_sigma_model": sig_m,
        "zscore_mu_expt": mu_e,
        "zscore_sigma_expt": sig_e,
        "zscore_diff_mean": d_mean,
        "zscore_diff_std": d_std,
        "zscore_mean": np.asarray([result.z_mean], dtype=float),
        "zscore_diff_mean_over_theta": np.asarray(
            [result.diff_mean_over_theta], dtype=float
        ),
        "zscore_diff_std_over_theta": np.asarray(
            [result.diff_std_over_theta], dtype=float
        ),
        "zscore_n_excluded_oor": np.asarray([result.n_excluded_oor], dtype=np.int64),
        "zscore_n_exp_total": np.asarray([result.n_exp_total], dtype=np.int64),
    }
