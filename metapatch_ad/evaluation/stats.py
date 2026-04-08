"""
__author__ = "Noel Jacob"
__copyright__ = "Copyright 2024, MetaPatch-AD"
__license__ = "MIT"
__version__ = "1.0.0"
__maintainer__ = "Noel Jacob"
__email__ = "noel.jacob@mautourco.com"
"""


import numpy as np
from scipy import stats as scipy_stats


def diebold_mariano_test(errors_1: np.ndarray, errors_2: np.ndarray,
                         h: int = 1, alternative: str = "two-sided") -> dict:
    """
    Diebold-Mariano test for comparing predictive accuracy of two forecasts.

    Tests the null hypothesis that two forecasts have equal predictive accuracy
    against the alternative that they differ (or one is better).

    Ref: Diebold & Mariano (1995), Research Proposal Section 6.4.

    Args:
        errors_1: Squared errors from model 1 (e.g., baseline).
        errors_2: Squared errors from model 2 (e.g., MetaPatch-AD).
        h: Forecast horizon (for Newey-West variance correction).
        alternative: "two-sided", "less" (model 2 better), or "greater".

    Returns:
        dict: DM statistic, p-value, and interpretation.
    """
    d = errors_1 - errors_2  # Loss differential
    n = len(d)

    if n == 0:
        return {"dm_stat": 0.0, "p_value": 1.0, "significant": False}

    d_mean = np.mean(d)

    # Newey-West variance estimator for autocorrelated loss differentials
    gamma_0 = np.var(d, ddof=1)
    gamma_sum = 0.0
    for k in range(1, h):
        gamma_k = np.cov(d[k:], d[:-k])[0, 1] if len(d[k:]) > 1 else 0.0
        gamma_sum += gamma_k

    variance = (gamma_0 + 2 * gamma_sum) / n

    if variance <= 0:
        return {"dm_stat": 0.0, "p_value": 1.0, "significant": False}

    dm_stat = d_mean / np.sqrt(variance)

    # p-value from standard normal
    if alternative == "two-sided":
        p_value = 2 * (1 - scipy_stats.norm.cdf(abs(dm_stat)))
    elif alternative == "less":
        p_value = scipy_stats.norm.cdf(dm_stat)
    elif alternative == "greater":
        p_value = 1 - scipy_stats.norm.cdf(dm_stat)
    else:
        raise ValueError(f"Unknown alternative: {alternative}")

    return {
        "dm_stat": dm_stat,
        "p_value": p_value,
        "significant": p_value < 0.05,
        "alternative": alternative,
    }


def paired_t_test(metric_1: np.ndarray, metric_2: np.ndarray) -> dict:
    """
    Paired t-test for comparing two sets of metric values.

    Useful for comparing performance across multiple drift events or
    multiple random seeds.

    Args:
        metric_1: Metric values from model 1 (e.g., recovery times).
        metric_2: Metric values from model 2.

    Returns:
        dict: t-statistic, p-value, and significance flag.
    """
    if len(metric_1) < 2 or len(metric_2) < 2:
        return {"t_stat": 0.0, "p_value": 1.0, "significant": False}

    t_stat, p_value = scipy_stats.ttest_rel(metric_1, metric_2)

    return {
        "t_stat": t_stat,
        "p_value": p_value,
        "significant": p_value < 0.05,
    }


def wilcoxon_test(metric_1: np.ndarray, metric_2: np.ndarray) -> dict:
    """
    Wilcoxon signed-rank test (non-parametric alternative to paired t-test).

    More robust when normality assumption doesn't hold.

    Args:
        metric_1: Metric values from model 1.
        metric_2: Metric values from model 2.

    Returns:
        dict: Test statistic, p-value, and significance flag.
    """
    diff = metric_1 - metric_2
    if np.all(diff == 0) or len(diff) < 2:
        return {"w_stat": 0.0, "p_value": 1.0, "significant": False}

    w_stat, p_value = scipy_stats.wilcoxon(diff)

    return {
        "w_stat": w_stat,
        "p_value": p_value,
        "significant": p_value < 0.05,
    }


def print_significance_report(name_1: str, name_2: str,
                              losses_1: np.ndarray, losses_2: np.ndarray,
                              forecast_horizon: int = 24):
    """
    Print a full statistical comparison report between two models.

    Args:
        name_1: Name of model 1 (e.g., "Baseline").
        name_2: Name of model 2 (e.g., "MetaPatch-AD").
        losses_1: Per-step losses from model 1.
        losses_2: Per-step losses from model 2.
        forecast_horizon: Prediction horizon for DM test correction.
    """
    print("\n" + "=" * 55)
    print(f"  Statistical Significance: {name_1} vs {name_2}")
    print("=" * 55)

    # Diebold-Mariano
    dm = diebold_mariano_test(losses_1, losses_2, h=forecast_horizon,
                              alternative="less")
    print(f"\nDiebold-Mariano Test (H1: {name_2} is better):")
    print(f"  DM Statistic: {dm['dm_stat']:.4f}")
    print(f"  p-value:      {dm['p_value']:.6f}")
    print(f"  Significant:  {'Yes' if dm['significant'] else 'No'} (alpha=0.05)")

    # Paired t-test
    pt = paired_t_test(losses_1, losses_2)
    print(f"\nPaired t-test:")
    print(f"  t-statistic:  {pt['t_stat']:.4f}")
    print(f"  p-value:      {pt['p_value']:.6f}")
    print(f"  Significant:  {'Yes' if pt['significant'] else 'No'} (alpha=0.05)")

    # Wilcoxon
    wt = wilcoxon_test(losses_1, losses_2)
    print(f"\nWilcoxon signed-rank test:")
    print(f"  W-statistic:  {wt['w_stat']:.4f}")
    print(f"  p-value:      {wt['p_value']:.6f}")
    print(f"  Significant:  {'Yes' if wt['significant'] else 'No'} (alpha=0.05)")

    print("=" * 55)
