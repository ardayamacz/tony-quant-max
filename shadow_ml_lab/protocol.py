"""Fixed before running the paired comparisons. These are research definitions, not trading rules."""

from adaptive_ml.models import MIN_DAYS
from feedback_store import digest
from shadow_execution.capacity import BUDGETS
from weighted_sim import DOWN, POLICY

from . import VERSION

FEATURES = (
    "sector_relative",
    "extension_5",
    "mean_abs_gap_20",
    "dip_recovery_20",
    "volume_divergence",
    "breadth",
    "consecutive_picks",
    "peer_correlation",
)
REGISTRY = {
    "version": VERSION,
    "mode": "SHADOW",
    "live": False,
    "promotion": False,
    "nominal_per_price_label": 10_000,
    "size_by_rank": list(BUDGETS),
    "minimum_days": MIN_DAYS,
    "ridge": 20.0,
    "train": 60,
    "gap": 1,
    "validation": 20,
    "test": 20,
    "min_class": 10,
    "commission": 0,
    "slip_bp": [5, POLICY["slip_bps"], 15],
    "dip": DOWN[0] / 10000,
    "second_stop": DOWN[-1] / 10000,
    "severe": -0.03,
    "exits": ["fixed_thirds", "close"],
    "execution": "fully_liquidated_price_proxy",
    "history_required": [18, 20],
    "features": list(FEATURES),
    "comparisons": ["hit_only", "expected_net", "net_less_downside", "cash_if_nonpositive"],
    "tests": ["core", *FEATURES],
    "primary": "single_session_paired_after_cost",
    "missing": "preserve holes, no substitution",
    "inference": "diagnostic_only",
    "factor_test": "paired_date_absolute_error_weekly_sign_holm_8",
    "family_size": len(FEATURES),
    "response_columns": [
        "hit",
        "net",
        "downside",
        "severe",
        "adverse",
        "favorable",
        "gap",
        "dip_recovery",
        "stop_recovery",
        "hold_edge",
    ],
    "conditionals": "close_at_or_above_entry_after_daily_dip_or_verified_sell_stop",
    "utility": "expected_net_minus_expected_negative_part",
    "controls": {"3": "BASE-3", "5": "BIRLESIK-1"},
    "portfolio_comparison": "match_day_size_and_two_sided_10bp_no_replacement",
    "inputs": "core_only_plus_one_feature_per_experiment",
}
PROTOCOL = digest(REGISTRY)
