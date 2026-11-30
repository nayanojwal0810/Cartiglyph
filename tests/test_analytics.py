from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

from analytics.decomposition import (
    RECONCILIATION_TOLERANCE_PP,
    decompose_all_eligible_dimensions,
    decompose_conversion_change,
)
from analytics.performance import (
    REQUIRED_SESSION_METRIC_COLUMNS,
    analyze_performance,
    compare_performance,
    filter_session_metrics,
    run_day_deletion_sensitivity,
)


def make_metrics_row(
    session_day: date,
    sessions: int,
    converted_sessions: int = 0,
    device: str = "desktop",
    country: str = "United States",
    medium: str = "Organic",
    customer_type: str = "New",
    ordered_purchase_sessions: int | None = None,
    boundary_sessions: int = 0,
) -> dict[str, object]:
    ordered = converted_sessions if ordered_purchase_sessions is None else ordered_purchase_sessions
    return {
        "session_day": session_day,
        "device": device,
        "country": country,
        "medium": medium,
        "customer_type": customer_type,
        "sessions": sessions,
        "converted_sessions": converted_sessions,
        "viewed_sessions": sessions,
        "cart_sessions": converted_sessions,
        "checkout_sessions": converted_sessions,
        "ordered_purchase_sessions": ordered,
        "event_count": sessions * 4,
        "purchase_event_count": converted_sessions,
        "boundary_sessions": boundary_sessions,
        "cross_day_sessions": 0,
        "missing_start_sessions": 0,
        "device_conflict_sessions": 0,
        "country_conflict_sessions": 0,
        "medium_conflict_sessions": 0,
        "session_number_conflict_sessions": 0,
        "invalid_session_number_sessions": 0,
        "invalid_timestamp_sessions": 0,
        "untimed_sessions": 0,
    }


def make_metrics_df(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=REQUIRED_SESSION_METRIC_COLUMNS)


def make_week_rows(
    start_day: date,
    daily_pairs: list[tuple[int, int]],
    **dims: object,
) -> list[dict[str, object]]:
    return [
        make_metrics_row(
            session_day=start_day + timedelta(days=offset),
            sessions=sess,
            converted_sessions=conv,
            **dims,
        )
        for offset, (sess, conv) in enumerate(daily_pairs)
        if sess > 0
    ]


def test_weighted_conversion_rates_relative_change_and_zero_baseline() -> None:
    # Day 1: 100/2 = 2%, Day 2: 900/18 = 2% -> unequal day sizes in baseline:
    # Day 1: 100/10 (10%), Day 2: 900/0 (0%) => true weighted = 10/1000 = 1%, NOT average (5%)
    rows = [
        make_metrics_row(date(2020, 11, 2), sessions=100, converted_sessions=10, ordered_purchase_sessions=6, boundary_sessions=2),
        make_metrics_row(date(2020, 11, 3), sessions=900, converted_sessions=0, ordered_purchase_sessions=0),
        make_metrics_row(date(2020, 11, 4), sessions=500, converted_sessions=15, ordered_purchase_sessions=15),
        make_metrics_row(date(2020, 11, 5), sessions=500, converted_sessions=5, ordered_purchase_sessions=5),
    ]
    df = make_metrics_df(rows)
    original_snapshot = df.copy(deep=True)

    res = analyze_performance(
        df,
        baseline_start=date(2020, 11, 2),
        baseline_end=date(2020, 11, 3),
        current_start=date(2020, 11, 4),
        current_end=date(2020, 11, 5),
    )

    # Input DataFrame must remain completely unchanged
    pd.testing.assert_frame_equal(df, original_snapshot)

    assert res["baseline"]["sessions"] == 1000
    assert res["baseline"]["converted_sessions"] == 10
    assert res["baseline"]["conversion_rate_pct"] == pytest.approx(1.0)
    assert res["baseline"]["converted_outside_ordered_path"] == 4
    assert res["baseline"]["session_quality"]["boundary_sessions"] == 2
    assert res["baseline"]["session_quality"]["boundary_session_pct"] == pytest.approx(0.2)

    assert res["current"]["sessions"] == 1000
    assert res["current"]["converted_sessions"] == 20
    assert res["current"]["conversion_rate_pct"] == pytest.approx(2.0)

    # Percentage-point change (+1.0 pp) vs relative change (+100.0%)
    assert res["comparison"]["conversion_movement_pp"] == pytest.approx(1.0)
    assert res["comparison"]["relative_rate_change_pct"] == pytest.approx(100.0)
    assert res["comparison"]["movement_direction"] == "increased"

    # Zero baseline rate -> relative rate change must be None (unavailable)
    zero_df = make_metrics_df(
        [
            make_metrics_row(date(2020, 11, 2), sessions=100, converted_sessions=0),
            make_metrics_row(date(2020, 11, 3), sessions=100, converted_sessions=0),
            make_metrics_row(date(2020, 11, 4), sessions=100, converted_sessions=5),
            make_metrics_row(date(2020, 11, 5), sessions=100, converted_sessions=5),
        ]
    )
    zero_res = analyze_performance(
        zero_df,
        date(2020, 11, 2),
        date(2020, 11, 3),
        date(2020, 11, 4),
        date(2020, 11, 5),
    )
    assert zero_res["baseline"]["conversion_rate_pct"] == 0.0
    assert zero_res["comparison"]["conversion_movement_pp"] == pytest.approx(5.0)
    assert zero_res["comparison"]["relative_rate_change_pct"] is None


def test_zero_session_days_filters_unknown_and_validation_errors() -> None:
    df = make_metrics_df(
        [
            make_metrics_row(date(2020, 11, 1), sessions=100, converted_sessions=5, device="mobile", country="Unknown", medium="Direct"),
            make_metrics_row(date(2020, 11, 3), sessions=100, converted_sessions=10, device="mobile", country="Unknown", medium="Direct"),
            make_metrics_row(date(2020, 11, 4), sessions=200, converted_sessions=10, device="desktop", country="Canada", medium="CPC"),
            make_metrics_row(date(2020, 11, 5), sessions=100, converted_sessions=4, device="mobile", country="Unknown", medium="Referral"),
        ]
    )

    res = analyze_performance(
        df,
        baseline_start=date(2020, 11, 1),
        baseline_end=date(2020, 11, 3),
        current_start=date(2020, 11, 4),
        current_end=date(2020, 11, 5),
        filters={"device": ["mobile"], "country": ["Unknown"], "medium": None},
    )
    # Day 2020-11-02 has 0 sessions and must be included with conversion_rate = None
    b_days = {row["session_day"]: row for row in res["daily"]["baseline"]}
    assert b_days[date(2020, 11, 2)]["sessions"] == 0
    assert b_days[date(2020, 11, 2)]["conversion_rate"] is None
    assert res["baseline"]["session_quality"]["unknown_country_sessions"] == 200
    assert res["baseline"]["session_quality"]["unknown_country_pct"] == pytest.approx(100.0)
    assert res["current"]["sessions"] == 100
    assert res["period_info"]["equal_length"] is False

    # Invalid dates: reversed, overlapping, out-of-coverage
    with pytest.raises(ValueError, match="exceed"):
        analyze_performance(df, date(2020, 11, 3), date(2020, 11, 1), date(2020, 11, 4), date(2020, 11, 5))
    with pytest.raises(ValueError, match="precede"):
        analyze_performance(df, date(2020, 11, 1), date(2020, 11, 4), date(2020, 11, 4), date(2020, 11, 5))
    with pytest.raises(ValueError, match="coverage"):
        analyze_performance(df, date(2020, 10, 31), date(2020, 11, 2), date(2020, 11, 4), date(2020, 11, 5))

    # Unsupported filter, explicitly empty filter, and zero-session filtered period
    with pytest.raises(ValueError, match="Unsupported"):
        filter_session_metrics(df, {"browser": ["chrome"]})
    with pytest.raises(ValueError, match="explicitly empty"):
        filter_session_metrics(df, {"device": []})
    with pytest.raises(ValueError, match="zero eligible sessions"):
        analyze_performance(
            df,
            date(2020, 11, 1),
            date(2020, 11, 3),
            date(2020, 11, 4),
            date(2020, 11, 5),
            filters={"device": ["desktop"]},
        )


def test_sensitivity_aligned_unaligned_reversal_zero_and_insufficient() -> None:
    # 1. Aligned 7-day stable positive movement
    b_start = date(2020, 11, 2)  # Monday
    c_start = date(2020, 11, 9)  # Monday
    df_pos = make_metrics_df(
        make_week_rows(b_start, [(100, 1)] * 7) + make_week_rows(c_start, [(100, 3)] * 7)
    )
    res_pos = analyze_performance(df_pos, b_start, b_start + timedelta(6), c_start, c_start + timedelta(6))
    s_pos = res_pos["sensitivity"]
    assert s_pos["method"] == "paired_weekday_deletion"
    assert s_pos["attempted_scenarios"] == 7
    assert s_pos["valid_scenarios"] == 7
    assert s_pos["unavailable_scenarios"] == 0
    assert s_pos["retained_direction_count"] == 7
    assert s_pos["reversed_direction_count"] == 0
    assert s_pos["direction_stability"] == "stable"
    assert s_pos["min_movement_pp"] == pytest.approx(2.0)
    assert s_pos["max_movement_pp"] == pytest.approx(2.0)

    # 2. Aligned 7-day stable negative movement
    df_neg = make_metrics_df(
        make_week_rows(b_start, [(100, 4)] * 7) + make_week_rows(c_start, [(100, 1)] * 7)
    )
    s_neg = analyze_performance(df_neg, b_start, b_start + timedelta(6), c_start, c_start + timedelta(6))["sensitivity"]
    assert s_neg["direction_stability"] == "stable"
    assert s_neg["original_direction"] == "decreased"
    assert s_neg["retained_direction_count"] == 7

    # 3. Direction reversal after deleting one outlier day
    df_rev = make_metrics_df(
        make_week_rows(b_start, [(100, 2)] * 7)
        + make_week_rows(c_start, [(100, 1)] * 6 + [(100, 15)])
    )
    # Full current: 21/700 = 3.0% vs 2.0% (+1.0 pp); removing last day leaves 6/600 = 1.0% vs 2.0% (-1.0 pp)
    s_rev = analyze_performance(df_rev, b_start, b_start + timedelta(6), c_start, c_start + timedelta(6))["sensitivity"]
    assert s_rev["direction_stability"] == "not_established"
    assert s_rev["reversed_direction_count"] == 1
    assert s_rev["retained_direction_count"] == 6
    assert s_rev["min_movement_pp"] == pytest.approx(-1.0)

    # 4. Zero original movement
    df_zero = make_metrics_df(
        make_week_rows(b_start, [(100, 2)] * 7) + make_week_rows(c_start, [(100, 2)] * 7)
    )
    s_zero = analyze_performance(df_zero, b_start, b_start + timedelta(6), c_start, c_start + timedelta(6))["sensitivity"]
    assert s_zero["original_direction"] == "unchanged"
    assert s_zero["direction_stability"] == "not_applicable"

    # 5. Unaligned unequal periods (5 days vs 7 days)
    res_unaligned = analyze_performance(df_pos, b_start, b_start + timedelta(4), c_start, c_start + timedelta(6))
    s_unaligned = res_unaligned["sensitivity"]
    assert s_unaligned["method"] == "unaligned_one_day_deletion"
    assert s_unaligned["attempted_scenarios"] == 12
    assert s_unaligned["valid_scenarios"] == 12
    assert s_unaligned["direction_stability"] == "not_applicable"

    # 6. Insufficient positive-traffic days (only 1 positive day in baseline)
    df_insuff = make_metrics_df(
        [make_metrics_row(b_start, 100, 2), make_metrics_row(b_start + timedelta(6), 0, 0)]
        + make_week_rows(c_start, [(100, 4)] * 7)
    )
    # Ensure coverage extends through b_start+6 using a dummy row on b_start+1 with another device filtered out
    df_insuff = pd.concat(
        [
            df_insuff,
            make_metrics_df([make_metrics_row(b_start + timedelta(6), 50, 1, device="mobile")]),
        ],
        ignore_index=True,
    )
    s_insuff = analyze_performance(
        df_insuff,
        b_start,
        b_start + timedelta(6),
        c_start,
        c_start + timedelta(6),
        filters={"device": ["desktop"]},
    )["sensitivity"]
    assert s_insuff["status"] == "insufficient_days"
    assert s_insuff["direction_stability"] == "not_applicable"

    # 7. Invalid scenario denominator guard when a remaining period hits zero sessions
    b_daily_zero = [
        {"session_day": date(2020, 11, 2), "sessions": 100, "converted_sessions": 2},
        {"session_day": date(2020, 11, 3), "sessions": 0, "converted_sessions": 0},
        {"session_day": date(2020, 11, 4), "sessions": 0, "converted_sessions": 0},
    ]
    c_daily_ok = [
        {"session_day": date(2020, 11, 5), "sessions": 100, "converted_sessions": 5},
        {"session_day": date(2020, 11, 6), "sessions": 100, "converted_sessions": 5},
    ]
    # Direct test with 2 positive days where one row had 100 and another had 100, vs unavailable scenario via misaligned guard
    assert run_day_deletion_sensitivity(b_daily_zero, c_daily_ok, {"is_weekday_aligned": False})["status"] == "insufficient_days"


def test_kitagawa_pure_mix_pure_rate_and_combined_worked_example() -> None:
    b_day = date(2020, 11, 1)
    c_day = date(2020, 11, 2)

    # 1. Pure mix change: mobile r=2%, desktop r=6% unchanged; mobile share 50% -> 80%
    df_mix = make_metrics_df(
        [
            make_metrics_row(b_day, 500, 10, device="mobile"),
            make_metrics_row(b_day, 500, 30, device="desktop"),
            make_metrics_row(c_day, 800, 16, device="mobile"),
            make_metrics_row(c_day, 200, 12, device="desktop"),
        ]
    )
    dec_mix = decompose_conversion_change(
        df_mix[df_mix["session_day"] == b_day],
        df_mix[df_mix["session_day"] == c_day],
        "device",
    )
    assert dec_mix["total_rate_effect_pp"] == pytest.approx(0.0, abs=1e-12)
    assert dec_mix["total_mix_effect_pp"] == pytest.approx(-1.2, abs=1e-9)
    assert abs(dec_mix["reconciliation_residual_pp"]) <= RECONCILIATION_TOLERANCE_PP

    # 2. Pure rate change: shares 50%/50% unchanged; mobile 2% -> 4%, desktop 6% -> 8% (+2.0 pp)
    df_rate = make_metrics_df(
        [
            make_metrics_row(b_day, 500, 10, device="mobile"),
            make_metrics_row(b_day, 500, 30, device="desktop"),
            make_metrics_row(c_day, 500, 20, device="mobile"),
            make_metrics_row(c_day, 500, 40, device="desktop"),
        ]
    )
    dec_rate = decompose_conversion_change(
        df_rate[df_rate["session_day"] == b_day],
        df_rate[df_rate["session_day"] == c_day],
        "device",
    )
    assert dec_rate["total_mix_effect_pp"] == pytest.approx(0.0, abs=1e-12)
    assert dec_rate["total_rate_effect_pp"] == pytest.approx(2.0, abs=1e-9)
    assert abs(dec_rate["reconciliation_residual_pp"]) <= RECONCILIATION_TOLERANCE_PP

    # 3. Combined mix + rate worked example from blueprint:
    # Mobile 4000/160 -> 6000/180 (mix +0.7 pp, rate -0.5 pp, net +0.2 pp)
    # Desktop 6000/360 -> 4000/240 (mix -1.2 pp, rate 0.0 pp, net -1.2 pp)
    df_worked = make_metrics_df(
        [
            make_metrics_row(b_day, 4000, 160, device="mobile"),
            make_metrics_row(b_day, 6000, 360, device="desktop"),
            make_metrics_row(c_day, 6000, 180, device="mobile"),
            make_metrics_row(c_day, 4000, 240, device="desktop"),
        ]
    )
    dec_worked = decompose_conversion_change(
        df_worked[df_worked["session_day"] == b_day],
        df_worked[df_worked["session_day"] == c_day],
        "device",
    )
    by_seg = {s["segment"]: s for s in dec_worked["segments"]}
    assert by_seg["mobile"]["mix_effect_pp"] == pytest.approx(0.7)
    assert by_seg["mobile"]["rate_effect_pp"] == pytest.approx(-0.5)
    assert by_seg["mobile"]["total_effect_pp"] == pytest.approx(0.2)
    assert by_seg["desktop"]["mix_effect_pp"] == pytest.approx(-1.2)
    assert by_seg["desktop"]["rate_effect_pp"] == pytest.approx(0.0)
    assert by_seg["desktop"]["total_effect_pp"] == pytest.approx(-1.2)
    assert dec_worked["overall_movement_pp"] == pytest.approx(-1.0)
    assert dec_worked["total_mix_effect_pp"] == pytest.approx(-0.5)
    assert dec_worked["total_rate_effect_pp"] == pytest.approx(-0.5)
    assert abs(dec_worked["reconciliation_residual_pp"]) <= RECONCILIATION_TOLERANCE_PP


def test_kitagawa_entry_exit_zero_unknown_and_restricted_dimension() -> None:
    b_day = date(2020, 11, 1)
    c_day = date(2020, 11, 2)
    df = make_metrics_df(
        [
            make_metrics_row(b_day, 500, 10, device="mobile", country="United States"),
            make_metrics_row(b_day, 300, 0, device="mobile", country="Unknown"),
            make_metrics_row(b_day, 200, 10, device="mobile", country="Canada"),  # exiting
            make_metrics_row(c_day, 600, 18, device="mobile", country="United States"),
            make_metrics_row(c_day, 200, 0, device="mobile", country="Unknown"),
            make_metrics_row(c_day, 200, 8, device="mobile", country="France"),  # entering
        ]
    )
    b_df = df[df["session_day"] == b_day]
    c_df = df[df["session_day"] == c_day]

    dec = decompose_conversion_change(b_df, c_df, "country", active_filters={"device": ("mobile",)})
    by_seg = {s["segment"]: s for s in dec["segments"]}

    assert by_seg["Unknown"]["presence_status"] == "both"
    assert by_seg["Unknown"]["baseline_rate_pct"] == 0.0
    assert by_seg["Unknown"]["current_rate_pct"] == 0.0
    assert by_seg["Unknown"]["total_effect_pp"] == 0.0

    # Exiting Canada: w0=0.2, r0=0.05 -> exit = -0.01 * 100 = -1.0 pp
    assert by_seg["Canada"]["presence_status"] == "exiting"
    assert by_seg["Canada"]["current_rate"] is None
    assert by_seg["Canada"]["mix_effect_pp"] is None
    assert by_seg["Canada"]["rate_effect_pp"] is None
    assert by_seg["Canada"]["exit_effect_pp"] == pytest.approx(-1.0)
    assert by_seg["Canada"]["total_effect_pp"] == pytest.approx(-1.0)

    # Entering France: w1=0.2, r1=0.04 -> entry = +0.008 * 100 = +0.8 pp
    assert by_seg["France"]["presence_status"] == "entering"
    assert by_seg["France"]["baseline_rate"] is None
    assert by_seg["France"]["mix_effect_pp"] is None
    assert by_seg["France"]["rate_effect_pp"] is None
    assert by_seg["France"]["entry_effect_pp"] == pytest.approx(0.8)
    assert by_seg["France"]["total_effect_pp"] == pytest.approx(0.8)

    assert abs(dec["reconciliation_residual_pp"]) <= RECONCILIATION_TOLERANCE_PP

    # Determinism across repeated runs
    dec_repeat = decompose_conversion_change(b_df, c_df, "country", active_filters={"device": ("mobile",)})
    assert dec_repeat == dec

    # Decomposition on active filter dimension must be rejected
    with pytest.raises(ValueError, match="already restricted"):
        decompose_conversion_change(b_df, c_df, "device", active_filters={"device": ("mobile",)})

    all_decomps = decompose_all_eligible_dimensions(b_df, c_df, active_filters={"device": ("mobile",)})
    assert set(all_decomps) == {"country", "medium", "customer_type"}
