from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd


SUPPORTED_DIMENSIONS = ("device", "country", "medium", "customer_type")
MOVEMENT_TOLERANCE_PP = 1e-9
DEFAULT_BASELINE_START = date(2020, 11, 9)
DEFAULT_BASELINE_END = date(2020, 11, 22)
DEFAULT_CURRENT_START = date(2020, 11, 23)
DEFAULT_CURRENT_END = date(2020, 12, 6)
BLACK_FRIDAY_DATE = date(2020, 11, 27)

REQUIRED_SESSION_METRIC_COLUMNS = (
    "session_day",
    "device",
    "country",
    "medium",
    "customer_type",
    "sessions",
    "converted_sessions",
    "viewed_sessions",
    "cart_sessions",
    "checkout_sessions",
    "ordered_purchase_sessions",
    "event_count",
    "purchase_event_count",
    "boundary_sessions",
    "cross_day_sessions",
    "missing_start_sessions",
    "device_conflict_sessions",
    "country_conflict_sessions",
    "medium_conflict_sessions",
    "session_number_conflict_sessions",
    "invalid_session_number_sessions",
    "invalid_timestamp_sessions",
    "untimed_sessions",
)

REQUIRED_DATA_QUALITY_COLUMNS = (
    "source_day",
    "source_events",
    "normalized_events",
    "eligible_events",
    "unassigned_events",
    "excluded_invalid_user_id",
    "excluded_conflicting_session_id",
    "excluded_invalid_session_id",
    "unknown_device_events",
    "unknown_country_events",
    "unknown_medium_events",
    "purchase_events",
    "eligible_purchase_events",
    "unassignable_purchase_events",
)

QUALITY_METRIC_COLUMNS = (
    "boundary_sessions",
    "cross_day_sessions",
    "missing_start_sessions",
    "device_conflict_sessions",
    "country_conflict_sessions",
    "medium_conflict_sessions",
    "session_number_conflict_sessions",
    "invalid_session_number_sessions",
    "invalid_timestamp_sessions",
    "untimed_sessions",
)


def _to_date(value: date | datetime | pd.Timestamp | str, field_name: str) -> date:
    if isinstance(value, pd.Timestamp):
        return value.date()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value.strip())
        except ValueError as error:
            raise ValueError(f"Invalid date for {field_name}: {value!r}") from error
    raise ValueError(f"Unsupported date value for {field_name}: {value!r}")


def _coerce_date_column(series: pd.Series, column_name: str) -> pd.Series:
    if series.empty:
        return series
    first = series.iloc[0]
    if type(first) is date and series.map(lambda v: type(v) is date).all():
        return series
    return pd.Series((_to_date(val, column_name) for val in series), index=series.index, dtype="object")


def _validate_columns(df: pd.DataFrame, required: Sequence[str], name: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def load_analytical_datasets(
    data_dir: Path | str = Path(__file__).resolve().parents[1] / "data",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    base_dir = Path(data_dir)
    metrics_path = base_dir / "session_metrics.parquet"
    quality_path = base_dir / "data_quality.parquet"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Session metrics Parquet not found: {metrics_path}")
    if not quality_path.is_file():
        raise FileNotFoundError(f"Data quality Parquet not found: {quality_path}")

    session_metrics = pd.read_parquet(metrics_path)
    data_quality = pd.read_parquet(quality_path)
    _validate_columns(session_metrics, REQUIRED_SESSION_METRIC_COLUMNS, "session_metrics")
    _validate_columns(data_quality, REQUIRED_DATA_QUALITY_COLUMNS, "data_quality")

    session_metrics = session_metrics.copy()
    data_quality = data_quality.copy()
    session_metrics["session_day"] = _coerce_date_column(session_metrics["session_day"], "session_day")
    data_quality["source_day"] = _coerce_date_column(data_quality["source_day"], "source_day")
    return session_metrics, data_quality


def get_coverage_bounds(session_metrics: pd.DataFrame) -> tuple[date, date]:
    _validate_columns(session_metrics, ("session_day",), "session_metrics")
    if session_metrics.empty:
        raise ValueError("session_metrics dataset is empty.")
    days = _coerce_date_column(session_metrics["session_day"], "session_day")
    return min(days), max(days)


def validate_periods(
    baseline_start: date | datetime | pd.Timestamp | str,
    baseline_end: date | datetime | pd.Timestamp | str,
    current_start: date | datetime | pd.Timestamp | str,
    current_end: date | datetime | pd.Timestamp | str,
    coverage_start: date,
    coverage_end: date,
) -> dict[str, Any]:
    b_start = _to_date(baseline_start, "baseline_start")
    b_end = _to_date(baseline_end, "baseline_end")
    c_start = _to_date(current_start, "current_start")
    c_end = _to_date(current_end, "current_end")

    if b_start > b_end:
        raise ValueError(f"Baseline start ({b_start}) cannot exceed baseline end ({b_end}).")
    if c_start > c_end:
        raise ValueError(f"Current start ({c_start}) cannot exceed current end ({c_end}).")
    if b_start < coverage_start or b_end > coverage_end:
        raise ValueError(
            f"Baseline period ({b_start} to {b_end}) is outside published coverage ({coverage_start} to {coverage_end})."
        )
    if c_start < coverage_start or c_end > coverage_end:
        raise ValueError(
            f"Current period ({c_start} to {c_end}) is outside published coverage ({coverage_start} to {coverage_end})."
        )
    if b_end >= c_start:
        raise ValueError(
            f"Baseline period ({b_start} to {b_end}) must precede and not overlap current period ({c_start} to {c_end})."
        )

    baseline_days = (b_end - b_start).days + 1
    current_days = (c_end - c_start).days + 1
    equal_length = baseline_days == current_days
    same_start_weekday = b_start.weekday() == c_start.weekday()
    whole_weeks = baseline_days % 7 == 0
    is_weekday_aligned = equal_length and same_start_weekday and whole_weeks

    return {
        "baseline_start": b_start,
        "baseline_end": b_end,
        "current_start": c_start,
        "current_end": c_end,
        "baseline_days": baseline_days,
        "current_days": current_days,
        "equal_length": equal_length,
        "same_start_weekday": same_start_weekday,
        "whole_weeks": whole_weeks,
        "is_weekday_aligned": is_weekday_aligned,
        "coverage_start": coverage_start,
        "coverage_end": coverage_end,
    }


def normalize_filters(
    session_metrics: pd.DataFrame,
    filters: Mapping[str, Sequence[str] | set[str] | None] | None,
) -> dict[str, tuple[str, ...]]:
    if not filters:
        return {}

    active: dict[str, tuple[str, ...]] = {}
    for dimension, raw_selection in filters.items():
        if dimension not in SUPPORTED_DIMENSIONS:
            raise ValueError(
                f"Unsupported filter dimension {dimension!r}. Supported dimensions: {SUPPORTED_DIMENSIONS}."
            )
        if raw_selection is None:
            continue
        if isinstance(raw_selection, (str, bytes)) or not isinstance(raw_selection, (Sequence, set, frozenset)):
            raise ValueError(f"Filter selection for {dimension!r} must be a sequence or set of category strings.")

        values = tuple(dict.fromkeys(str(item) for item in raw_selection))
        if not values:
            raise ValueError(
                f"Filter selection for {dimension!r} is explicitly empty; pass None to leave unrestricted."
            )
        observed = set(session_metrics[dimension].astype(str).unique())
        invalid = [val for val in values if val not in observed]
        if invalid:
            raise ValueError(f"Invalid filter value(s) for {dimension!r}: {invalid}")
        active[dimension] = values

    return active


def filter_session_metrics(
    session_metrics: pd.DataFrame,
    filters: Mapping[str, Sequence[str] | set[str] | None] | None = None,
) -> tuple[pd.DataFrame, dict[str, tuple[str, ...]]]:
    _validate_columns(session_metrics, REQUIRED_SESSION_METRIC_COLUMNS, "session_metrics")
    active_filters = normalize_filters(session_metrics, filters)

    working = session_metrics.copy()
    working["session_day"] = _coerce_date_column(working["session_day"], "session_day")

    if not active_filters:
        return working, active_filters

    mask = pd.Series(True, index=working.index)
    for dimension, values in active_filters.items():
        mask &= working[dimension].astype(str).isin(values)

    filtered = working.loc[mask].copy()
    return filtered, active_filters


def prepare_period_frames(
    session_metrics: pd.DataFrame,
    baseline_start: date | datetime | pd.Timestamp | str = DEFAULT_BASELINE_START,
    baseline_end: date | datetime | pd.Timestamp | str = DEFAULT_BASELINE_END,
    current_start: date | datetime | pd.Timestamp | str = DEFAULT_CURRENT_START,
    current_end: date | datetime | pd.Timestamp | str = DEFAULT_CURRENT_END,
    filters: Mapping[str, Sequence[str] | set[str] | None] | None = None,
    data_quality: pd.DataFrame | None = None,
) -> dict[str, Any]:
    coverage_start, coverage_end = get_coverage_bounds(session_metrics)
    period_info = validate_periods(
        baseline_start,
        baseline_end,
        current_start,
        current_end,
        coverage_start,
        coverage_end,
    )
    filtered_df, active_filters = filter_session_metrics(session_metrics, filters)

    b_start = period_info["baseline_start"]
    b_end = period_info["baseline_end"]
    c_start = period_info["current_start"]
    c_end = period_info["current_end"]

    baseline_df = filtered_df[
        (filtered_df["session_day"] >= b_start) & (filtered_df["session_day"] <= b_end)
    ].copy()
    current_df = filtered_df[
        (filtered_df["session_day"] >= c_start) & (filtered_df["session_day"] <= c_end)
    ].copy()

    baseline_sessions = int(baseline_df["sessions"].sum()) if not baseline_df.empty else 0
    current_sessions = int(current_df["sessions"].sum()) if not current_df.empty else 0
    if baseline_sessions <= 0:
        raise ValueError("Baseline period contains zero eligible sessions for the selected filters.")
    if current_sessions <= 0:
        raise ValueError("Current period contains zero eligible sessions for the selected filters.")

    baseline_quality_df = None
    current_quality_df = None
    if data_quality is not None:
        _validate_columns(data_quality, REQUIRED_DATA_QUALITY_COLUMNS, "data_quality")
        dq = data_quality.copy()
        dq["source_day"] = _coerce_date_column(dq["source_day"], "source_day")
        baseline_quality_df = dq[(dq["source_day"] >= b_start) & (dq["source_day"] <= b_end)].copy()
        current_quality_df = dq[(dq["source_day"] >= c_start) & (dq["source_day"] <= c_end)].copy()

    return {
        "period_info": period_info,
        "active_filters": active_filters,
        "baseline_df": baseline_df,
        "current_df": current_df,
        "baseline_quality_df": baseline_quality_df,
        "current_quality_df": current_quality_df,
    }


def _safe_ratio(numerator: int, denominator: int) -> float | None:
    return (numerator / denominator) if denominator > 0 else None


def _safe_pct(numerator: int, denominator: int) -> float | None:
    return (100.0 * numerator / denominator) if denominator > 0 else None


def _summarize_period_sessions(df: pd.DataFrame) -> dict[str, Any]:
    sessions = int(df["sessions"].sum())
    converted = int(df["converted_sessions"].sum())
    viewed = int(df["viewed_sessions"].sum())
    cart = int(df["cart_sessions"].sum())
    checkout = int(df["checkout_sessions"].sum())
    ordered_purchase = int(df["ordered_purchase_sessions"].sum())
    event_count = int(df["event_count"].sum())
    purchase_event_count = int(df["purchase_event_count"].sum())

    unknown_counts = {
        f"unknown_{dim}_sessions": int(df.loc[df[dim] == "Unknown", "sessions"].sum())
        for dim in SUPPORTED_DIMENSIONS
    }
    quality_counts = {col: int(df[col].sum()) for col in QUALITY_METRIC_COLUMNS}

    return {
        "sessions": sessions,
        "converted_sessions": converted,
        "non_converted_sessions": sessions - converted,
        "conversion_rate": _safe_ratio(converted, sessions),
        "conversion_rate_pct": _safe_pct(converted, sessions),
        "viewed_sessions": viewed,
        "cart_sessions": cart,
        "checkout_sessions": checkout,
        "ordered_purchase_sessions": ordered_purchase,
        "ordered_completion_rate": _safe_ratio(ordered_purchase, sessions),
        "ordered_completion_rate_pct": _safe_pct(ordered_purchase, sessions),
        "converted_outside_ordered_path": converted - ordered_purchase,
        "event_count": event_count,
        "purchase_event_count": purchase_event_count,
        "session_quality": {
            **quality_counts,
            **unknown_counts,
            "boundary_session_pct": _safe_pct(quality_counts["boundary_sessions"], sessions),
            "cross_day_session_pct": _safe_pct(quality_counts["cross_day_sessions"], sessions),
            "missing_start_session_pct": _safe_pct(quality_counts["missing_start_sessions"], sessions),
            "unknown_device_pct": _safe_pct(unknown_counts["unknown_device_sessions"], sessions),
            "unknown_country_pct": _safe_pct(unknown_counts["unknown_country_sessions"], sessions),
            "unknown_medium_pct": _safe_pct(unknown_counts["unknown_medium_sessions"], sessions),
            "unknown_customer_type_pct": _safe_pct(unknown_counts["unknown_customer_type_sessions"], sessions),
        },
    }


def _summarize_event_quality(dq_df: pd.DataFrame | None) -> dict[str, Any] | None:
    if dq_df is None:
        return None
    cols = [col for col in dq_df.columns if col != "source_day"]
    totals = {col: int(dq_df[col].sum()) for col in cols}
    totals["days"] = int(len(dq_df))
    totals["note"] = (
        "Event-level quality is filtered by source date only across the full dataset; "
        "it does not apply device, country, medium, or customer_type filters."
    )
    return totals


def _build_daily_series(
    df: pd.DataFrame,
    start_date: date,
    end_date: date,
    period_label: str,
) -> list[dict[str, Any]]:
    grouped = (
        df.groupby("session_day", as_index=False)[["sessions", "converted_sessions"]]
        .sum()
        .set_index("session_day")
    )
    records: list[dict[str, Any]] = []
    current = start_date
    while current <= end_date:
        if current in grouped.index:
            day_sessions = int(grouped.loc[current, "sessions"])
            day_converted = int(grouped.loc[current, "converted_sessions"])
        else:
            day_sessions = 0
            day_converted = 0
        records.append(
            {
                "period": period_label,
                "session_day": current,
                "sessions": day_sessions,
                "converted_sessions": day_converted,
                "conversion_rate": _safe_ratio(day_converted, day_sessions),
                "conversion_rate_pct": _safe_pct(day_converted, day_sessions),
            }
        )
        current += timedelta(days=1)
    return records


def _classify_direction(movement_pp: float) -> str:
    if movement_pp > MOVEMENT_TOLERANCE_PP:
        return "increased"
    if movement_pp < -MOVEMENT_TOLERANCE_PP:
        return "decreased"
    return "unchanged"


def compare_performance(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    period_info: Mapping[str, Any],
    active_filters: Mapping[str, tuple[str, ...]] | None = None,
    baseline_quality_df: pd.DataFrame | None = None,
    current_quality_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    baseline_summary = _summarize_period_sessions(baseline_df)
    current_summary = _summarize_period_sessions(current_df)
    if baseline_summary["sessions"] <= 0 or current_summary["sessions"] <= 0:
        raise ValueError("Both baseline and current periods must have positive session counts.")

    r0 = baseline_summary["conversion_rate"]
    r1 = current_summary["conversion_rate"]
    assert r0 is not None and r1 is not None

    conversion_movement_pp = (r1 - r0) * 100.0
    direction = _classify_direction(conversion_movement_pp)

    session_change = current_summary["sessions"] - baseline_summary["sessions"]
    session_change_pct = 100.0 * session_change / baseline_summary["sessions"]
    converted_change = current_summary["converted_sessions"] - baseline_summary["converted_sessions"]
    relative_rate_change_pct = (100.0 * (r1 - r0) / r0) if r0 > 0 else None

    b_start = period_info["baseline_start"]
    b_end = period_info["baseline_end"]
    c_start = period_info["current_start"]
    c_end = period_info["current_end"]

    baseline_daily = _build_daily_series(baseline_df, b_start, b_end, "baseline")
    current_daily = _build_daily_series(current_df, c_start, c_end, "current")

    context_notes: list[str] = []
    if not period_info["equal_length"]:
        context_notes.append(
            f"Periods have unequal lengths ({period_info['baseline_days']} baseline days vs "
            f"{period_info['current_days']} current days); interpret traffic volume changes accordingly."
        )
    if b_start <= BLACK_FRIDAY_DATE <= b_end or c_start <= BLACK_FRIDAY_DATE <= c_end:
        location = "baseline" if b_start <= BLACK_FRIDAY_DATE <= b_end else "current"
        context_notes.append(
            f"The {location} period includes {BLACK_FRIDAY_DATE.isoformat()} (Black Friday) as historical context, "
            "not causal evidence."
        )
    if baseline_summary["session_quality"]["boundary_sessions"] > 0 or current_summary["session_quality"]["boundary_sessions"] > 0:
        context_notes.append(
            "Sessions touching the first or last published dataset dates are retained and flagged as potentially incomplete."
        )

    return {
        "period_info": dict(period_info),
        "active_filters": dict(active_filters or {}),
        "baseline": baseline_summary,
        "current": current_summary,
        "comparison": {
            "conversion_movement_pp": conversion_movement_pp,
            "movement_direction": direction,
            "relative_rate_change_pct": relative_rate_change_pct,
            "session_change": session_change,
            "session_change_pct": session_change_pct,
            "converted_change": converted_change,
            "ordered_completion_movement_pp": (
                current_summary["ordered_completion_rate"] - baseline_summary["ordered_completion_rate"]
            )
            * 100.0,
        },
        "daily": {
            "baseline": baseline_daily,
            "current": current_daily,
        },
        "data_quality": {
            "baseline_session_quality": baseline_summary["session_quality"],
            "current_session_quality": current_summary["session_quality"],
            "baseline_event_quality": _summarize_event_quality(baseline_quality_df),
            "current_event_quality": _summarize_event_quality(current_quality_df),
        },
        "context_notes": context_notes,
    }


def run_day_deletion_sensitivity(
    baseline_daily: Sequence[Mapping[str, Any]],
    current_daily: Sequence[Mapping[str, Any]],
    period_info: Mapping[str, Any],
) -> dict[str, Any]:
    b_total_sess = sum(int(d["sessions"]) for d in baseline_daily)
    b_total_conv = sum(int(d["converted_sessions"]) for d in baseline_daily)
    c_total_sess = sum(int(d["sessions"]) for d in current_daily)
    c_total_conv = sum(int(d["converted_sessions"]) for d in current_daily)

    if b_total_sess <= 0 or c_total_sess <= 0:
        raise ValueError("Both periods must contain positive sessions for sensitivity analysis.")

    original_movement_pp = ((c_total_conv / c_total_sess) - (b_total_conv / b_total_sess)) * 100.0
    original_direction = _classify_direction(original_movement_pp)

    is_aligned = bool(period_info.get("is_weekday_aligned"))
    method = "paired_weekday_deletion" if is_aligned else "unaligned_one_day_deletion"

    positive_b_days = sum(1 for d in baseline_daily if int(d["sessions"]) > 0)
    positive_c_days = sum(1 for d in current_daily if int(d["sessions"]) > 0)

    if positive_b_days < 2 or positive_c_days < 2:
        return {
            "method": method,
            "is_aligned": is_aligned,
            "status": "insufficient_days",
            "original_movement_pp": original_movement_pp,
            "original_direction": original_direction,
            "attempted_scenarios": 0,
            "valid_scenarios": 0,
            "unavailable_scenarios": 0,
            "min_movement_pp": None,
            "max_movement_pp": None,
            "retained_direction_count": 0,
            "reversed_direction_count": 0,
            "zero_movement_count": 0,
            "direction_stability": "not_applicable",
            "scenarios": [],
        }

    scenarios: list[dict[str, Any]] = []
    if is_aligned:
        for idx, (b_day, c_day) in enumerate(zip(baseline_daily, current_daily)):
            rem_b_sess = b_total_sess - int(b_day["sessions"])
            rem_b_conv = b_total_conv - int(b_day["converted_sessions"])
            rem_c_sess = c_total_sess - int(c_day["sessions"])
            rem_c_conv = c_total_conv - int(c_day["converted_sessions"])
            valid = rem_b_sess > 0 and rem_c_sess > 0
            movement_pp = (
                ((rem_c_conv / rem_c_sess) - (rem_b_conv / rem_b_sess)) * 100.0 if valid else None
            )
            scenarios.append(
                {
                    "scenario_index": idx + 1,
                    "removed_baseline_day": b_day["session_day"],
                    "removed_current_day": c_day["session_day"],
                    "valid": valid,
                    "movement_pp": movement_pp,
                    "direction": _classify_direction(movement_pp) if movement_pp is not None else None,
                }
            )
    else:
        idx = 0
        for b_day in baseline_daily:
            idx += 1
            rem_b_sess = b_total_sess - int(b_day["sessions"])
            rem_b_conv = b_total_conv - int(b_day["converted_sessions"])
            valid = rem_b_sess > 0
            movement_pp = (
                ((c_total_conv / c_total_sess) - (rem_b_conv / rem_b_sess)) * 100.0 if valid else None
            )
            scenarios.append(
                {
                    "scenario_index": idx,
                    "removed_baseline_day": b_day["session_day"],
                    "removed_current_day": None,
                    "valid": valid,
                    "movement_pp": movement_pp,
                    "direction": _classify_direction(movement_pp) if movement_pp is not None else None,
                }
            )
        for c_day in current_daily:
            idx += 1
            rem_c_sess = c_total_sess - int(c_day["sessions"])
            rem_c_conv = c_total_conv - int(c_day["converted_sessions"])
            valid = rem_c_sess > 0
            movement_pp = (
                ((rem_c_conv / rem_c_sess) - (b_total_conv / b_total_sess)) * 100.0 if valid else None
            )
            scenarios.append(
                {
                    "scenario_index": idx,
                    "removed_baseline_day": None,
                    "removed_current_day": c_day["session_day"],
                    "valid": valid,
                    "movement_pp": movement_pp,
                    "direction": _classify_direction(movement_pp) if movement_pp is not None else None,
                }
            )

    valid_movements = [float(s["movement_pp"]) for s in scenarios if s["valid"] and s["movement_pp"] is not None]
    attempted_scenarios = len(scenarios)
    valid_scenarios = len(valid_movements)
    unavailable_scenarios = attempted_scenarios - valid_scenarios

    if original_direction == "unchanged":
        retained = 0
        reversed_count = 0
        zero_count = sum(1 for val in valid_movements if _classify_direction(val) == "unchanged")
        stability = "not_applicable"
    else:
        retained = sum(1 for val in valid_movements if _classify_direction(val) == original_direction)
        zero_count = sum(1 for val in valid_movements if _classify_direction(val) == "unchanged")
        reversed_count = valid_scenarios - retained - zero_count
        if not is_aligned:
            stability = "not_applicable"
        elif unavailable_scenarios == 0 and valid_scenarios == attempted_scenarios and retained == valid_scenarios:
            stability = "stable"
        else:
            stability = "not_established"

    return {
        "method": method,
        "is_aligned": is_aligned,
        "status": "completed",
        "original_movement_pp": original_movement_pp,
        "original_direction": original_direction,
        "attempted_scenarios": attempted_scenarios,
        "valid_scenarios": valid_scenarios,
        "unavailable_scenarios": unavailable_scenarios,
        "min_movement_pp": min(valid_movements) if valid_movements else None,
        "max_movement_pp": max(valid_movements) if valid_movements else None,
        "retained_direction_count": retained,
        "reversed_direction_count": reversed_count,
        "zero_movement_count": zero_count,
        "direction_stability": stability,
        "scenarios": scenarios,
    }


def analyze_performance(
    session_metrics: pd.DataFrame,
    baseline_start: date | datetime | pd.Timestamp | str = DEFAULT_BASELINE_START,
    baseline_end: date | datetime | pd.Timestamp | str = DEFAULT_BASELINE_END,
    current_start: date | datetime | pd.Timestamp | str = DEFAULT_CURRENT_START,
    current_end: date | datetime | pd.Timestamp | str = DEFAULT_CURRENT_END,
    filters: Mapping[str, Sequence[str] | set[str] | None] | None = None,
    data_quality: pd.DataFrame | None = None,
) -> dict[str, Any]:
    prepared = prepare_period_frames(
        session_metrics=session_metrics,
        baseline_start=baseline_start,
        baseline_end=baseline_end,
        current_start=current_start,
        current_end=current_end,
        filters=filters,
        data_quality=data_quality,
    )
    perf = compare_performance(
        baseline_df=prepared["baseline_df"],
        current_df=prepared["current_df"],
        period_info=prepared["period_info"],
        active_filters=prepared["active_filters"],
        baseline_quality_df=prepared["baseline_quality_df"],
        current_quality_df=prepared["current_quality_df"],
    )
    sensitivity = run_day_deletion_sensitivity(
        baseline_daily=perf["daily"]["baseline"],
        current_daily=perf["daily"]["current"],
        period_info=perf["period_info"],
    )
    return {
        **perf,
        "sensitivity": sensitivity,
    }
