from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from analytics.performance import SUPPORTED_DIMENSIONS


RECONCILIATION_TOLERANCE_PP = 1e-9
SHARE_SUM_TOLERANCE = 1e-12


def eligible_decomposition_dimensions(
    active_filters: Mapping[str, Sequence[str] | None] | None = None,
) -> tuple[str, ...]:
    restricted = {dim for dim, values in (active_filters or {}).items() if values is not None}
    return tuple(dim for dim in SUPPORTED_DIMENSIONS if dim not in restricted)


def _aggregate_dimension_counts(df: pd.DataFrame, dimension: str) -> dict[str, tuple[int, int]]:
    if df.empty:
        return {}
    grouped = df.groupby(dimension, as_index=False)[["sessions", "converted_sessions"]].sum()
    return {
        str(row[dimension]): (int(row["sessions"]), int(row["converted_sessions"]))
        for _, row in grouped.iterrows()
    }


def decompose_conversion_change(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    dimension: str,
    active_filters: Mapping[str, Sequence[str] | None] | None = None,
) -> dict[str, Any]:
    if dimension not in SUPPORTED_DIMENSIONS:
        raise ValueError(
            f"Unsupported decomposition dimension {dimension!r}. Supported dimensions: {SUPPORTED_DIMENSIONS}."
        )
    if active_filters and active_filters.get(dimension) is not None:
        raise ValueError(
            f"Cannot decompose on dimension {dimension!r} because it is already restricted by an active "
            "investigation filter; the filtered population is already conditioned on it."
        )
    if dimension not in baseline_df.columns or dimension not in current_df.columns:
        raise ValueError(f"Input frames must contain dimension column {dimension!r}.")

    baseline_total_sessions = int(baseline_df["sessions"].sum()) if not baseline_df.empty else 0
    current_total_sessions = int(current_df["sessions"].sum()) if not current_df.empty else 0
    if baseline_total_sessions <= 0 or current_total_sessions <= 0:
        raise ValueError("Both baseline and current periods must have positive session counts.")

    baseline_total_converted = int(baseline_df["converted_sessions"].sum())
    current_total_converted = int(current_df["converted_sessions"].sum())

    baseline_counts = _aggregate_dimension_counts(baseline_df, dimension)
    current_counts = _aggregate_dimension_counts(current_df, dimension)

    if sum(s for s, _ in baseline_counts.values()) != baseline_total_sessions:
        raise RuntimeError(f"Baseline segment session counts do not reconcile for {dimension}.")
    if sum(c for _, c in baseline_counts.values()) != baseline_total_converted:
        raise RuntimeError(f"Baseline segment converted counts do not reconcile for {dimension}.")
    if sum(s for s, _ in current_counts.values()) != current_total_sessions:
        raise RuntimeError(f"Current segment session counts do not reconcile for {dimension}.")
    if sum(c for _, c in current_counts.values()) != current_total_converted:
        raise RuntimeError(f"Current segment converted counts do not reconcile for {dimension}.")

    overall_r0 = baseline_total_converted / baseline_total_sessions
    overall_r1 = current_total_converted / current_total_sessions
    overall_movement_pp = (overall_r1 - overall_r0) * 100.0

    segments = sorted(set(baseline_counts) | set(current_counts))
    records: list[dict[str, Any]] = []
    total_w0 = 0.0
    total_w1 = 0.0
    total_mix_pp = 0.0
    total_rate_pp = 0.0
    total_entry_pp = 0.0
    total_exit_pp = 0.0

    for segment in segments:
        b_sess, b_conv = baseline_counts.get(segment, (0, 0))
        c_sess, c_conv = current_counts.get(segment, (0, 0))
        w0 = b_sess / baseline_total_sessions
        w1 = c_sess / current_total_sessions
        total_w0 += w0
        total_w1 += w1

        if b_sess > 0 and c_sess > 0:
            presence_status = "both"
            r0: float | None = b_conv / b_sess
            r1: float | None = c_conv / c_sess
            rate_change_pp: float | None = (r1 - r0) * 100.0
            mix_effect_pp: float | None = (w1 - w0) * ((r0 + r1) / 2.0) * 100.0
            rate_effect_pp: float | None = (r1 - r0) * ((w0 + w1) / 2.0) * 100.0
            entry_effect_pp: float | None = None
            exit_effect_pp: float | None = None
            total_effect_pp = mix_effect_pp + rate_effect_pp
            total_mix_pp += mix_effect_pp
            total_rate_pp += rate_effect_pp
        elif b_sess == 0 and c_sess > 0:
            presence_status = "entering"
            r0 = None
            r1 = c_conv / c_sess
            rate_change_pp = None
            mix_effect_pp = None
            rate_effect_pp = None
            entry_effect_pp = (w1 * r1) * 100.0
            exit_effect_pp = None
            total_effect_pp = entry_effect_pp
            total_entry_pp += entry_effect_pp
        elif b_sess > 0 and c_sess == 0:
            presence_status = "exiting"
            r0 = b_conv / b_sess
            r1 = None
            rate_change_pp = None
            mix_effect_pp = None
            rate_effect_pp = None
            entry_effect_pp = None
            exit_effect_pp = -(w0 * r0) * 100.0
            total_effect_pp = exit_effect_pp
            total_exit_pp += exit_effect_pp
        else:
            raise RuntimeError(f"Observed segment {segment!r} has zero sessions in both periods.")

        records.append(
            {
                "segment": segment,
                "presence_status": presence_status,
                "baseline_sessions": b_sess,
                "current_sessions": c_sess,
                "baseline_converted": b_conv,
                "current_converted": c_conv,
                "baseline_share": w0,
                "current_share": w1,
                "baseline_share_pct": w0 * 100.0,
                "current_share_pct": w1 * 100.0,
                "share_change_pp": (w1 - w0) * 100.0,
                "baseline_rate": r0,
                "current_rate": r1,
                "baseline_rate_pct": (r0 * 100.0) if r0 is not None else None,
                "current_rate_pct": (r1 * 100.0) if r1 is not None else None,
                "rate_change_pp": rate_change_pp,
                "mix_effect_pp": mix_effect_pp,
                "rate_effect_pp": rate_effect_pp,
                "entry_effect_pp": entry_effect_pp,
                "exit_effect_pp": exit_effect_pp,
                "total_effect_pp": total_effect_pp,
            }
        )

    if abs(total_w0 - 1.0) > SHARE_SUM_TOLERANCE or abs(total_w1 - 1.0) > SHARE_SUM_TOLERANCE:
        raise RuntimeError(
            f"Traffic shares do not sum to 1 for {dimension}: baseline={total_w0}, current={total_w1}."
        )
    if len({rec["segment"] for rec in records}) != len(records):
        raise RuntimeError(f"Duplicate segment records produced for {dimension}.")

    reconstructed_movement_pp = total_mix_pp + total_rate_pp + total_entry_pp + total_exit_pp
    residual_pp = overall_movement_pp - reconstructed_movement_pp
    if abs(residual_pp) > RECONCILIATION_TOLERANCE_PP:
        raise RuntimeError(
            f"Kitagawa reconciliation failed for {dimension}: residual {residual_pp} pp exceeds {RECONCILIATION_TOLERANCE_PP} pp."
        )

    records.sort(key=lambda rec: (-abs(rec["total_effect_pp"]), rec["segment"]))

    return {
        "dimension": dimension,
        "baseline_sessions": baseline_total_sessions,
        "current_sessions": current_total_sessions,
        "baseline_converted": baseline_total_converted,
        "current_converted": current_total_converted,
        "overall_movement_pp": overall_movement_pp,
        "total_mix_effect_pp": total_mix_pp,
        "total_rate_effect_pp": total_rate_pp,
        "total_entry_effect_pp": total_entry_pp,
        "total_exit_effect_pp": total_exit_pp,
        "reconstructed_movement_pp": reconstructed_movement_pp,
        "reconciliation_residual_pp": residual_pp,
        "segment_count": len(records),
        "segments": records,
    }


def decompose_all_eligible_dimensions(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    active_filters: Mapping[str, Sequence[str] | None] | None = None,
) -> dict[str, dict[str, Any]]:
    dimensions = eligible_decomposition_dimensions(active_filters)
    return {
        dim: decompose_conversion_change(
            baseline_df=baseline_df,
            current_df=current_df,
            dimension=dim,
            active_filters=active_filters,
        )
        for dim in dimensions
    }
