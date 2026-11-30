from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
import tracemalloc
import uuid
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from pipeline.extract_events import (  # noqa: E402
    SCHEMA_VERSION,
    load_manifest,
    memory_status,
    output_directory_lock,
    query_fingerprint,
    validate_parquet,
)


START_DATE = date(2020, 11, 1)
END_DATE = date(2021, 1, 31)
MIB = 1024 * 1024
MINIMUM_AVAILABLE_MEMORY_BYTES = 256 * MIB
MINIMUM_FREE_DISK_BYTES = 1024 * MIB
DEFAULT_MEMORY_LIMIT_MIB = 256
MAXIMUM_MEMORY_LIMIT_MIB = 512
DEFAULT_THREADS = 1
PARTITION_BUCKETS = 16


def expected_dates(
    start_date: date = START_DATE,
    end_date: date = END_DATE,
) -> list[date]:
    dates: list[date] = []
    current = start_date
    while current <= end_date:
        dates.append(current)
        current += timedelta(days=1)
    return dates


def sql_quote_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def validate_db_path(data_dir: Path, db_path: Path) -> Path:
    resolved_data = data_dir.resolve()
    resolved_db = db_path.resolve()
    raw_dir = resolved_data / "raw"

    if not resolved_db.is_relative_to(resolved_data) or resolved_db == resolved_data:
        raise ValueError(f"Database path must be inside data directory {resolved_data}: {resolved_db}")
    if resolved_db.is_relative_to(raw_dir):
        raise ValueError(f"Database path cannot be inside raw directory {raw_dir}: {resolved_db}")
    if resolved_db.suffix.lower() != ".duckdb" or not resolved_db.stem or resolved_db.name.startswith("."):
        raise ValueError(f"Database path must be a non-hidden .duckdb file: {resolved_db}")
    return resolved_db


def verify_local_resources(data_dir: Path, requested_memory_mib: int | None) -> dict[str, int]:
    total_memory, available_memory = memory_status()
    if available_memory < MINIMUM_AVAILABLE_MEMORY_BYTES:
        raise RuntimeError(
            f"Only {available_memory} bytes of physical memory are available; "
            f"at least {MINIMUM_AVAILABLE_MEMORY_BYTES} bytes are required."
        )

    data_dir.mkdir(parents=True, exist_ok=True)
    free_disk = shutil.disk_usage(data_dir.resolve()).free
    if free_disk < MINIMUM_FREE_DISK_BYTES:
        raise RuntimeError(
            f"Only {free_disk} disk bytes are free; at least "
            f"{MINIMUM_FREE_DISK_BYTES} bytes are required."
        )

    available_mib = available_memory // MIB
    if requested_memory_mib is not None:
        if not 128 <= requested_memory_mib <= MAXIMUM_MEMORY_LIMIT_MIB:
            raise ValueError(
                f"--memory-limit-mib must be between 128 and {MAXIMUM_MEMORY_LIMIT_MIB}."
            )
        memory_limit_mib = requested_memory_mib
    else:
        memory_limit_mib = min(DEFAULT_MEMORY_LIMIT_MIB, max(128, available_mib // 2))

    return {
        "total_memory_bytes": total_memory,
        "available_memory_bytes": available_memory,
        "free_disk_bytes": free_disk,
        "duckdb_memory_limit_mib": memory_limit_mib,
    }


def load_and_verify_inputs(
    data_dir: Path,
    dates: list[date] | None = None,
) -> dict[str, Any]:
    manifest_path = data_dir / "extraction_manifest.json"
    raw_dir = data_dir / "raw"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Extraction manifest not found: {manifest_path}")
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw Parquet directory not found: {raw_dir}")

    manifest = load_manifest(manifest_path)
    days = manifest["days"]
    expected_fingerprint = query_fingerprint()

    target_dates = dates if dates is not None else expected_dates()
    expected_suffixes = {dt.strftime("%Y%m%d") for dt in target_dates}
    extra_suffixes = sorted(set(days) - expected_suffixes)
    if extra_suffixes:
        raise RuntimeError(f"Manifest contains unexpected dates: {extra_suffixes}")

    actual_files = sorted(path.name for path in raw_dir.iterdir())
    expected_files = sorted(f"events_{suffix}.parquet" for suffix in expected_suffixes)
    if actual_files != expected_files:
        raise RuntimeError(
            f"Raw directory files do not match the expected {len(expected_files)} daily Parquet files."
        )

    expected_by_date: dict[date, dict[str, Any]] = {}
    total_source_rows = 0
    total_purchase_events = 0
    total_raw_bytes = 0

    for dt in target_dates:
        suffix = dt.strftime("%Y%m%d")
        entry = days.get(suffix)
        if not isinstance(entry, dict):
            raise RuntimeError(f"Manifest entry missing for {dt.isoformat()}.")
        if entry.get("completion_status") != "complete":
            raise RuntimeError(f"Extraction is not complete for {dt.isoformat()}.")
        if entry.get("source_date") != dt.isoformat():
            raise RuntimeError(f"Manifest source_date mismatch for {suffix}.")
        if entry.get("schema_version") != SCHEMA_VERSION:
            raise RuntimeError(f"Manifest schema_version mismatch for {dt.isoformat()}.")
        if entry.get("query_fingerprint") != expected_fingerprint:
            raise RuntimeError(f"Manifest query_fingerprint mismatch for {dt.isoformat()}.")

        source_rows = int(entry["source_row_count"])
        extracted_rows = int(entry["extracted_row_count"])
        if source_rows != extracted_rows:
            raise RuntimeError(f"Manifest row count mismatch for {dt.isoformat()}.")
        expected_checksum = entry.get("file_checksum")
        if not isinstance(expected_checksum, str):
            raise RuntimeError(f"Manifest checksum missing for {dt.isoformat()}.")

        parquet_path = raw_dir / f"events_{suffix}.parquet"
        actual_size = parquet_path.stat().st_size
        if actual_size != int(entry["file_size_bytes"]):
            raise RuntimeError(f"Parquet file size mismatch for {parquet_path.name}.")

        valid, reason, validation = validate_parquet(
            parquet_path,
            expected_rows=source_rows,
            expected_source_day=suffix,
            expected_checksum=expected_checksum,
        )
        if not valid or validation is None:
            raise RuntimeError(f"Parquet validation failed for {parquet_path.name}: {reason}")
        if validation["event_type_counts"] != entry.get("event_type_counts"):
            raise RuntimeError(f"Parquet event-type counts differ from manifest for {parquet_path.name}.")
        if validation["purchase_count"] != int(entry["purchase_count"]):
            raise RuntimeError(f"Parquet purchase count differs from manifest for {parquet_path.name}.")

        expected_by_date[dt] = {
            "source_row_count": source_rows,
            "purchase_count": int(entry["purchase_count"]),
            "file_size_bytes": actual_size,
            "event_type_counts": dict(entry["event_type_counts"]),
        }
        total_source_rows += source_rows
        total_purchase_events += int(entry["purchase_count"])
        total_raw_bytes += actual_size

    return {
        "dates": target_dates,
        "expected_by_date": expected_by_date,
        "total_source_rows": total_source_rows,
        "total_purchase_events": total_purchase_events,
        "total_raw_bytes": total_raw_bytes,
    }


def reconcile_event_quality(
    connection: duckdb.DuckDBPyConnection,
    expected_by_date: dict[date, dict[str, Any]],
) -> dict[str, Any]:
    rows = connection.execute("SELECT * FROM event_quality_daily ORDER BY source_day").fetchall()
    columns = [desc[0] for desc in connection.description]
    daily_records = [dict(zip(columns, row)) for row in rows]

    observed_dates = [record["source_day"] for record in daily_records]
    expected_dates_sorted = sorted(expected_by_date)
    if observed_dates != expected_dates_sorted:
        raise RuntimeError(
            f"Normalized daily summary dates ({len(observed_dates)}) do not match expected {len(expected_dates_sorted)} dates."
        )

    totals: dict[str, int] = {name: 0 for name in columns if name != "source_day"}
    for record in daily_records:
        day = record["source_day"]
        expected = expected_by_date[day]

        if record["source_events"] != expected["source_row_count"]:
            raise RuntimeError(
                f"Source row count mismatch on {day}: {record['source_events']} != {expected['source_row_count']}"
            )
        if record["source_events"] != record["normalized_events"]:
            raise RuntimeError(f"Source/normalized count mismatch on {day}.")
        if record["normalized_events"] != record["eligible_events"] + record["unassigned_events"]:
            raise RuntimeError(f"Eligibility accounting mismatch on {day}.")
        if record["eligible_events"] != record["eligible_reason_events"]:
            raise RuntimeError(f"Eligible reason count mismatch on {day}.")
        exclusion_sum = (
            record["excluded_invalid_user_id"]
            + record["excluded_conflicting_session_id"]
            + record["excluded_invalid_session_id"]
        )
        if record["unassigned_events"] != exclusion_sum:
            raise RuntimeError(f"Exclusion reason accounting mismatch on {day}.")
        if record["source_purchase_events"] != expected["purchase_count"]:
            raise RuntimeError(
                f"Source purchase count mismatch on {day}: {record['source_purchase_events']} != {expected['purchase_count']}"
            )
        if record["purchase_events"] != record["source_purchase_events"]:
            raise RuntimeError(f"Normalized purchase count mismatch on {day}.")
        if record["purchase_events"] != record["eligible_purchase_events"] + record["unassignable_purchase_events"]:
            raise RuntimeError(f"Purchase accounting mismatch on {day}.")

        for key in totals:
            totals[key] += int(record[key])

    raw_count = int(connection.execute("SELECT COUNT(*) FROM raw_events").fetchone()[0])
    norm_count = int(connection.execute("SELECT COUNT(*) FROM normalized_events").fetchone()[0])
    if raw_count != totals["source_events"] or norm_count != totals["normalized_events"]:
        raise RuntimeError(
            f"Table count mismatch: raw={raw_count}, normalized={norm_count}, summary={totals['normalized_events']}."
        )

    for relation_name, day_expr in (
        ("raw_events", "TRY_STRPTIME(TRIM(CAST(source_day AS VARCHAR)), '%Y%m%d')::DATE"),
        ("normalized_events", "source_day"),
    ):
        type_rows = connection.execute(
            f"""
            SELECT {day_expr} AS day, COALESCE(event_name, '<NULL>') AS event_key, COUNT(*)::BIGINT
            FROM {relation_name}
            GROUP BY 1, 2
            """
        ).fetchall()
        observed_types: dict[date, dict[str, int]] = {}
        for day_val, event_key, cnt in type_rows:
            if day_val not in expected_by_date:
                raise RuntimeError(f"Unexpected date {day_val} in {relation_name} event-type counts.")
            observed_types.setdefault(day_val, {})[event_key] = int(cnt)
        for dt, expected in expected_by_date.items():
            if observed_types.get(dt, {}) != expected["event_type_counts"]:
                raise RuntimeError(f"Event-type distribution mismatch on {dt} in {relation_name}.")

    return {"days_verified": len(daily_records), "totals": totals}


def _count_except_all(
    connection: duckdb.DuckDBPyConnection,
    raw_file_sql: str,
    day: date,
    bucket: int | None = None,
) -> tuple[int, int]:
    bucket_clause = ""
    if bucket is not None:
        bucket_clause = f" AND (COALESCE(HASH(user_pseudo_id), 0) & {PARTITION_BUCKETS - 1}) = {bucket}"

    raw_select = f"""
        SELECT
            TRY_STRPTIME(TRIM(CAST(source_day AS VARCHAR)), '%Y%m%d')::DATE AS source_day,
            CAST(event_date AS VARCHAR) AS raw_event_date,
            CAST(event_timestamp AS BIGINT) AS event_timestamp,
            CAST(event_name AS VARCHAR) AS event_name,
            CAST(user_pseudo_id AS VARCHAR) AS user_pseudo_id,
            CAST(session_id AS BIGINT) AS session_id,
            CAST(session_number AS BIGINT) AS session_number,
            CAST(device AS VARCHAR) AS raw_device,
            CAST(country AS VARCHAR) AS raw_country,
            CAST(medium AS VARCHAR) AS raw_medium,
            COALESCE(id_conflict, FALSE) AS id_conflict,
            COALESCE(number_conflict, FALSE) AS number_conflict
        FROM read_parquet('{raw_file_sql}')
        WHERE 1=1{bucket_clause}
    """
    norm_select = f"""
        SELECT
            source_day,
            raw_event_date,
            event_timestamp,
            event_name,
            user_pseudo_id,
            session_id,
            session_number,
            raw_device,
            raw_country,
            raw_medium,
            id_conflict,
            number_conflict
        FROM normalized_events
        WHERE source_day = ?{bucket_clause}
    """

    raw_minus_norm = int(
        connection.execute(f"SELECT COUNT(*) FROM ({raw_select} EXCEPT ALL {norm_select})", [day]).fetchone()[0]
    )
    norm_minus_raw = int(
        connection.execute(f"SELECT COUNT(*) FROM ({norm_select} EXCEPT ALL {raw_select})", [day]).fetchone()[0]
    )
    return raw_minus_norm, norm_minus_raw


def verify_exact_record_preservation(
    connection: duckdb.DuckDBPyConnection,
    raw_dir: Path,
    expected_by_date: dict[date, dict[str, Any]],
    force_partitioned: bool = False,
) -> int:
    days_checked = 0
    for day in sorted(expected_by_date):
        suffix = day.strftime("%Y%m%d")
        raw_file_sql = sql_quote_path(raw_dir / f"events_{suffix}.parquet")
        if force_partitioned:
            diff_a, diff_b = _verify_day_partitioned(connection, raw_file_sql, day)
        else:
            try:
                diff_a, diff_b = _count_except_all(connection, raw_file_sql, day, bucket=None)
            except duckdb.OutOfMemoryException:
                diff_a, diff_b = _verify_day_partitioned(connection, raw_file_sql, day)

        if diff_a != 0 or diff_b != 0:
            raise RuntimeError(
                f"Exact EXCEPT ALL record mismatch on {day}: raw_minus_norm={diff_a}, norm_minus_raw={diff_b}"
            )
        days_checked += 1
    return days_checked


def _verify_day_partitioned(
    connection: duckdb.DuckDBPyConnection,
    raw_file_sql: str,
    day: date,
) -> tuple[int, int]:
    diff_a = 0
    diff_b = 0
    for bucket in range(PARTITION_BUCKETS):
        part_a, part_b = _count_except_all(connection, raw_file_sql, day, bucket=bucket)
        diff_a += part_a
        diff_b += part_b
    return diff_a, diff_b


def reconcile_sessions(connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    summary_row = connection.execute(
        """
        SELECT
            COUNT(*)::BIGINT AS total_sessions,
            COUNT(DISTINCT (user_pseudo_id, session_id))::BIGINT AS distinct_keys,
            COUNT(*) FILTER (WHERE user_pseudo_id IS NULL OR session_id IS NULL)::BIGINT AS null_keys,
            COALESCE(SUM(event_count), 0)::BIGINT AS sum_event_counts,
            COALESCE(SUM(purchase_count), 0)::BIGINT AS sum_purchase_counts,
            COUNT(*) FILTER (WHERE converted)::BIGINT AS converted_sessions,
            COUNT(*) FILTER (WHERE NOT converted)::BIGINT AS non_converted_sessions,
            COUNT(*) FILTER (WHERE purchase_count > 1)::BIGINT AS repeated_purchase_sessions,
            COUNT(*) FILTER (WHERE converted <> (purchase_count > 0))::BIGINT AS conversion_flag_mismatches,
            COUNT(*) FILTER (WHERE customer_type NOT IN ('New', 'Returning', 'Unknown') OR customer_type IS NULL)::BIGINT AS invalid_customer_types,
            COUNT(*) FILTER (WHERE device IS NULL OR country IS NULL OR medium IS NULL)::BIGINT AS null_categories,
            COUNT(*) FILTER (WHERE session_day > latest_source_day OR is_cross_day <> (session_day < latest_source_day))::BIGINT AS cross_day_mismatches,
            COUNT(*) FILTER (WHERE is_untimed_session AND NOT has_invalid_timestamp)::BIGINT AS untimed_flag_mismatches,
            COUNT(*) FILTER (WHERE has_session_number_conflict <> (has_session_number_param_conflict OR has_multiple_session_numbers))::BIGINT AS sn_conflict_mismatches,
            COUNT(*) FILTER (WHERE is_cross_day)::BIGINT AS cross_day_sessions,
            COUNT(*) FILTER (WHERE is_boundary_session)::BIGINT AS boundary_sessions,
            COUNT(*) FILTER (WHERE is_missing_start)::BIGINT AS missing_start_sessions,
            COUNT(*) FILTER (WHERE has_device_conflict)::BIGINT AS device_conflict_sessions,
            COUNT(*) FILTER (WHERE has_country_conflict)::BIGINT AS country_conflict_sessions,
            COUNT(*) FILTER (WHERE has_medium_conflict)::BIGINT AS medium_conflict_sessions,
            COUNT(*) FILTER (WHERE has_session_number_conflict)::BIGINT AS session_number_conflict_sessions,
            COUNT(*) FILTER (WHERE has_invalid_session_number)::BIGINT AS invalid_session_number_sessions,
            COUNT(*) FILTER (WHERE is_unknown_device)::BIGINT AS unknown_device_sessions,
            COUNT(*) FILTER (WHERE is_unknown_country)::BIGINT AS unknown_country_sessions,
            COUNT(*) FILTER (WHERE is_unknown_medium)::BIGINT AS unknown_medium_sessions,
            COUNT(*) FILTER (WHERE has_invalid_timestamp)::BIGINT AS invalid_timestamp_sessions,
            COUNT(*) FILTER (WHERE is_untimed_session)::BIGINT AS untimed_sessions
        FROM sessions
        """
    ).fetchone()
    cols = [desc[0] for desc in connection.description]
    stats = dict(zip(cols, summary_row))

    if stats["null_keys"] != 0 or stats["total_sessions"] != stats["distinct_keys"]:
        raise RuntimeError("sessions table composite keys are missing or non-unique.")
    if stats["conversion_flag_mismatches"] != 0 or stats["converted_sessions"] > stats["total_sessions"]:
        raise RuntimeError("sessions converted flag is inconsistent.")
    if stats["invalid_customer_types"] != 0 or stats["null_categories"] != 0:
        raise RuntimeError("sessions table contains invalid customer_type or NULL category values.")
    if stats["cross_day_mismatches"] != 0 or stats["untimed_flag_mismatches"] != 0 or stats["sn_conflict_mismatches"] != 0:
        raise RuntimeError("sessions quality flags are inconsistent.")

    # Single grouped comparison against eligible normalized events.
    compared_rows, mismatch_rows = connection.execute(
        """
        WITH expected_sessions AS (
            SELECT
                user_pseudo_id,
                session_id,
                MIN(source_day) AS min_day,
                MAX(source_day) AS max_day,
                COUNT(*)::BIGINT AS event_count,
                COUNT(*) FILTER (WHERE is_purchase)::BIGINT AS purchase_count,
                BOOL_OR(is_purchase) AS converted
            FROM normalized_events
            WHERE is_eligible
            GROUP BY user_pseudo_id, session_id
        )
        SELECT
            COUNT(*)::BIGINT,
            COUNT(*) FILTER (
                WHERE s.user_pseudo_id IS NULL
                   OR e.user_pseudo_id IS NULL
                   OR s.event_count IS DISTINCT FROM e.event_count
                   OR s.purchase_count IS DISTINCT FROM e.purchase_count
                   OR s.converted IS DISTINCT FROM e.converted
                   OR s.session_day IS DISTINCT FROM e.min_day
                   OR s.latest_source_day IS DISTINCT FROM e.max_day
            )::BIGINT
        FROM sessions AS s
        FULL OUTER JOIN expected_sessions AS e
            ON s.user_pseudo_id = e.user_pseudo_id
           AND s.session_id = e.session_id
        """
    ).fetchone()
    if int(compared_rows) != stats["total_sessions"] or int(mismatch_rows) != 0:
        raise RuntimeError(
            f"Per-session reconciliation failed: compared={compared_rows}, total={stats['total_sessions']}, mismatches={mismatch_rows}."
        )

    distributions: dict[str, list[dict[str, Any]]] = {}
    for dimension in ("device", "country", "medium", "customer_type"):
        dim_rows = connection.execute(
            f"""
            SELECT
                {dimension} AS category,
                COUNT(*)::BIGINT AS sessions,
                COUNT(*) FILTER (WHERE converted)::BIGINT AS converted_sessions
            FROM sessions
            GROUP BY 1
            ORDER BY sessions DESC, category ASC
            """
        ).fetchall()
        if sum(r[1] for r in dim_rows) != stats["total_sessions"]:
            raise RuntimeError(f"Dimension {dimension} session total does not reconcile.")
        distributions[dimension] = [
            {
                "category": r[0],
                "sessions": int(r[1]),
                "converted_sessions": int(r[2]),
                "conversion_rate_pct": (100.0 * r[2] / r[1]) if r[1] else None,
            }
            for r in dim_rows
        ]

    total_sessions = int(stats["total_sessions"])
    conversion_rate_pct = (100.0 * stats["converted_sessions"] / total_sessions) if total_sessions else None
    return {
        "stats": {k: int(v) for k, v in stats.items()},
        "conversion_rate_pct": conversion_rate_pct,
        "distributions": distributions,
    }


def _rate_pct(numerator: int, denominator: int) -> float | None:
    return (100.0 * numerator / denominator) if denominator > 0 else None


def reconcile_journeys(connection: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    # 1. Explicitly verify unique, non-null journey keys and 1:1 coverage with sessions.
    journey_rows, journey_distinct, journey_nulls, session_rows = [
        int(v)
        for v in connection.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM session_journeys)::BIGINT,
                (SELECT COUNT(DISTINCT (user_pseudo_id, session_id)) FROM session_journeys)::BIGINT,
                (SELECT COUNT(*) FROM session_journeys WHERE user_pseudo_id IS NULL OR session_id IS NULL)::BIGINT,
                (SELECT COUNT(*) FROM sessions)::BIGINT
            """
        ).fetchone()
    ]
    if journey_nulls != 0:
        raise RuntimeError("session_journeys contains NULL composite session keys.")
    if journey_rows != journey_distinct:
        raise RuntimeError(
            f"session_journeys contains duplicate composite keys: rows={journey_rows}, distinct={journey_distinct}."
        )
    if journey_rows != session_rows:
        raise RuntimeError(
            f"session_journeys row count ({journey_rows}) does not match sessions ({session_rows})."
        )

    summary_row = connection.execute(
        """
        SELECT
            COUNT(*)::BIGINT AS total_journeys,
            COUNT(*) FILTER (WHERE j.user_pseudo_id IS NULL OR s.user_pseudo_id IS NULL)::BIGINT AS key_mismatches,
            COUNT(*) FILTER (WHERE j.user_pseudo_id IS NULL OR j.session_id IS NULL)::BIGINT AS null_keys,
            COUNT(*) FILTER (
                WHERE j.viewed IS DISTINCT FROM (j.view_timestamp IS NOT NULL)
                   OR j.cart IS DISTINCT FROM (j.cart_timestamp IS NOT NULL)
                   OR j.checkout IS DISTINCT FROM (j.checkout_timestamp IS NOT NULL)
                   OR j.ordered_purchase IS DISTINCT FROM (j.purchase_timestamp IS NOT NULL)
            )::BIGINT AS flag_mismatches,
            COUNT(*) FILTER (
                WHERE (j.cart AND NOT j.viewed)
                   OR (j.checkout AND NOT j.cart)
                   OR (j.ordered_purchase AND NOT j.checkout)
            )::BIGINT AS stage_hierarchy_violations,
            COUNT(*) FILTER (
                WHERE (j.cart_timestamp IS NOT NULL AND j.cart_timestamp <= j.view_timestamp)
                   OR (j.checkout_timestamp IS NOT NULL AND j.checkout_timestamp <= j.cart_timestamp)
                   OR (j.purchase_timestamp IS NOT NULL AND j.purchase_timestamp <= j.checkout_timestamp)
            )::BIGINT AS timestamp_order_violations,
            COUNT(*) FILTER (WHERE j.ordered_purchase AND NOT s.converted)::BIGINT AS non_converted_ordered_violations,
            COUNT(*)::BIGINT AS total_sessions,
            COUNT(*) FILTER (WHERE j.viewed)::BIGINT AS viewed,
            COUNT(*) FILTER (WHERE j.cart)::BIGINT AS cart,
            COUNT(*) FILTER (WHERE j.checkout)::BIGINT AS checkout,
            COUNT(*) FILTER (WHERE j.ordered_purchase)::BIGINT AS ordered_purchase,
            COUNT(*) FILTER (WHERE s.converted)::BIGINT AS converted_sessions,
            COUNT(*) FILTER (WHERE s.converted AND NOT j.ordered_purchase)::BIGINT AS converted_outside_ordered_path,
            COUNT(*) FILTER (WHERE s.is_cross_day AND j.ordered_purchase)::BIGINT AS cross_day_ordered_purchase
        FROM sessions AS s
        FULL OUTER JOIN session_journeys AS j
            ON s.user_pseudo_id = j.user_pseudo_id
           AND s.session_id = j.session_id
        """
    ).fetchone()
    cols = [desc[0] for desc in connection.description]
    stats = {k: int(v) for k, v in zip(cols, summary_row)}

    if stats["key_mismatches"] != 0 or stats["null_keys"] != 0:
        raise RuntimeError("session_journeys keys do not match sessions 1:1.")
    if stats["flag_mismatches"] != 0:
        raise RuntimeError("session_journeys stage Boolean flags disagree with timestamps.")
    if stats["stage_hierarchy_violations"] != 0 or stats["timestamp_order_violations"] != 0:
        raise RuntimeError("session_journeys violates strict ordered stage progression.")
    if stats["non_converted_ordered_violations"] != 0:
        raise RuntimeError("session_journeys contains ordered purchases that are not marked converted.")
    if not (
        stats["total_sessions"]
        >= stats["viewed"]
        >= stats["cart"]
        >= stats["checkout"]
        >= stats["ordered_purchase"]
    ):
        raise RuntimeError("Funnel stage counts violate monotonic non-increasing invariant.")
    if stats["converted_sessions"] != stats["ordered_purchase"] + stats["converted_outside_ordered_path"]:
        raise RuntimeError("Converted sessions accounting outside ordered path failed.")

    # 2. Independently verify every selected timestamp is the earliest valid qualifying event.
    stage_ts_mismatches = int(
        connection.execute(
            """
            WITH eligible_stage_events AS (
                SELECT
                    user_pseudo_id,
                    session_id,
                    event_name,
                    event_timestamp
                FROM normalized_events
                WHERE is_eligible
                  AND NOT is_invalid_timestamp
                  AND event_name IN ('view_item', 'add_to_cart', 'begin_checkout', 'purchase')
            ),
            expected_stages AS (
                SELECT
                    j.user_pseudo_id,
                    j.session_id,
                    j.view_timestamp,
                    j.cart_timestamp,
                    j.checkout_timestamp,
                    j.purchase_timestamp,
                    MIN(CASE WHEN e.event_name = 'view_item' THEN e.event_timestamp END) AS exp_view,
                    MIN(
                        CASE
                            WHEN e.event_name = 'add_to_cart' AND e.event_timestamp > j.view_timestamp
                            THEN e.event_timestamp
                        END
                    ) AS exp_cart,
                    MIN(
                        CASE
                            WHEN e.event_name = 'begin_checkout' AND e.event_timestamp > j.cart_timestamp
                            THEN e.event_timestamp
                        END
                    ) AS exp_checkout,
                    MIN(
                        CASE
                            WHEN e.event_name = 'purchase' AND e.event_timestamp > j.checkout_timestamp
                            THEN e.event_timestamp
                        END
                    ) AS exp_purchase
                FROM session_journeys AS j
                LEFT JOIN eligible_stage_events AS e
                    ON j.user_pseudo_id = e.user_pseudo_id
                   AND j.session_id = e.session_id
                GROUP BY
                    j.user_pseudo_id,
                    j.session_id,
                    j.view_timestamp,
                    j.cart_timestamp,
                    j.checkout_timestamp,
                    j.purchase_timestamp
            )
            SELECT COUNT(*)
            FROM expected_stages
            WHERE view_timestamp IS DISTINCT FROM exp_view
               OR cart_timestamp IS DISTINCT FROM exp_cart
               OR checkout_timestamp IS DISTINCT FROM exp_checkout
               OR purchase_timestamp IS DISTINCT FROM exp_purchase
            """
        ).fetchone()[0]
    )
    if stage_ts_mismatches != 0:
        raise RuntimeError(f"Ordered stage timestamp verification found {stage_ts_mismatches} mismatched sessions.")

    funnel_stages = [
        ("Eligible session", stats["total_sessions"], None, None, None),
        ("View item", stats["viewed"], stats["total_sessions"], "Session -> View", stats["total_sessions"] - stats["viewed"]),
        ("Add to cart", stats["cart"], stats["viewed"], "View -> Cart", stats["viewed"] - stats["cart"]),
        ("Begin checkout", stats["checkout"], stats["cart"], "Cart -> Checkout", stats["cart"] - stats["checkout"]),
        (
            "Ordered purchase",
            stats["ordered_purchase"],
            stats["checkout"],
            "Checkout -> Purchase",
            stats["checkout"] - stats["ordered_purchase"],
        ),
    ]
    funnel_summary = [
        {
            "stage": stage,
            "sessions_reached": reached,
            "progression_rate_pct": _rate_pct(reached, denom) if denom is not None else None,
            "drop_off_count": drop_off,
            "drop_off_rate_pct": _rate_pct(drop_off, denom) if (drop_off is not None and denom is not None) else None,
        }
        for stage, reached, denom, _, drop_off in funnel_stages
    ]

    customer_type_rows = connection.execute(
        """
        SELECT
            s.customer_type,
            COUNT(*)::BIGINT AS total_sessions,
            COUNT(*) FILTER (WHERE j.viewed)::BIGINT AS viewed,
            COUNT(*) FILTER (WHERE j.cart)::BIGINT AS cart,
            COUNT(*) FILTER (WHERE j.checkout)::BIGINT AS checkout,
            COUNT(*) FILTER (WHERE j.ordered_purchase)::BIGINT AS ordered_purchase,
            COUNT(*) FILTER (WHERE s.converted)::BIGINT AS converted_sessions,
            COUNT(*) FILTER (WHERE s.converted AND NOT j.ordered_purchase)::BIGINT AS converted_outside_ordered_path
        FROM sessions AS s
        INNER JOIN session_journeys AS j
            ON s.user_pseudo_id = j.user_pseudo_id
           AND s.session_id = j.session_id
        GROUP BY 1
        ORDER BY total_sessions DESC, s.customer_type ASC
        """
    ).fetchall()

    by_customer_type = []
    for ctype, tot, vw, ct, chk, ord_p, conv, out_p in customer_type_rows:
        by_customer_type.append(
            {
                "customer_type": ctype,
                "total_sessions": int(tot),
                "viewed": int(vw),
                "cart": int(ct),
                "checkout": int(chk),
                "ordered_purchase": int(ord_p),
                "converted_sessions": int(conv),
                "converted_outside_ordered_path": int(out_p),
                "session_to_view_pct": _rate_pct(int(vw), int(tot)),
                "view_to_cart_pct": _rate_pct(int(ct), int(vw)),
                "cart_to_checkout_pct": _rate_pct(int(chk), int(ct)),
                "checkout_to_purchase_pct": _rate_pct(int(ord_p), int(chk)),
                "ordered_completion_pct": _rate_pct(int(ord_p), int(tot)),
            }
        )

    if sum(row["total_sessions"] for row in by_customer_type) != stats["total_sessions"]:
        raise RuntimeError("Customer-type funnel counts do not reconcile with overall funnel.")
    if sum(row["ordered_purchase"] for row in by_customer_type) != stats["ordered_purchase"]:
        raise RuntimeError("Customer-type ordered purchases do not reconcile with overall funnel.")

    return {
        "stats": stats,
        "funnel_summary": funnel_summary,
        "ordered_completion_rate_pct": _rate_pct(stats["ordered_purchase"], stats["total_sessions"]),
        "converted_in_ordered_path_pct": _rate_pct(stats["ordered_purchase"], stats["converted_sessions"]),
        "by_customer_type": by_customer_type,
    }


def reconcile_aggregates(
    connection: duckdb.DuckDBPyConnection,
    expected_dates_sorted: list[date],
) -> dict[str, Any]:
    min_date, max_date = expected_dates_sorted[0], expected_dates_sorted[-1]
    quality_cols = (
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
    count_cols = (
        "sessions",
        "converted_sessions",
        "viewed_sessions",
        "cart_sessions",
        "checkout_sessions",
        "ordered_purchase_sessions",
        "event_count",
        "purchase_event_count",
        *quality_cols,
    )
    neg_expr = " OR ".join(f"{col} < 0" for col in count_cols)
    qual_bound_expr = " OR ".join(f"{col} < 0 OR {col} > sessions" for col in quality_cols)
    sum_exprs = ",\n            ".join(f"COALESCE(SUM({col}), 0)::BIGINT AS {col}" for col in count_cols)

    summary_row = connection.execute(
        f"""
        SELECT
            COUNT(*)::BIGINT AS record_count,
            COUNT(DISTINCT (session_day, device, country, medium, customer_type))::BIGINT AS distinct_keys,
            COUNT(*) FILTER (
                WHERE session_day IS NULL OR device IS NULL OR country IS NULL OR medium IS NULL OR customer_type IS NULL
            )::BIGINT AS null_dimensions,
            COUNT(*) FILTER (WHERE sessions <= 0)::BIGINT AS non_positive_sessions,
            COUNT(*) FILTER (WHERE session_day < ? OR session_day > ?)::BIGINT AS invalid_dates,
            COUNT(*) FILTER (WHERE {neg_expr})::BIGINT AS negative_counts,
            COUNT(*) FILTER (
                WHERE sessions < viewed_sessions
                   OR viewed_sessions < cart_sessions
                   OR cart_sessions < checkout_sessions
                   OR checkout_sessions < ordered_purchase_sessions
            )::BIGINT AS funnel_invariant_violations,
            COUNT(*) FILTER (
                WHERE converted_sessions > sessions
                   OR ordered_purchase_sessions > converted_sessions
                   OR purchase_event_count < converted_sessions
                   OR event_count < sessions
            )::BIGINT AS count_invariant_violations,
            COUNT(*) FILTER (WHERE {qual_bound_expr})::BIGINT AS quality_bound_violations,
            COUNT(DISTINCT session_day)::BIGINT AS distinct_dates,
            COUNT(DISTINCT device)::BIGINT AS distinct_devices,
            COUNT(DISTINCT country)::BIGINT AS distinct_countries,
            COUNT(DISTINCT medium)::BIGINT AS distinct_mediums,
            COUNT(DISTINCT customer_type)::BIGINT AS distinct_customer_types,
            {sum_exprs}
        FROM session_metrics
        """,
        [min_date, max_date],
    ).fetchone()
    cols = [desc[0] for desc in connection.description]
    stats = {k: int(v) for k, v in zip(cols, summary_row)}

    if stats["null_dimensions"] != 0 or stats["record_count"] != stats["distinct_keys"]:
        raise RuntimeError("session_metrics contains NULL or duplicate joint dimension keys.")
    if stats["non_positive_sessions"] != 0 or stats["invalid_dates"] != 0 or stats["negative_counts"] != 0:
        raise RuntimeError("session_metrics contains non-positive sessions, invalid dates, or negative counts.")
    if (
        stats["funnel_invariant_violations"] != 0
        or stats["count_invariant_violations"] != 0
        or stats["quality_bound_violations"] != 0
    ):
        raise RuntimeError("session_metrics violates analytical or session-quality invariants.")

    observed_days = [r[0] for r in connection.execute("SELECT DISTINCT session_day FROM session_metrics ORDER BY 1").fetchall()]
    if set(observed_days) - set(expected_dates_sorted):
        raise RuntimeError("session_metrics contains unexpected session_day values.")

    # Reconcile all 18 summed metrics directly against sessions + session_journeys.
    expected_row = connection.execute(
        """
        SELECT
            COUNT(*)::BIGINT,
            COUNT(*) FILTER (WHERE s.converted)::BIGINT,
            COUNT(*) FILTER (WHERE j.viewed)::BIGINT,
            COUNT(*) FILTER (WHERE j.cart)::BIGINT,
            COUNT(*) FILTER (WHERE j.checkout)::BIGINT,
            COUNT(*) FILTER (WHERE j.ordered_purchase)::BIGINT,
            COALESCE(SUM(s.event_count), 0)::BIGINT,
            COALESCE(SUM(s.purchase_count), 0)::BIGINT,
            COUNT(*) FILTER (WHERE s.is_boundary_session)::BIGINT,
            COUNT(*) FILTER (WHERE s.is_cross_day)::BIGINT,
            COUNT(*) FILTER (WHERE s.is_missing_start)::BIGINT,
            COUNT(*) FILTER (WHERE s.has_device_conflict)::BIGINT,
            COUNT(*) FILTER (WHERE s.has_country_conflict)::BIGINT,
            COUNT(*) FILTER (WHERE s.has_medium_conflict)::BIGINT,
            COUNT(*) FILTER (WHERE s.has_session_number_conflict)::BIGINT,
            COUNT(*) FILTER (WHERE s.has_invalid_session_number)::BIGINT,
            COUNT(*) FILTER (WHERE s.has_invalid_timestamp)::BIGINT,
            COUNT(*) FILTER (WHERE s.is_untimed_session)::BIGINT
        FROM sessions AS s
        INNER JOIN session_journeys AS j
            ON s.user_pseudo_id = j.user_pseudo_id
           AND s.session_id = j.session_id
        """
    ).fetchone()
    expected_totals = {col: int(val) for col, val in zip(count_cols, expected_row)}
    for col in count_cols:
        if stats[col] != expected_totals[col]:
            raise RuntimeError(f"Aggregate total mismatch for {col}: {stats[col]} != {expected_totals[col]}")

    # Exact joint five-dimension EXCEPT ALL verification in both directions.
    direct_query = """
        SELECT
            s.session_day,
            s.device,
            s.country,
            s.medium,
            s.customer_type,
            COUNT(*)::BIGINT AS sessions,
            COUNT(*) FILTER (WHERE s.converted)::BIGINT AS converted_sessions,
            COUNT(*) FILTER (WHERE j.viewed)::BIGINT AS viewed_sessions,
            COUNT(*) FILTER (WHERE j.cart)::BIGINT AS cart_sessions,
            COUNT(*) FILTER (WHERE j.checkout)::BIGINT AS checkout_sessions,
            COUNT(*) FILTER (WHERE j.ordered_purchase)::BIGINT AS ordered_purchase_sessions,
            SUM(s.event_count)::BIGINT AS event_count,
            SUM(s.purchase_count)::BIGINT AS purchase_event_count,
            COUNT(*) FILTER (WHERE s.is_boundary_session)::BIGINT AS boundary_sessions,
            COUNT(*) FILTER (WHERE s.is_cross_day)::BIGINT AS cross_day_sessions,
            COUNT(*) FILTER (WHERE s.is_missing_start)::BIGINT AS missing_start_sessions,
            COUNT(*) FILTER (WHERE s.has_device_conflict)::BIGINT AS device_conflict_sessions,
            COUNT(*) FILTER (WHERE s.has_country_conflict)::BIGINT AS country_conflict_sessions,
            COUNT(*) FILTER (WHERE s.has_medium_conflict)::BIGINT AS medium_conflict_sessions,
            COUNT(*) FILTER (WHERE s.has_session_number_conflict)::BIGINT AS session_number_conflict_sessions,
            COUNT(*) FILTER (WHERE s.has_invalid_session_number)::BIGINT AS invalid_session_number_sessions,
            COUNT(*) FILTER (WHERE s.has_invalid_timestamp)::BIGINT AS invalid_timestamp_sessions,
            COUNT(*) FILTER (WHERE s.is_untimed_session)::BIGINT AS untimed_sessions
        FROM sessions AS s
        INNER JOIN session_journeys AS j
            ON s.user_pseudo_id = j.user_pseudo_id
           AND s.session_id = j.session_id
        GROUP BY s.session_day, s.device, s.country, s.medium, s.customer_type
    """
    agg_minus_direct = int(
        connection.execute(f"SELECT COUNT(*) FROM (SELECT * FROM session_metrics EXCEPT ALL ({direct_query}))").fetchone()[0]
    )
    direct_minus_agg = int(
        connection.execute(f"SELECT COUNT(*) FROM (({direct_query}) EXCEPT ALL SELECT * FROM session_metrics)").fetchone()[0]
    )
    if agg_minus_direct != 0 or direct_minus_agg != 0:
        raise RuntimeError(
            f"Joint aggregate EXCEPT ALL mismatch: agg_minus_direct={agg_minus_direct}, direct_minus_agg={direct_minus_agg}"
        )

    # Verify single-dimension rollups and representative combined filters.
    for dim in ("session_day", "device", "country", "medium", "customer_type"):
        dim_diff = int(
            connection.execute(
                f"""
                WITH m AS (
                    SELECT {dim} AS k, SUM(sessions)::BIGINT AS s_cnt, SUM(converted_sessions)::BIGINT AS c_cnt,
                           SUM(ordered_purchase_sessions)::BIGINT AS o_cnt, SUM(boundary_sessions)::BIGINT AS b_cnt
                    FROM session_metrics GROUP BY 1
                ),
                d AS (
                    SELECT s.{dim} AS k, COUNT(*)::BIGINT AS s_cnt, COUNT(*) FILTER (WHERE s.converted)::BIGINT AS c_cnt,
                           COUNT(*) FILTER (WHERE j.ordered_purchase)::BIGINT AS o_cnt,
                           COUNT(*) FILTER (WHERE s.is_boundary_session)::BIGINT AS b_cnt
                    FROM sessions AS s
                    INNER JOIN session_journeys AS j USING (user_pseudo_id, session_id)
                    GROUP BY 1
                )
                SELECT COUNT(*) FROM m FULL OUTER JOIN d USING (k)
                WHERE m.s_cnt IS DISTINCT FROM d.s_cnt
                   OR m.c_cnt IS DISTINCT FROM d.c_cnt
                   OR m.o_cnt IS DISTINCT FROM d.o_cnt
                   OR m.b_cnt IS DISTINCT FROM d.b_cnt
                """
            ).fetchone()[0]
        )
        if dim_diff != 0:
            raise RuntimeError(f"Dimension rollup mismatch for {dim}: {dim_diff} differing groups.")

    combined_checks: list[dict[str, Any]] = []
    for label, metric_where, detail_where in (
        (
            "mobile_new",
            "device = 'mobile' AND customer_type = 'New'",
            "s.device = 'mobile' AND s.customer_type = 'New'",
        ),
        (
            "desktop_us_organic",
            "device = 'desktop' AND country = 'United States' AND medium = 'Organic'",
            "s.device = 'desktop' AND s.country = 'United States' AND s.medium = 'Organic'",
        ),
        (
            "unknown_country_or_medium",
            "country = 'Unknown' OR medium = 'Unknown'",
            "s.country = 'Unknown' OR s.medium = 'Unknown'",
        ),
    ):
        m_vals = connection.execute(
            f"""
            SELECT
                COALESCE(SUM(sessions), 0)::BIGINT,
                COALESCE(SUM(converted_sessions), 0)::BIGINT,
                COALESCE(SUM(viewed_sessions), 0)::BIGINT,
                COALESCE(SUM(cart_sessions), 0)::BIGINT,
                COALESCE(SUM(checkout_sessions), 0)::BIGINT,
                COALESCE(SUM(ordered_purchase_sessions), 0)::BIGINT,
                COALESCE(SUM(event_count), 0)::BIGINT
            FROM session_metrics
            WHERE {metric_where}
            """
        ).fetchone()
        d_vals = connection.execute(
            f"""
            SELECT
                COUNT(*)::BIGINT,
                COUNT(*) FILTER (WHERE s.converted)::BIGINT,
                COUNT(*) FILTER (WHERE j.viewed)::BIGINT,
                COUNT(*) FILTER (WHERE j.cart)::BIGINT,
                COUNT(*) FILTER (WHERE j.checkout)::BIGINT,
                COUNT(*) FILTER (WHERE j.ordered_purchase)::BIGINT,
                COALESCE(SUM(s.event_count), 0)::BIGINT
            FROM sessions AS s
            INNER JOIN session_journeys AS j USING (user_pseudo_id, session_id)
            WHERE {detail_where}
            """
        ).fetchone()
        if m_vals != d_vals:
            raise RuntimeError(f"Combined-filter mismatch for {label}: {m_vals} != {d_vals}")
        combined_checks.append(
            {
                "filter": label,
                "sessions": int(m_vals[0]),
                "converted_sessions": int(m_vals[1]),
                "viewed_sessions": int(m_vals[2]),
                "cart_sessions": int(m_vals[3]),
                "checkout_sessions": int(m_vals[4]),
                "ordered_purchase_sessions": int(m_vals[5]),
                "event_count": int(m_vals[6]),
            }
        )

    return {
        "stats": stats,
        "combined_checks": combined_checks,
    }


def export_and_verify_parquet(
    connection: duckdb.DuckDBPyConnection,
    table_name: str,
    order_by_sql: str,
    key_expr_sql: str,
    temp_parquet_path: Path,
    expected_rows: int | None = None,
) -> dict[str, Any]:
    path_sql = sql_quote_path(temp_parquet_path)
    connection.execute(
        f"COPY (SELECT * FROM {table_name} ORDER BY {order_by_sql}) TO '{path_sql}' (FORMAT PARQUET, COMPRESSION ZSTD)"
    )

    table_schema = [(r[0], r[1]) for r in connection.execute(f"DESCRIBE {table_name}").fetchall()]
    parquet_schema = [(r[0], r[1]) for r in connection.execute(f"DESCRIBE SELECT * FROM read_parquet('{path_sql}')").fetchall()]
    if parquet_schema != table_schema:
        raise RuntimeError(f"Exported Parquet schema mismatch for {table_name}: {parquet_schema} != {table_schema}")

    row_count, distinct_keys = [
        int(v)
        for v in connection.execute(
            f"SELECT COUNT(*)::BIGINT, COUNT(DISTINCT {key_expr_sql})::BIGINT FROM read_parquet('{path_sql}')"
        ).fetchone()
    ]
    if row_count != distinct_keys:
        raise RuntimeError(f"Exported Parquet {table_name} has duplicate keys: rows={row_count}, distinct={distinct_keys}")
    if expected_rows is not None and row_count != expected_rows:
        raise RuntimeError(f"Exported Parquet {table_name} expected {expected_rows} rows, got {row_count}")

    diff_a = int(
        connection.execute(
            f"SELECT COUNT(*) FROM (SELECT * FROM read_parquet('{path_sql}') EXCEPT ALL SELECT * FROM {table_name})"
        ).fetchone()[0]
    )
    diff_b = int(
        connection.execute(
            f"SELECT COUNT(*) FROM (SELECT * FROM {table_name} EXCEPT ALL SELECT * FROM read_parquet('{path_sql}'))"
        ).fetchone()[0]
    )
    if diff_a != 0 or diff_b != 0:
        raise RuntimeError(f"Exported Parquet {table_name} EXCEPT ALL mismatch: {diff_a}, {diff_b}")

    return {
        "row_count": row_count,
        "file_size_bytes": temp_parquet_path.stat().st_size,
        "schema": table_schema,
    }


def _publish_staged_outputs(staged_pairs: list[tuple[Path, Path]]) -> None:
    backups: list[tuple[Path, Path]] = []
    replaced: list[Path] = []
    try:
        for temp_path, final_path in staged_pairs:
            if final_path.exists():
                backup_path = final_path.with_name(f".{final_path.name}.bak.{uuid.uuid4().hex}")
                os.replace(final_path, backup_path)
                backups.append((backup_path, final_path))
            os.replace(temp_path, final_path)
            replaced.append(final_path)
    except Exception:
        for final_path in replaced:
            final_path.unlink(missing_ok=True)
        for backup_path, final_path in backups:
            if backup_path.exists():
                os.replace(backup_path, final_path)
        raise
    else:
        for backup_path, _ in backups:
            backup_path.unlink(missing_ok=True)


def run_build(
    data_dir: Path,
    db_path: Path,
    sql_dir: Path,
    memory_limit_mib: int | None,
    threads: int,
    dates: list[date] | None = None,
    fail_before_publish: bool = False,
) -> dict[str, Any]:
    if threads < 1:
        raise ValueError("--threads must be at least 1.")

    resolved_data = data_dir.resolve()
    resolved_db = validate_db_path(resolved_data, db_path)
    metrics_parquet_path = resolved_data / "session_metrics.parquet"
    quality_parquet_path = resolved_data / "data_quality.parquet"

    started = time.perf_counter()
    tracemalloc.start()
    run_token = uuid.uuid4().hex
    temp_db_path = resolved_db.with_name(f".{resolved_db.name}.{run_token}.tmp")
    temp_metrics_path = metrics_parquet_path.with_name(f".{metrics_parquet_path.name}.{run_token}.tmp")
    temp_quality_path = quality_parquet_path.with_name(f".{quality_parquet_path.name}.{run_token}.tmp")
    spill_dir = resolved_data / f".duckdb_tmp_{run_token}"

    try:
        with output_directory_lock(resolved_data):
            resources_before = verify_local_resources(resolved_data, memory_limit_mib)
            inputs = load_and_verify_inputs(resolved_data, dates=dates)
            expected_dates_sorted = sorted(inputs["expected_by_date"])

            normalize_sql = (sql_dir / "normalize_events.sql").read_text(encoding="utf-8")
            sessions_sql = (sql_dir / "build_sessions.sql").read_text(encoding="utf-8")
            journeys_sql = (sql_dir / "build_journeys.sql").read_text(encoding="utf-8")
            aggregates_sql = (sql_dir / "build_aggregates.sql").read_text(encoding="utf-8")

            raw_glob = sql_quote_path(resolved_data / "raw" / "events_*.parquet")
            spill_dir.mkdir(parents=True, exist_ok=True)
            spill_path_sql = sql_quote_path(spill_dir)

            connection = duckdb.connect(str(temp_db_path))
            try:
                connection.execute(f"SET memory_limit = '{resources_before['duckdb_memory_limit_mib']}MB'")
                connection.execute(f"SET threads = {threads}")
                connection.execute(f"SET temp_directory = '{spill_path_sql}'")
                connection.execute(
                    f"CREATE OR REPLACE TEMP VIEW raw_events AS SELECT * FROM read_parquet('{raw_glob}')"
                )
                connection.execute(normalize_sql)
                normalization = reconcile_event_quality(connection, inputs["expected_by_date"])
                exact_days_checked = verify_exact_record_preservation(
                    connection, resolved_data / "raw", inputs["expected_by_date"]
                )
                connection.execute(sessions_sql)
                sessions_summary = reconcile_sessions(connection)
                connection.execute(journeys_sql)
                journeys_summary = reconcile_journeys(connection)
                connection.execute(aggregates_sql)
                aggregates_summary = reconcile_aggregates(connection, expected_dates_sorted)
                metrics_export = export_and_verify_parquet(
                    connection,
                    table_name="session_metrics",
                    order_by_sql="session_day, device, country, medium, customer_type",
                    key_expr_sql="(session_day, device, country, medium, customer_type)",
                    temp_parquet_path=temp_metrics_path,
                )
                quality_export = export_and_verify_parquet(
                    connection,
                    table_name="event_quality_daily",
                    order_by_sql="source_day",
                    key_expr_sql="source_day",
                    temp_parquet_path=temp_quality_path,
                    expected_rows=len(expected_dates_sorted),
                )
            finally:
                connection.close()

            if fail_before_publish:
                raise RuntimeError("Simulated validation failure before output publication.")

            _publish_staged_outputs(
                [
                    (temp_db_path, resolved_db),
                    (temp_metrics_path, metrics_parquet_path),
                    (temp_quality_path, quality_parquet_path),
                ]
            )
            _, available_after = memory_status()
            _, python_peak_memory = tracemalloc.get_traced_memory()

            return {
                "database_path": str(resolved_db),
                "database_size_bytes": resolved_db.stat().st_size,
                "session_metrics_path": str(metrics_parquet_path),
                "session_metrics_size_bytes": metrics_export["file_size_bytes"],
                "data_quality_path": str(quality_parquet_path),
                "data_quality_size_bytes": quality_export["file_size_bytes"],
                "raw_size_bytes": inputs["total_raw_bytes"],
                "threads": threads,
                "duckdb_memory_limit_mib": resources_before["duckdb_memory_limit_mib"],
                "available_memory_before_bytes": resources_before["available_memory_bytes"],
                "available_memory_after_bytes": available_after,
                "python_peak_memory_bytes": python_peak_memory,
                "free_disk_after_bytes": shutil.disk_usage(resolved_data).free,
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "exact_days_checked": exact_days_checked,
                "normalization": normalization,
                "sessions": sessions_summary,
                "journeys": journeys_summary,
                "aggregates": aggregates_summary,
                "exports": {
                    "session_metrics": metrics_export,
                    "data_quality": quality_export,
                },
            }
    finally:
        tracemalloc.stop()
        temp_db_path.unlink(missing_ok=True)
        temp_metrics_path.unlink(missing_ok=True)
        temp_quality_path.unlink(missing_ok=True)
        shutil.rmtree(spill_dir, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build local DuckDB normalized events, customer sessions, and purchasing journeys."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPOSITORY_ROOT / "data",
        help="Directory containing raw Parquet files and extraction manifest.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=None,
        help="Output DuckDB database path (must be a .duckdb file inside --data-dir).",
    )
    parser.add_argument(
        "--memory-limit-mib",
        type=int,
        default=None,
        help="Conservative DuckDB memory limit in MiB (default: auto-bounded <= 256 MiB).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=DEFAULT_THREADS,
        help=f"DuckDB worker threads (default: {DEFAULT_THREADS}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    db_path = args.db_path.resolve() if args.db_path else (data_dir / "cartiglyph.duckdb")
    sql_dir = Path(__file__).resolve().parent / "sql"

    try:
        summary = run_build(
            data_dir=data_dir,
            db_path=db_path,
            sql_dir=sql_dir,
            memory_limit_mib=args.memory_limit_mib,
            threads=args.threads,
        )
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)

    norm_totals = summary["normalization"]["totals"]
    sess_stats = summary["sessions"]["stats"]
    journey_stats = summary["journeys"]["stats"]
    conv_rate = summary["sessions"]["conversion_rate_pct"]
    conv_rate_text = f"{conv_rate:.4f}%" if conv_rate is not None else "N/A"
    ord_rate = summary["journeys"]["ordered_completion_rate_pct"]
    ord_rate_text = f"{ord_rate:.4f}%" if ord_rate is not None else "N/A"
    print(
        f"Normalization complete: days={summary['normalization']['days_verified']}; "
        f"exact_days_checked={summary['exact_days_checked']}; "
        f"source_events={norm_totals['source_events']}; "
        f"normalized_events={norm_totals['normalized_events']}; "
        f"eligible_events={norm_totals['eligible_events']}; "
        f"purchase_events={norm_totals['purchase_events']}"
    )
    print(
        f"Sessions complete: total_sessions={sess_stats['total_sessions']}; "
        f"converted_sessions={sess_stats['converted_sessions']}; "
        f"conversion_rate={conv_rate_text}; "
        f"session_events={sess_stats['sum_event_counts']}; "
        f"session_purchases={sess_stats['sum_purchase_counts']}"
    )
    agg_stats = summary["aggregates"]["stats"]
    print(
        f"Journeys complete: viewed={journey_stats['viewed']}; "
        f"cart={journey_stats['cart']}; "
        f"checkout={journey_stats['checkout']}; "
        f"ordered_purchase={journey_stats['ordered_purchase']}; "
        f"converted_outside_ordered_path={journey_stats['converted_outside_ordered_path']}; "
        f"ordered_completion_rate={ord_rate_text}"
    )
    print(
        f"Aggregates complete: records={agg_stats['record_count']}; "
        f"sessions={agg_stats['sessions']}; "
        f"converted_sessions={agg_stats['converted_sessions']}; "
        f"session_metrics_bytes={summary['session_metrics_size_bytes']}; "
        f"data_quality_bytes={summary['data_quality_size_bytes']}"
    )
    print(
        f"Resources: db_bytes={summary['database_size_bytes']}; "
        f"memory_limit_mib={summary['duckdb_memory_limit_mib']}; "
        f"threads={summary['threads']}; "
        f"avail_mem_before={summary['available_memory_before_bytes']}; "
        f"avail_mem_after={summary['available_memory_after_bytes']}; "
        f"python_peak_mem={summary['python_peak_memory_bytes']}; "
        f"elapsed_seconds={summary['elapsed_seconds']}"
    )


if __name__ == "__main__":
    main()
