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
    load_manifest,
    memory_status,
    output_directory_lock,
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
        # Keep DuckDB memory conservative so it spills safely instead of oversubscribing RAM.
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
    rows = connection.execute(
        """
        SELECT
            source_day,
            source_events,
            normalized_events,
            eligible_events,
            unassigned_events,
            eligible_reason_events,
            excluded_invalid_user_id,
            excluded_conflicting_session_id,
            excluded_invalid_session_id,
            invalid_user_id_events,
            invalid_session_id_events,
            conflicting_session_id_events,
            invalid_session_number_events,
            conflicting_session_number_events,
            invalid_timestamp_events,
            invalid_event_date_events,
            date_mismatch_events,
            unknown_device_events,
            unknown_country_events,
            unknown_medium_events,
            source_purchase_events,
            purchase_events,
            eligible_purchase_events,
            unassignable_purchase_events
        FROM event_quality_daily
        ORDER BY source_day
        """
    ).fetchall()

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

    raw_table_count = int(connection.execute("SELECT COUNT(*) FROM raw_events").fetchone()[0])
    normalized_table_count = int(connection.execute("SELECT COUNT(*) FROM normalized_events").fetchone()[0])
    if raw_table_count != totals["source_events"] or normalized_table_count != totals["normalized_events"]:
        raise RuntimeError(
            f"Table count mismatch: raw={raw_table_count}, normalized={normalized_table_count}, summary={totals['normalized_events']}."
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

    return {
        "days_verified": len(daily_records),
        "totals": totals,
    }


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
        connection.execute(
            f"SELECT COUNT(*) FROM ({raw_select} EXCEPT ALL {norm_select})",
            [day],
        ).fetchone()[0]
    )
    norm_minus_raw = int(
        connection.execute(
            f"SELECT COUNT(*) FROM ({norm_select} EXCEPT ALL {raw_select})",
            [day],
        ).fetchone()[0]
    )
    return raw_minus_norm, norm_minus_raw


def verify_exact_record_preservation(
    connection: duckdb.DuckDBPyConnection,
    raw_dir: Path,
    expected_by_date: dict[date, dict[str, Any]],
) -> int:
    days_checked = 0
    for day in sorted(expected_by_date):
        suffix = day.strftime("%Y%m%d")
        raw_file_sql = sql_quote_path(raw_dir / f"events_{suffix}.parquet")
        try:
            diff_a, diff_b = _count_except_all(connection, raw_file_sql, day, bucket=None)
        except duckdb.OutOfMemoryException:
            diff_a = 0
            diff_b = 0
            for bucket in range(PARTITION_BUCKETS):
                part_a, part_b = _count_except_all(connection, raw_file_sql, day, bucket=bucket)
                diff_a += part_a
                diff_b += part_b

        if diff_a != 0 or diff_b != 0:
            raise RuntimeError(
                f"Exact EXCEPT ALL record mismatch on {day}: raw_minus_norm={diff_a}, norm_minus_raw={diff_b}"
            )
        days_checked += 1
    return days_checked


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
            COUNT(*) FILTER (WHERE has_session_number_param_conflict)::BIGINT AS session_number_param_conflict_sessions,
            COUNT(*) FILTER (WHERE has_multiple_session_numbers)::BIGINT AS multiple_session_number_sessions,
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

    if stats["null_keys"] != 0:
        raise RuntimeError("sessions table contains NULL composite session keys.")
    if stats["total_sessions"] != stats["distinct_keys"]:
        raise RuntimeError("sessions table composite keys are not unique.")
    if stats["conversion_flag_mismatches"] != 0:
        raise RuntimeError("sessions converted flag disagrees with purchase_count.")
    if stats["converted_sessions"] > stats["total_sessions"]:
        raise RuntimeError("converted_sessions exceeds total_sessions.")
    if stats["invalid_customer_types"] != 0:
        raise RuntimeError("sessions table contains invalid customer_type values.")
    if stats["null_categories"] != 0:
        raise RuntimeError("sessions table contains NULL category values.")
    if stats["cross_day_mismatches"] != 0:
        raise RuntimeError("sessions cross-day indicators are inconsistent with session dates.")
    if stats["untimed_flag_mismatches"] != 0:
        raise RuntimeError("is_untimed_session disagrees with has_invalid_timestamp.")
    if stats["sn_conflict_mismatches"] != 0:
        raise RuntimeError("has_session_number_conflict disagrees with component flags.")

    independent = connection.execute(
        """
        SELECT
            COUNT(*)::BIGINT AS eligible_events,
            COUNT(DISTINCT (user_pseudo_id, session_id))::BIGINT AS distinct_sessions,
            COUNT(*) FILTER (WHERE is_purchase)::BIGINT AS eligible_purchases,
            COUNT(DISTINCT CASE WHEN is_purchase THEN (user_pseudo_id, session_id) END)::BIGINT AS converted_sessions
        FROM normalized_events
        WHERE is_eligible
        """
    ).fetchone()
    ind_events, ind_sessions, ind_purchases, ind_converted = [int(v) for v in independent]

    if stats["total_sessions"] != ind_sessions:
        raise RuntimeError(f"Session count mismatch: {stats['total_sessions']} != {ind_sessions}")
    if stats["sum_event_counts"] != ind_events:
        raise RuntimeError(f"Session event count mismatch: {stats['sum_event_counts']} != {ind_events}")
    if stats["sum_purchase_counts"] != ind_purchases:
        raise RuntimeError(f"Session purchase count mismatch: {stats['sum_purchase_counts']} != {ind_purchases}")
    if stats["converted_sessions"] != ind_converted:
        raise RuntimeError(f"Converted session mismatch: {stats['converted_sessions']} != {ind_converted}")

    date_mismatches = int(
        connection.execute(
            """
            WITH expected_dates_per_session AS (
                SELECT
                    user_pseudo_id,
                    session_id,
                    MIN(source_day) AS min_day,
                    MAX(source_day) AS max_day
                FROM normalized_events
                WHERE is_eligible
                GROUP BY user_pseudo_id, session_id
            )
            SELECT COUNT(*)
            FROM sessions AS s
            FULL OUTER JOIN expected_dates_per_session AS e
                ON s.user_pseudo_id = e.user_pseudo_id AND s.session_id = e.session_id
            WHERE s.session_day IS DISTINCT FROM e.min_day
               OR s.latest_source_day IS DISTINCT FROM e.max_day
            """
        ).fetchone()[0]
    )
    if date_mismatches != 0:
        raise RuntimeError(f"Session earliest/latest date mismatch count: {date_mismatches}")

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


def run_build(
    data_dir: Path,
    db_path: Path,
    sql_dir: Path,
    memory_limit_mib: int | None,
    threads: int,
    dates: list[date] | None = None,
) -> dict[str, Any]:
    if threads < 1:
        raise ValueError("--threads must be at least 1.")

    started = time.perf_counter()
    tracemalloc.start()
    temp_db_path = db_path.with_name(f".{db_path.name}.{uuid.uuid4().hex}.tmp")
    spill_dir = data_dir / f".duckdb_tmp_{uuid.uuid4().hex}"

    try:
        with output_directory_lock(data_dir):
            resources_before = verify_local_resources(data_dir, memory_limit_mib)
            inputs = load_and_verify_inputs(data_dir, dates=dates)

            normalize_sql = (sql_dir / "normalize_events.sql").read_text(encoding="utf-8")
            sessions_sql = (sql_dir / "build_sessions.sql").read_text(encoding="utf-8")

            raw_glob = sql_quote_path(data_dir / "raw" / "events_*.parquet")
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
                    connection, data_dir / "raw", inputs["expected_by_date"]
                )
                connection.execute(sessions_sql)
                sessions_summary = reconcile_sessions(connection)
            finally:
                connection.close()

            os.replace(temp_db_path, db_path)
            _, available_after = memory_status()
            _, python_peak_memory = tracemalloc.get_traced_memory()

            return {
                "database_path": str(db_path),
                "database_size_bytes": db_path.stat().st_size,
                "raw_size_bytes": inputs["total_raw_bytes"],
                "threads": threads,
                "duckdb_memory_limit_mib": resources_before["duckdb_memory_limit_mib"],
                "available_memory_before_bytes": resources_before["available_memory_bytes"],
                "available_memory_after_bytes": available_after,
                "python_peak_memory_bytes": python_peak_memory,
                "free_disk_after_bytes": shutil.disk_usage(data_dir.resolve()).free,
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "exact_days_checked": exact_days_checked,
                "normalization": normalization,
                "sessions": sessions_summary,
            }
    finally:
        tracemalloc.stop()
        temp_db_path.unlink(missing_ok=True)
        shutil.rmtree(spill_dir, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build local DuckDB normalized events and customer sessions."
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
        help="Output DuckDB database path (defaults to <data-dir>/cartiglyph.duckdb).",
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
    conv_rate = summary["sessions"]["conversion_rate_pct"]
    conv_rate_text = f"{conv_rate:.4f}%" if conv_rate is not None else "N/A"
    print(
        f"Normalization complete: days={summary['normalization']['days_verified']}; "
        f"exact_days_checked={summary['exact_days_checked']}; "
        f"source_events={norm_totals['source_events']}; "
        f"normalized_events={norm_totals['normalized_events']}; "
        f"eligible_events={norm_totals['eligible_events']}; "
        f"unassigned_events={norm_totals['unassigned_events']}; "
        f"purchase_events={norm_totals['purchase_events']}"
    )
    print(
        f"Sessions complete: total_sessions={sess_stats['total_sessions']}; "
        f"converted_sessions={sess_stats['converted_sessions']}; "
        f"non_converted_sessions={sess_stats['non_converted_sessions']}; "
        f"conversion_rate={conv_rate_text}; "
        f"session_events={sess_stats['sum_event_counts']}; "
        f"session_purchases={sess_stats['sum_purchase_counts']}; "
        f"repeated_purchase_sessions={sess_stats['repeated_purchase_sessions']}"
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
