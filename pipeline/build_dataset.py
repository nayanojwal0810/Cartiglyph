from __future__ import annotations

import argparse
import ctypes
import json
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


DATASET = "bigquery-public-data.ga4_obfuscated_sample_ecommerce"
LOCATION = "US"
START_DATE = date(2020, 11, 1)
END_DATE = date(2021, 1, 31)
MANIFEST_VERSION = 1
MIB = 1024 * 1024
MINIMUM_AVAILABLE_MEMORY_BYTES = 256 * MIB
MINIMUM_FREE_DISK_BYTES = 1024 * MIB
DEFAULT_MEMORY_LIMIT_MIB = 256
MAXIMUM_MEMORY_LIMIT_MIB = 512
DEFAULT_THREADS = 1


def expected_dates() -> list[date]:
    dates: list[date] = []
    current = START_DATE
    while current <= END_DATE:
        dates.append(current)
        current += timedelta(days=1)
    return dates


def memory_status() -> tuple[int, int]:
    if sys.platform == "win32":
        class WindowsMemoryStatus(ctypes.Structure):
            _fields_ = [
                ("length", ctypes.c_ulong),
                ("memory_load", ctypes.c_ulong),
                ("total_physical", ctypes.c_ulonglong),
                ("available_physical", ctypes.c_ulonglong),
                ("total_page_file", ctypes.c_ulonglong),
                ("available_page_file", ctypes.c_ulonglong),
                ("total_virtual", ctypes.c_ulonglong),
                ("available_virtual", ctypes.c_ulonglong),
                ("available_extended_virtual", ctypes.c_ulonglong),
            ]

        status = WindowsMemoryStatus()
        status.length = ctypes.sizeof(status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("Could not read Windows memory status.")
        return int(status.total_physical), int(status.available_physical)

    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        values: dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            key, value = line.split(":", 1)
            values[key] = int(value.strip().split()[0]) * 1024
        return values["MemTotal"], values.get("MemAvailable", values["MemFree"])
    raise OSError("This platform does not expose supported physical-memory counters.")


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
        # Stay conservative when free RAM is tight so DuckDB spills rather than oversubscribing.
        memory_limit_mib = min(DEFAULT_MEMORY_LIMIT_MIB, max(128, available_mib // 2))

    return {
        "total_memory_bytes": total_memory,
        "available_memory_bytes": available_memory,
        "free_disk_bytes": free_disk,
        "duckdb_memory_limit_mib": memory_limit_mib,
    }


def load_and_verify_inputs(data_dir: Path) -> dict[str, Any]:
    manifest_path = data_dir / "extraction_manifest.json"
    raw_dir = data_dir / "raw"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Extraction manifest not found: {manifest_path}")
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw Parquet directory not found: {raw_dir}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        raise RuntimeError("Unsupported extraction manifest version.")
    if manifest.get("dataset") != DATASET or manifest.get("location") != LOCATION:
        raise RuntimeError("Manifest dataset or location does not match expected source.")

    days = manifest.get("days")
    if not isinstance(days, dict):
        raise RuntimeError("Manifest days section is invalid.")

    dates = expected_dates()
    expected_suffixes = {dt.strftime("%Y%m%d") for dt in dates}
    extra_suffixes = sorted(set(days) - expected_suffixes)
    if extra_suffixes:
        raise RuntimeError(f"Manifest contains unexpected dates: {extra_suffixes}")

    actual_files = sorted(path.name for path in raw_dir.iterdir())
    expected_files = sorted(f"events_{suffix}.parquet" for suffix in expected_suffixes)
    if actual_files != expected_files:
        raise RuntimeError("Raw directory files do not match the expected 92 daily Parquet files.")

    expected_by_date: dict[date, dict[str, int]] = {}
    total_source_rows = 0
    total_purchase_events = 0
    total_raw_bytes = 0

    for dt in dates:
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

        parquet_path = raw_dir / f"events_{suffix}.parquet"
        actual_size = parquet_path.stat().st_size
        if actual_size != int(entry["file_size_bytes"]):
            raise RuntimeError(f"Parquet file size mismatch for {parquet_path.name}.")

        purchase_count = int(entry["purchase_count"])
        expected_by_date[dt] = {
            "source_row_count": source_rows,
            "purchase_count": purchase_count,
            "file_size_bytes": actual_size,
        }
        total_source_rows += source_rows
        total_purchase_events += purchase_count
        total_raw_bytes += actual_size

    return {
        "dates": dates,
        "expected_by_date": expected_by_date,
        "total_source_rows": total_source_rows,
        "total_purchase_events": total_purchase_events,
        "total_raw_bytes": total_raw_bytes,
    }


def reconcile_event_quality(
    connection: duckdb.DuckDBPyConnection,
    expected_by_date: dict[date, dict[str, int]],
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
            f"Normalized daily summary dates ({len(observed_dates)}) do not match expected 92 dates."
        )

    totals: dict[str, int] = {name: 0 for name in columns if name != "source_day"}

    for record in daily_records:
        day = record["source_day"]
        expected = expected_by_date[day]

        if record["source_events"] != expected["source_row_count"]:
            raise RuntimeError(f"Row count mismatch on {day}: {record['source_events']} != {expected['source_row_count']}")
        if record["source_events"] != record["normalized_events"]:
            raise RuntimeError(f"Source/normalized mismatch on {day}.")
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
        if record["purchase_events"] != expected["purchase_count"]:
            raise RuntimeError(
                f"Purchase count mismatch on {day}: {record['purchase_events']} != {expected['purchase_count']}"
            )
        if record["purchase_events"] != record["eligible_purchase_events"] + record["unassignable_purchase_events"]:
            raise RuntimeError(f"Purchase accounting mismatch on {day}.")

        for key in totals:
            totals[key] += int(record[key])

    normalized_table_count = int(
        connection.execute("SELECT COUNT(*) FROM normalized_events").fetchone()[0]
    )
    if normalized_table_count != totals["normalized_events"]:
        raise RuntimeError(
            f"normalized_events count ({normalized_table_count}) differs from daily summary ({totals['normalized_events']})."
        )

    if totals["source_events"] != totals["normalized_events"]:
        raise RuntimeError("Dataset source_events != normalized_events.")
    if totals["normalized_events"] != totals["eligible_events"] + totals["unassigned_events"]:
        raise RuntimeError("Dataset eligibility identity failed.")
    total_exclusions = (
        totals["excluded_invalid_user_id"]
        + totals["excluded_conflicting_session_id"]
        + totals["excluded_invalid_session_id"]
    )
    if totals["unassigned_events"] != total_exclusions:
        raise RuntimeError("Dataset exclusion identity failed.")
    if totals["purchase_events"] != totals["eligible_purchase_events"] + totals["unassignable_purchase_events"]:
        raise RuntimeError("Dataset purchase identity failed.")

    return {
        "days_verified": len(daily_records),
        "totals": totals,
    }


def sql_quote_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def run_normalization(
    data_dir: Path,
    db_path: Path,
    sql_path: Path,
    memory_limit_mib: int | None,
    threads: int,
) -> dict[str, Any]:
    if threads < 1:
        raise ValueError("--threads must be at least 1.")

    started = time.perf_counter()
    tracemalloc.start()
    temp_db_path = db_path.with_name(f".{db_path.name}.{uuid.uuid4().hex}.tmp")
    spill_dir = data_dir / f".duckdb_tmp_{uuid.uuid4().hex}"

    try:
        resources_before = verify_local_resources(data_dir, memory_limit_mib)
        inputs = load_and_verify_inputs(data_dir)
        normalize_sql = sql_path.read_text(encoding="utf-8")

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
            reconciliation = reconcile_event_quality(connection, inputs["expected_by_date"])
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
            **reconciliation,
        }
    finally:
        tracemalloc.stop()
        temp_db_path.unlink(missing_ok=True)
        shutil.rmtree(spill_dir, ignore_errors=True)


def parse_args() -> argparse.Namespace:
    repository_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Run local DuckDB event normalization and quality accounting."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=repository_root / "data",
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
    sql_path = Path(__file__).resolve().parent / "sql" / "normalize_events.sql"

    try:
        summary = run_normalization(
            data_dir=data_dir,
            db_path=db_path,
            sql_path=sql_path,
            memory_limit_mib=args.memory_limit_mib,
            threads=args.threads,
        )
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)

    totals = summary["totals"]
    print(
        f"Normalization complete: days={summary['days_verified']}; "
        f"source_events={totals['source_events']}; "
        f"normalized_events={totals['normalized_events']}; "
        f"eligible_events={totals['eligible_events']}; "
        f"unassigned_events={totals['unassigned_events']}; "
        f"purchase_events={totals['purchase_events']}; "
        f"unassignable_purchases={totals['unassignable_purchase_events']}"
    )
    print(
        f"Quality totals: unknown_device={totals['unknown_device_events']}; "
        f"unknown_country={totals['unknown_country_events']}; "
        f"unknown_medium={totals['unknown_medium_events']}; "
        f"invalid_ts={totals['invalid_timestamp_events']}; "
        f"invalid_event_date={totals['invalid_event_date_events']}; "
        f"date_mismatch={totals['date_mismatch_events']}"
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
