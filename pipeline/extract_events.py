from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import tracemalloc
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import quote

import google.auth
import pyarrow as pa
import pyarrow.parquet as pq
from google.auth.transport.requests import AuthorizedSession
from google.cloud import bigquery


DATASET = "bigquery-public-data.ga4_obfuscated_sample_ecommerce"
LOCATION = "US"
START_DATE = date(2020, 11, 1)
END_DATE = date(2021, 1, 31)
SCHEMA_VERSION = "1"
QUERY_VERSION = "1"
MANIFEST_VERSION = 1
SANDBOX_MONTHLY_QUERY_BYTES = 1 << 40
MIB = 1024 * 1024
MINIMUM_QUERY_BYTES = 10 * MIB
VALIDATION_BATCH_SIZE = 50_000
LOCK_DIRECTORY_NAME = ".extract_events.lock"
LOCK_INITIALIZATION_GRACE_SECONDS = 30

PARQUET_SCHEMA = pa.schema(
    [
        pa.field("source_day", pa.string(), nullable=False),
        pa.field("event_date", pa.string()),
        pa.field("event_timestamp", pa.int64()),
        pa.field("event_name", pa.string()),
        pa.field("user_pseudo_id", pa.string()),
        pa.field("session_id", pa.int64()),
        pa.field("session_number", pa.int64()),
        pa.field("device", pa.string()),
        pa.field("country", pa.string()),
        pa.field("medium", pa.string()),
        pa.field("id_conflict", pa.bool_(), nullable=False),
        pa.field("number_conflict", pa.bool_(), nullable=False),
    ]
)

QUERY_TEMPLATE = """
WITH source AS (
  SELECT
    '{suffix}' AS source_day,
    event_date,
    event_timestamp,
    event_name,
    user_pseudo_id,
    device.category AS device,
    geo.country AS country,
    traffic_source.medium AS medium,
    (
      SELECT AS STRUCT
        COUNT(DISTINCT parameter.value.int_value) AS distinct_value_count,
        MIN(parameter.value.int_value) AS parameter_value
      FROM UNNEST(event_params) AS parameter
      WHERE parameter.key = 'ga_session_id'
    ) AS session_id_metadata,
    (
      SELECT AS STRUCT
        COUNT(DISTINCT parameter.value.int_value) AS distinct_value_count,
        MIN(parameter.value.int_value) AS parameter_value
      FROM UNNEST(event_params) AS parameter
      WHERE parameter.key = 'ga_session_number'
    ) AS session_number_metadata
  FROM `{dataset}.events_{suffix}`
)
SELECT
  source_day,
  event_date,
  event_timestamp,
  event_name,
  user_pseudo_id,
  IF(
    session_id_metadata.distinct_value_count = 1,
    session_id_metadata.parameter_value,
    NULL
  ) AS session_id,
  IF(
    session_number_metadata.distinct_value_count = 1,
    session_number_metadata.parameter_value,
    NULL
  ) AS session_number,
  device,
  country,
  medium,
  session_id_metadata.distinct_value_count > 1 AS id_conflict,
  session_number_metadata.distinct_value_count > 1 AS number_conflict,
  COUNT(*) OVER (PARTITION BY event_name) AS source_event_type_count,
  COUNTIF(event_name = 'purchase') OVER () AS source_purchase_count
FROM source
"""


def parse_args() -> argparse.Namespace:
    repository_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Extract daily GA4 sample events to validated local Parquet files."
    )
    parser.add_argument("--project", required=True, help="Google Cloud billing/quota project ID.")
    date_group = parser.add_mutually_exclusive_group(required=True)
    date_group.add_argument(
        "--dates",
        nargs="+",
        metavar="YYYY-MM-DD",
        help="One or more source dates to extract.",
    )
    date_group.add_argument(
        "--all-dates",
        action="store_true",
        help="Extract all published dates from 2020-11-01 through 2021-01-31.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10_000,
        help="Maximum requested result rows per API page (default: 10000).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repository_root / "data",
        help=argparse.SUPPRESS,
    )
    return parser.parse_args()


def selected_dates(args: argparse.Namespace) -> list[date]:
    if args.all_dates:
        dates = []
        current = START_DATE
        while current <= END_DATE:
            dates.append(current)
            current += timedelta(days=1)
        return dates

    dates = []
    for value in args.dates:
        try:
            parsed = date.fromisoformat(value)
        except ValueError as error:
            raise ValueError(f"Invalid date {value!r}; expected YYYY-MM-DD.") from error
        if not START_DATE <= parsed <= END_DATE:
            raise ValueError(
                f"Date {parsed.isoformat()} is outside {START_DATE} through {END_DATE}."
            )
        dates.append(parsed)

    if len(set(dates)) != len(dates):
        raise ValueError("Duplicate dates are not allowed.")
    return dates


def build_query(source_date: date) -> str:
    suffix = source_date.strftime("%Y%m%d")
    return QUERY_TEMPLATE.format(dataset=DATASET, suffix=suffix)


def query_fingerprint() -> str:
    fingerprint_input = "\n".join(
        [QUERY_VERSION, DATASET, QUERY_TEMPLATE, PARQUET_SCHEMA.to_string()]
    )
    return hashlib.sha256(fingerprint_input.encode("utf-8")).hexdigest()


def billing_status_from_gcloud(project: str) -> bool:
    gcloud_path = shutil.which("gcloud") or shutil.which("gcloud.cmd")
    if gcloud_path is None and sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            candidate = (
                Path(local_app_data)
                / "Google"
                / "Cloud SDK"
                / "google-cloud-sdk"
                / "bin"
                / "gcloud.cmd"
            )
            if candidate.is_file():
                gcloud_path = str(candidate)
    if gcloud_path is None:
        raise RuntimeError(
            "Cloud Billing API access failed and the gcloud executable was not found."
        )

    completed = subprocess.run(
        [
            gcloud_path,
            "billing",
            "projects",
            "describe",
            project,
            "--format=json",
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "Could not verify billing through either ADC or the installed gcloud CLI."
        )
    try:
        billing_info = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise RuntimeError("gcloud returned invalid billing information.") from error
    if not isinstance(billing_info.get("billingEnabled"), bool):
        raise RuntimeError("gcloud did not return an explicit billingEnabled value.")
    return billing_info["billingEnabled"]


def verify_billing_disabled(credentials: Any, project: str) -> None:
    session = AuthorizedSession(credentials)
    project_name = quote(project, safe="")
    response = session.get(
        f"https://cloudbilling.googleapis.com/v1/projects/{project_name}/billingInfo",
        timeout=30,
    )
    if response.ok:
        billing_enabled = response.json().get("billingEnabled")
        source = "ADC"
    else:
        billing_enabled = billing_status_from_gcloud(project)
        source = "gcloud fallback"
    if billing_enabled is not False:
        raise RuntimeError(
            "Extraction requires a project with billing explicitly disabled; stopping."
        )
    print(f"Billing verification: disabled ({source})")


def monthly_query_usage(client: bigquery.Client) -> dict[str, int]:
    now = datetime.now(timezone.utc)
    month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    billed_bytes = 0
    processed_bytes = 0
    query_jobs = 0
    active_jobs = 0

    for job in client.list_jobs(all_users=True, min_creation_time=month_start):
        if getattr(job, "job_type", None) != "query":
            continue
        query_jobs += 1
        billed_bytes += int(job.total_bytes_billed or 0)
        processed_bytes += int(job.total_bytes_processed or 0)
        if job.state != "DONE":
            active_jobs += 1

    if active_jobs:
        raise RuntimeError(
            f"Found {active_jobs} active query job(s); remaining free quota is not stable."
        )
    return {
        "query_jobs": query_jobs,
        "processed_bytes": processed_bytes,
        "billed_bytes": billed_bytes,
        "remaining_bytes": max(0, SANDBOX_MONTHLY_QUERY_BYTES - billed_bytes),
    }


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
        values = {}
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            key, value = line.split(":", 1)
            values[key] = int(value.strip().split()[0]) * 1024
        return values["MemTotal"], values.get("MemAvailable", values["MemFree"])
    raise OSError("This platform does not expose supported physical-memory counters.")


def verify_available_memory(batch_size: int) -> dict[str, int]:
    total_memory, available_memory = memory_status()
    minimum_memory = max(256 * MIB, batch_size * 4096)
    if available_memory < minimum_memory:
        raise RuntimeError(
            f"Only {available_memory} bytes of physical memory are available; "
            f"at least {minimum_memory} bytes are required for bounded extraction."
        )
    return {
        "total_memory_bytes": total_memory,
        "available_memory_bytes": available_memory,
        "minimum_memory_bytes": minimum_memory,
    }


def verify_local_resources(output_dir: Path, total_rows: int, batch_size: int) -> dict[str, int]:
    resources = verify_available_memory(batch_size)
    disk_path = output_dir.resolve()
    while not disk_path.exists():
        parent = disk_path.parent
        if parent == disk_path:
            raise OSError(f"Could not find an existing parent for {output_dir}.")
        disk_path = parent

    disk = shutil.disk_usage(disk_path)
    estimated_disk_required = max(256 * MIB, total_rows * 1024)
    if disk.free < estimated_disk_required:
        raise RuntimeError(
            f"Only {disk.free} disk bytes are free; conservative requirement is "
            f"{estimated_disk_required} bytes."
        )
    return {
        **resources,
        "free_disk_bytes": disk.free,
        "estimated_disk_required_bytes": estimated_disk_required,
    }


def process_is_running(process_id: int) -> bool:
    if process_id <= 0:
        return False
    if process_id == os.getpid():
        return True
    if sys.platform == "win32":
        process_query_limited_information = 0x1000
        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.restype = ctypes.c_void_p
        handle = kernel32.OpenProcess(
            process_query_limited_information, False, process_id
        )
        if not handle:
            return False
        kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(process_id, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def recover_stale_lock(lock_directory: Path) -> str:
    owner_path = lock_directory / "owner.json"
    owner = None
    try:
        owner = json.loads(owner_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        pass

    current_host = socket.gethostname()
    if isinstance(owner, dict) and isinstance(owner.get("process_id"), int):
        if owner.get("host") != current_host:
            raise RuntimeError(
                f"Output directory is locked by process {owner['process_id']} on another host."
            )
        if process_is_running(owner["process_id"]):
            raise RuntimeError(
                f"Output directory is locked by active process {owner['process_id']}."
            )
        reason = f"recovered lock from stopped process {owner['process_id']}"
    else:
        age_seconds = time.time() - lock_directory.stat().st_mtime
        if age_seconds < LOCK_INITIALIZATION_GRACE_SECONDS:
            raise RuntimeError("Output-directory lock is still being initialized.")
        reason = "recovered an incomplete stale lock"

    quarantine = lock_directory.with_name(
        f"{lock_directory.name}.stale.{uuid.uuid4().hex}"
    )
    try:
        os.replace(lock_directory, quarantine)
    except FileNotFoundError:
        return "lock disappeared during recovery"
    shutil.rmtree(quarantine)
    return reason


@contextmanager
def output_directory_lock(output_dir: Path) -> Iterator[str | None]:
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_directory = output_dir / LOCK_DIRECTORY_NAME
    owner_path = lock_directory / "owner.json"
    token = uuid.uuid4().hex
    recovery_message = None

    while True:
        try:
            lock_directory.mkdir()
            break
        except FileExistsError:
            recovery_message = recover_stale_lock(lock_directory)

    owner = {
        "process_id": os.getpid(),
        "host": socket.gethostname(),
        "token": token,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    try:
        with owner_path.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(owner, handle, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        yield recovery_message
    finally:
        try:
            current_owner = json.loads(owner_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            current_owner = None
        if current_owner is not None and current_owner.get("token") != token:
            raise RuntimeError("Output lock ownership changed; lock was not removed.")
        try:
            owner_path.unlink(missing_ok=True)
            lock_directory.rmdir()
        except OSError as error:
            raise RuntimeError(f"Could not release output lock: {error}") from error


def load_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {
            "manifest_version": MANIFEST_VERSION,
            "dataset": DATASET,
            "location": LOCATION,
            "days": {},
        }
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Manifest is unreadable: {path}") from error
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        raise RuntimeError("Unsupported extraction manifest version.")
    if manifest.get("dataset") != DATASET or manifest.get("location") != LOCATION:
        raise RuntimeError("Manifest source dataset or location does not match this pipeline.")
    if not isinstance(manifest.get("days"), dict):
        raise RuntimeError("Manifest days value is invalid.")
    return manifest


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary_path.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def file_checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def event_name_key(value: str | None) -> str:
    return value if value is not None else "<NULL>"


def validate_parquet(
    path: Path,
    expected_rows: int,
    expected_source_day: str,
    expected_checksum: str | None = None,
) -> tuple[bool, str, dict[str, Any] | None]:
    if not path.is_file():
        return False, "Parquet file is missing", None
    try:
        checksum = file_checksum(path)
        if expected_checksum is not None and checksum != expected_checksum:
            return False, "Parquet checksum does not match the manifest", None

        parquet_file = pq.ParquetFile(path)
        if not parquet_file.schema_arrow.equals(PARQUET_SCHEMA, check_metadata=False):
            return False, "Parquet schema does not match schema version 1", None
        if parquet_file.metadata.num_rows != expected_rows:
            return False, "Parquet metadata row count does not match source metadata", None

        event_counts: Counter[str] = Counter()
        readable_rows = 0
        for batch in parquet_file.iter_batches(batch_size=VALIDATION_BATCH_SIZE):
            if not batch.schema.equals(PARQUET_SCHEMA, check_metadata=False):
                return False, "Parquet batch schema is inconsistent", None
            batch.validate(full=True)
            for field, column in zip(PARQUET_SCHEMA, batch.columns):
                if not field.nullable and column.null_count:
                    return False, f"Non-null column {field.name} contains null values", None

            source_days = batch.column(PARQUET_SCHEMA.get_field_index("source_day")).to_pylist()
            if any(value != expected_source_day for value in source_days):
                return False, "Parquet contains an incorrect source_day value", None
            event_names = batch.column(PARQUET_SCHEMA.get_field_index("event_name")).to_pylist()
            event_counts.update(event_name_key(value) for value in event_names)
            readable_rows += batch.num_rows

        if readable_rows != expected_rows:
            return False, "Readable Parquet row count does not match source metadata", None

        result = {
            "row_count": readable_rows,
            "checksum": checksum,
            "file_size_bytes": path.stat().st_size,
            "event_type_counts": dict(sorted(event_counts.items())),
            "purchase_count": event_counts.get("purchase", 0),
        }
        return True, "valid", result
    except (OSError, ValueError, pa.ArrowException) as error:
        return False, f"Parquet validation failed: {error}", None


def cleanup_stale_temporary_files(raw_dir: Path, suffix: str) -> int:
    removed = 0
    for path in raw_dir.glob(f".events_{suffix}.parquet.*.tmp"):
        path.unlink()
        removed += 1
    return removed


def completed_day_is_valid(
    entry: dict[str, Any] | None,
    final_path: Path,
    source_date: date,
    source_rows: int,
    fingerprint: str,
) -> tuple[bool, str, dict[str, Any] | None]:
    if not entry:
        return False, "manifest entry is missing", None
    expected_values = {
        "completion_status": "complete",
        "source_date": source_date.isoformat(),
        "source_row_count": source_rows,
        "extracted_row_count": source_rows,
        "query_fingerprint": fingerprint,
        "schema_version": SCHEMA_VERSION,
    }
    for key, expected_value in expected_values.items():
        if entry.get(key) != expected_value:
            return False, f"manifest {key} differs", None
    if not isinstance(entry.get("file_checksum"), str):
        return False, "manifest checksum is missing", None

    valid, reason, validation = validate_parquet(
        final_path,
        expected_rows=source_rows,
        expected_source_day=source_date.strftime("%Y%m%d"),
        expected_checksum=entry["file_checksum"],
    )
    if not valid or validation is None:
        return False, reason, None
    if validation["event_type_counts"] != entry.get("event_type_counts"):
        return False, "Parquet event counts differ from the manifest", None
    if validation["purchase_count"] != entry.get("purchase_count"):
        return False, "Parquet purchase count differs from the manifest", None
    return True, "valid", validation


def source_table_metadata(client: bigquery.Client, source_date: date) -> dict[str, Any]:
    suffix = source_date.strftime("%Y%m%d")
    table = client.get_table(f"{DATASET}.events_{suffix}")
    if table.location.upper() != LOCATION:
        raise RuntimeError(
            f"Table events_{suffix} is in {table.location}, not required location {LOCATION}."
        )
    return {"source_date": source_date, "suffix": suffix, "row_count": int(table.num_rows)}


def dry_run_plan(client: bigquery.Client, metadata: dict[str, Any]) -> dict[str, Any]:
    query = build_query(metadata["source_date"])
    configuration = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
    job = client.query(query, job_config=configuration, location=LOCATION)
    processed_bytes = int(job.total_bytes_processed or 0)
    return {
        **metadata,
        "query": query,
        "dry_run_bytes": processed_bytes,
        "maximum_bytes_billed": max(
            MINIMUM_QUERY_BYTES,
            ((processed_bytes + MIB - 1) // MIB) * MIB,
        ),
    }


def write_query_results(
    result: Any,
    temporary_path: Path,
    source_rows: int,
    batch_size: int,
) -> dict[str, Any]:
    extracted_rows = 0
    local_event_counts: Counter[str] = Counter()
    source_event_counts: dict[str, int] = {}
    source_purchase_count: int | None = None

    with pq.ParquetWriter(
        temporary_path,
        PARQUET_SCHEMA,
        compression="zstd",
        use_dictionary=True,
        write_statistics=True,
    ) as writer:
        for page in result.pages:
            rows = list(page)
            if not rows:
                continue

            for row in rows:
                event_key = event_name_key(row["event_name"])
                local_event_counts[event_key] += 1
                source_count = int(row["source_event_type_count"])
                previous_count = source_event_counts.setdefault(event_key, source_count)
                if previous_count != source_count:
                    raise RuntimeError("Inconsistent source event-type window count.")
                purchase_count = int(row["source_purchase_count"])
                if source_purchase_count is None:
                    source_purchase_count = purchase_count
                elif source_purchase_count != purchase_count:
                    raise RuntimeError("Inconsistent source purchase window count.")

            columns = {
                field.name: [row[field.name] for row in rows]
                for field in PARQUET_SCHEMA
            }
            table = pa.Table.from_pydict(columns, schema=PARQUET_SCHEMA)
            writer.write_table(table, row_group_size=batch_size)
            extracted_rows += table.num_rows

    source_purchase_count = source_purchase_count or 0
    if extracted_rows != source_rows:
        raise RuntimeError(
            f"Extracted {extracted_rows} rows but source metadata reports {source_rows}."
        )
    if dict(local_event_counts) != source_event_counts:
        raise RuntimeError("Extracted event-type counts do not match source-side counts.")
    if local_event_counts.get("purchase", 0) != source_purchase_count:
        raise RuntimeError("Extracted purchase count does not match the source-side count.")
    return {
        "row_count": extracted_rows,
        "event_type_counts": dict(sorted(source_event_counts.items())),
        "purchase_count": source_purchase_count,
    }


def execute_day(
    client: bigquery.Client,
    plan: dict[str, Any],
    raw_dir: Path,
    manifest_path: Path,
    manifest: dict[str, Any],
    fingerprint: str,
    batch_size: int,
) -> dict[str, Any]:
    source_date = plan["source_date"]
    suffix = plan["suffix"]
    source_rows = plan["row_count"]
    final_path = raw_dir / f"events_{suffix}.parquet"
    temporary_path = raw_dir / f".events_{suffix}.parquet.{uuid.uuid4().hex}.tmp"
    started = time.perf_counter()
    job = None

    day_memory = verify_available_memory(batch_size)
    entry = {
        "source_date": source_date.isoformat(),
        "source_row_count": source_rows,
        "extracted_row_count": 0,
        "processed_bytes": 0,
        "billed_bytes": 0,
        "query_version": QUERY_VERSION,
        "query_fingerprint": fingerprint,
        "schema_version": SCHEMA_VERSION,
        "file_checksum": None,
        "completion_status": "incomplete",
        "available_memory_before_bytes": day_memory["available_memory_bytes"],
    }
    manifest["days"][suffix] = entry
    write_manifest(manifest_path, manifest)

    try:
        usage = monthly_query_usage(client)
        if plan["maximum_bytes_billed"] > usage["remaining_bytes"]:
            raise RuntimeError(
                f"Day {source_date} requires up to {plan['maximum_bytes_billed']} billed bytes, "
                f"but only {usage['remaining_bytes']} conservatively remain."
            )

        configuration = bigquery.QueryJobConfig(
            use_query_cache=False,
            maximum_bytes_billed=plan["maximum_bytes_billed"],
        )
        job = client.query(plan["query"], job_config=configuration, location=LOCATION)
        result = job.result(page_size=batch_size)
        extracted = write_query_results(result, temporary_path, source_rows, batch_size)

        valid, reason, validation = validate_parquet(
            temporary_path,
            expected_rows=source_rows,
            expected_source_day=suffix,
        )
        if not valid or validation is None:
            raise RuntimeError(reason)
        if validation["event_type_counts"] != extracted["event_type_counts"]:
            raise RuntimeError("Written Parquet event counts do not match source-side counts.")
        if validation["purchase_count"] != extracted["purchase_count"]:
            raise RuntimeError("Written Parquet purchase count does not match source-side count.")

        os.replace(temporary_path, final_path)
        elapsed_seconds = time.perf_counter() - started
        entry.update(
            {
                "extracted_row_count": validation["row_count"],
                "processed_bytes": int(job.total_bytes_processed or 0),
                "billed_bytes": int(job.total_bytes_billed or 0),
                "file_checksum": validation["checksum"],
                "file_size_bytes": validation["file_size_bytes"],
                "event_type_counts": validation["event_type_counts"],
                "purchase_count": validation["purchase_count"],
                "completion_status": "complete",
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "elapsed_seconds": round(elapsed_seconds, 3),
            }
        )
        manifest["days"][suffix] = entry
        write_manifest(manifest_path, manifest)
        return {
            "source_date": source_date.isoformat(),
            "status": "extracted",
            "source_row_count": source_rows,
            "extracted_row_count": validation["row_count"],
            "processed_bytes": entry["processed_bytes"],
            "billed_bytes": entry["billed_bytes"],
            "file_size_bytes": entry["file_size_bytes"],
            "elapsed_seconds": entry["elapsed_seconds"],
        }
    except Exception as error:
        temporary_path.unlink(missing_ok=True)
        entry.update(
            {
                "processed_bytes": int(job.total_bytes_processed or 0) if job else 0,
                "billed_bytes": int(job.total_bytes_billed or 0) if job else 0,
                "completion_status": "failed",
                "error": str(error),
            }
        )
        manifest["days"][suffix] = entry
        write_manifest(manifest_path, manifest)
        raise


def run_extraction(
    args: argparse.Namespace,
    dates: list[date],
    run_started: float,
) -> dict[str, Any]:
    credentials, default_project = google.auth.default(
        scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )
    verify_billing_disabled(credentials, args.project)
    client = bigquery.Client(
        project=args.project,
        credentials=credentials,
        location=LOCATION,
    )

    usage_before = monthly_query_usage(client)
    metadata = [source_table_metadata(client, source_date) for source_date in dates]
    total_source_rows = sum(item["row_count"] for item in metadata)
    resources_before = verify_local_resources(
        args.output_dir, total_source_rows, args.batch_size
    )

    raw_dir = args.output_dir / "raw"
    manifest_path = args.output_dir / "extraction_manifest.json"
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(manifest_path)
    fingerprint = query_fingerprint()

    results = []
    pending_metadata = []
    for item in metadata:
        suffix = item["suffix"]
        removed_temporary_files = cleanup_stale_temporary_files(raw_dir, suffix)
        entry = manifest["days"].get(suffix)
        valid, reason, validation = completed_day_is_valid(
            entry,
            raw_dir / f"events_{suffix}.parquet",
            item["source_date"],
            item["row_count"],
            fingerprint,
        )
        if valid and validation is not None:
            results.append(
                {
                    "source_date": item["source_date"].isoformat(),
                    "status": "skipped",
                    "source_row_count": item["row_count"],
                    "extracted_row_count": validation["row_count"],
                    "processed_bytes": 0,
                    "billed_bytes": 0,
                    "file_size_bytes": validation["file_size_bytes"],
                    "elapsed_seconds": 0,
                    "stale_temporary_files_removed": removed_temporary_files,
                }
            )
        else:
            print(f"{item['source_date']}: extraction required ({reason})")
            pending_metadata.append(item)

    plans = [dry_run_plan(client, item) for item in pending_metadata]
    planned_billed_bytes = sum(plan["maximum_bytes_billed"] for plan in plans)
    if planned_billed_bytes > usage_before["remaining_bytes"]:
        raise RuntimeError(
            f"Pending extraction requires up to {planned_billed_bytes} billed bytes, "
            f"but only {usage_before['remaining_bytes']} conservatively remain."
        )

    for plan in plans:
        print(
            f"{plan['source_date']}: dry run {plan['dry_run_bytes']} bytes; "
            f"cap {plan['maximum_bytes_billed']} bytes"
        )
        results.append(
            execute_day(
                client,
                plan,
                raw_dir,
                manifest_path,
                manifest,
                fingerprint,
                args.batch_size,
            )
        )

    results.sort(key=lambda item: item["source_date"])
    usage_after = monthly_query_usage(client)
    total_memory_after, available_memory_after = memory_status()
    _, python_peak_memory = tracemalloc.get_traced_memory()
    return {
        "project": args.project,
        "adc_default_project_matches": default_project == args.project,
        "source_row_count": total_source_rows,
        "usage_before": usage_before,
        "usage_after": usage_after,
        "resources_before": resources_before,
        "total_memory_after_bytes": total_memory_after,
        "available_memory_after_bytes": available_memory_after,
        "python_peak_memory_bytes": python_peak_memory,
        "free_disk_after_bytes": shutil.disk_usage(args.output_dir).free,
        "run_elapsed_seconds": round(time.perf_counter() - run_started, 3),
        "days": results,
    }


def run() -> dict[str, Any]:
    args = parse_args()
    if not 100 <= args.batch_size <= 100_000:
        raise ValueError("--batch-size must be between 100 and 100000.")

    dates = selected_dates(args)
    run_started = time.perf_counter()
    tracemalloc.start()
    try:
        with output_directory_lock(args.output_dir) as recovered_lock:
            if recovered_lock:
                print(f"Lock recovery: {recovered_lock}")
            return run_extraction(args, dates, run_started)
    finally:
        tracemalloc.stop()


def print_summary(summary: dict[str, Any]) -> None:
    for day in summary["days"]:
        print(
            f"{day['source_date']}: {day['status']}; "
            f"source_rows={day['source_row_count']}; "
            f"extracted_rows={day['extracted_row_count']}; "
            f"processed_bytes={day['processed_bytes']}; "
            f"billed_bytes={day['billed_bytes']}; "
            f"file_size_bytes={day['file_size_bytes']}; "
            f"elapsed_seconds={day['elapsed_seconds']}"
        )
    processed_bytes = sum(day["processed_bytes"] for day in summary["days"])
    billed_bytes = sum(day["billed_bytes"] for day in summary["days"])
    print(
        f"Run complete: days={len(summary['days'])}; "
        f"source_rows={summary['source_row_count']}; "
        f"processed_bytes={processed_bytes}; billed_bytes={billed_bytes}; "
        f"runtime_seconds={summary['run_elapsed_seconds']}; "
        f"available_memory_before_bytes="
        f"{summary['resources_before']['available_memory_bytes']}; "
        f"available_memory_after_bytes={summary['available_memory_after_bytes']}; "
        f"python_peak_memory_bytes={summary['python_peak_memory_bytes']}"
    )


def main() -> None:
    try:
        summary = run()
    except KeyboardInterrupt:
        print("Extraction interrupted; temporary output was not finalized.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
    print_summary(summary)


if __name__ == "__main__":
    main()
