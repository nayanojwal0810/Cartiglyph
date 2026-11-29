from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline.build_dataset import (
    load_and_verify_inputs,
    reconcile_sessions,
    run_build,
    sql_quote_path,
)
from pipeline.extract_events import PARQUET_SCHEMA, file_checksum


SQL_DIR = Path(__file__).resolve().parents[1] / "pipeline" / "sql"
NORMALIZE_SQL_PATH = SQL_DIR / "normalize_events.sql"
SESSIONS_SQL_PATH = SQL_DIR / "build_sessions.sql"


def run_sql_pipeline(
    rows: list[dict[str, object]],
    tmp_path: Path,
    include_sessions: bool = False,
) -> duckdb.DuckDBPyConnection:
    parquet_path = tmp_path / "synthetic_events.parquet"
    columns = {field.name: [row[field.name] for row in rows] for field in PARQUET_SCHEMA}
    table = pa.Table.from_pydict(columns, schema=PARQUET_SCHEMA)
    pq.write_table(table, parquet_path)

    connection = duckdb.connect(":memory:")
    connection.execute(
        f"CREATE TEMP VIEW raw_events AS SELECT * FROM read_parquet('{sql_quote_path(parquet_path)}')"
    )
    connection.execute(NORMALIZE_SQL_PATH.read_text(encoding="utf-8"))
    if include_sessions:
        connection.execute(SESSIONS_SQL_PATH.read_text(encoding="utf-8"))
    return connection


def base_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "source_day": "20201101",
        "event_date": "20201101",
        "event_timestamp": 1604188804579566,
        "event_name": "page_view",
        "user_pseudo_id": "user_001",
        "session_id": 1001,
        "session_number": 1,
        "device": "desktop",
        "country": "United States",
        "medium": "organic",
        "id_conflict": False,
        "number_conflict": False,
    }
    row.update(overrides)
    return row


def write_synthetic_day_package(
    data_dir: Path,
    day: date,
    rows: list[dict[str, object]],
) -> Path:
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    suffix = day.strftime("%Y%m%d")
    parquet_path = raw_dir / f"events_{suffix}.parquet"

    columns = {field.name: [row[field.name] for row in rows] for field in PARQUET_SCHEMA}
    pq.write_table(pa.Table.from_pydict(columns, schema=PARQUET_SCHEMA), parquet_path, compression="zstd")

    event_counts: dict[str, int] = {}
    for row in rows:
        key = row["event_name"] if row["event_name"] is not None else "<NULL>"
        event_counts[str(key)] = event_counts.get(str(key), 0) + 1

    manifest = {
        "manifest_version": 1,
        "dataset": "bigquery-public-data.ga4_obfuscated_sample_ecommerce",
        "location": "US",
        "days": {
            suffix: {
                "completion_status": "complete",
                "source_date": day.isoformat(),
                "source_row_count": len(rows),
                "extracted_row_count": len(rows),
                "file_checksum": file_checksum(parquet_path),
                "file_size_bytes": parquet_path.stat().st_size,
                "event_type_counts": dict(sorted(event_counts.items())),
                "purchase_count": event_counts.get("purchase", 0),
            }
        },
    }
    (data_dir / "extraction_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return parquet_path


def test_session_eligibility_and_precedence(tmp_path: Path) -> None:
    rows = [
        base_row(event_timestamp=1, user_pseudo_id="u_valid", session_id=101),
        base_row(event_timestamp=2, user_pseudo_id=None, session_id=102),
        base_row(event_timestamp=3, user_pseudo_id="  ", session_id=103),
        base_row(event_timestamp=4, user_pseudo_id=" (Not Set) ", session_id=104),
        base_row(event_timestamp=5, user_pseudo_id="UNKNOWN", session_id=105),
        base_row(event_timestamp=6, user_pseudo_id="u_null_sid", session_id=None),
        base_row(event_timestamp=7, user_pseudo_id="u_zero_sid", session_id=0),
        base_row(event_timestamp=8, user_pseudo_id="u_neg_sid", session_id=-5),
        base_row(event_timestamp=9, user_pseudo_id="u_conflict_sid", session_id=None, id_conflict=True),
        base_row(
            event_timestamp=-1,
            user_pseudo_id="(not set)",
            session_id=None,
            session_number=0,
            event_date="20201102",
            device=None,
            country="(not set)",
            medium="<Other>",
            id_conflict=True,
            number_conflict=True,
        ),
    ]

    con = run_sql_pipeline(rows, tmp_path)
    try:
        result = con.execute(
            """
            SELECT
                event_timestamp,
                is_eligible,
                assignment_reason,
                is_invalid_user_id,
                is_id_conflict,
                is_invalid_session_id,
                is_invalid_session_number,
                is_number_conflict,
                is_invalid_timestamp,
                is_date_mismatch
            FROM normalized_events
            ORDER BY event_timestamp ASC
            """
        ).fetchall()
    finally:
        con.close()

    by_ts = {row[0]: row[1:] for row in result}
    assert by_ts[1][:2] == (True, "eligible")
    for ts in (2, 3, 4, 5):
        assert by_ts[ts][:2] == (False, "invalid_user_id")
    for ts in (6, 7, 8):
        assert by_ts[ts][:2] == (False, "invalid_session_id")
    assert by_ts[9][:5] == (False, "conflicting_session_id", False, True, True)
    assert by_ts[-1] == (False, "invalid_user_id", True, True, True, True, True, True, True)


def test_timestamps_and_session_numbers_do_not_exclude_eligible_events(tmp_path: Path) -> None:
    rows = [
        base_row(user_pseudo_id="u_none_ts", event_timestamp=None),
        base_row(user_pseudo_id="u_zero_ts", event_timestamp=0),
        base_row(user_pseudo_id="u_neg_ts", event_timestamp=-100),
        base_row(user_pseudo_id="u_big_ts", event_timestamp=9_223_372_036_854_775_807),
        base_row(user_pseudo_id="u_none_sn", session_number=None),
        base_row(user_pseudo_id="u_zero_sn", session_number=0),
        base_row(user_pseudo_id="u_conf_sn", session_number=None, number_conflict=True),
    ]

    con = run_sql_pipeline(rows, tmp_path)
    try:
        out = con.execute(
            """
            SELECT
                user_pseudo_id,
                event_timestamp,
                is_eligible,
                assignment_reason,
                is_invalid_timestamp,
                is_invalid_session_number,
                is_number_conflict
            FROM normalized_events
            ORDER BY user_pseudo_id ASC
            """
        ).fetchall()
    finally:
        con.close()

    by_user = {row[0]: row[1:] for row in out}
    assert all(vals[1] is True and vals[2] == "eligible" for vals in by_user.values())
    for uid in ("u_none_ts", "u_zero_ts", "u_neg_ts", "u_big_ts"):
        assert by_user[uid][3] is True
    assert by_user["u_none_sn"][4:6] == (True, False)
    assert by_user["u_zero_sn"][4:6] == (True, False)
    assert by_user["u_conf_sn"][4:6] == (True, True)
    assert isinstance(by_user["u_big_ts"][0], int)
    assert by_user["u_big_ts"][0] == 9_223_372_036_854_775_807


def test_category_normalization_and_direct_preservation(tmp_path: Path) -> None:
    rows = [
        base_row(user_pseudo_id="c1", device=" mobile ", country=" Canada ", medium=" (None) "),
        base_row(user_pseudo_id="c2", device="unknown", country=" (not set) ", medium=" <Other> "),
        base_row(user_pseudo_id="c3", device=None, country="", medium=" (Data Deleted) "),
        base_row(user_pseudo_id="c4", device="tablet", country="India", medium="ORGANIC"),
        base_row(user_pseudo_id="c5", device="desktop", country="Japan", medium=" referral "),
        base_row(user_pseudo_id="c6", device="desktop", country="Germany", medium="CpC"),
        base_row(user_pseudo_id="c7", device="desktop", country="France", medium="email"),
    ]

    con = run_sql_pipeline(rows, tmp_path)
    try:
        out = con.execute(
            """
            SELECT
                user_pseudo_id,
                raw_device, device, is_unknown_device,
                raw_country, country, is_unknown_country,
                raw_medium, medium, is_unknown_medium
            FROM normalized_events
            ORDER BY user_pseudo_id ASC
            """
        ).fetchall()
    finally:
        con.close()

    by_user = {row[0]: row[1:] for row in out}
    assert by_user["c1"] == (" mobile ", "mobile", False, " Canada ", "Canada", False, " (None) ", "Direct", False)
    assert by_user["c2"] == ("unknown", "Unknown", True, " (not set) ", "Unknown", True, " <Other> ", "Unknown", True)
    assert by_user["c3"] == (None, "Unknown", True, "", "Unknown", True, " (Data Deleted) ", "Unknown", True)
    assert by_user["c4"][6:9] == ("ORGANIC", "Organic", False)
    assert by_user["c5"][6:9] == (" referral ", "Referral", False)
    assert by_user["c6"][6:9] == ("CpC", "CPC", False)
    assert by_user["c7"][6:9] == ("email", "email", False)


def test_dates_purchases_repeated_events_and_accounting(tmp_path: Path) -> None:
    rows = [
        base_row(source_day="20201101", event_date="20201101", event_timestamp=10, event_name="view_item"),
        base_row(source_day="20201101", event_date="20201101", event_timestamp=10, event_name="view_item"),
        base_row(source_day="20201101", event_date="20201102", event_timestamp=20, event_name="purchase"),
        base_row(
            source_day="20201102",
            event_date="bad_date",
            event_timestamp=30,
            event_name="purchase",
            session_id=None,
        ),
        base_row(source_day="20201102", event_date=None, event_timestamp=40, user_pseudo_id=""),
    ]

    con = run_sql_pipeline(rows, tmp_path)
    try:
        flags = con.execute(
            """
            SELECT
                event_timestamp,
                source_day, event_date, is_invalid_event_date, is_date_mismatch,
                is_purchase, is_eligible_purchase, is_unassignable_purchase
            FROM normalized_events
            ORDER BY event_timestamp ASC
            """
        ).fetchall()
        daily = con.execute(
            """
            SELECT
                source_day,
                source_events,
                normalized_events,
                eligible_events,
                unassigned_events,
                excluded_invalid_user_id,
                excluded_conflicting_session_id,
                excluded_invalid_session_id,
                invalid_event_date_events,
                date_mismatch_events,
                source_purchase_events,
                purchase_events,
                eligible_purchase_events,
                unassignable_purchase_events
            FROM event_quality_daily
            ORDER BY source_day ASC
            """
        ).fetchall()
    finally:
        con.close()

    assert len(flags) == 5
    by_ts = {row[0]: row[1:] for row in flags}
    assert by_ts[20] == (date(2020, 11, 1), date(2020, 11, 2), False, True, True, True, False)
    assert by_ts[30] == (date(2020, 11, 2), None, True, False, True, False, True)
    assert by_ts[40] == (date(2020, 11, 2), None, True, False, False, False, False)

    assert daily == [
        (date(2020, 11, 1), 3, 3, 3, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0),
        (date(2020, 11, 2), 2, 2, 0, 2, 1, 0, 1, 2, 0, 1, 1, 0, 1),
    ]
    for row in daily:
        assert row[1] == row[2]
        assert row[2] == row[3] + row[4]
        assert row[4] == row[5] + row[6] + row[7]
        assert row[10] == row[11] == row[12] + row[13]


def test_session_reconstruction_comprehensive(tmp_path: Path) -> None:
    rows = [
        # 1. Shared session_id=500 across two users (u1 on boundary day 1->day 2; u2 on middle day 2)
        base_row(
            source_day="20201101",
            event_date="20201101",
            event_timestamp=100,
            event_name="session_start",
            user_pseudo_id="u1",
            session_id=500,
            session_number=1,
            device="(not set)",
            country="Canada",
            medium="(none)",
        ),
        base_row(
            source_day="20201102",
            event_date="20201102",
            event_timestamp=200,
            event_name="purchase",
            user_pseudo_id="u1",
            session_id=500,
            session_number=1,
            device="desktop",
            country="Canada",
            medium="organic",
        ),
        base_row(
            source_day="20201102",
            event_date="20201102",
            event_timestamp=250,
            event_name="purchase",
            user_pseudo_id="u1",
            session_id=500,
            session_number=1,
            device="desktop",
            country="Canada",
            medium="organic",
        ),
        # Unassignable event with same (u1, 500) must be excluded from sessions
        base_row(
            source_day="20201102",
            event_date="20201102",
            event_timestamp=260,
            event_name="purchase",
            user_pseudo_id="u1",
            session_id=None,
            id_conflict=True,
        ),
        # User u2 shares session_id=500 on middle day 2; equal timestamps break lexically ('desktop' < 'mobile')
        # Also missing session_number alongside consistent positive session_number=3 + first_visit does NOT make New
        base_row(
            source_day="20201102",
            event_date="20201102",
            event_timestamp=300,
            event_name="first_visit",
            user_pseudo_id="u2",
            session_id=500,
            session_number=3,
            device="mobile",
            country="India",
            medium="referral",
        ),
        base_row(
            source_day="20201102",
            event_date="20201102",
            event_timestamp=300,
            event_name="page_view",
            user_pseudo_id="u2",
            session_id=500,
            session_number=None,
            device="desktop",
            country="India",
            medium="referral",
        ),
        # 2. Same user u2 with a second session (session_id=501): purchase-only with invalid timestamp on day 2
        base_row(
            source_day="20201102",
            event_date="20201102",
            event_timestamp=0,
            event_name="purchase",
            user_pseudo_id="u2",
            session_id=501,
            session_number=None,
            device="tablet",
            country="France",
            medium="cpc",
        ),
        # 3. Entirely untimed session with conflicting session_numbers (2 vs 3) -> Unknown customer_type
        base_row(
            source_day="20201102",
            event_date="20201102",
            event_timestamp=None,
            event_name="page_view",
            user_pseudo_id="u3",
            session_id=600,
            session_number=2,
            device="mobile",
            country="Japan",
            medium="cpc",
        ),
        base_row(
            source_day="20201102",
            event_date="20201102",
            event_timestamp=-5,
            event_name="view_item",
            user_pseudo_id="u3",
            session_id=600,
            session_number=3,
            device="desktop",
            country="Germany",
            medium="organic",
        ),
        # 4. Session with number_conflict=True on last boundary day (20201103) -> Unknown customer_type
        base_row(
            source_day="20201103",
            event_date="20201103",
            event_timestamp=400,
            event_name="session_start",
            user_pseudo_id="u4",
            session_id=700,
            session_number=None,
            number_conflict=True,
            device="desktop",
            country="(not set)",
            medium="<Other>",
        ),
    ]

    con = run_sql_pipeline(rows, tmp_path, include_sessions=True)
    try:
        reconciliation = reconcile_sessions(con)
        session_rows = con.execute(
            """
            SELECT
                user_pseudo_id,
                session_id,
                session_day,
                latest_source_day,
                event_count,
                purchase_count,
                converted,
                device,
                country,
                medium,
                customer_type,
                is_missing_start,
                is_cross_day,
                is_boundary_session,
                has_device_conflict,
                has_medium_conflict,
                has_session_number_conflict,
                has_invalid_session_number,
                is_unknown_device,
                is_unknown_country,
                is_unknown_medium,
                has_invalid_timestamp,
                is_untimed_session
            FROM sessions
            ORDER BY user_pseudo_id ASC, session_id ASC
            """
        ).fetchall()
    finally:
        con.close()

    by_key = {(r[0], r[1]): r[2:] for r in session_rows}
    assert len(by_key) == 5

    # (u1, 500): earliest day 1, cross-day to day 2, boundary (touches day 1), Unknown device wins on earlier ts=100,
    # repeated purchases (2) -> converted once (True), New customer
    assert by_key[("u1", 500)] == (
        date(2020, 11, 1),
        date(2020, 11, 2),
        3,
        2,
        True,
        "Unknown",
        "Canada",
        "Direct",
        "New",
        False,
        True,
        True,
        True,
        True,
        False,
        False,
        True,
        False,
        False,
        False,
        False,
    )

    # (u2, 500): equal timestamps -> 'desktop' < 'mobile'; Returning despite missing session_number & first_visit;
    # middle day only -> not boundary, missing session_start
    assert by_key[("u2", 500)] == (
        date(2020, 11, 2),
        date(2020, 11, 2),
        2,
        0,
        False,
        "desktop",
        "India",
        "Referral",
        "Returning",
        True,
        False,
        False,
        True,
        False,
        False,
        True,
        False,
        False,
        False,
        False,
        False,
    )

    # (u2, 501): purchase-only with invalid timestamp -> converted=True, untimed
    assert by_key[("u2", 501)] == (
        date(2020, 11, 2),
        date(2020, 11, 2),
        1,
        1,
        True,
        "tablet",
        "France",
        "CPC",
        "Unknown",
        True,
        False,
        False,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        True,
        True,
    )

    # (u3, 600): entirely untimed -> lexical fallback ('desktop', 'Germany', 'CPC'), conflicting session numbers -> Unknown
    assert by_key[("u3", 600)] == (
        date(2020, 11, 2),
        date(2020, 11, 2),
        2,
        0,
        False,
        "desktop",
        "Germany",
        "CPC",
        "Unknown",
        True,
        False,
        False,
        True,
        True,
        True,
        False,
        False,
        False,
        False,
        True,
        True,
    )

    # (u4, 700): last boundary day, number_conflict=True -> Unknown customer, Unknown country & medium
    assert by_key[("u4", 700)] == (
        date(2020, 11, 3),
        date(2020, 11, 3),
        1,
        0,
        False,
        "desktop",
        "Unknown",
        "Unknown",
        "Unknown",
        False,
        False,
        True,
        False,
        False,
        True,
        True,
        False,
        True,
        True,
        False,
        False,
    )

    assert reconciliation["stats"]["total_sessions"] == 5
    assert reconciliation["stats"]["converted_sessions"] == 2
    assert reconciliation["stats"]["sum_event_counts"] == 9
    assert reconciliation["stats"]["sum_purchase_counts"] == 3


def test_checksum_rejection_and_failed_build_protection(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    db_path = data_dir / "cartiglyph.duckdb"
    day = date(2020, 11, 1)
    rows = [
        base_row(source_day="20201101", event_timestamp=100, event_name="session_start", session_id=101),
        base_row(source_day="20201101", event_timestamp=200, event_name="purchase", session_id=101),
    ]
    parquet_path = write_synthetic_day_package(data_dir, day, rows)

    first = run_build(
        data_dir=data_dir,
        db_path=db_path,
        sql_dir=SQL_DIR,
        memory_limit_mib=128,
        threads=1,
        dates=[day],
    )
    second = run_build(
        data_dir=data_dir,
        db_path=db_path,
        sql_dir=SQL_DIR,
        memory_limit_mib=128,
        threads=1,
        dates=[day],
    )
    assert first["sessions"]["stats"]["total_sessions"] == 1
    assert second["sessions"]["stats"] == first["sessions"]["stats"]
    assert second["normalization"]["totals"] == first["normalization"]["totals"]

    # Modify 1 byte inside the Parquet file while preserving exact file size
    original_bytes = bytearray(parquet_path.read_bytes())
    original_bytes[len(original_bytes) // 2] ^= 0xFF
    parquet_path.write_bytes(bytes(original_bytes))

    with pytest.raises(RuntimeError, match="checksum"):
        load_and_verify_inputs(data_dir, dates=[day])

    with pytest.raises(RuntimeError, match="checksum"):
        run_build(
            data_dir=data_dir,
            db_path=db_path,
            sql_dir=SQL_DIR,
            memory_limit_mib=128,
            threads=1,
            dates=[day],
        )

    # Previously validated database must remain intact and readable
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        assert con.execute("SELECT COUNT(*), SUM(event_count) FROM sessions").fetchone() == (1, 2)
    finally:
        con.close()
    assert not list(data_dir.glob("*.tmp"))
    assert not list(data_dir.glob(".duckdb_tmp_*"))
