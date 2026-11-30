from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline.build_dataset import (
    _publish_staged_outputs,
    load_and_verify_inputs,
    reconcile_aggregates,
    reconcile_event_quality,
    reconcile_journeys,
    reconcile_sessions,
    run_build,
    sql_quote_path,
    validate_db_path,
    verify_exact_record_preservation,
)
from pipeline.extract_events import (
    PARQUET_SCHEMA,
    SCHEMA_VERSION,
    file_checksum,
    query_fingerprint,
)


SQL_DIR = Path(__file__).resolve().parents[1] / "pipeline" / "sql"
NORMALIZE_SQL_PATH = SQL_DIR / "normalize_events.sql"
SESSIONS_SQL_PATH = SQL_DIR / "build_sessions.sql"
JOURNEYS_SQL_PATH = SQL_DIR / "build_journeys.sql"
AGGREGATES_SQL_PATH = SQL_DIR / "build_aggregates.sql"


def run_sql_pipeline(
    rows: list[dict[str, object]],
    tmp_path: Path,
    include_sessions: bool = False,
    include_journeys: bool = False,
    include_aggregates: bool = False,
) -> duckdb.DuckDBPyConnection:
    parquet_path = tmp_path / "synthetic_events.parquet"
    columns = {field.name: [row[field.name] for row in rows] for field in PARQUET_SCHEMA}
    pq.write_table(pa.Table.from_pydict(columns, schema=PARQUET_SCHEMA), parquet_path)

    connection = duckdb.connect(":memory:")
    connection.execute(
        f"CREATE TEMP VIEW raw_events AS SELECT * FROM read_parquet('{sql_quote_path(parquet_path)}')"
    )
    connection.execute(NORMALIZE_SQL_PATH.read_text(encoding="utf-8"))
    if include_sessions or include_journeys or include_aggregates:
        connection.execute(SESSIONS_SQL_PATH.read_text(encoding="utf-8"))
    if include_journeys or include_aggregates:
        connection.execute(JOURNEYS_SQL_PATH.read_text(encoding="utf-8"))
    if include_aggregates:
        connection.execute(AGGREGATES_SQL_PATH.read_text(encoding="utf-8"))
    return connection


def fetch_keyed_dicts(
    connection: duckdb.DuckDBPyConnection,
    query: str,
) -> dict[tuple[str, int], dict[str, object]]:
    rows = connection.execute(query).fetchall()
    cols = [desc[0] for desc in connection.description]
    result: dict[tuple[str, int], dict[str, object]] = {}
    for row in rows:
        record = dict(zip(cols, row))
        result[(str(record["user_pseudo_id"]), int(record["session_id"]))] = record
    return result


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
    schema_version: str = SCHEMA_VERSION,
    fingerprint: str | None = None,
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
                "schema_version": schema_version,
                "query_fingerprint": fingerprint or query_fingerprint(),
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
        rows_out = con.execute(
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

    by_ts = {row[0]: row[1:] for row in rows_out}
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


def test_session_reconstruction_comprehensive(tmp_path: Path) -> None:
    rows = [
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
        base_row(
            source_day="20201102",
            event_date="20201102",
            event_timestamp=260,
            event_name="purchase",
            user_pseudo_id="u1",
            session_id=None,
            id_conflict=True,
        ),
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
        sessions_by_key = fetch_keyed_dicts(con, "SELECT * FROM sessions")
    finally:
        con.close()

    assert len(sessions_by_key) == 5

    u1 = sessions_by_key[("u1", 500)]
    assert u1["session_day"] == date(2020, 11, 1)
    assert u1["latest_source_day"] == date(2020, 11, 2)
    assert u1["event_count"] == 3 and u1["purchase_count"] == 2 and u1["converted"] is True
    assert u1["device"] == "Unknown" and u1["is_unknown_device"] is True
    assert u1["country"] == "Canada" and u1["medium"] == "Direct" and u1["customer_type"] == "New"
    assert u1["is_cross_day"] is True and u1["is_boundary_session"] is True and u1["is_missing_start"] is False
    assert u1["has_device_conflict"] is True and u1["has_medium_conflict"] is True

    u2_500 = sessions_by_key[("u2", 500)]
    assert u2_500["device"] == "desktop"
    assert u2_500["customer_type"] == "Returning"
    assert u2_500["has_invalid_session_number"] is True
    assert u2_500["is_boundary_session"] is False and u2_500["is_missing_start"] is True

    u2_501 = sessions_by_key[("u2", 501)]
    assert u2_501["converted"] is True and u2_501["customer_type"] == "Unknown"
    assert u2_501["has_invalid_timestamp"] is True and u2_501["is_untimed_session"] is True

    u3 = sessions_by_key[("u3", 600)]
    assert (u3["device"], u3["country"], u3["medium"]) == ("desktop", "Germany", "CPC")
    assert u3["customer_type"] == "Unknown" and u3["has_session_number_conflict"] is True
    assert u3["is_untimed_session"] is True

    u4 = sessions_by_key[("u4", 700)]
    assert u4["is_boundary_session"] is True and u4["customer_type"] == "Unknown"
    assert u4["is_unknown_country"] is True and u4["is_unknown_medium"] is True

    assert reconciliation["stats"]["total_sessions"] == 5
    assert reconciliation["stats"]["converted_sessions"] == 2
    assert reconciliation["stats"]["sum_event_counts"] == 9
    assert reconciliation["stats"]["sum_purchase_counts"] == 3


def test_ordered_purchasing_journeys(tmp_path: Path) -> None:
    rows = [
        # 1. Cross-day complete journey with unrelated events, out-of-order cart, repeated cart, and later purchase
        base_row(source_day="20201101", event_timestamp=90, event_name="add_to_cart", user_pseudo_id="u_full", session_id=900),
        base_row(source_day="20201101", event_timestamp=100, event_name="view_item", user_pseudo_id="u_full", session_id=900),
        base_row(source_day="20201101", event_timestamp=110, event_name="scroll", user_pseudo_id="u_full", session_id=900),
        base_row(source_day="20201102", event_timestamp=120, event_name="add_to_cart", user_pseudo_id="u_full", session_id=900),
        base_row(source_day="20201102", event_timestamp=130, event_name="add_to_cart", user_pseudo_id="u_full", session_id=900),
        base_row(source_day="20201102", event_timestamp=140, event_name="begin_checkout", user_pseudo_id="u_full", session_id=900),
        base_row(source_day="20201102", event_timestamp=140, event_name="purchase", user_pseudo_id="u_full", session_id=900),
        base_row(source_day="20201102", event_timestamp=150, event_name="purchase", user_pseudo_id="u_full", session_id=900),
        base_row(source_day="20201102", event_timestamp=160, event_name="purchase", user_pseudo_id="u_full", session_id=900),
        # 2. Different user sharing session_id=900: equal view/cart timestamp with no later cart -> stops at view
        base_row(source_day="20201101", event_timestamp=200, event_name="view_item", user_pseudo_id="u_tied", session_id=900),
        base_row(source_day="20201101", event_timestamp=200, event_name="add_to_cart", user_pseudo_id="u_tied", session_id=900),
        base_row(source_day="20201101", event_timestamp=210, event_name="begin_checkout", user_pseudo_id="u_tied", session_id=900),
        # 3. Missing cart intermediate stage: view -> checkout -> purchase (converted outside ordered path)
        base_row(source_day="20201101", event_timestamp=300, event_name="view_item", user_pseudo_id="u_skip", session_id=901, session_number=2),
        base_row(source_day="20201101", event_timestamp=310, event_name="begin_checkout", user_pseudo_id="u_skip", session_id=901, session_number=2),
        base_row(source_day="20201101", event_timestamp=320, event_name="purchase", user_pseudo_id="u_skip", session_id=901, session_number=2),
        # 4. Earlier invalid-timestamp purchase + unassignable view_item excluded, leaving only valid purchase -> outside ordered path
        base_row(source_day="20201101", event_timestamp=10, event_name="view_item", user_pseudo_id="u_inv", session_id=None, id_conflict=True),
        base_row(source_day="20201101", event_timestamp=0, event_name="view_item", user_pseudo_id="u_inv", session_id=902),
        base_row(source_day="20201101", event_timestamp=0, event_name="purchase", user_pseudo_id="u_inv", session_id=902),
        # 5. Purchase-only session with valid timestamp (converted outside ordered path)
        base_row(source_day="20201101", event_timestamp=400, event_name="purchase", user_pseudo_id="u_ponly", session_id=903),
        # 6. Session with no funnel events
        base_row(source_day="20201101", event_timestamp=500, event_name="page_view", user_pseudo_id="u_none", session_id=904),
    ]

    con = run_sql_pipeline(rows, tmp_path, include_journeys=True)
    try:
        reconcile_sessions(con)
        journey_summary = reconcile_journeys(con)
        journeys = fetch_keyed_dicts(con, "SELECT * FROM session_journeys")
    finally:
        con.close()

    assert journeys[("u_full", 900)] == {
        "user_pseudo_id": "u_full",
        "session_id": 900,
        "view_timestamp": 100,
        "cart_timestamp": 120,
        "checkout_timestamp": 140,
        "purchase_timestamp": 150,
        "viewed": True,
        "cart": True,
        "checkout": True,
        "ordered_purchase": True,
    }
    assert journeys[("u_tied", 900)]["viewed"] is True
    assert journeys[("u_tied", 900)]["cart"] is False
    assert journeys[("u_tied", 900)]["checkout"] is False

    assert journeys[("u_skip", 901)]["view_timestamp"] == 300
    assert journeys[("u_skip", 901)]["cart"] is False
    assert journeys[("u_skip", 901)]["checkout"] is False
    assert journeys[("u_skip", 901)]["ordered_purchase"] is False

    assert journeys[("u_inv", 902)]["viewed"] is False
    assert journeys[("u_inv", 902)]["ordered_purchase"] is False
    assert journeys[("u_ponly", 903)]["viewed"] is False
    assert journeys[("u_ponly", 903)]["ordered_purchase"] is False
    assert journeys[("u_none", 904)]["viewed"] is False

    stats = journey_summary["stats"]
    assert stats["total_sessions"] == 6
    assert stats["viewed"] == 3
    assert stats["cart"] == 1
    assert stats["checkout"] == 1
    assert stats["ordered_purchase"] == 1
    assert stats["converted_sessions"] == 4
    assert stats["converted_outside_ordered_path"] == 3
    assert stats["cross_day_ordered_purchase"] == 1


def test_partitioned_exact_record_preservation(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    day = date(2020, 11, 1)
    rows = [
        base_row(source_day="20201101", event_timestamp=100, event_name="view_item", user_pseudo_id="u_dup"),
        base_row(source_day="20201101", event_timestamp=100, event_name="view_item", user_pseudo_id="u_dup"),
        base_row(source_day="20201101", event_timestamp=200, event_name="page_view", user_pseudo_id=None, session_id=202),
        base_row(source_day="20201101", event_timestamp=200, event_name="page_view", user_pseudo_id=None, session_id=202),
        base_row(source_day="20201101", event_timestamp=300, event_name="scroll", user_pseudo_id="", session_id=303),
    ]
    write_synthetic_day_package(data_dir, day, rows)
    inputs = load_and_verify_inputs(data_dir, dates=[day])

    raw_glob = sql_quote_path(data_dir / "raw" / "events_*.parquet")
    con = duckdb.connect(":memory:")
    try:
        con.execute(f"CREATE TEMP VIEW raw_events AS SELECT * FROM read_parquet('{raw_glob}')")
        con.execute(NORMALIZE_SQL_PATH.read_text(encoding="utf-8"))
        reconcile_event_quality(con, inputs["expected_by_date"])
        checked = verify_exact_record_preservation(
            con, data_dir / "raw", inputs["expected_by_date"], force_partitioned=True
        )
        assert checked == 1

        # Deleting one duplicate NULL-user row must be caught by partitioned EXCEPT ALL.
        con.execute("DELETE FROM normalized_events WHERE rowid = (SELECT MIN(rowid) FROM normalized_events WHERE user_pseudo_id IS NULL)")
        with pytest.raises(RuntimeError, match="EXCEPT ALL"):
            verify_exact_record_preservation(
                con, data_dir / "raw", inputs["expected_by_date"], force_partitioned=True
            )
    finally:
        con.close()


def test_input_version_db_path_safety_and_failed_build_protection(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    db_path = data_dir / "cartiglyph.duckdb"
    day = date(2020, 11, 1)
    rows = [
        base_row(source_day="20201101", event_timestamp=100, event_name="view_item", session_id=101),
        base_row(source_day="20201101", event_timestamp=150, event_name="add_to_cart", session_id=101),
        base_row(source_day="20201101", event_timestamp=200, event_name="begin_checkout", session_id=101),
        base_row(source_day="20201101", event_timestamp=250, event_name="purchase", session_id=101),
    ]
    parquet_path = write_synthetic_day_package(data_dir, day, rows)

    for unsafe in (
        tmp_path / "outside.duckdb",
        data_dir / "raw" / "events_20201101.parquet",
        data_dir / "raw" / "nested.duckdb",
        data_dir / "extraction_manifest.json",
        data_dir / ".extract_events.lock",
        data_dir / ".hidden.duckdb",
    ):
        with pytest.raises(ValueError):
            validate_db_path(data_dir, unsafe)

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
    assert first["journeys"]["stats"]["ordered_purchase"] == 1
    assert second["journeys"]["stats"] == first["journeys"]["stats"]
    assert second["aggregates"]["stats"] == first["aggregates"]["stats"]

    metrics_file = data_dir / "session_metrics.parquet"
    quality_file = data_dir / "data_quality.parquet"
    assert metrics_file.is_file() and quality_file.is_file()

    con_readback = duckdb.connect(":memory:")
    try:
        con_readback.execute(f"ATTACH '{sql_quote_path(db_path)}' AS db (READ_ONLY)")
        assert (
            con_readback.execute(
                f"SELECT COUNT(*) FROM (SELECT * FROM read_parquet('{sql_quote_path(metrics_file)}') EXCEPT ALL SELECT * FROM db.session_metrics)"
            ).fetchone()[0]
            == 0
        )
        assert (
            con_readback.execute(
                f"SELECT COUNT(*) FROM (SELECT * FROM db.session_metrics EXCEPT ALL SELECT * FROM read_parquet('{sql_quote_path(metrics_file)}'))"
            ).fetchone()[0]
            == 0
        )
        assert (
            con_readback.execute(
                f"SELECT COUNT(*) FROM (SELECT * FROM read_parquet('{sql_quote_path(quality_file)}') EXCEPT ALL SELECT * FROM db.event_quality_daily)"
            ).fetchone()[0]
            == 0
        )
    finally:
        con_readback.close()

    prior_metrics_bytes = metrics_file.read_bytes()
    prior_quality_bytes = quality_file.read_bytes()

    # Failure right before publication must preserve all three prior validated outputs.
    with pytest.raises(RuntimeError, match="Simulated validation failure"):
        run_build(
            data_dir=data_dir,
            db_path=db_path,
            sql_dir=SQL_DIR,
            memory_limit_mib=128,
            threads=1,
            dates=[day],
            fail_before_publish=True,
        )
    assert metrics_file.read_bytes() == prior_metrics_bytes
    assert quality_file.read_bytes() == prior_quality_bytes

    # Reject mismatched schema_version or query_fingerprint.
    write_synthetic_day_package(data_dir, day, rows, schema_version="999")
    with pytest.raises(RuntimeError, match="schema_version"):
        load_and_verify_inputs(data_dir, dates=[day])

    write_synthetic_day_package(data_dir, day, rows, fingerprint="0" * 64)
    with pytest.raises(RuntimeError, match="query_fingerprint"):
        load_and_verify_inputs(data_dir, dates=[day])

    # Restore valid manifest, then corrupt 1 byte inside Parquet with same byte size.
    write_synthetic_day_package(data_dir, day, rows)
    original_bytes = bytearray(parquet_path.read_bytes())
    original_bytes[len(original_bytes) // 2] ^= 0xFF
    parquet_path.write_bytes(bytes(original_bytes))

    with pytest.raises(RuntimeError, match="checksum"):
        run_build(
            data_dir=data_dir,
            db_path=db_path,
            sql_dir=SQL_DIR,
            memory_limit_mib=128,
            threads=1,
            dates=[day],
        )

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        assert con.execute("SELECT COUNT(*), SUM(ordered_purchase::INT) FROM session_journeys").fetchone() == (1, 1)
    finally:
        con.close()
    assert metrics_file.read_bytes() == prior_metrics_bytes
    assert quality_file.read_bytes() == prior_quality_bytes
    assert not list(data_dir.glob("*.tmp"))
    assert not list(data_dir.glob(".duckdb_tmp_*"))


def test_duplicate_journey_key_rejected(tmp_path: Path) -> None:
    rows = [
        base_row(source_day="20201101", event_timestamp=100, event_name="view_item", user_pseudo_id="u1", session_id=10),
        base_row(source_day="20201101", event_timestamp=200, event_name="view_item", user_pseudo_id="u2", session_id=20),
    ]
    con = run_sql_pipeline(rows, tmp_path, include_journeys=True)
    try:
        reconcile_journeys(con)
        con.execute("INSERT INTO session_journeys SELECT * FROM session_journeys WHERE user_pseudo_id = 'u1'")
        with pytest.raises(RuntimeError, match="duplicate composite keys"):
            reconcile_journeys(con)
    finally:
        con.close()


def test_analytical_aggregation_and_combined_filters(tmp_path: Path) -> None:
    rows = [
        # Group A (2020-11-01, mobile, United States, Organic, New): 2 sessions sharing key
        # Session 1: cross-day (day 1 -> day 2), boundary, ordered purchase + repeated purchase (2 events), missing start
        base_row(
            source_day="20201101", event_timestamp=100, event_name="view_item",
            user_pseudo_id="m_us_1", session_id=1, session_number=1,
            device="mobile", country="United States", medium="organic",
        ),
        base_row(
            source_day="20201101", event_timestamp=110, event_name="add_to_cart",
            user_pseudo_id="m_us_1", session_id=1, session_number=1,
            device="mobile", country="United States", medium="organic",
        ),
        base_row(
            source_day="20201102", event_timestamp=120, event_name="begin_checkout",
            user_pseudo_id="m_us_1", session_id=1, session_number=1,
            device="mobile", country="United States", medium="organic",
        ),
        base_row(
            source_day="20201102", event_timestamp=130, event_name="purchase",
            user_pseudo_id="m_us_1", session_id=1, session_number=1,
            device="mobile", country="United States", medium="organic",
        ),
        base_row(
            source_day="20201102", event_timestamp=140, event_name="purchase",
            user_pseudo_id="m_us_1", session_id=1, session_number=1,
            device="mobile", country="United States", medium="organic",
        ),
        # Session 2 in Group A: view_item + purchase outside ordered path + device conflict (valid ts 200 mobile vs ts 210 desktop)
        base_row(
            source_day="20201101", event_timestamp=200, event_name="session_start",
            user_pseudo_id="m_us_2", session_id=2, session_number=1,
            device="mobile", country="United States", medium="organic",
        ),
        base_row(
            source_day="20201101", event_timestamp=210, event_name="view_item",
            user_pseudo_id="m_us_2", session_id=2, session_number=1,
            device="desktop", country="United States", medium="organic",
        ),
        base_row(
            source_day="20201101", event_timestamp=220, event_name="purchase",
            user_pseudo_id="m_us_2", session_id=2, session_number=1,
            device="mobile", country="United States", medium="organic",
        ),
        # Group B (2020-11-02, desktop, Unknown, Unknown, Returning): zero converted sessions, untimed
        base_row(
            source_day="20201102", event_timestamp=None, event_name="page_view",
            user_pseudo_id="d_unk_1", session_id=3, session_number=2,
            device="desktop", country="(not set)", medium="<Other>",
        ),
        # Group C (2020-11-02, desktop, United States, Direct, New): zero converted, boundary day 2, valid ts
        base_row(
            source_day="20201102", event_timestamp=300, event_name="session_start",
            user_pseudo_id="d_us_1", session_id=4, session_number=1,
            device="desktop", country="United States", medium="(none)",
        ),
    ]

    con = run_sql_pipeline(rows, tmp_path, include_aggregates=True)
    try:
        reconcile_sessions(con)
        reconcile_journeys(con)
        agg_report = reconcile_aggregates(con, [date(2020, 11, 1), date(2020, 11, 2)])

        agg_rows = con.execute("SELECT * FROM session_metrics ORDER BY 1, 2, 3, 4, 5").fetchall()
        cols = [desc[0] for desc in con.description]
        by_key = {}
        for row in agg_rows:
            rec = dict(zip(cols, row))
            by_key[(rec["session_day"], rec["device"], rec["country"], rec["medium"], rec["customer_type"])] = rec

        assert len(by_key) == 3
        grp_a = by_key[(date(2020, 11, 1), "mobile", "United States", "Organic", "New")]
        assert grp_a["sessions"] == 2
        assert grp_a["converted_sessions"] == 2
        assert grp_a["viewed_sessions"] == 2
        assert grp_a["cart_sessions"] == 1
        assert grp_a["checkout_sessions"] == 1
        assert grp_a["ordered_purchase_sessions"] == 1
        assert grp_a["event_count"] == 8
        assert grp_a["purchase_event_count"] == 3
        assert grp_a["boundary_sessions"] == 2
        assert grp_a["cross_day_sessions"] == 1
        assert grp_a["missing_start_sessions"] == 1
        assert grp_a["device_conflict_sessions"] == 1

        grp_b = by_key[(date(2020, 11, 2), "desktop", "Unknown", "Unknown", "Returning")]
        assert grp_b["sessions"] == 1 and grp_b["converted_sessions"] == 0
        assert grp_b["untimed_sessions"] == 1 and grp_b["invalid_timestamp_sessions"] == 1

        grp_c = by_key[(date(2020, 11, 2), "desktop", "United States", "Direct", "New")]
        assert grp_c["sessions"] == 1 and grp_c["converted_sessions"] == 0

        # Combined filter check against sessions + session_journeys
        assert agg_report["combined_checks"][0] == {
            "filter": "mobile_new",
            "sessions": 2,
            "converted_sessions": 2,
            "viewed_sessions": 2,
            "cart_sessions": 1,
            "checkout_sessions": 1,
            "ordered_purchase_sessions": 1,
            "event_count": 8,
        }

        # Misallocate 1 missing_start_sessions from Group A (1->0) to Group C (0->1) so all row invariants and totals stay valid.
        con.execute(
            """
            UPDATE session_metrics
            SET missing_start_sessions = missing_start_sessions - 1
            WHERE session_day = DATE '2020-11-01' AND device = 'mobile'
            """
        )
        con.execute(
            """
            UPDATE session_metrics
            SET missing_start_sessions = missing_start_sessions + 1
            WHERE session_day = DATE '2020-11-02' AND country = 'United States'
            """
        )
        with pytest.raises(RuntimeError, match="EXCEPT ALL"):
            reconcile_aggregates(con, [date(2020, 11, 1), date(2020, 11, 2)])
    finally:
        con.close()


def test_publish_staged_outputs_rollback_on_mid_swap_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    # Case 1: Existing validated outputs + one brand-new output; fail on replacing the 2nd file.
    old_db = data_dir / "cartiglyph.duckdb"
    old_metrics = data_dir / "session_metrics.parquet"
    new_quality = data_dir / "data_quality.parquet"

    old_db.write_bytes(b"validated-db-v1")
    old_metrics.write_bytes(b"validated-metrics-v1")

    tmp_db = data_dir / ".cartiglyph.duckdb.tmp"
    tmp_metrics = data_dir / ".session_metrics.parquet.tmp"
    tmp_quality = data_dir / ".data_quality.parquet.tmp"
    tmp_db.write_bytes(b"new-db-v2")
    tmp_metrics.write_bytes(b"new-metrics-v2")
    tmp_quality.write_bytes(b"new-quality-v2")

    real_replace = os.replace

    def flaky_replace(src: Path | str, dst: Path | str) -> None:
        if Path(src) == tmp_metrics and Path(dst) == old_metrics:
            raise OSError("simulated replacement failure")
        real_replace(src, dst)

    monkeypatch.setattr("pipeline.build_dataset.os.replace", flaky_replace)

    with pytest.raises(OSError, match="simulated replacement failure"):
        _publish_staged_outputs(
            [
                (tmp_db, old_db),
                (tmp_metrics, old_metrics),
                (tmp_quality, new_quality),
            ]
        )

    assert old_db.read_bytes() == b"validated-db-v1"
    assert old_metrics.read_bytes() == b"validated-metrics-v1"
    assert not new_quality.exists()
    assert not list(data_dir.glob("*.bak.*"))

    # Case 2: Newly introduced first file (did not exist previously) must be removed on later failure.
    fresh_dir = tmp_path / "fresh"
    fresh_dir.mkdir()
    fresh_db = fresh_dir / "cartiglyph.duckdb"
    existing_metrics = fresh_dir / "session_metrics.parquet"
    existing_metrics.write_bytes(b"metrics-v1")

    t_db = fresh_dir / ".db.tmp"
    t_met = fresh_dir / ".met.tmp"
    t_db.write_bytes(b"db-v2")
    t_met.write_bytes(b"met-v2")

    def flaky_replace_2(src: Path | str, dst: Path | str) -> None:
        if Path(src) == t_met and Path(dst) == existing_metrics:
            raise OSError("simulated second replacement failure")
        real_replace(src, dst)

    monkeypatch.setattr("pipeline.build_dataset.os.replace", flaky_replace_2)

    with pytest.raises(OSError, match="simulated second replacement failure"):
        _publish_staged_outputs([(t_db, fresh_db), (t_met, existing_metrics)])

    assert not fresh_db.exists()
    assert existing_metrics.read_bytes() == b"metrics-v1"
    assert not list(fresh_dir.glob("*.bak.*"))
