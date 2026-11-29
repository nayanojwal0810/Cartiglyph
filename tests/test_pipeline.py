from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.build_dataset import sql_quote_path


SQL_PATH = Path(__file__).resolve().parents[1] / "pipeline" / "sql" / "normalize_events.sql"

RAW_SCHEMA = pa.schema(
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


def run_normalize_sql(rows: list[dict[str, object]], tmp_path: Path) -> duckdb.DuckDBPyConnection:
    parquet_path = tmp_path / "synthetic_events.parquet"
    columns = {field.name: [row[field.name] for row in rows] for field in RAW_SCHEMA}
    table = pa.Table.from_pydict(columns, schema=RAW_SCHEMA)
    pq.write_table(table, parquet_path)

    connection = duckdb.connect(":memory:")
    connection.execute(
        f"CREATE TEMP VIEW raw_events AS SELECT * FROM read_parquet('{sql_quote_path(parquet_path)}')"
    )
    connection.execute(SQL_PATH.read_text(encoding="utf-8"))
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


def test_session_eligibility_and_precedence(tmp_path: Path) -> None:
    rows = [
        # 1. Valid event
        base_row(user_pseudo_id="u_valid", session_id=101),
        # 2. Missing and placeholder user identities
        base_row(user_pseudo_id=None, session_id=102),
        base_row(user_pseudo_id="  ", session_id=103),
        base_row(user_pseudo_id=" (Not Set) ", session_id=104),
        base_row(user_pseudo_id="UNKNOWN", session_id=105),
        # 3. Missing, zero, and negative session IDs
        base_row(user_pseudo_id="u_null_sid", session_id=None),
        base_row(user_pseudo_id="u_zero_sid", session_id=0),
        base_row(user_pseudo_id="u_neg_sid", session_id=-5),
        # 4. Conflicting session ID with NULL extracted value takes precedence over missing ID
        base_row(user_pseudo_id="u_conflict_sid", session_id=None, id_conflict=True),
        # 5. Invalid user overrides conflicting session ID and multiple overlapping flags
        base_row(
            user_pseudo_id="(not set)",
            session_id=None,
            session_number=0,
            event_timestamp=-1,
            event_date="20201102",
            device=None,
            country="(not set)",
            medium="<Other>",
            id_conflict=True,
            number_conflict=True,
        ),
    ]

    con = run_normalize_sql(rows, tmp_path)
    try:
        result = con.execute(
            """
            SELECT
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
            """
        ).fetchall()
    finally:
        con.close()

    assert result[0][:2] == (True, "eligible")
    for idx in (1, 2, 3, 4):
        assert result[idx][:2] == (False, "invalid_user_id")
    for idx in (5, 6, 7):
        assert result[idx][:2] == (False, "invalid_session_id")

    # Conflicting ID with NULL session_id: primary reason is conflict, both independent flags are True
    assert result[8][:5] == (False, "conflicting_session_id", False, True, True)

    # Multiple overlapping quality conditions on row 9
    assert result[9] == (False, "invalid_user_id", True, True, True, True, True, True, True)


def test_timestamps_and_session_numbers_do_not_exclude_eligible_events(tmp_path: Path) -> None:
    rows = [
        base_row(event_timestamp=None),
        base_row(event_timestamp=0),
        base_row(event_timestamp=-100),
        base_row(event_timestamp=9_223_372_036_854_775_807),
        base_row(session_number=None),
        base_row(session_number=0),
        base_row(session_number=None, number_conflict=True),
    ]

    con = run_normalize_sql(rows, tmp_path)
    try:
        out = con.execute(
            """
            SELECT
                event_timestamp,
                is_eligible,
                assignment_reason,
                is_invalid_timestamp,
                is_invalid_session_number,
                is_number_conflict
            FROM normalized_events
            """
        ).fetchall()
    finally:
        con.close()

    assert all(row[1] is True and row[2] == "eligible" for row in out)
    assert [row[3] for row in out[:4]] == [True, True, True, True]
    assert out[4][4:6] == (True, False)
    assert out[5][4:6] == (True, False)
    assert out[6][4:6] == (True, True)
    assert isinstance(out[3][0], int) and out[3][0] == 9_223_372_036_854_775_807


def test_category_normalization_and_direct_preservation(tmp_path: Path) -> None:
    rows = [
        base_row(device=" mobile ", country=" Canada ", medium=" (None) "),
        base_row(device="unknown", country=" (not set) ", medium=" <Other> "),
        base_row(device=None, country="", medium=" (Data Deleted) "),
        base_row(device="tablet", country="India", medium="ORGANIC"),
        base_row(device="desktop", country="Japan", medium=" referral "),
        base_row(device="desktop", country="Germany", medium="CpC"),
        base_row(device="desktop", country="France", medium="email"),
    ]

    con = run_normalize_sql(rows, tmp_path)
    try:
        out = con.execute(
            """
            SELECT
                raw_device, device, is_unknown_device,
                raw_country, country, is_unknown_country,
                raw_medium, medium, is_unknown_medium
            FROM normalized_events
            """
        ).fetchall()
    finally:
        con.close()

    assert out[0] == (" mobile ", "mobile", False, " Canada ", "Canada", False, " (None) ", "Direct", False)
    assert out[1] == ("unknown", "Unknown", True, " (not set) ", "Unknown", True, " <Other> ", "Unknown", True)
    assert out[2] == (None, "Unknown", True, "", "Unknown", True, " (Data Deleted) ", "Unknown", True)
    assert out[3][6:9] == ("ORGANIC", "Organic", False)
    assert out[4][6:9] == (" referral ", "Referral", False)
    assert out[5][6:9] == ("CpC", "CPC", False)
    assert out[6][6:9] == ("email", "email", False)


def test_dates_purchases_repeated_events_and_accounting(tmp_path: Path) -> None:
    rows = [
        # Repeated identical view_item events on day 1 must both be preserved
        base_row(source_day="20201101", event_date="20201101", event_name="view_item"),
        base_row(source_day="20201101", event_date="20201101", event_name="view_item"),
        # Eligible purchase with reported date mismatch
        base_row(source_day="20201101", event_date="20201102", event_name="purchase"),
        # Unassignable purchase with invalid event_date on day 2
        base_row(
            source_day="20201102",
            event_date="bad_date",
            event_name="purchase",
            session_id=None,
        ),
        # Excluded due to user on day 2
        base_row(source_day="20201102", event_date=None, user_pseudo_id=""),
    ]

    con = run_normalize_sql(rows, tmp_path)
    try:
        flags = con.execute(
            """
            SELECT
                source_day, event_date, is_invalid_event_date, is_date_mismatch,
                is_purchase, is_eligible_purchase, is_unassignable_purchase
            FROM normalized_events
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
                purchase_events,
                eligible_purchase_events,
                unassignable_purchase_events
            FROM event_quality_daily
            ORDER BY source_day
            """
        ).fetchall()
    finally:
        con.close()

    assert len(flags) == 5
    assert flags[2] == (date(2020, 11, 1), date(2020, 11, 2), False, True, True, True, False)
    assert flags[3] == (date(2020, 11, 2), None, True, False, True, False, True)
    assert flags[4] == (date(2020, 11, 2), None, True, False, False, False, False)

    assert daily == [
        (date(2020, 11, 1), 3, 3, 3, 0, 0, 0, 0, 0, 1, 1, 1, 0),
        (date(2020, 11, 2), 2, 2, 0, 2, 1, 0, 1, 2, 0, 1, 0, 1),
    ]
    for row in daily:
        assert row[1] == row[2]
        assert row[2] == row[3] + row[4]
        assert row[4] == row[5] + row[6] + row[7]
        assert row[10] == row[11] + row[12]
