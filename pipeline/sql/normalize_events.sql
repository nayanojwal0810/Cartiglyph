CREATE OR REPLACE TABLE normalized_events AS
WITH flagged AS (
    SELECT
        TRY_STRPTIME(TRIM(CAST(source_day AS VARCHAR)), '%Y%m%d')::DATE AS source_day,
        TRY_STRPTIME(TRIM(CAST(event_date AS VARCHAR)), '%Y%m%d')::DATE AS event_date,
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
        COALESCE(number_conflict, FALSE) AS number_conflict,
        CASE
            WHEN device IS NULL
                OR LOWER(TRIM(CAST(device AS VARCHAR))) IN (
                    '', '(not set)', 'not set', 'unknown', 'null', 'none', '(none)', 'na', 'n/a', '<other>', '(data deleted)'
                )
            THEN 'Unknown'
            ELSE TRIM(CAST(device AS VARCHAR))
        END AS device,
        CASE
            WHEN country IS NULL
                OR LOWER(TRIM(CAST(country AS VARCHAR))) IN (
                    '', '(not set)', 'not set', 'unknown', 'null', 'none', '(none)', 'na', 'n/a', '<other>', '(data deleted)'
                )
            THEN 'Unknown'
            ELSE TRIM(CAST(country AS VARCHAR))
        END AS country,
        CASE
            WHEN medium IS NULL
                OR LOWER(TRIM(CAST(medium AS VARCHAR))) IN (
                    '', '<other>', '(data deleted)', '(not set)', 'not set', 'unknown', 'null', 'na', 'n/a'
                )
            THEN 'Unknown'
            WHEN LOWER(TRIM(CAST(medium AS VARCHAR))) = '(none)' THEN 'Direct'
            WHEN LOWER(TRIM(CAST(medium AS VARCHAR))) = 'organic' THEN 'Organic'
            WHEN LOWER(TRIM(CAST(medium AS VARCHAR))) = 'referral' THEN 'Referral'
            WHEN LOWER(TRIM(CAST(medium AS VARCHAR))) = 'cpc' THEN 'CPC'
            ELSE TRIM(CAST(medium AS VARCHAR))
        END AS medium,
        (
            user_pseudo_id IS NULL
            OR LOWER(TRIM(CAST(user_pseudo_id AS VARCHAR))) IN (
                '', '(not set)', 'not set', 'unknown', 'null', 'none', '(none)', 'na', 'n/a', '<other>', '(data deleted)'
            )
        ) AS is_invalid_user_id,
        (session_id IS NULL OR session_id <= 0) AS is_invalid_session_id,
        COALESCE(id_conflict, FALSE) AS is_id_conflict,
        (session_number IS NULL OR session_number <= 0) AS is_invalid_session_number,
        COALESCE(number_conflict, FALSE) AS is_number_conflict,
        (
            event_timestamp IS NULL
            OR event_timestamp <= 0
            OR TRY(MAKE_TIMESTAMP(CAST(event_timestamp AS BIGINT))) IS NULL
        ) AS is_invalid_timestamp,
        COALESCE(event_name = 'purchase', FALSE) AS is_purchase
    FROM raw_events
),
evaluated AS (
    SELECT
        *,
        (event_date IS NULL) AS is_invalid_event_date,
        (source_day IS NOT NULL AND event_date IS NOT NULL AND event_date <> source_day) AS is_date_mismatch,
        (device = 'Unknown') AS is_unknown_device,
        (country = 'Unknown') AS is_unknown_country,
        (medium = 'Unknown') AS is_unknown_medium,
        -- Check conflicting ID before missing ID because extraction outputs NULL on conflict.
        CASE
            WHEN is_invalid_user_id THEN 'invalid_user_id'
            WHEN is_id_conflict THEN 'conflicting_session_id'
            WHEN is_invalid_session_id THEN 'invalid_session_id'
            ELSE 'eligible'
        END AS assignment_reason
    FROM flagged
)
SELECT
    source_day,
    event_date,
    raw_event_date,
    event_timestamp,
    event_name,
    user_pseudo_id,
    session_id,
    session_number,
    raw_device,
    raw_country,
    raw_medium,
    device,
    country,
    medium,
    id_conflict,
    number_conflict,
    is_invalid_user_id,
    is_invalid_session_id,
    is_id_conflict,
    is_invalid_session_number,
    is_number_conflict,
    is_invalid_timestamp,
    is_invalid_event_date,
    is_date_mismatch,
    is_unknown_device,
    is_unknown_country,
    is_unknown_medium,
    is_purchase,
    (assignment_reason = 'eligible') AS is_eligible,
    assignment_reason,
    (is_purchase AND assignment_reason = 'eligible') AS is_eligible_purchase,
    (is_purchase AND assignment_reason <> 'eligible') AS is_unassignable_purchase
FROM evaluated;

CREATE OR REPLACE TABLE event_quality_daily AS
WITH raw_daily AS (
    SELECT
        TRY_STRPTIME(TRIM(CAST(source_day AS VARCHAR)), '%Y%m%d')::DATE AS source_day,
        COUNT(*)::BIGINT AS source_events,
        COUNT(*) FILTER (WHERE COALESCE(event_name = 'purchase', FALSE))::BIGINT AS source_purchase_events
    FROM raw_events
    GROUP BY 1
),
normalized_daily AS (
    SELECT
        source_day,
        COUNT(*)::BIGINT AS normalized_events,
        COUNT(*) FILTER (WHERE is_eligible)::BIGINT AS eligible_events,
        COUNT(*) FILTER (WHERE NOT is_eligible)::BIGINT AS unassigned_events,
        COUNT(*) FILTER (WHERE assignment_reason = 'eligible')::BIGINT AS eligible_reason_events,
        COUNT(*) FILTER (WHERE assignment_reason = 'invalid_user_id')::BIGINT AS excluded_invalid_user_id,
        COUNT(*) FILTER (WHERE assignment_reason = 'conflicting_session_id')::BIGINT AS excluded_conflicting_session_id,
        COUNT(*) FILTER (WHERE assignment_reason = 'invalid_session_id')::BIGINT AS excluded_invalid_session_id,
        COUNT(*) FILTER (WHERE is_invalid_user_id)::BIGINT AS invalid_user_id_events,
        COUNT(*) FILTER (WHERE is_invalid_session_id)::BIGINT AS invalid_session_id_events,
        COUNT(*) FILTER (WHERE is_id_conflict)::BIGINT AS conflicting_session_id_events,
        COUNT(*) FILTER (WHERE is_invalid_session_number)::BIGINT AS invalid_session_number_events,
        COUNT(*) FILTER (WHERE is_number_conflict)::BIGINT AS conflicting_session_number_events,
        COUNT(*) FILTER (WHERE is_invalid_timestamp)::BIGINT AS invalid_timestamp_events,
        COUNT(*) FILTER (WHERE is_invalid_event_date)::BIGINT AS invalid_event_date_events,
        COUNT(*) FILTER (WHERE is_date_mismatch)::BIGINT AS date_mismatch_events,
        COUNT(*) FILTER (WHERE is_unknown_device)::BIGINT AS unknown_device_events,
        COUNT(*) FILTER (WHERE is_unknown_country)::BIGINT AS unknown_country_events,
        COUNT(*) FILTER (WHERE is_unknown_medium)::BIGINT AS unknown_medium_events,
        COUNT(*) FILTER (WHERE is_purchase)::BIGINT AS purchase_events,
        COUNT(*) FILTER (WHERE is_eligible_purchase)::BIGINT AS eligible_purchase_events,
        COUNT(*) FILTER (WHERE is_unassignable_purchase)::BIGINT AS unassignable_purchase_events
    FROM normalized_events
    GROUP BY 1
)
SELECT
    COALESCE(r.source_day, n.source_day) AS source_day,
    COALESCE(r.source_events, 0)::BIGINT AS source_events,
    COALESCE(n.normalized_events, 0)::BIGINT AS normalized_events,
    COALESCE(n.eligible_events, 0)::BIGINT AS eligible_events,
    COALESCE(n.unassigned_events, 0)::BIGINT AS unassigned_events,
    COALESCE(n.eligible_reason_events, 0)::BIGINT AS eligible_reason_events,
    COALESCE(n.excluded_invalid_user_id, 0)::BIGINT AS excluded_invalid_user_id,
    COALESCE(n.excluded_conflicting_session_id, 0)::BIGINT AS excluded_conflicting_session_id,
    COALESCE(n.excluded_invalid_session_id, 0)::BIGINT AS excluded_invalid_session_id,
    COALESCE(n.invalid_user_id_events, 0)::BIGINT AS invalid_user_id_events,
    COALESCE(n.invalid_session_id_events, 0)::BIGINT AS invalid_session_id_events,
    COALESCE(n.conflicting_session_id_events, 0)::BIGINT AS conflicting_session_id_events,
    COALESCE(n.invalid_session_number_events, 0)::BIGINT AS invalid_session_number_events,
    COALESCE(n.conflicting_session_number_events, 0)::BIGINT AS conflicting_session_number_events,
    COALESCE(n.invalid_timestamp_events, 0)::BIGINT AS invalid_timestamp_events,
    COALESCE(n.invalid_event_date_events, 0)::BIGINT AS invalid_event_date_events,
    COALESCE(n.date_mismatch_events, 0)::BIGINT AS date_mismatch_events,
    COALESCE(n.unknown_device_events, 0)::BIGINT AS unknown_device_events,
    COALESCE(n.unknown_country_events, 0)::BIGINT AS unknown_country_events,
    COALESCE(n.unknown_medium_events, 0)::BIGINT AS unknown_medium_events,
    COALESCE(r.source_purchase_events, 0)::BIGINT AS source_purchase_events,
    COALESCE(n.purchase_events, 0)::BIGINT AS purchase_events,
    COALESCE(n.eligible_purchase_events, 0)::BIGINT AS eligible_purchase_events,
    COALESCE(n.unassignable_purchase_events, 0)::BIGINT AS unassignable_purchase_events
FROM raw_daily AS r
FULL OUTER JOIN normalized_daily AS n
    ON r.source_day IS NOT DISTINCT FROM n.source_day
ORDER BY source_day;
