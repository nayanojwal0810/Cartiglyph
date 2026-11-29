CREATE OR REPLACE TABLE sessions AS
WITH dataset_bounds AS (
    SELECT
        MIN(source_day) AS first_published_day,
        MAX(source_day) AS last_published_day
    FROM event_quality_daily
),
grouped AS (
    SELECT
        e.user_pseudo_id,
        e.session_id,
        MIN(e.source_day) AS session_day,
        MAX(e.source_day) AS latest_source_day,
        COUNT(*)::BIGINT AS event_count,
        COUNT(*) FILTER (WHERE e.is_purchase)::BIGINT AS purchase_count,
        BOOL_OR(e.is_purchase) AS converted,
        FIRST(
            e.device
            ORDER BY
                e.is_invalid_timestamp ASC,
                CASE WHEN NOT e.is_invalid_timestamp THEN e.event_timestamp END ASC NULLS LAST,
                e.device ASC
        ) AS device,
        FIRST(
            e.country
            ORDER BY
                e.is_invalid_timestamp ASC,
                CASE WHEN NOT e.is_invalid_timestamp THEN e.event_timestamp END ASC NULLS LAST,
                e.country ASC
        ) AS country,
        FIRST(
            e.medium
            ORDER BY
                e.is_invalid_timestamp ASC,
                CASE WHEN NOT e.is_invalid_timestamp THEN e.event_timestamp END ASC NULLS LAST,
                e.medium ASC
        ) AS medium,
        COUNT(DISTINCT e.device) > 1 AS has_device_conflict,
        COUNT(DISTINCT e.country) > 1 AS has_country_conflict,
        COUNT(DISTINCT e.medium) > 1 AS has_medium_conflict,
        BOOL_OR(e.is_number_conflict) AS has_session_number_param_conflict,
        COUNT(DISTINCT CASE WHEN e.session_number > 0 THEN e.session_number END) > 1 AS has_multiple_session_numbers,
        BOOL_OR(e.is_invalid_session_number) AS has_invalid_session_number,
        CASE
            WHEN NOT BOOL_OR(e.is_number_conflict)
             AND COUNT(DISTINCT CASE WHEN e.session_number > 0 THEN e.session_number END) = 1
            THEN MIN(CASE WHEN e.session_number > 0 THEN e.session_number END)
            ELSE NULL
        END AS observed_session_number,
        CASE
            WHEN BOOL_OR(e.is_number_conflict) THEN 'Unknown'
            WHEN COUNT(DISTINCT CASE WHEN e.session_number > 0 THEN e.session_number END) <> 1 THEN 'Unknown'
            WHEN MIN(CASE WHEN e.session_number > 0 THEN e.session_number END) = 1 THEN 'New'
            WHEN MIN(CASE WHEN e.session_number > 0 THEN e.session_number END) > 1 THEN 'Returning'
            ELSE 'Unknown'
        END AS customer_type,
        NOT BOOL_OR(COALESCE(e.event_name = 'session_start', FALSE)) AS is_missing_start,
        MIN(e.source_day) <> MAX(e.source_day) AS is_cross_day,
        (
            MIN(e.source_day) = ANY_VALUE(b.first_published_day)
            OR MAX(e.source_day) = ANY_VALUE(b.last_published_day)
        ) AS is_boundary_session,
        BOOL_OR(e.is_invalid_timestamp) AS has_invalid_timestamp,
        NOT BOOL_OR(NOT e.is_invalid_timestamp) AS is_untimed_session
    FROM normalized_events AS e
    CROSS JOIN dataset_bounds AS b
    WHERE e.is_eligible
    GROUP BY e.user_pseudo_id, e.session_id
)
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
    observed_session_number,
    customer_type,
    is_missing_start,
    is_cross_day,
    is_boundary_session,
    has_device_conflict,
    has_country_conflict,
    has_medium_conflict,
    has_session_number_param_conflict,
    has_multiple_session_numbers,
    (has_session_number_param_conflict OR has_multiple_session_numbers) AS has_session_number_conflict,
    has_invalid_session_number,
    (device = 'Unknown') AS is_unknown_device,
    (country = 'Unknown') AS is_unknown_country,
    (medium = 'Unknown') AS is_unknown_medium,
    has_invalid_timestamp,
    is_untimed_session
FROM grouped;
