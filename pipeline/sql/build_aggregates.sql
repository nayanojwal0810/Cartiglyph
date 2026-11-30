CREATE OR REPLACE TABLE session_metrics AS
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
GROUP BY
    s.session_day,
    s.device,
    s.country,
    s.medium,
    s.customer_type
ORDER BY
    s.session_day,
    s.device,
    s.country,
    s.medium,
    s.customer_type;
