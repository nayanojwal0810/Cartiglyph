CREATE OR REPLACE TABLE session_journeys AS
WITH stage_events AS (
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
viewed_stage AS (
    SELECT
        user_pseudo_id,
        session_id,
        MIN(event_timestamp) AS view_timestamp
    FROM stage_events
    WHERE event_name = 'view_item'
    GROUP BY user_pseudo_id, session_id
),
cart_stage AS (
    SELECT
        e.user_pseudo_id,
        e.session_id,
        MIN(e.event_timestamp) AS cart_timestamp
    FROM stage_events AS e
    INNER JOIN viewed_stage AS v
        ON e.user_pseudo_id = v.user_pseudo_id
       AND e.session_id = v.session_id
    WHERE e.event_name = 'add_to_cart'
      AND e.event_timestamp > v.view_timestamp
    GROUP BY e.user_pseudo_id, e.session_id
),
checkout_stage AS (
    SELECT
        e.user_pseudo_id,
        e.session_id,
        MIN(e.event_timestamp) AS checkout_timestamp
    FROM stage_events AS e
    INNER JOIN cart_stage AS c
        ON e.user_pseudo_id = c.user_pseudo_id
       AND e.session_id = c.session_id
    WHERE e.event_name = 'begin_checkout'
      AND e.event_timestamp > c.cart_timestamp
    GROUP BY e.user_pseudo_id, e.session_id
),
purchase_stage AS (
    SELECT
        e.user_pseudo_id,
        e.session_id,
        MIN(e.event_timestamp) AS purchase_timestamp
    FROM stage_events AS e
    INNER JOIN checkout_stage AS ch
        ON e.user_pseudo_id = ch.user_pseudo_id
       AND e.session_id = ch.session_id
    WHERE e.event_name = 'purchase'
      AND e.event_timestamp > ch.checkout_timestamp
    GROUP BY e.user_pseudo_id, e.session_id
)
SELECT
    s.user_pseudo_id,
    s.session_id,
    v.view_timestamp,
    c.cart_timestamp,
    ch.checkout_timestamp,
    p.purchase_timestamp,
    (v.view_timestamp IS NOT NULL) AS viewed,
    (c.cart_timestamp IS NOT NULL) AS cart,
    (ch.checkout_timestamp IS NOT NULL) AS checkout,
    (p.purchase_timestamp IS NOT NULL) AS ordered_purchase
FROM sessions AS s
LEFT JOIN viewed_stage AS v
    ON s.user_pseudo_id = v.user_pseudo_id
   AND s.session_id = v.session_id
LEFT JOIN cart_stage AS c
    ON s.user_pseudo_id = c.user_pseudo_id
   AND s.session_id = c.session_id
LEFT JOIN checkout_stage AS ch
    ON s.user_pseudo_id = ch.user_pseudo_id
   AND s.session_id = ch.session_id
LEFT JOIN purchase_stage AS p
    ON s.user_pseudo_id = p.user_pseudo_id
   AND s.session_id = p.session_id;
