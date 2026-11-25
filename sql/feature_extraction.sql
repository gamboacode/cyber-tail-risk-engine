-- Query 1: Incident arrival timeline and inter-arrival deltas for Hawkes MLE
-- Optional filter: add `WHERE attack_vector = ?` or filter in Python/SQL as needed.
WITH ordered_incidents AS (
    SELECT
        incident_id,
        occurred_at,
        attack_vector,
        primary_asset_id,
        julianday(occurred_at) AS jd,
        MIN(julianday(occurred_at)) OVER () AS start_jd,
        LAG(julianday(occurred_at)) OVER (
            ORDER BY occurred_at ASC, incident_id ASC
        ) AS prev_jd
    FROM incidents
)
SELECT
    incident_id,
    occurred_at,
    attack_vector,
    primary_asset_id,
    ROUND((jd - start_jd) / 365.25, 8) AS t_years,
    ROUND(jd - prev_jd, 6) AS delta_t_days,
    ROUND((jd - prev_jd) / 365.25, 8) AS delta_t_years
FROM ordered_incidents
ORDER BY occurred_at ASC, incident_id ASC;

-- Query 2: Empirical patching / remediation durations and open exposure by asset tier
WITH remediation_events AS (
    SELECT
        a.asset_tier,
        a.os_family,
        v.is_kev,
        av.detected_at,
        av.patched_at,
        CASE
            WHEN av.patched_at IS NOT NULL THEN julianday(av.patched_at) - julianday(av.detected_at)
            ELSE NULL
        END AS days_to_patch
    FROM asset_vulnerabilities AS av
    JOIN assets AS a
        ON av.asset_id = a.asset_id
    JOIN vulnerabilities AS v
        ON av.cve_id = v.cve_id
)
SELECT
    asset_tier,
    COUNT(*) AS total_exposure_records,
    SUM(CASE WHEN patched_at IS NOT NULL THEN 1 ELSE 0 END) AS patched_count,
    SUM(CASE WHEN patched_at IS NULL THEN 1 ELSE 0 END) AS open_unpatched_count,
    ROUND(
        100.0 * SUM(CASE WHEN patched_at IS NOT NULL THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0),
        2
    ) AS pct_patched,
    ROUND(AVG(days_to_patch), 2) AS mean_days_to_patch,
    ROUND(MIN(days_to_patch), 2) AS min_days_to_patch,
    ROUND(MAX(days_to_patch), 2) AS max_days_to_patch
FROM remediation_events
GROUP BY asset_tier
ORDER BY asset_tier ASC;

-- Query 3: 3-hop downstream network blast radius from Tier-3 assets
WITH RECURSIVE blast_walk(
    root_asset_id,
    current_asset_id,
    hop_count,
    path_trust,
    visited_path
) AS (
    SELECT
        a.asset_id AS root_asset_id,
        a.asset_id AS current_asset_id,
        0 AS hop_count,
        1.0 AS path_trust,
        ',' || CAST(a.asset_id AS TEXT) || ',' AS visited_path
    FROM assets AS a
    WHERE a.asset_tier = 3

    UNION ALL

    SELECT
        bw.root_asset_id,
        ne.target_asset_id AS current_asset_id,
        bw.hop_count + 1 AS hop_count,
        bw.path_trust * ne.trust_weight AS path_trust,
        bw.visited_path || CAST(ne.target_asset_id AS TEXT) || ',' AS visited_path
    FROM blast_walk AS bw
    JOIN network_edges AS ne
        ON bw.current_asset_id = ne.source_asset_id
    WHERE bw.hop_count < 3
      AND INSTR(bw.visited_path, ',' || CAST(ne.target_asset_id AS TEXT) || ',') = 0
),
reachable_targets AS (
    -- Distinct downstream targets reached per root asset within 1..3 hops (taking max path trust)
    SELECT
        root_asset_id,
        current_asset_id AS target_asset_id,
        MIN(hop_count) AS min_hops,
        MAX(path_trust) AS max_path_trust
    FROM blast_walk
    WHERE hop_count >= 1
    GROUP BY root_asset_id, current_asset_id
)
SELECT
    root.asset_id AS source_asset_id,
    root.hostname AS source_hostname,
    root.replacement_value AS source_replacement_value,
    root.daily_downtime_cost AS source_daily_downtime_cost,
    COUNT(rt.target_asset_id) AS reachable_assets_3hops,
    ROUND(COALESCE(SUM(tgt.replacement_value), 0.0), 2) AS downstream_replacement_value_3hops,
    ROUND(COALESCE(SUM(tgt.daily_downtime_cost), 0.0), 2) AS downstream_daily_downtime_3hops,
    ROUND(
        COALESCE(
            SUM((tgt.replacement_value + tgt.daily_downtime_cost) * rt.max_path_trust),
            0.0
        ),
        2
    ) AS trust_weighted_exposure_3hops
FROM assets AS root
LEFT JOIN reachable_targets AS rt
    ON root.asset_id = rt.root_asset_id
LEFT JOIN assets AS tgt
    ON rt.target_asset_id = tgt.asset_id
WHERE root.asset_tier = 3
GROUP BY
    root.asset_id,
    root.hostname,
    root.replacement_value,
    root.daily_downtime_cost
ORDER BY trust_weighted_exposure_3hops DESC, source_asset_id ASC
LIMIT 15;