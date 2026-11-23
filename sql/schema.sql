PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS assets (
    asset_id INTEGER PRIMARY KEY,
    hostname TEXT NOT NULL,
    asset_tier INTEGER CHECK (asset_tier BETWEEN 1 AND 3), -- 1: Crown Jewels, 2: Internal, 3: Edge
    os_family TEXT,
    replacement_value REAL,
    daily_downtime_cost REAL
);

CREATE TABLE IF NOT EXISTS network_edges (
    source_asset_id INTEGER REFERENCES assets(asset_id),
    target_asset_id INTEGER REFERENCES assets(asset_id),
    trust_weight REAL CHECK (trust_weight BETWEEN 0.0 AND 1.0),
    PRIMARY KEY (source_asset_id, target_asset_id)
);

CREATE TABLE IF NOT EXISTS vulnerabilities (
    cve_id TEXT PRIMARY KEY,
    cvss_base_score REAL,
    epss_score REAL,
    published_at TEXT NOT NULL,
    is_kev INTEGER DEFAULT 0 CHECK (is_kev IN (0, 1))
);

CREATE TABLE IF NOT EXISTS asset_vulnerabilities (
    asset_id INTEGER REFERENCES assets(asset_id),
    cve_id TEXT REFERENCES vulnerabilities(cve_id),
    detected_at TEXT NOT NULL,
    patched_at TEXT,
    PRIMARY KEY (asset_id, cve_id)
);

CREATE TABLE IF NOT EXISTS incidents (
    incident_id INTEGER PRIMARY KEY,
    occurred_at TEXT NOT NULL,
    attack_vector TEXT,
    primary_asset_id INTEGER REFERENCES assets(asset_id),
    records_compromised INTEGER,
    direct_loss_usd REAL,
    business_interruption_usd REAL,
    regulatory_fine_usd REAL
);