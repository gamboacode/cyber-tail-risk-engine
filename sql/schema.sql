CREATE SEQUENCE IF NOT EXISTS seq_incident_id START 1;

CREATE TABLE IF NOT EXISTS assets (
    asset_id INTEGER PRIMARY KEY,
    hostname VARCHAR(100) NOT NULL,
    asset_tier INTEGER CHECK (asset_tier BETWEEN 1 AND 3), -- 1: Crown Jewels, 2: Internal, 3: Edge
    os_family VARCHAR(50),
    replacement_value DOUBLE,
    daily_downtime_cost DOUBLE
);

CREATE TABLE IF NOT EXISTS network_edges (
    source_asset_id INTEGER REFERENCES assets(asset_id),
    target_asset_id INTEGER REFERENCES assets(asset_id),
    trust_weight DOUBLE CHECK (trust_weight BETWEEN 0.0 AND 1.0),
    PRIMARY KEY (source_asset_id, target_asset_id)
);

CREATE TABLE IF NOT EXISTS vulnerabilities (
    cve_id VARCHAR(20) PRIMARY KEY,
    cvss_base_score DOUBLE,
    epss_score DOUBLE,
    published_at TIMESTAMP NOT NULL,
    is_kev BOOLEAN DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS asset_vulnerabilities (
    asset_id INTEGER REFERENCES assets(asset_id),
    cve_id VARCHAR(20) REFERENCES vulnerabilities(cve_id),
    detected_at TIMESTAMP NOT NULL,
    patched_at TIMESTAMP,
    PRIMARY KEY (asset_id, cve_id)
);

CREATE TABLE IF NOT EXISTS incidents (
    incident_id INTEGER PRIMARY KEY DEFAULT nextval('seq_incident_id'),
    occurred_at TIMESTAMP NOT NULL,
    attack_vector VARCHAR(50),
    primary_asset_id INTEGER REFERENCES assets(asset_id),
    records_compromised BIGINT,
    direct_loss_usd DOUBLE,
    business_interruption_usd DOUBLE,
    regulatory_fine_usd DOUBLE
);