-- Saanjh's own tables, next to the panel's original (pzem3_data, pzem4_data, dc_meter_data, relay_events) in power_monitor.
-- Run once on the Pi:   mysql -u solaruser -p power_monitor < sql/saanjh_tables.sql
-- Safe to run again: nothing is dropped.

CREATE TABLE IF NOT EXISTS saanjh_sources (
  id        BIGINT AUTO_INCREMENT PRIMARY KEY,
  ts        DATETIME    NOT NULL,
  policy    VARCHAR(8)  NOT NULL,          -- transfer | saanjh (who was in control)
  source    VARCHAR(8)  NOT NULL,          -- DC1 DC2 AC1 AC2
  voltage   FLOAT,                         -- AC volts (inverters: 230 when running, 0 when off)
  power_w   FLOAT,                         -- AC watts delivered
  cap_w     FLOAT,                         -- what it may carry now (after any load limit)
  health    VARCHAR(12),                   -- good degraded poor dead overvolt
  soc       FLOAT NULL,                    -- battery state of charge 0..1 (inverters only)
  INDEX (ts), INDEX (source, ts)
);

CREATE TABLE IF NOT EXISTS saanjh_outputs (
  id            BIGINT AUTO_INCREMENT PRIMARY KEY,
  ts            DATETIME    NOT NULL,
  policy        VARCHAR(8)  NOT NULL,
  output        VARCHAR(8)  NOT NULL,      -- O1..O4
  source        VARCHAR(8)  NOT NULL,      -- source feeding it, or '-' when open
  demand_w      FLOAT,                     -- what its circuits want now
  served_w      FLOAT,                     -- what it gets
  cap_w         FLOAT NULL,                -- Saanjh's cap (NULL under the original panel software: no load control)
  voltage       FLOAT,
  essential_ok  TINYINT,                   -- 1 = its essential lights are on (or not needed now)
  circuits_on   VARCHAR(64),               -- e.g. "essential,comfort"
  INDEX (ts), INDEX (output, ts)
);

CREATE TABLE IF NOT EXISTS saanjh_events (
  id      BIGINT AUTO_INCREMENT PRIMARY KEY,
  ts      DATETIME     NOT NULL,
  policy  VARCHAR(8)   NOT NULL,
  kind    VARCHAR(12)  NOT NULL,           -- transfer protect TRIP FAULT test policy
  detail  VARCHAR(255),
  INDEX (ts)
);

-- Rows grow by about 8 every 5 s (about 140 000 a day). To keep a week:
--   DELETE FROM saanjh_sources WHERE ts < NOW() - INTERVAL 7 DAY;
--   DELETE FROM saanjh_outputs WHERE ts < NOW() - INTERVAL 7 DAY;
