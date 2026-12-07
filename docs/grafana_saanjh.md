# Grafana panels for Saanjh (on the Pi's existing Grafana, port 3000)

the panel's original existing panels keep working unchanged: the fused controller still writes `pzem3_data`,
`pzem4_data`, `dc_meter_data` and `relay_events` every second, in the panel's original format. These panels add
Saanjh's view. Data source: the MySQL source the panel's original dashboards already use (database `power_monitor`).

First create the tables once: `mysql -u solaruser -p power_monitor < sql/saanjh_tables.sql`, then run
the controller with `--mysql` (and `SAANJH_DB_PASSWORD` set, see the README).

In each panel: Add > Visualization > pick the type below, choose the MySQL data source, switch the
query editor to **Code**, paste the query, and set **Format** as stated.

## 1. Source voltages (Time series, Format: Time series)

```sql
SELECT ts AS time, source AS metric, voltage AS value
FROM saanjh_sources WHERE $__timeFilter(ts) ORDER BY ts
```
Add thresholds at 216 and 244 V (the ±6 % band) and 100 V (dead) so a sag is obvious.

## 2. Load on each source against what it may carry (Time series, Format: Time series)

```sql
SELECT ts AS time, CONCAT(source, ' load') AS metric, power_w AS value
FROM saanjh_sources WHERE $__timeFilter(ts)
UNION ALL
SELECT ts AS time, CONCAT(source, ' may carry') AS metric, cap_w AS value
FROM saanjh_sources WHERE $__timeFilter(ts)
ORDER BY time
```
Style the "may carry" series as dashed lines.

## 3. Battery state of charge (Time series, Format: Time series, unit Percent 0.0-1.0)

```sql
SELECT ts AS time, source AS metric, soc AS value
FROM saanjh_sources WHERE $__timeFilter(ts) AND soc IS NOT NULL ORDER BY ts
```
Threshold at 0.4: below it Saanjh serves only essentials from that battery.

## 4. Which source feeds each output (State timeline, Format: Table)

```sql
SELECT ts AS time, output, source
FROM saanjh_outputs WHERE $__timeFilter(ts) ORDER BY ts
```
Add the transformation **Partition by values** on `output`, then in Value mappings give `-` the
text "open" and a red colour.

## 5. Essential lights on or dark (State timeline, Format: Table)

```sql
SELECT ts AS time, output, essential_ok
FROM saanjh_outputs WHERE $__timeFilter(ts) ORDER BY ts
```
Partition by `output`; value mappings 1 = "lit" (green), 0 = "dark" (red).

## 6. Served against wanted per output (Time series, Format: Time series)

```sql
SELECT ts AS time, CONCAT(output, ' served') AS metric, served_w AS value
FROM saanjh_outputs WHERE $__timeFilter(ts)
UNION ALL
SELECT ts AS time, CONCAT(output, ' wanted') AS metric, demand_w AS value
FROM saanjh_outputs WHERE $__timeFilter(ts)
ORDER BY time
```

## 7. Events (Table, Format: Table)

```sql
SELECT ts AS time, policy, kind, detail
FROM saanjh_events WHERE $__timeFilter(ts) ORDER BY ts DESC LIMIT 200
```

## 8. Essential-dark minutes by policy (Stat, Format: Table)

Rows are written every 5 s, so each dark row is 5/60 of a minute.

```sql
SELECT policy, ROUND(SUM(essential_ok = 0) * 5 / 60, 1) AS dark_output_minutes
FROM saanjh_outputs WHERE $__timeFilter(ts) GROUP BY policy
```
If you change `saanjh_every_s` in `config/panel.yaml`, change the 5 here too.
