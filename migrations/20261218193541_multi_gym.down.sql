-- Back to one gym: only Fürstenfeldbruck's (id 3) rows can be kept.

ALTER TABLE model_forecast_log DROP CONSTRAINT model_forecast_log_pkey;
DELETE FROM model_forecast_log WHERE gym_id <> 3;
ALTER TABLE model_forecast_log DROP COLUMN gym_id;
ALTER TABLE model_forecast_log ADD PRIMARY KEY (made_at, model);

ALTER TABLE forecast_history DROP CONSTRAINT forecast_history_pkey;
DELETE FROM forecast_history WHERE gym_id <> 3;
ALTER TABLE forecast_history DROP COLUMN gym_id;
ALTER TABLE forecast_history ADD PRIMARY KEY (target);

ALTER TABLE live_forecasts DROP CONSTRAINT live_forecasts_pkey;
DELETE FROM live_forecasts WHERE gym_id <> 3;
ALTER TABLE live_forecasts DROP COLUMN gym_id;
ALTER TABLE live_forecasts ADD PRIMARY KEY (model, target);

ALTER TABLE forecast_selection DROP CONSTRAINT forecast_selection_pkey;
DELETE FROM forecast_selection WHERE gym_id <> 3;
ALTER TABLE forecast_selection DROP COLUMN gym_id;
ALTER TABLE forecast_selection ADD PRIMARY KEY (bucket);

-- Cascades to benchmark_models, benchmark_scores and benchmark_selection.
DELETE FROM benchmark_runs WHERE gym_id <> 3;
DROP INDEX benchmark_runs_gym_id;
ALTER TABLE benchmark_runs DROP COLUMN gym_id;

ALTER TABLE forecast_models DROP CONSTRAINT forecast_models_pkey;
DELETE FROM forecast_models WHERE gym_id <> 3;
ALTER TABLE forecast_models DROP COLUMN gym_id;
ALTER TABLE forecast_models ADD PRIMARY KEY (model);

DROP INDEX forecast_log_gym_target;
ALTER TABLE forecast_log DROP CONSTRAINT forecast_log_pkey;
DELETE FROM forecast_log WHERE gym_id <> 3;
ALTER TABLE forecast_log DROP COLUMN gym_id;
ALTER TABLE forecast_log ADD PRIMARY KEY (made_at, horizon_hours);
CREATE INDEX forecast_log_target ON forecast_log (target);

DELETE FROM repair_state WHERE gym_id <> 3;
ALTER TABLE repair_state DROP CONSTRAINT repair_state_pkey;
ALTER TABLE repair_state DROP COLUMN gym_id;
ALTER TABLE repair_state ADD COLUMN id SMALLINT NOT NULL DEFAULT 1 CHECK (id = 1);
ALTER TABLE repair_state ADD PRIMARY KEY (id);

DELETE FROM alert_settings WHERE gym_id <> 3;
ALTER TABLE alert_settings DROP CONSTRAINT alert_settings_pkey;
ALTER TABLE alert_settings DROP COLUMN gym_id;
ALTER TABLE alert_settings ADD COLUMN id SMALLINT NOT NULL DEFAULT 1 CHECK (id = 1);
ALTER TABLE alert_settings ADD PRIMARY KEY (id);

DELETE FROM occupancy_logs_quarantine WHERE gym_id <> 3;
ALTER TABLE occupancy_logs_quarantine DROP COLUMN gym_id;

ALTER TABLE occupancy_logs DROP CONSTRAINT occupancy_logs_gym_timestamp_key;
DELETE FROM occupancy_logs WHERE gym_id <> 3;
ALTER TABLE occupancy_logs DROP COLUMN gym_id;
ALTER TABLE occupancy_logs
    ADD CONSTRAINT occupancy_logs_timestamp_key UNIQUE (timestamp);

DROP TABLE gyms;
