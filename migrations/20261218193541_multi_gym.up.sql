-- Follow several gyms: every per-gym row names its gym. Rows from before
-- belong to Fürstenfeldbruck (id 3, the endpoint's stud_nr).

CREATE TABLE gyms (
    id SMALLINT PRIMARY KEY CHECK (id > 0),
    key TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL
);

INSERT INTO gyms (id, key, name) VALUES
    (1, 'greifenberg', 'Greifenberg'),
    (2, 'landsberg', 'Landsberg'),
    (3, 'ffb', 'Fürstenfeldbruck'),
    (4, 'gauting', 'Gauting'),
    (5, 'thegym', 'FFB "The Gym"'),
    (6, 'germering', 'Germering');

-- Readings: one per gym and minute.
ALTER TABLE occupancy_logs
    ADD COLUMN gym_id SMALLINT NOT NULL DEFAULT 3 REFERENCES gyms (id);
ALTER TABLE occupancy_logs ALTER COLUMN gym_id DROP DEFAULT;
ALTER TABLE occupancy_logs DROP CONSTRAINT occupancy_logs_timestamp_key;
ALTER TABLE occupancy_logs
    ADD CONSTRAINT occupancy_logs_gym_timestamp_key UNIQUE (gym_id, timestamp);

ALTER TABLE occupancy_logs_quarantine
    ADD COLUMN gym_id SMALLINT NOT NULL DEFAULT 3 REFERENCES gyms (id);
ALTER TABLE occupancy_logs_quarantine ALTER COLUMN gym_id DROP DEFAULT;

-- One alert setting and one repair state per gym.
ALTER TABLE alert_settings
    ADD COLUMN gym_id SMALLINT NOT NULL DEFAULT 3 REFERENCES gyms (id);
ALTER TABLE alert_settings DROP COLUMN id;
ALTER TABLE alert_settings ADD PRIMARY KEY (gym_id);
ALTER TABLE alert_settings ALTER COLUMN gym_id DROP DEFAULT;
INSERT INTO alert_settings (gym_id, enabled, threshold_percent, updated_by)
SELECT id, false, 30, 'migration' FROM gyms WHERE id <> 3;

ALTER TABLE repair_state
    ADD COLUMN gym_id SMALLINT NOT NULL DEFAULT 3 REFERENCES gyms (id);
ALTER TABLE repair_state DROP COLUMN id;
ALTER TABLE repair_state ADD PRIMARY KEY (gym_id);
ALTER TABLE repair_state ALTER COLUMN gym_id DROP DEFAULT;
INSERT INTO repair_state (gym_id) SELECT id FROM gyms WHERE id <> 3;

-- Forecasts. benchmark_models, benchmark_scores and benchmark_selection
-- reach their gym through benchmark_runs.
ALTER TABLE forecast_log
    ADD COLUMN gym_id SMALLINT NOT NULL DEFAULT 3 REFERENCES gyms (id);
ALTER TABLE forecast_log ALTER COLUMN gym_id DROP DEFAULT;
ALTER TABLE forecast_log DROP CONSTRAINT forecast_log_pkey;
ALTER TABLE forecast_log ADD PRIMARY KEY (gym_id, made_at, horizon_hours);
DROP INDEX forecast_log_target;
CREATE INDEX forecast_log_gym_target ON forecast_log (gym_id, target);

ALTER TABLE forecast_models
    ADD COLUMN gym_id SMALLINT NOT NULL DEFAULT 3 REFERENCES gyms (id);
ALTER TABLE forecast_models ALTER COLUMN gym_id DROP DEFAULT;
ALTER TABLE forecast_models DROP CONSTRAINT forecast_models_pkey;
ALTER TABLE forecast_models ADD PRIMARY KEY (gym_id, model);

ALTER TABLE benchmark_runs
    ADD COLUMN gym_id SMALLINT NOT NULL DEFAULT 3 REFERENCES gyms (id);
ALTER TABLE benchmark_runs ALTER COLUMN gym_id DROP DEFAULT;
CREATE INDEX benchmark_runs_gym_id ON benchmark_runs (gym_id, id);

ALTER TABLE forecast_selection
    ADD COLUMN gym_id SMALLINT NOT NULL DEFAULT 3 REFERENCES gyms (id);
ALTER TABLE forecast_selection ALTER COLUMN gym_id DROP DEFAULT;
ALTER TABLE forecast_selection DROP CONSTRAINT forecast_selection_pkey;
ALTER TABLE forecast_selection ADD PRIMARY KEY (gym_id, bucket);

ALTER TABLE live_forecasts
    ADD COLUMN gym_id SMALLINT NOT NULL DEFAULT 3 REFERENCES gyms (id);
ALTER TABLE live_forecasts ALTER COLUMN gym_id DROP DEFAULT;
ALTER TABLE live_forecasts DROP CONSTRAINT live_forecasts_pkey;
ALTER TABLE live_forecasts ADD PRIMARY KEY (gym_id, model, target);

ALTER TABLE forecast_history
    ADD COLUMN gym_id SMALLINT NOT NULL DEFAULT 3 REFERENCES gyms (id);
ALTER TABLE forecast_history ALTER COLUMN gym_id DROP DEFAULT;
ALTER TABLE forecast_history DROP CONSTRAINT forecast_history_pkey;
ALTER TABLE forecast_history ADD PRIMARY KEY (gym_id, target);

ALTER TABLE model_forecast_log
    ADD COLUMN gym_id SMALLINT NOT NULL DEFAULT 3 REFERENCES gyms (id);
ALTER TABLE model_forecast_log ALTER COLUMN gym_id DROP DEFAULT;
ALTER TABLE model_forecast_log DROP CONSTRAINT model_forecast_log_pkey;
ALTER TABLE model_forecast_log ADD PRIMARY KEY (gym_id, made_at, model);
