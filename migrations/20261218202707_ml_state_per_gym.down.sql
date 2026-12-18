-- Back to one shared row: Fürstenfeldbruck's.
DELETE FROM ml_state WHERE gym_id <> 3;
ALTER TABLE ml_state DROP CONSTRAINT ml_state_pkey;
ALTER TABLE ml_state DROP COLUMN gym_id;
ALTER TABLE ml_state ADD COLUMN id SMALLINT NOT NULL DEFAULT 1 CHECK (id = 1);
ALTER TABLE ml_state ADD PRIMARY KEY (id);
