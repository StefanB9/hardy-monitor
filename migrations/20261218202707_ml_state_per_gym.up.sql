-- One nightly-run state per gym: a shared last attempt would let one gym's
-- run suppress every other gym's. The existing row is Fürstenfeldbruck's.
ALTER TABLE ml_state
    ADD COLUMN gym_id SMALLINT NOT NULL DEFAULT 3 REFERENCES gyms (id);
ALTER TABLE ml_state DROP COLUMN id;
ALTER TABLE ml_state ADD PRIMARY KEY (gym_id);
ALTER TABLE ml_state ALTER COLUMN gym_id DROP DEFAULT;
INSERT INTO ml_state (gym_id) SELECT id FROM gyms WHERE id <> 3;
