# Multiple gyms

Hardy Monitor follows one gym (Fürstenfeldbruck). It is to follow all six
Hardy's gyms: collect every gym's occupancy, forecast each one with the full
suite, alert per gym, and show an overview in the GUI from which a gym is
picked.

## Gyms

All six endpoints answer the same JSON as today; the response's `gym` field
equals the URL's `stud_nr`, which becomes the gym's id.

| Id | Key | Name | Mo–Fr | Sa / So / holidays |
|---|---|---|---|---|
| 1 | `greifenberg` | Greifenberg | 06:30–23:00 | 09:00–21:00 |
| 2 | `landsberg` | Landsberg | 06:00–23:00 | 09:00–21:00 |
| 3 | `ffb` | Fürstenfeldbruck | 06:00–23:00 | 09:00–21:00 |
| 4 | `gauting` | Gauting | 06:00–22:30 | 06:00–21:00 |
| 5 | `thegym` | FFB "The Gym" | 00:00–24:00 | 00:00–24:00 |
| 6 | `germering` | Germering | 06:00–24:00 | 06:00–24:00 |

URLs: `https://portal.aidoo-online.de/workload?mandant=<mandant>&stud_nr=<id>&jsonResponse=1`
with mandants `202300178_greifenberg`, `202300182_landsberg`,
`202300180_fuerstenfeldbruck`, `202300183_gauting`, `202300181_thegym`,
`202400017_germering`.

## Findings

| Area | Today | Consequence |
|---|---|---|
| Config | One `[gym] api_url`, one `[schedule]` with whole hours | Gym list with per-gym hours at minute resolution |
| Schedule | `open_hour`/`close_hour: u32`; the closing minute itself counts as open; a closing hour of 24 is midnight | 06:30 / 22:30 need minutes; 24:00 closing puts the open closing minute on the next calendar day; The Gym never closes |
| Readings | `occupancy_logs UNIQUE (timestamp)` | Key becomes `(gym_id, timestamp)` |
| Single-row state | `alert_settings`, `repair_state` (`id = 1`) | One row per gym; `ml_state` and `forecaster_lease` stay global (one forecaster) |
| Forecast tables | `forecast_models`, `live_forecasts`, `forecast_history`, `forecast_log`, `model_forecast_log`, `benchmark_*`, `forecast_selection`, `benchmark_selection` keyed without a gym | `gym_id` in every key |
| DB API | 49 public async functions, 58 cached queries | Per-gym functions take a `GymId`; `.sqlx` regenerated |
| Repair | Writes 0 % boundary entries at opening and closing; nightly repair runs 15 min after the last closing | No boundary entries at a closing that is not one (The Gym, midnight); day end for The Gym is local midnight |
| Forecasting | ~17 min nightly for 51 models on 4 cores; grid is 96 slots per day with closed slots masked, so 24/7 needs no grid change | ~100 min nightly for six gyms, run one after another |
| Alerts | One setting, one ntfy topic, commands without a gym | Per-gym settings; commands name the gym; messages name the gym |
| GUI | Every view shows the one gym | New overview of all gyms; clicking a gym opens today's views for it |

## Decisions (agreed)

| Topic | Decision |
|---|---|
| Gym identity | `GymId(i16)` newtype = the API's `stud_nr`; each response is checked against the gym it was fetched for (mismatch → validation error, nothing stored) |
| Gym list | Config is the source: `[[gyms]]` with `id`, `key`, `name`, `api_url`, `weekday`/`weekend` hours (`open = "HH:MM"`, `close = "HH:MM"`, `"24:00"` allowed); defaults are the six gyms above. A `gyms` table (`id`, `key`, `name`) exists only so every row references a known gym; the daemon upserts it from config at start-up. Validation rejects duplicate ids/keys and `open >= close` |
| Hours per gym | As in the table above; holidays use weekend hours for every gym (today's rule) |
| Existing data | All existing rows belong to gym 3 (FFB); the migration fills `gym_id = 3` |
| Forecasting | Full suite for all six gyms |
| Alerts | Settings per gym; phone commands name the gym |
| GUI | Overview of all gyms; clicking a gym selects it |
| Holidays | Gyms without listed holiday hours (Greifenberg, FFB) use their weekend hours on holidays |
| Commands without a gym | Rejected with a hint naming the gym keys; `status` alone answers for all gyms |
| Storage | No pruning for now; revisit if the Neon plan's storage runs short |
| Nightly timing | Each gym's run becomes due after its own closing (The Gym, Germering: after midnight); runs queue one at a time (~17 min each, ~100 min a night); live forecasts keep publishing meanwhile |

## Design

### Schedule (hardy-core)

- `ScheduleHours { open: LocalTime, close: LocalTime }` where the
  `LocalTime` type holds minutes since midnight `0..=1440` (so `24:00` exists),
  deserialised from `"HH:MM"`. `GymSchedule` stores minutes.
- `is_open(t)`: open in `[open, close)` of the local day, plus the closing
  minute itself (today's rule). For a 24:00 closing the closing minute is
  00:00 of the next day, so `is_open` also checks the previous day's closing.
- `always_open()`: true when both day kinds are 00:00–24:00. For such a gym
  `next_closing_after` / `last_closing_at_or_before` return local midnight (the
  day boundary), which is what repair, retrain timing and features use as
  "end of day"; the GUI shows "open 24/7" instead of a closing time.
- The existing whole-hour accessors (`get_open_hour`, …) are replaced by
  minute-based ones; their callers (≈170 uses across crates) move along.

### Config

```toml
[[gyms]]
id = 3
key = "ffb"
name = "Fürstenfeldbruck"
api_url = "https://portal.aidoo-online.de/workload?mandant=202300180_fuerstenfeldbruck&stud_nr=3&jsonResponse=1"
weekday = { open = "06:00", close = "23:00" }
weekend = { open = "09:00", close = "21:00" }
```

`[schedule]` keeps only `timezone` (shared). `[gym]` is removed; an old
config that still has it is rejected with a message naming the new section.

### Schema (one reversible migration)

- `gyms (id SMALLINT PRIMARY KEY, key TEXT UNIQUE NOT NULL, name TEXT NOT NULL)`,
  seeded with the six gyms.
- `gym_id SMALLINT NOT NULL REFERENCES gyms` (filled with 3, no lasting
  default) on `occupancy_logs`, `occupancy_logs_quarantine`, `alert_settings`,
  `repair_state`, `forecast_log`, `forecast_models`, `benchmark_runs`,
  `forecast_selection`, `benchmark_selection`, `live_forecasts`,
  `forecast_history`, `model_forecast_log`. `benchmark_models` /
  `benchmark_scores` reach the gym through `run_id`.
- Keys: `occupancy_logs UNIQUE (gym_id, timestamp)`; `alert_settings` and
  `repair_state` primary key `gym_id` (the `id = 1` check goes; a row per gym
  inserted); `forecast_models (gym_id, model)`; `live_forecasts (gym_id, model,
  target)`; `forecast_history (gym_id, target)`; `forecast_log (gym_id,
  made_at, horizon_hours)`; `model_forecast_log (gym_id, made_at, model)`;
  `forecast_selection (gym_id, bucket)`. Indexes lead with `gym_id`.
- The down migration keeps gym 3's rows only (it cannot represent the others).

### DB API

Every per-gym function takes `gym: GymId` (first argument after `&self`).
New: `latest_readings_all()` (newest reading per gym, for the overview),
`upsert_gyms()`. Integration tests per table plus a cross-gym isolation test
(gym A's writes never show up in gym B's reads) with `TestDatabase`.

### Daemon

- One `Gym` per configured gym: id, `GymApiClient`, `GymSchedule`,
  `HealthMonitor`, `NightlyRepair`.
- Each minute tick fetches the open gyms concurrently (`join_all`, each with
  its own retry and the shared cycle budget), stores each reading under its
  gym, then evaluates that gym's alert. One gym failing never delays or
  blocks another.
- Health messages and nightly repair per gym; the repair of one gym runs at
  a time to keep the pool small.

### Forecaster

- The nightly run loops over the gyms one after another (same lease), each
  with its own schedule; progress bars show the gym. Catch-up and backfill per
  gym. A gym with too little data stays "waiting" (existing status).
- Live forecasts every quarter hour and the hourly accuracy log per open gym.
- New gyms start with no history; their models fit once enough data exists.

#### PR 2 details (agreed 2026-12-18)

Found while planning: `ml_state` is one row, and its `last_attempt_at`
decides whether the nightly run was tried since the last closing. Shared,
one gym's attempt would suppress every other gym's run.

- **`ml_state` per gym:** a second migration gives it `gym_id` (PK, references
  `gyms`). The existing row goes to gym 3, the other gyms get empty rows, and
  `upsert_gyms` adds rows for new gyms. The down migration keeps gym 3's row.
  `get_ml_state`, `request_retrain`, `start_training_attempt` and the
  finish/error updates take the gym. The GUI's "Train model" requests the
  viewed gym (FFB until PR 3).
- **One `ForecastService` per gym**, all kept in memory (agreed: about six
  times today's memory use).
- **One run at a time:** `ForecastService::tick` gets a `may_start` flag, and
  finished runs are always collected. The forecaster passes `true` only while
  no gym is running or backfilling, so gyms take turns (in config order when
  several are due). Each gym's nightly run is due 15 minutes after its own
  closing: Gauting 22:45, FFB/Landsberg/Greifenberg 23:15, Germering and The
  Gym 00:15.
- **Backfill:** at start-up, queued for every gym without forecast history
  (all of them with `--backfill`), and run one gym at a time under the same
  rule.
- **Live forecasts:** every quarter hour for each open gym, and for all gyms
  once at start-up. Hourly accuracy log per gym.
- **Terminal:** the progress bars and log lines name the gym. The status
  line shows each gym's state in short form.
- **New gyms** start with too little history and stay "waiting" (the
  existing status) until they have enough data.

### Alerts

- `alert_settings` per gym; the GUI edits the selected gym's row.
- Commands: `on <gym> [threshold] [duration]`, `off <gym>`, `status [gym]`
  (no gym: all gyms). Gym = key (`ffb`, `thegym`, …).
- Alert and health messages start with the gym name. `closing` for The Gym
  means local midnight.

### GUI

- New first view **Gyms**: a card per gym with name, current occupancy (colour
  scale), open/closed (or "24/7"), freshness, today's line, and the next
  quiet hour where a forecast exists. Clicking a card selects the gym and
  opens **Now**.
- The sidebar shows the selected gym with a way back to the overview; all
  existing views load for the selected gym. The choice is remembered between
  starts.
- Window title: "Hardy's Gym Monitor — <gym>".

#### PR 3 details (agreed 2026-12-18)

- **Gyms overview:** a card per configured gym with its current occupancy (on the
  colour scale), open/closed or "24/7", and whether the reading is live or
  stale. Today's line and the next quiet hour are added where the card has room.
  The overview polls `latest_readings_all()` (newest reading per gym, one query).
  Clicking a card selects the gym and opens **Now**.
- **Selected gym:** every view, the tray (tooltip and status dot) and the
  desktop popups follow it. Switching clears the loaded data and reloads it for
  the new gym.
- **Remembered:** the selected gym is kept per computer in `gui.json` next to
  `plan.json`. The GUI opens on that gym's Now view, and on the overview only
  on the first start (or when the remembered gym is no longer configured).
- **Sidebar:** shows the selected gym's name with a "Gyms" entry back to the
  overview. **Window title:** "Hardy's Gym Monitor — <gym>".

## Delivery

Each step is a PR into `dev`, written test-first, with the pre-merge
checklist run.

1. **Core + daemon:** `GymId`, gym config, minute-resolution schedule
   (24:00, 24/7), migration, DB API per gym, daemon fetching all gyms. The GUI
   and forecaster are moved to the new API for gym 3 only, so the workspace
   keeps building. After merging, all six gyms collect data.
2. **Forecaster per gym.**
3. **GUI:** overview and gym selection.
4. **Alerts per gym:** settings, commands, messages.

## Dependencies

None new.

## PR 4 details: alerts per gym

Approved answers: `all` may stand for every gym; `status` without a gym
answers with one line per gym.

- **Grammar:** `on <gym|all> [<0-100>[%]] [closing | always | <1-12>h]`,
  `off <gym|all>`, `status [<gym|all>]`. The gym is the token right after the
  verb and is a configured key (`ffb`, `thegym`, …). `on` / `off` without a
  gym, or with an unknown one, is rejected with a reply naming the keys.
- **Parsing:** `ControlCommand` gains a `target: Target { All, Gym(GymKey) }`;
  the parser only checks the shape, the service resolves keys against the
  configured gyms.
- **Daemon:** one `AlertService` holds an engine and schedule per gym (cooldown
  and dip tracking are per gym) and evaluates every stored reading of every
  gym, not only the primary one. `closing` follows each gym's own hours (local
  midnight for The Gym).
- **Messages:** alerts read "Gauting: Quiet now: 18% (below 25%)"; replies
  give one "<name>: <state>" line per gym changed or asked about. Health
  messages already carry the gym name.
- **GUI:** the alert controls already edit the selected gym's row; switching
  gyms resets the desktop-popup engine so a dip at one gym is not carried to
  another.
