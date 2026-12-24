# Hardy Monitor Engineering Standards

Gym occupancy monitoring application built in Rust. Fetches real-time occupancy data, stores in PostgreSQL, analyzes historical patterns, predicts future occupancy via ML, and provides an iced desktop GUI with system tray. Correctness-critical data pipeline.

## Project Structure

Cargo workspace with 5 members:

```
hardy-monitor/                         (workspace root)
├── Cargo.toml                         [workspace] manifest — all dependency versions here
├── config.toml                        Documented example configuration
├── migrations/                        sqlx migrations: gyms, occupancy_logs (+ quarantine), alert_settings,
│                                      ml_state, repair_state, forecast_log, forecast suite (forecast_models,
│                                      benchmark_runs / _models / _scores, forecast_selection, live_forecasts),
│                                      forecast_history, forecaster_lease
├── .sqlx/                             sqlx offline query cache
├── docs/plan/                         Approved plans
│
├── crates/
│   ├── hardy-core/                    (library — shared by daemon, forecaster, ML and GUI)
│   │   ├── src/
│   │   │   ├── lib.rs                 Module declarations + re-exports
│   │   │   ├── accuracy/              Accuracy measures (error sums → MAE, bias, skill, coverage, …),
│   │   │   │                          breakdowns per day, summaries of the hourly log; decisions.rs:
│   │   │   │                          whether picked quiet hours turned out quiet
│   │   │   ├── alert/                 Low-occupancy alerts: settings, engine, windows, phone commands, service
│   │   │   ├── analytics/             Stats, day analysis, peak/quiet slots, insights, period comparison,
│   │   │   │                          trend; time.rs: gym-local time helpers
│   │   │   ├── api.rs                 GymApiClient (reqwest HTTP)
│   │   │   ├── cli.rs                 Command-line options shared by daemon and GUI (--console)
│   │   │   ├── config/                AppConfig + load (TOML + env var); one file per section group;
│   │   │   │                          gyms.rs: [[gyms]] list (ids, URLs, hours); validation.rs
│   │   │   ├── db/                    Database (sqlx PgPool), per gym: gyms, readings, averages, export (CSV), alert settings,
│   │   │   │                          ml state, suite (model states), benchmark, live forecasts, repair state,
│   │   │   │                          forecast log, forecast history; schema.rs: migrations + version check
│   │   │   ├── error.rs               AppError, NetworkErrorKind, DatabaseError (thiserror)
│   │   │   ├── gym.rs                 GymId (the endpoint's stud_nr), GymKey (short name in commands)
│   │   │   ├── health.rs              HealthMonitor: outage / resumed messages for the daemon
│   │   │   ├── ntfy.rs                ntfy client (publish, poll)
│   │   │   ├── repair/                DataRepairer; steps.rs: gap filling, outliers, smoothing, boundaries;
│   │   │   │                          nightly.rs: automatic nightly repair
│   │   │   ├── retry.rs               RetryPolicy + retry() for transient errors
│   │   │   ├── schedule/              GymSchedule; hours.rs: opening/closing times; holidays.rs: Bavarian
│   │   │   │                          holidays (Easter)
│   │   │   └── traits.rs              Clock, Notifier, SystemClock, MockClock, MockNotifier
│   │   └── tests/                     Integration tests (TestDatabase / wiremock): api, api_errors,
│   │                                  db_connect, db_gyms, db_readings, db_averages, db_alert_settings, db_models,
│   │                                  schema, migrations, repair, forecast_log, forecast_history,
│   │                                  forecaster_lease, alert_service, ntfy,
│   │                                  notifier, schedule_clock; common/mod.rs: TestDatabase and
│   │                                  RawTestDatabase
│   │
│   ├── hardy-ml/                      (library — forecasting, shared by forecaster and GUI)
│   │   ├── src/                       grid (15-minute slots), history, profile, baseline; suite/ (model
│   │   │                              interface + registry, baselines, profiles/, statistical/ (smoothing,
│   │   │                              Theta, AR, Holt–Winters, Kalman; Nelder–Mead, faer OLS), packaged/
│   │   │                              (anofox-forecast + stlrs models refitted per origin, Fourier + ARIMA),
│   │   │                              tabular/ (slot features; ridge, elastic-net, spline GAM, median
│   │   │                              regression, random forest, boosted trees, SVR per horizon bucket),
│   │   │                              neural/ (burn, flex CPU backend: windows, training with early
│   │   │                              stopping; MLP, TCN, GRU, LSTM, N-BEATS, N-HiTS, PatchTST; weekly
│   │   │                              refits in the backtest), legacy wrapper, linalg, safety);
│   │   │                              benchmark/ (rolling-origin backtest, metrics + conformal
│   │   │                              intervals, ensembles, selection, past: the default forecast
│   │   │                              as it would have been); nightly, live, backfill (history
│   │   │                              rows), service, retrain, confidence, progress (stage reporting)
│   │   └── tests/service.rs           Nightly run and live publishing against a real database
│   │
│   ├── hardy-daemon/                  (binary — headless fetch loop for all configured gyms on a small
│   │   │                              cloud instance; the only process that migrates; no forecasting)
│   │   └── src/
│   │       ├── main.rs                Startup and the fetch loop
│   │       ├── cycle.rs               One fetch cycle: every open gym at once, store, log (shutdown grace)
│       ├── gyms.rs                The monitored gyms: client, hours, outage tracking, nightly repair
│   │       ├── timing.rs              Minute alignment and drift correction
│   │       ├── connect.rs             Database connect with retry, health and schema checks
│   │       ├── upkeep.rs              Nightly repair per gym, schema check
│   │       └── logging.rs             tracing setup (console / rotated file)
│   │
│   ├── hardy-forecaster/              (binary — long-running forecasting on a stronger machine; one at a
│   │   │                              time via a lease row (works through poolers); waits for the
│   │   │                              daemon's migrations)
│   │   └── src/
│   │       ├── main.rs                Startup (schema wait, lock, a service per gym) and the minute loop:
│   │       │                          nightly runs, quarter-hour publishing
│   │       ├── gyms.rs                A forecasting service per gym; one runs (nightly run or backfill)
│   │       │                          at a time
│   │       ├── args.rs                Command line: shared options plus --backfill
│   │       ├── lease.rs               Lease holder id, renewal tracking (stop when lost)
│   │       ├── forecasts.rs           Live forecasts every quarter hour while open, hourly accuracy log
│   │       ├── status.rs              Status line between runs: busy gym, models per gym
│   │       ├── progress.rs            Terminal progress bars (indicatif), labelled with the gym; log lines
│   │       │                          above the bars
│   │       └── logging.rs             tracing setup (rotated file; console with --console / debug)
│   │
│   └── hardy-gui/                     (binary + library — iced desktop GUI)
│       ├── assets/icon.png
│       └── src/
│           ├── main.rs                Entry point, tray icon, iced runner
│           ├── lib.rs                 Module declarations
│           ├── app/                   HardyMonitorApp (mod), message (Message, ViewMode; results tagged with
│           │                          their gym), update, gyms (overview, switching gym), data
│           │                          (applying loaded data), data_tab (Data tab loads, period, scroll),
│           │                          forecasts (Forecasts tab loads, sub-page, period, model picked),
│           │                          maintenance (export/repair), view (shell), sidebar, tasks (DB loads)
│           ├── gui_settings.rs        gui.json: the gym last shown (per computer)
│           ├── gym_cards.rs           Overview cards: occupancy while open, opening state, today's line
│           ├── style.rs               Design tokens: colours, occupancy scale, type/spacing scales
│           ├── forecasting.rs         Forecast state: published forecast, model states, quiet window
│           ├── leaderboard/           Forecast models table: benchmark error per horizon, standing;
│           │                          order.rs: column sort, family filter, picker order
│           ├── performance/           Forecasts tab figures: period, measures over time, live scores per
│           │                          model (live.rs), a model's detail (model.rs), misses, worst days
│           │                          and decision quality (misses.rs)
│           ├── quiet_window.rs        Next quiet hour (forecast, else slot averages)
│           ├── time_range.rs          ChartRange / AnalyticsRange and the instants they cover
│           ├── data_table.rs          Data tab: day/week periods, rows in view, reading counts by source
│           ├── freshness.rs           Whether the newest reading is live or stale
│           ├── tray.rs                Tray tooltip and status dot
│           ├── alerts.rs              Alert controls (shared settings, desktop popups)
│           ├── notifier.rs            SystemNotifier (desktop popups)
│           ├── widgets/               Canvas widgets: gauge, heatmap/ (grid.rs: WeekGrid; occupancy or error
│           │                          scale), sparkline (today's line on a card), history_chart/
│           │                          (plot, layers, past forecast layer, axis), plot/ (line chart,
│           │                          scatter plot)
│           └── views/                 gyms (overview), now/, week, data (readings table), insights, plan/, forecasts/
│                                      (overview, models, model detail, leaderboard, hourly log, when &
│                                      where, intervals & bias, misses & days),
│                                      maintenance/ (repair, export), schema_notice, opening;
│                                      components/ (cards, buttons, …)
```

**Dependency boundary:** core ← ml ← forecaster / gui; core ← daemon. Core has zero GUI or ML dependencies; `hardy-ml` depends only on core plus ML crates; the forecaster and the GUI depend on core and ml, the daemon on core only. GUI-only crates stay in `hardy-gui`. Never reverse.

## Planning Process

**Planning is interactive, not autonomous.** When asked to plan a step or feature:

1. Research the codebase and external dependencies. Present findings.
2. **Ask questions** before finalizing the plan — surface ambiguities, trade-offs, API changes, and design decisions that need the user's input.
3. Only finalize and save the plan after the user has reviewed and approved the approach.
4. Save the final plan to `docs/plan/` before implementation begins.

Do not silently make architectural decisions. If the implementation plan document conflicts with the current codebase state (e.g., outdated dependency versions, changed APIs), flag the discrepancy and ask how to proceed.

## Quick Reference

```bash
cargo nextest run --workspace                 # All workspace tests (use nextest, not cargo test)
cargo nextest run -p hardy-core               # Core-only tests
cargo clippy --workspace --all-targets        # Zero warnings required (includes tests)
cargo check --workspace --all-targets         # Type-check everything including tests
cargo fmt --all -- --check                    # Format check
cargo build -p hardy-daemon                   # Build daemon only
cargo build -p hardy-forecaster               # Build forecaster only
cargo build -p hardy-gui                      # Build GUI only
```

**Always use `cargo nextest run` instead of `cargo test`.** Nextest is the project's test runner.

**Headless GUI checks (Linux/CI-like environments):** the committed iced features target the desktop platform and do not build on a bare Linux box. For local verification only, temporarily add iced's `x11` + `tiny-skia` features, notify-rust's `z` and tray-icon's `ksni` (tray-icon has no default Linux backend and refuses to compile without one), run the GUI under `xvfb-run` with `ICED_BACKEND=tiny-skia`, skip the tray (no tray host under Xvfb) and screenshot with ImageMagick `import`. Never commit those changes.

**`--all-targets` is mandatory** for `clippy` and `check`. Lints must pass in tests and examples — not just lib/bin targets. Test code follows the same quality standards as production code.

## Test-Driven Development

**Strict red-green-refactor. No exceptions.**

1. **Red** — Write a failing test first. Run it. Confirm it fails for the right reason.
2. **Green** — Write the minimum code to make the test pass. Nothing more.
3. **Refactor** — Clean up while all tests stay green.

### Test Requirements

| Context | Requirement |
|---------|------------|
| Every public function | At least one unit test |
| Data pipeline / analytics logic | Property-based tests (`proptest`, 1000+ cases) |
| Async flows | Integration test with `#[tokio::test]` + `tokio::time::timeout` |
| API client changes | `wiremock`-based integration tests |
| Database queries | Integration test with `TestDatabase` isolation |
| `thiserror` enum variants | Test verifying each variant's Display output |

### Test Conventions

- **Naming:** `test_<unit>_<scenario>` (e.g., `test_database_rejects_duplicate_timestamp`)
- **Location:** `#[cfg(test)] mod tests` inline in the source file. Integration tests in `crates/hardy-core/tests/`.
- **Assertions:** `assert_eq!`, `assert!`, `prop_assert!`, `assert_relative_eq!` (approx)
- **Errors:** Tests return `anyhow::Result<()>` with `.context()` for diagnostics.
- **Quality:** Test code follows the same lint rules as production code. No `.unwrap()`, `.expect()`, or `panic!()` in tests — use `?` with `anyhow::Result` or `anyhow::bail!`.
- **Proptest config:** `#![proptest_config(ProptestConfig::with_cases(1000))]`
- **Database tests:** Use `TestDatabase` from `crates/hardy-core/tests/common/mod.rs` for isolated per-test databases.
- **Time mocking:** Use `MockClock` with `set_time()` / `advance()` instead of real time.
- **Notification mocking:** Use `MockNotifier` with `notification_count()`.

## Performance Rules

### Mandatory

- **Pre-allocate when size is known.** `String::with_capacity()`, `Vec::with_capacity()`.
- **`rust_decimal` or integer types for financial/percentage math where precision matters.** Use `f64` only where approximate values are acceptable (ML features, display percentages).
- **No allocation in tight loops.** Data processing and analytics paths should minimize allocations.

### Avoid

- `clone()` when a borrow suffices
- `Box<dyn Trait>` when monomorphic generics work
- `String` for fixed-vocabulary identifiers — use enums or newtypes
- `Arc<Mutex<T>>` when channels or `RwLock` suffice

## Error Handling

- **Public APIs:** Return `anyhow::Result<T>`. Add `.context("msg")` or `.with_context(|| format!(...))` (lazy) on every `?`.
- **Domain errors:** `thiserror` enums for recoverable, matchable errors (`AppError`, `DatabaseError`, `NetworkErrorKind`).
- **Retryable errors:** Use `AppError::is_retryable()` for network timeouts and pool exhaustion.
- **Forbidden everywhere (including tests):** `.unwrap()`, `.expect()`, `panic!()`, `todo!()` — enforced by lints with `--all-targets`.
- **Fallible constructors:** Return `Result<Self>` not `Self`. Validate inputs at construction.

## Coding Standards

### Lints (Cargo.toml, applied to all targets)

```
unsafe_code       = "forbid"
unwrap_used       = "deny"
expect_used       = "deny"
panic             = "deny"
todo              = "deny"
print_stdout      = "warn"
print_stderr      = "warn"
clippy::pedantic  = "warn" (priority -1)
```

These lints apply to **all code** — lib, bin, tests. Run `cargo clippy --all-targets` to verify.

### Formatting (`rustfmt.toml`)

- `max_width = 100`
- `imports_granularity = "Crate"`
- `group_imports = "StdExternalCrate"`
- `wrap_comments = true`
- `format_code_in_doc_comments = true`
- Edition 2024

### Import Order

```rust
use std::...;

use anyhow::...;       // external crates
use serde::...;

use crate::...;        // local
use super::...;
```

One blank line between groups.

### Visibility

Minimum necessary. `pub(super)` or `pub(crate)` for internal types. Private fields by default.

### Module Organization

- One responsibility per file.
- Split at ~300 lines. Convert to directory module (`mod.rs` + submodules) at ~500 lines.
- Directory modules: `mod.rs` is the coordinator (struct, trait impl, re-exports). Submodules own specific concerns.
- GUI-specific modules live in `hardy-gui`, core modules in `hardy-core`. No feature gates needed.

### Comments

- `///` doc comments on all public items.
- `// SAFETY:` for correctness reasoning (cancellation safety, invariant guarantees, why a conversion is sound).
- No trivial comments restating what code does. Comments explain *why*.

### Type Safety

- Domain types: `OccupancyLog`, `HourlyAverage`, `AppConfig`, `GymResponse`. No raw primitives in public APIs where a domain type exists.
- Trait abstractions: `Clock` and `Notifier` for testability. Always accept trait bounds, not concrete types, in functions that need time or notifications.

### Dependencies

**Rule 1: Always Disable Default Features.** Always explicitly set `default-features = false` when declaring dependencies. Only enable the specific features required.

**Rule 2: Minimum Features Enabled.** Strictly limit feature opt-ins to the absolute bare minimum required for the code to compile and run. Never use blanket features like `features = ["full"]`. This keeps compile times fast, binary sizes small, and the attack surface minimal.

**Rule 3: Deps live in the narrowest crate.** GUI-only dependencies belong in `hardy-gui/Cargo.toml`, ML-only ones in `hardy-ml/Cargo.toml`, never in `hardy-core`. All versions are defined in the workspace root `[workspace.dependencies]`.

**General:**
- New dependencies require justification: what problem, why this crate, what alternatives were considered.
- Prefer zero-cost abstractions over convenience crates.
- No exact (`=`) version pins: every dependency goes through the upgrade workflow below.

### Upgrading Dependencies

On a feature branch (`chore/upgrade-deps`), never directly on `dev`:

```bash
cargo upgrade --dry-run -vv                   # Every dependency: current, compatible and latest version
cargo upgrade                                 # Compatible upgrades (Cargo.toml and Cargo.lock)
cargo upgrade --incompatible                  # Also major / 0.x-minor upgrades: read their changelogs first
```

Then run the full check (fmt, clippy, check, nextest, as in the Pre-Merge Checklist), plus the offline cache check `SQLX_OFFLINE=true cargo check --workspace --all-targets` after an sqlx upgrade.

The forecasting crates change forecasts silently, even in patch releases (anofox-forecast 0.16.1 changed how AutoARIMA fits):

- **anofox-forecast, stlrs:** `cargo nextest run -p hardy-ml golden` pins their forecasts. If it fails, the forecasts changed: benchmark the affected models on the dev database with the old and new version (same data, same cut-off) and update the golden values only when the new version is not worse. Put the comparison in the PR.
- **burn, forust-ml, smartcore, faer:** no golden values. The suite's tests must pass; after merging, compare the leaderboard of the next nightly run with the one before.
- **Stored models:** if a crate can no longer read a model saved by the old version, the forecaster logs "stored model unreadable" and refits it in the next run. No migration is needed.

## Database & sqlx

- **Migrations:** Use `cargo sqlx migrate add -r <name>` to create reversible migration files. Run from the project root.
- **Running migrations:** Only the daemon migrates: it connects with `Migrations::Apply`, the GUI and the forecaster with `Migrations::Verify` and wait (GUI: full-window notice) until `Database::schema_status()` is `Current`. A build older than the database refuses to run (`AppError::SchemaTooNew`). `Database::new()` (tests) applies migrations. `DATABASE_URL` is read from `.env`.
- **Offline cache:** After adding or changing queries, regenerate with `cargo sqlx prepare --workspace` from the project root. Commit the `.sqlx/` directory.
- **Compile-time checked queries:** Use `sqlx::query!` and `sqlx::query_as!` — never raw string queries without compile-time verification.
- **Never hand-create migration files.** Always use the `cargo sqlx migrate add` command so timestamps are generated correctly.
- **Test isolation:** Integration tests use `TestDatabase` (creates a unique `hardy_test_*` database per test, dropped on cleanup).
- **Test database:** the tests create and drop databases on the server `DATABASE_URL` points at. Run them against the local Postgres from `docker-compose.dev.yaml`, never the production (Neon) database.
- **Poolers:** production goes through Neon's `-pooler` endpoint (transaction pooling), which shares server sessions between clients: no session state may be relied on (advisory locks, `SET`, temporary tables). Use rows in tables instead, as the forecaster lease does.

## Tracing & Observability

- **`#[instrument]`** on all public `async fn`. Use `skip(self)` or `skip_all` with explicit `fields(...)`.
- **Field syntax:** `%value` for Display, `?value` for Debug, bare primitives for Copy types.
- **Levels:** `error!` = failures requiring attention. `warn!` = degraded states. `info!` = lifecycle events. `debug!` = protocol detail.
- **Default filter:** `hardy_core=DEBUG,hardy_daemon=DEBUG` / `hardy_gui=DEBUG` (debug), `INFO` (release). Noisy crates (fontdb, wgpu, naga, iced) filtered out in GUI.
- **Override:** `RUST_LOG` env var via `EnvFilter::try_from_default_env()`.
- **Release logging:** Writes to `logs/hardy-monitor.log` (forecaster: `logs/hardy-forecaster.log`) with daily rotation via `tracing-appender`; `--console` (all binaries, parsed by `hardy_core::cli::Options`) also logs to the console.

## Git Workflow

No CI, no hooks. All verification is the developer's responsibility before merging.

### Branch Structure

```
main          Stable release branch. Always clean: compiles, all tests pass, zero warnings.
  └── dev     Integration branch. Features merge here first via PR. Periodically merged to main.
       ├── feature/<name>   New functionality
       ├── fix/<name>       Bug fixes
       ├── refactor/<name>  Code restructuring
       ├── test/<name>      Test additions/improvements
       └── docs/<name>      Documentation changes
```

### Branch Lifecycle

1. **Create** a feature branch from `dev`:
   ```bash
   git checkout dev
   git pull origin dev
   git checkout -b feature/<name>
   ```

2. **Work** on the branch. Make atomic commits (each compiles, passes tests, zero warnings).

3. **Push** the branch and open a PR targeting `dev`:
   ```bash
   git push -u origin feature/<name>
   ```

4. **Verify** locally before merging (no CI — you must run these):
   ```bash
   cargo fmt --all -- --check
   cargo clippy --workspace --all-targets
   cargo nextest run --workspace
   ```

5. **Merge** the PR into `dev` via merge commit (no squash — preserve commit history).

6. **Delete** the feature branch after merge.

7. **Promote** `dev` to `main` when a stable milestone is reached:
   ```bash
   git checkout main
   git merge dev
   git push origin main
   ```

### Branch Rules

- **Never commit directly to `main` or `dev`.** All changes go through feature branches + PRs.
- **Never force-push** to `main` or `dev`.
- **No WIP commits** on `dev` or `main`. Feature branches may have WIP commits but clean them up before PR.
- **New commits over amends** — preserve history.
- **Delete merged branches** to keep the branch list clean.

### Commit Messages

```
<type>: <imperative summary, max 72 chars>

<optional body: explains WHY, not what. Motivation, trade-offs, context.>

Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>
```

Types: `feat`, `fix`, `refactor`, `test`, `docs`, `chore`

### Pull Requests

All PRs target `dev` unless it is a `dev` → `main` promotion.

#### PR Format

```
Title: <type>: <short description> (under 72 chars)

## Summary
- Bullet points of what changed and why

## Test Plan
- [ ] Tests written first (red-green-refactor)
- [ ] cargo fmt --all -- --check passes
- [ ] cargo nextest run passes
- [ ] cargo clippy --all-targets clean
- [ ] cargo check --all-targets clean
```

#### Pre-Merge Checklist

Run locally before every merge — there is no CI to catch failures:

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --workspace --all-targets` — zero warnings
- [ ] `cargo nextest run --workspace` — all tests pass
- [ ] `cargo check --workspace --all-targets` — all targets type-check
- [ ] Tests written first (TDD evidence in commit history)
- [ ] No `.unwrap()`, `.expect()`, `panic!()`, `todo!()`
- [ ] Error paths have `.context()`
- [ ] New public items have doc comments
- [ ] Minimum visibility applied
