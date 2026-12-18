//! Integration tests for schema migrations that rewrite existing data.
#![allow(clippy::float_cmp)]

mod common;

use std::borrow::Cow;

use anyhow::{Context, Result};
use chrono::{DateTime, TimeZone, Utc};
use sqlx::{PgPool, migrate::Migrator};

const DATA_INTEGRITY_VERSION: i64 = 20_261_006_164_725;
const MULTI_GYM_VERSION: i64 = 20_261_218_193_541;
const ML_STATE_PER_GYM_VERSION: i64 = 20_261_218_202_707;

fn utc(s: &str) -> Result<DateTime<Utc>> {
    Ok(DateTime::parse_from_rfc3339(s)
        .with_context(|| format!("parse {s}"))?
        .with_timezone(&Utc))
}

/// Applies every migration older than `version`.
async fn migrate_before(pool: &PgPool, version: i64) -> Result<()> {
    let mut migrator: Migrator = sqlx::migrate!("../../migrations");
    let older: Vec<_> = migrator
        .migrations
        .iter()
        .filter(|m| m.version < version)
        .cloned()
        .collect();
    migrator.migrations = Cow::Owned(older);
    migrator.run(pool).await.context("older migrations apply")?;
    Ok(())
}

async fn insert_raw(pool: &PgPool, ts: DateTime<Utc>, pct: f64) -> Result<()> {
    sqlx::query("INSERT INTO occupancy_logs (timestamp, percentage) VALUES ($1, $2)")
        .bind(ts)
        .bind(pct)
        .execute(pool)
        .await
        .context("raw insert")?;
    Ok(())
}

#[tokio::test]
async fn test_data_integrity_migration_quarantines_and_normalizes() -> Result<()> {
    let raw = common::RawTestDatabase::new().await?;
    migrate_before(&raw.pool, DATA_INTEGRITY_VERSION).await?;

    // id 1: measured at 10:00:05 — kept, truncated to 10:00.
    insert_raw(&raw.pool, utc("2024-06-15T10:00:05Z")?, 40.0).await?;
    // id 2: repair row in the same minute — duplicate.
    insert_raw(&raw.pool, utc("2024-06-15T10:00:00Z")?, 0.0).await?;
    // id 3, 4: impossible values.
    insert_raw(&raw.pool, utc("2024-06-15T10:01:30Z")?, 120.0).await?;
    insert_raw(&raw.pool, utc("2024-06-15T10:02:00Z")?, f64::NAN).await?;
    // id 5: valid, sub-minute.
    insert_raw(&raw.pool, utc("2024-06-15T10:03:12.5Z")?, 55.0).await?;

    sqlx::migrate!("../../migrations")
        .run(&raw.pool)
        .await
        .context("data_integrity migration applies to dirty data")?;

    let kept: Vec<(i64, DateTime<Utc>, f64, String)> =
        sqlx::query_as("SELECT id, timestamp, percentage, source FROM occupancy_logs ORDER BY id")
            .fetch_all(&raw.pool)
            .await?;
    assert_eq!(
        kept,
        vec![
            (
                1,
                Utc.with_ymd_and_hms(2024, 6, 15, 10, 0, 0)
                    .single()
                    .context("valid time")?,
                40.0,
                "measured".to_string()
            ),
            (
                5,
                Utc.with_ymd_and_hms(2024, 6, 15, 10, 3, 0)
                    .single()
                    .context("valid time")?,
                55.0,
                "measured".to_string()
            ),
        ]
    );

    let quarantined: Vec<(i64, String)> =
        sqlx::query_as("SELECT id, reason FROM occupancy_logs_quarantine ORDER BY id")
            .fetch_all(&raw.pool)
            .await?;
    assert_eq!(
        quarantined,
        vec![
            (2, "duplicate_minute".to_string()),
            (3, "out_of_range".to_string()),
            (4, "out_of_range".to_string()),
        ]
    );

    raw.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_data_integrity_constraints_reject_invalid_rows() -> Result<()> {
    let raw = common::RawTestDatabase::new().await?;
    migrate_before(&raw.pool, MULTI_GYM_VERSION).await?;

    insert_raw(&raw.pool, utc("2024-06-15T10:00:00Z")?, 40.0).await?;

    for (ts, pct, why) in [
        ("2024-06-15T10:00:00Z", 41.0, "duplicate minute"),
        ("2024-06-15T10:01:30Z", 41.0, "not minute-aligned"),
        ("2024-06-15T10:02:00Z", 100.5, "above 100"),
        ("2024-06-15T10:03:00Z", -0.5, "below 0"),
    ] {
        let result =
            sqlx::query("INSERT INTO occupancy_logs (timestamp, percentage) VALUES ($1, $2)")
                .bind(utc(ts)?)
                .bind(pct)
                .execute(&raw.pool)
                .await;
        assert!(result.is_err(), "insert should be rejected: {why}");
    }

    let bad_source = sqlx::query(
        "INSERT INTO occupancy_logs (timestamp, percentage, source) VALUES ($1, 10, 'guessed')",
    )
    .bind(utc("2024-06-15T10:04:00Z")?)
    .execute(&raw.pool)
    .await;
    assert!(bad_source.is_err(), "unknown source should be rejected");

    raw.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_data_integrity_migration_reverts_and_restores_quarantine() -> Result<()> {
    let raw = common::RawTestDatabase::new().await?;
    migrate_before(&raw.pool, DATA_INTEGRITY_VERSION).await?;
    insert_raw(&raw.pool, utc("2024-06-15T10:00:05Z")?, 40.0).await?;
    insert_raw(&raw.pool, utc("2024-06-15T10:00:00Z")?, 0.0).await?;

    let migrator = sqlx::migrate!("../../migrations");
    migrator.run(&raw.pool).await?;
    migrator
        .undo(&raw.pool, DATA_INTEGRITY_VERSION - 1)
        .await
        .context("down migration applies")?;

    let count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM occupancy_logs")
        .fetch_one(&raw.pool)
        .await?;
    assert_eq!(count, 2, "quarantined row is restored on revert");

    raw.cleanup().await;
    Ok(())
}

const ALERT_SETTINGS_VERSION: i64 = 20_261_006_175_013;

#[tokio::test]
async fn test_alert_settings_migration_seeds_single_disarmed_row() -> Result<()> {
    let raw = common::RawTestDatabase::new().await?;
    migrate_before(&raw.pool, MULTI_GYM_VERSION).await?;

    let row: (bool, f64, String) =
        sqlx::query_as("SELECT enabled, threshold_percent, updated_by FROM alert_settings")
            .fetch_one(&raw.pool)
            .await
            .context("exactly one seeded row")?;
    assert_eq!(row, (false, 30.0, "migration".to_string()));

    let second = sqlx::query(
        "INSERT INTO alert_settings (id, enabled, threshold_percent, updated_by) VALUES (2, true, \
         10, 'gui')",
    )
    .execute(&raw.pool)
    .await;
    assert!(second.is_err(), "only one settings row may exist");

    let bad_threshold = sqlx::query("UPDATE alert_settings SET threshold_percent = 150")
        .execute(&raw.pool)
        .await;
    assert!(bad_threshold.is_err(), "threshold must stay within 0..=100");

    raw.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_alert_settings_migration_reverts() -> Result<()> {
    let raw = common::RawTestDatabase::new().await?;
    let migrator = sqlx::migrate!("../../migrations");
    migrator.run(&raw.pool).await?;
    migrator
        .undo(&raw.pool, ALERT_SETTINGS_VERSION - 1)
        .await
        .context("down migration applies")?;

    let exists: bool = sqlx::query_scalar("SELECT to_regclass('alert_settings') IS NOT NULL")
        .fetch_one(&raw.pool)
        .await?;
    assert!(!exists);

    raw.cleanup().await;
    Ok(())
}

const ML_MODELS_VERSION: i64 = 20_261_006_191_435;

#[tokio::test]
async fn test_ml_models_migration_seeds_state_and_reverts() -> Result<()> {
    let raw = common::RawTestDatabase::new().await?;
    let migrator = sqlx::migrate!("../../migrations");
    migrate_before(&raw.pool, ML_STATE_PER_GYM_VERSION).await?;

    let rows: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM ml_state")
        .fetch_one(&raw.pool)
        .await?;
    assert_eq!(rows, 1);
    let second = sqlx::query("INSERT INTO ml_state (id) VALUES (2)")
        .execute(&raw.pool)
        .await;
    assert!(second.is_err(), "only one state row may exist");

    migrator
        .undo(&raw.pool, ML_MODELS_VERSION - 1)
        .await
        .context("down migration applies")?;
    let exists: bool = sqlx::query_scalar(
        "SELECT to_regclass('ml_models') IS NOT NULL OR to_regclass('ml_state') IS NOT NULL",
    )
    .fetch_one(&raw.pool)
    .await?;
    assert!(!exists);

    raw.cleanup().await;
    Ok(())
}

const REPAIR_STATE_VERSION: i64 = 20_261_007_064_211;

#[tokio::test]
async fn test_repair_state_migration_seeds_single_row_and_reverts() -> Result<()> {
    let raw = common::RawTestDatabase::new().await?;
    let migrator = sqlx::migrate!("../../migrations");
    migrate_before(&raw.pool, MULTI_GYM_VERSION).await?;

    let through: Option<chrono::NaiveDate> =
        sqlx::query_scalar("SELECT repaired_through FROM repair_state")
            .fetch_one(&raw.pool)
            .await?;
    assert_eq!(through, None);
    let second = sqlx::query("INSERT INTO repair_state (id) VALUES (2)")
        .execute(&raw.pool)
        .await;
    assert!(second.is_err(), "only one state row may exist");

    migrator
        .undo(&raw.pool, REPAIR_STATE_VERSION - 1)
        .await
        .context("down migration applies")?;
    let exists: bool = sqlx::query_scalar("SELECT to_regclass('repair_state') IS NOT NULL")
        .fetch_one(&raw.pool)
        .await?;
    assert!(!exists);

    raw.cleanup().await;
    Ok(())
}

const FORECAST_LOG_VERSION: i64 = 20_261_007_072_032;

#[tokio::test]
async fn test_forecast_log_migration_reverts() -> Result<()> {
    let raw = common::RawTestDatabase::new().await?;
    let migrator = sqlx::migrate!("../../migrations");
    migrator.run(&raw.pool).await?;
    migrator
        .undo(&raw.pool, FORECAST_LOG_VERSION - 1)
        .await
        .context("down migration applies")?;
    let exists: bool = sqlx::query_scalar("SELECT to_regclass('forecast_log') IS NOT NULL")
        .fetch_one(&raw.pool)
        .await?;
    assert!(!exists);
    raw.cleanup().await;
    Ok(())
}

const FORECAST_SUITE_VERSION: i64 = 20_261_012_051_621;

#[tokio::test]
async fn test_forecast_suite_migration_replaces_ml_models_and_reverts() -> Result<()> {
    let raw = common::RawTestDatabase::new().await?;
    let migrator = sqlx::migrate!("../../migrations");
    migrate_before(&raw.pool, MULTI_GYM_VERSION).await?;

    let replaced: bool = sqlx::query_scalar(
        "SELECT to_regclass('ml_models') IS NULL AND to_regclass('live_forecasts') IS NOT NULL",
    )
    .fetch_one(&raw.pool)
    .await?;
    assert!(replaced);
    let bad_status = sqlx::query(
        "INSERT INTO forecast_models (model, status, updated_at) VALUES ('naive', 'odd', now())",
    )
    .execute(&raw.pool)
    .await;
    assert!(bad_status.is_err(), "status is checked");

    migrator
        .undo(&raw.pool, FORECAST_SUITE_VERSION - 1)
        .await
        .context("down migration applies")?;
    let restored: bool = sqlx::query_scalar(
        "SELECT to_regclass('ml_models') IS NOT NULL AND to_regclass('forecast_models') IS NULL",
    )
    .fetch_one(&raw.pool)
    .await?;
    assert!(restored);
    let model_id: i64 = sqlx::query_scalar(
        "SELECT COUNT(*) FROM information_schema.columns WHERE table_name = 'forecast_log' AND \
         column_name = 'model_id'",
    )
    .fetch_one(&raw.pool)
    .await?;
    assert_eq!(model_id, 1);

    raw.cleanup().await;
    Ok(())
}

async fn count(pool: &PgPool, sql: &'static str) -> Result<i64> {
    sqlx::query_scalar(sql)
        .fetch_one(pool)
        .await
        .with_context(|| format!("count: {sql}"))
}

#[tokio::test]
async fn test_multi_gym_migration_files_existing_rows_under_fuerstenfeldbruck() -> Result<()> {
    let raw = common::RawTestDatabase::new().await?;
    migrate_before(&raw.pool, MULTI_GYM_VERSION).await?;
    let ts = utc("2024-06-17T08:00:00Z")?;
    insert_raw(&raw.pool, ts, 42.0).await?;
    sqlx::query(
        "INSERT INTO forecast_models (model, status, updated_at) VALUES ('naive', 'fitted', now())",
    )
    .execute(&raw.pool)
    .await?;
    sqlx::query("UPDATE alert_settings SET enabled = true, threshold_percent = 20")
        .execute(&raw.pool)
        .await?;

    sqlx::migrate!("../../migrations").run(&raw.pool).await?;

    let gyms = count(&raw.pool, "SELECT COUNT(*) FROM gyms").await?;
    assert_eq!(gyms, 6);
    let ffb_readings = count(
        &raw.pool,
        "SELECT COUNT(*) FROM occupancy_logs WHERE gym_id = 3",
    )
    .await?;
    assert_eq!(ffb_readings, 1);
    let ffb_models = count(
        &raw.pool,
        "SELECT COUNT(*) FROM forecast_models WHERE gym_id = 3",
    )
    .await?;
    assert_eq!(ffb_models, 1);
    // Fürstenfeldbruck keeps its settings; every other gym starts disarmed.
    let settings: Vec<(i16, bool, f64)> = sqlx::query_as(
        "SELECT gym_id, enabled, threshold_percent FROM alert_settings ORDER BY gym_id",
    )
    .fetch_all(&raw.pool)
    .await?;
    let expected: Vec<(i16, bool, f64)> = (1..=6)
        .map(|id| {
            if id == 3 {
                (3, true, 20.0)
            } else {
                (id, false, 30.0)
            }
        })
        .collect();
    assert_eq!(settings, expected);
    let repair_rows = count(&raw.pool, "SELECT COUNT(*) FROM repair_state").await?;
    assert_eq!(repair_rows, 6);

    // Two gyms may store the same minute; one gym may not store it twice.
    let insert = |gym: i16| {
        sqlx::query(
            "INSERT INTO occupancy_logs (gym_id, timestamp, percentage) VALUES ($1, $2, 10)",
        )
        .bind(gym)
        .bind(ts)
        .execute(&raw.pool)
    };
    insert(5)
        .await
        .context("another gym's reading in the same minute")?;
    assert!(insert(3).await.is_err(), "one reading per gym and minute");
    assert!(insert(9).await.is_err(), "readings belong to a known gym");

    raw.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_multi_gym_migration_reverts_to_fuerstenfeldbruck() -> Result<()> {
    let raw = common::RawTestDatabase::new().await?;
    let migrator = sqlx::migrate!("../../migrations");
    migrator.run(&raw.pool).await?;
    let ts = utc("2024-06-17T08:00:00Z")?;
    for gym in [3_i16, 5] {
        sqlx::query(
            "INSERT INTO occupancy_logs (gym_id, timestamp, percentage) VALUES ($1, $2, 10)",
        )
        .bind(gym)
        .bind(ts)
        .execute(&raw.pool)
        .await?;
        sqlx::query(
            "INSERT INTO benchmark_runs (gym_id, started_at, finished_at, days, origins) VALUES \
             ($1, now(), now(), 1, 1)",
        )
        .bind(gym)
        .execute(&raw.pool)
        .await?;
    }

    migrator
        .undo(&raw.pool, MULTI_GYM_VERSION - 1)
        .await
        .context("down migration applies")?;

    assert_eq!(
        count(&raw.pool, "SELECT COUNT(*) FROM occupancy_logs").await?,
        1
    );
    assert_eq!(
        count(&raw.pool, "SELECT COUNT(*) FROM benchmark_runs").await?,
        1
    );
    assert_eq!(
        count(&raw.pool, "SELECT COUNT(*) FROM alert_settings").await?,
        1
    );
    assert_eq!(
        count(&raw.pool, "SELECT COUNT(*) FROM repair_state WHERE id = 1").await?,
        1
    );
    let gyms_gone: bool = sqlx::query_scalar("SELECT to_regclass('gyms') IS NULL")
        .fetch_one(&raw.pool)
        .await?;
    assert!(gyms_gone);
    let second = sqlx::query(
        "INSERT INTO alert_settings (id, enabled, threshold_percent, updated_by) VALUES (2, true, \
         10, 'gui')",
    )
    .execute(&raw.pool)
    .await;
    assert!(second.is_err(), "back to a single settings row");

    // And forward again.
    migrator.run(&raw.pool).await.context("re-apply")?;
    raw.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_ml_state_per_gym_migration_gives_every_gym_a_row() -> Result<()> {
    let raw = common::RawTestDatabase::new().await?;
    migrate_before(&raw.pool, ML_STATE_PER_GYM_VERSION).await?;
    let attempt = utc("2024-06-17T21:15:00Z")?;
    sqlx::query("UPDATE ml_state SET last_attempt_at = $1, last_error = 'too little data'")
        .bind(attempt)
        .execute(&raw.pool)
        .await?;

    sqlx::migrate!("../../migrations").run(&raw.pool).await?;

    assert_eq!(count(&raw.pool, "SELECT COUNT(*) FROM ml_state").await?, 6);
    let ffb: (Option<DateTime<Utc>>, Option<String>) =
        sqlx::query_as("SELECT last_attempt_at, last_error FROM ml_state WHERE gym_id = 3")
            .fetch_one(&raw.pool)
            .await?;
    assert_eq!(ffb, (Some(attempt), Some("too little data".to_string())));
    let gauting: (Option<DateTime<Utc>>, Option<String>) =
        sqlx::query_as("SELECT last_attempt_at, last_error FROM ml_state WHERE gym_id = 4")
            .fetch_one(&raw.pool)
            .await?;
    assert_eq!(gauting, (None, None));
    let unknown_gym = sqlx::query("INSERT INTO ml_state (gym_id) VALUES (99)")
        .execute(&raw.pool)
        .await;
    assert!(unknown_gym.is_err(), "state rows belong to known gyms");

    raw.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_ml_state_per_gym_migration_reverts_to_fuerstenfeldbruck() -> Result<()> {
    let raw = common::RawTestDatabase::new().await?;
    let migrator = sqlx::migrate!("../../migrations");
    migrator.run(&raw.pool).await?;
    sqlx::query("UPDATE ml_state SET last_error = 'gym ' || gym_id")
        .execute(&raw.pool)
        .await?;

    migrator
        .undo(&raw.pool, ML_STATE_PER_GYM_VERSION - 1)
        .await
        .context("down migration applies")?;

    let rows: Vec<(i16, Option<String>)> = sqlx::query_as("SELECT id, last_error FROM ml_state")
        .fetch_all(&raw.pool)
        .await?;
    assert_eq!(rows, [(1, Some("gym 3".to_string()))]);

    raw.cleanup().await;
    Ok(())
}
