//! Integration tests for the gym list and per-gym isolation.
//!
//! Each test uses its own isolated database (`common::TestDatabase`).
#![allow(clippy::float_cmp)]

mod common;

use anyhow::{Context, Result};
use chrono::{DateTime, Duration, TimeZone, Utc};
use hardy_core::{
    GymId, GymSchedule,
    alert::{AlertDuration, AlertSettings, SettingsSource},
    config::{GymConfig, ScheduleHours, default_gyms},
    db::{DataSource, MlState},
};

fn utc(h: u32, mi: u32) -> Result<DateTime<Utc>> {
    Utc.with_ymd_and_hms(2024, 6, 17, h, mi, 0)
        .single()
        .context("valid UTC timestamp")
}

fn gym(id: i16) -> Result<GymId> {
    GymId::new(id).context("valid gym id")
}

#[tokio::test]
async fn test_upsert_gyms_adds_a_gym_with_its_settings_and_repair_state() -> Result<()> {
    let tdb = common::TestDatabase::new().await?;
    let mut gyms = default_gyms();
    gyms.push(GymConfig {
        id: gym(7)?,
        key: "puchheim".parse()?,
        name: "Puchheim".to_string(),
        api_url: "https://example.com/workload?stud_nr=7".to_string(),
        weekday: ScheduleHours::ALL_DAY,
        weekend: ScheduleHours::ALL_DAY,
    });

    tdb.db.upsert_gyms(&gyms).await?;
    // Twice: start-up runs it every time.
    tdb.db.upsert_gyms(&gyms).await?;

    let settings = tdb.db.get_alert_settings(gym(7)?).await?;
    assert!(!settings.enabled());
    let state = tdb.db.get_repair_state(gym(7)?).await?;
    assert_eq!(state.repaired_through, None);
    assert_eq!(tdb.db.get_ml_state(gym(7)?).await?, MlState::default());
    let stored = tdb.db.gyms().await?;
    assert_eq!(stored.len(), 7);
    assert_eq!(
        stored
            .last()
            .map(|(id, key, name)| (id.get(), key.as_str(), name.as_str())),
        Some((7, "puchheim", "Puchheim"))
    );
    tdb.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_upsert_gyms_renames_and_keeps_settings() -> Result<()> {
    let tdb = common::TestDatabase::new().await?;
    let ffb = GymId::FUERSTENFELDBRUCK;
    let armed = AlertSettings::armed(
        25.0,
        AlertDuration::Always,
        utc(8, 0)?,
        &GymSchedule::default(),
        SettingsSource::Gui,
    )?;
    tdb.db.save_alert_settings(ffb, &armed).await?;
    let mut gyms = default_gyms();
    for g in &mut gyms {
        if g.id == ffb {
            g.name = "Hardy's FFB".to_string();
        }
    }

    tdb.db.upsert_gyms(&gyms).await?;

    let stored = tdb.db.gyms().await?;
    let name = stored
        .iter()
        .find(|(id, _, _)| *id == ffb)
        .map(|(_, _, n)| n.as_str());
    assert_eq!(name, Some("Hardy's FFB"));
    assert_eq!(tdb.db.get_alert_settings(ffb).await?, armed);
    tdb.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_gyms_readings_do_not_mix() -> Result<()> {
    let tdb = common::TestDatabase::new().await?;
    let (ffb, the_gym) = (GymId::FUERSTENFELDBRUCK, gym(5)?);

    // Same minute for both gyms: both stored.
    assert!(tdb.db.insert_record(ffb, utc(8, 0)?, 40.0).await?.is_some());
    assert!(
        tdb.db
            .insert_record(the_gym, utc(8, 0)?, 12.0)
            .await?
            .is_some()
    );
    // The same gym twice in a minute: the first stays.
    assert!(tdb.db.insert_record(ffb, utc(8, 0)?, 99.0).await?.is_none());
    tdb.db
        .batch_insert(the_gym, &[(utc(8, 1)?, 13.0)], DataSource::Interpolated)
        .await?;

    let ffb_rows = tdb
        .db
        .get_history_range(ffb, utc(0, 0)?, utc(23, 0)?)
        .await?;
    let gym_rows = tdb
        .db
        .get_history_range(the_gym, utc(0, 0)?, utc(23, 0)?)
        .await?;
    assert_eq!(
        ffb_rows.iter().map(|r| r.percentage).collect::<Vec<_>>(),
        [40.0]
    );
    assert_eq!(
        gym_rows.iter().map(|r| r.percentage).collect::<Vec<_>>(),
        [12.0, 13.0]
    );
    assert_eq!(
        tdb.db
            .get_latest_record(the_gym)
            .await?
            .map(|r| r.percentage),
        Some(13.0)
    );
    assert_eq!(tdb.db.first_reading_time(gym(1)?).await?, None);

    let averages = tdb
        .db
        .get_averages_range(
            ffb,
            utc(0, 0)?,
            utc(0, 0)? + Duration::days(1),
            chrono_tz::Europe::Berlin,
        )
        .await?;
    assert_eq!(
        averages
            .iter()
            .map(|a| a.avg_percentage)
            .collect::<Vec<_>>(),
        [40.0]
    );
    tdb.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_gyms_alert_settings_and_repair_state_are_separate() -> Result<()> {
    let tdb = common::TestDatabase::new().await?;
    let (ffb, germering) = (GymId::FUERSTENFELDBRUCK, gym(6)?);
    let armed = AlertSettings::armed(
        20.0,
        AlertDuration::Always,
        utc(8, 0)?,
        &GymSchedule::default(),
        SettingsSource::Phone,
    )?;

    tdb.db.save_alert_settings(germering, &armed).await?;
    let day = utc(8, 0)?.date_naive();
    tdb.db.record_repair_success(ffb, day, utc(22, 0)?).await?;

    assert_eq!(tdb.db.get_alert_settings(germering).await?, armed);
    assert!(!tdb.db.get_alert_settings(ffb).await?.enabled());
    assert_eq!(
        tdb.db.get_repair_state(ffb).await?.repaired_through,
        Some(day)
    );
    assert_eq!(
        tdb.db.get_repair_state(germering).await?.repaired_through,
        None
    );
    tdb.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_latest_readings_all_gives_each_gyms_newest_reading() -> Result<()> {
    let tdb = common::TestDatabase::new().await?;
    let (ffb, gauting, germering) = (GymId::FUERSTENFELDBRUCK, gym(4)?, gym(6)?);
    tdb.db.insert_record(ffb, utc(8, 0)?, 40.0).await?;
    tdb.db.insert_record(ffb, utc(8, 1)?, 41.0).await?;
    tdb.db.insert_record(gauting, utc(7, 59)?, 20.0).await?;
    // A closing anchor is no reading.
    tdb.db
        .batch_insert(gauting, &[(utc(8, 5)?, 0.0)], DataSource::Boundary)
        .await?;

    let latest = tdb.db.latest_readings_all().await?;
    let summary: Vec<(i16, DateTime<Utc>, f64)> = latest
        .iter()
        .map(|(gym, log)| (gym.get(), log.timestamp, log.percentage))
        .collect();
    tdb.cleanup().await;

    assert_eq!(
        summary,
        [(3, utc(8, 1)?, 41.0), (4, utc(7, 59)?, 20.0)],
        "by gym; Germering ({germering}) has no reading"
    );
    Ok(())
}
