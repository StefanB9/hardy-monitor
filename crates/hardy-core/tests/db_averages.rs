//! Integration tests for hourly averages bucketed by gym-local time.
//!
//! Each test uses its own isolated database (`common::TestDatabase`).
#![allow(clippy::float_cmp)]
#![allow(clippy::cast_precision_loss)]

mod common;

use anyhow::{Context, Result};
use chrono::{DateTime, Duration, TimeZone, Utc};
use chrono_tz::{America::New_York, Europe::Berlin};
use hardy_core::db::DataSource;

fn utc(y: i32, mo: u32, d: u32, h: u32, mi: u32) -> Result<DateTime<Utc>> {
    Utc.with_ymd_and_hms(y, mo, d, h, mi, 0)
        .single()
        .context("valid UTC time")
}

#[tokio::test]
async fn test_get_averages_range() -> Result<()> {
    let tdb = common::TestDatabase::new().await?;

    let base_time = Utc
        .with_ymd_and_hms(2024, 6, 15, 10, 30, 0)
        .single()
        .context("valid time")?;

    for i in 0..3i64 {
        tdb.db
            .insert_record(
                common::GYM,
                base_time - Duration::minutes(i * 10),
                30.0 + (i as f64) * 10.0,
            )
            .await
            .context("insert should succeed")?;
    }

    let averages = tdb
        .db
        .get_averages_range(
            common::GYM,
            base_time - Duration::hours(1),
            base_time + Duration::hours(1),
            Berlin,
        )
        .await
        .context("averages query should succeed")?;

    assert_eq!(
        averages.len(),
        1,
        "all three records fall in hour 10, so exactly one hourly bucket expected"
    );
    assert!(
        (averages[0].avg_percentage - 40.0).abs() < 0.001,
        "average of 30, 40, 50 should be 40.0; got {:.4}",
        averages[0].avg_percentage
    );

    tdb.cleanup().await;
    Ok(())
}

/// Returns `(weekday, hour, avg)` triples for compact assertions.
async fn bucket_averages(
    tdb: &common::TestDatabase,
    start: DateTime<Utc>,
    end: DateTime<Utc>,
    tz: chrono_tz::Tz,
) -> Result<Vec<(i32, i32, f64)>> {
    Ok(tdb
        .db
        .get_averages_range(common::GYM, start, end, tz)
        .await
        .context("averages query should succeed")?
        .into_iter()
        .map(|a| (a.weekday, a.hour, a.avg_percentage))
        .collect())
}

#[tokio::test]
async fn test_get_averages_range_buckets_by_gym_local_hour() -> Result<()> {
    let tdb = common::TestDatabase::new().await?;

    // Saturday 10:30 UTC is 12:30 CEST in the gym.
    tdb.db
        .insert_record(common::GYM, utc(2024, 6, 15, 10, 30)?, 42.0)
        .await
        .context("insert should succeed")?;

    let buckets = bucket_averages(
        &tdb,
        utc(2024, 6, 15, 0, 0)?,
        utc(2024, 6, 16, 0, 0)?,
        Berlin,
    )
    .await?;
    assert_eq!(buckets, vec![(5, 12, 42.0)]);

    tdb.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_get_averages_range_merges_same_local_hour_across_dst() -> Result<()> {
    let tdb = common::TestDatabase::new().await?;

    // Both are Mondays at 10:15 gym-local time: CET (UTC+1) and CEST (UTC+2).
    tdb.db
        .insert_record(common::GYM, utc(2024, 1, 15, 9, 15)?, 20.0)
        .await
        .context("insert should succeed")?;
    tdb.db
        .insert_record(common::GYM, utc(2024, 7, 15, 8, 15)?, 40.0)
        .await
        .context("insert should succeed")?;

    let buckets = bucket_averages(
        &tdb,
        utc(2024, 1, 1, 0, 0)?,
        utc(2024, 12, 31, 0, 0)?,
        Berlin,
    )
    .await?;
    assert_eq!(buckets, vec![(0, 10, 30.0)]);

    tdb.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_get_averages_range_local_weekday_rolls_over_at_local_midnight() -> Result<()> {
    let tdb = common::TestDatabase::new().await?;

    // Sunday 22:30 UTC is already Monday 00:30 CEST.
    tdb.db
        .insert_record(common::GYM, utc(2024, 6, 16, 22, 30)?, 5.0)
        .await
        .context("insert should succeed")?;

    let buckets = bucket_averages(
        &tdb,
        utc(2024, 6, 16, 0, 0)?,
        utc(2024, 6, 17, 6, 0)?,
        Berlin,
    )
    .await?;
    assert_eq!(buckets, vec![(0, 0, 5.0)]);

    tdb.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_get_averages_range_respects_requested_timezone() -> Result<()> {
    let tdb = common::TestDatabase::new().await?;

    // Saturday 10:30 UTC is 06:30 EDT.
    tdb.db
        .insert_record(common::GYM, utc(2024, 6, 15, 10, 30)?, 42.0)
        .await
        .context("insert should succeed")?;

    let buckets = bucket_averages(
        &tdb,
        utc(2024, 6, 15, 0, 0)?,
        utc(2024, 6, 16, 0, 0)?,
        New_York,
    )
    .await?;
    assert_eq!(buckets, vec![(5, 6, 42.0)]);

    tdb.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_get_averages_range_ignores_repair_boundary_rows() -> Result<()> {
    let tdb = common::TestDatabase::new().await?;

    // Saturday 21:00 CEST closing: a measured 40% at 20:30, plus repair's
    // artificial 0% boundary entry at 21:00 and an interpolated value.
    tdb.db
        .insert_record(common::GYM, utc(2024, 6, 15, 18, 30)?, 40.0)
        .await?;
    tdb.db
        .insert_with_source(
            common::GYM,
            utc(2024, 6, 15, 19, 0)?,
            0.0,
            DataSource::Boundary,
        )
        .await?;
    tdb.db
        .insert_with_source(
            common::GYM,
            utc(2024, 6, 15, 18, 31)?,
            20.0,
            DataSource::Interpolated,
        )
        .await?;

    let buckets = bucket_averages(
        &tdb,
        utc(2024, 6, 15, 0, 0)?,
        utc(2024, 6, 16, 0, 0)?,
        Berlin,
    )
    .await?;
    // Only the 20:00 slot remains (measured + interpolated); no 21:00 slot.
    assert_eq!(buckets, vec![(5, 20, 30.0)]);

    tdb.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_get_averages_range_counts_distinct_local_days() -> Result<()> {
    let tdb = common::TestDatabase::new().await?;
    // Monday 10:xx Berlin (08:xx UTC) on two dates a week apart: three
    // readings on the first day, one on the second.
    for (day, minute) in [(17, 0), (17, 10), (17, 20), (24, 0)] {
        tdb.db
            .insert_record(common::GYM, utc(2024, 6, day, 8, minute)?, 30.0)
            .await?;
    }
    let averages = tdb
        .db
        .get_averages_range(
            common::GYM,
            utc(2024, 6, 16, 0, 0)?,
            utc(2024, 6, 30, 0, 0)?,
            Berlin,
        )
        .await?;
    tdb.cleanup().await;

    assert_eq!(averages.len(), 1);
    assert_eq!(averages[0].sample_count, 4, "readings");
    assert_eq!(averages[0].days, 2, "distinct gym-local days");
    Ok(())
}

#[tokio::test]
async fn test_get_averages_range_spread_is_between_days() -> Result<()> {
    let tdb = common::TestDatabase::new().await?;
    // Monday 10:xx Berlin: 20 and 30 on the first day (day average 25), 35
    // on the second.
    for (day, minute, pct) in [(17, 0, 20.0), (17, 10, 30.0), (24, 0, 35.0)] {
        tdb.db
            .insert_record(common::GYM, utc(2024, 6, day, 8, minute)?, pct)
            .await?;
    }
    // Tuesday 10:xx, seen once.
    tdb.db
        .insert_record(common::GYM, utc(2024, 6, 18, 8, 0)?, 12.0)
        .await?;
    let averages = tdb
        .db
        .get_averages_range(
            common::GYM,
            utc(2024, 6, 16, 0, 0)?,
            utc(2024, 6, 30, 0, 0)?,
            Berlin,
        )
        .await?;
    tdb.cleanup().await;

    assert_eq!(averages.len(), 2);
    let monday = &averages[0];
    // The average stays over readings; the spread is between the days.
    assert!(
        (monday.avg_percentage - 85.0 / 3.0).abs() < 1e-9,
        "{monday:?}"
    );
    assert!(
        (monday.std_dev - 50.0_f64.sqrt()).abs() < 1e-9,
        "{monday:?}"
    );
    assert!(averages[1].std_dev.abs() < 1e-12, "one day: no spread");
    Ok(())
}
