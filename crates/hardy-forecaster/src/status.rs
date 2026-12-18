//! The status line shown between runs.

use chrono::{DateTime, DurationRound, TimeDelta, Utc};
use hardy_core::{Tz, schedule::GymSchedule};

use crate::{
    forecasts::should_publish,
    gyms::{Activity, Forecasters, GymForecaster},
};

/// The status line for `forecasters` at `now`.
pub(crate) fn line(forecasters: &Forecasters, tz: Tz, now: DateTime<Utc>) -> String {
    let models: Vec<(&str, usize)> = forecasters
        .iter()
        .map(|g| (g.key(), g.service().fitted_count()))
        .collect();
    describe(
        forecasters.activity(),
        &models,
        earliest_publish(forecasters.iter().map(GymForecaster::schedule), now),
        tz,
    )
}

/// The next quarter hour after `now` at which forecasts are published.
fn next_publish(schedule: &GymSchedule, now: DateTime<Utc>) -> Option<DateTime<Utc>> {
    let quarter = TimeDelta::minutes(15);
    let start = now.duration_trunc(quarter).ok()? + quarter;
    // Two days covers any closure the schedule has.
    (0..2 * 24 * 4)
        .map(|i| start + quarter * i)
        .find(|&slot| should_publish(schedule, slot))
}

/// The next quarter hour after `now` at which any gym publishes.
fn earliest_publish<'a>(
    schedules: impl IntoIterator<Item = &'a GymSchedule>,
    now: DateTime<Utc>,
) -> Option<DateTime<Utc>> {
    schedules
        .into_iter()
        .filter_map(|schedule| next_publish(schedule, now))
        .min()
}

/// The status line: the busy gym, if any, then each gym's fitted models
/// (by key) and the next forecasts.
fn describe(
    activity: Option<(&str, Activity)>,
    models: &[(&str, usize)],
    next: Option<DateTime<Utc>>,
    tz: Tz,
) -> String {
    let mut parts = Vec::with_capacity(3);
    if let Some((gym, activity)) = activity {
        let what = match activity {
            Activity::Run => "forecast run in progress",
            Activity::Backfill => "history backfill in progress",
        };
        parts.push(format!("{gym}: {what}"));
    }
    let fitted: Vec<String> = models
        .iter()
        .map(|(key, n)| {
            if *n == 0 {
                format!("{key} –")
            } else {
                format!("{key} {n}")
            }
        })
        .collect();
    parts.push(if fitted.is_empty() {
        "models: none".to_string()
    } else {
        format!("models: {}", fitted.join(", "))
    });
    if let Some(next) = next {
        parts.push(format!(
            "next forecasts {}",
            next.with_timezone(&tz).format("%H:%M")
        ));
    }
    parts.join(" · ")
}

#[cfg(test)]
mod tests {
    use anyhow::{Context, Result};
    use chrono::TimeZone;

    use super::*;

    fn berlin(day: u32, h: u32, mi: u32) -> Result<DateTime<Utc>> {
        // The default schedule's time zone is Europe/Berlin.
        Ok(GymSchedule::default()
            .timezone()
            .with_ymd_and_hms(2024, 6, day, h, mi, 0)
            .single()
            .context("time")?
            .with_timezone(&Utc))
    }

    #[test]
    fn test_next_publish_is_the_next_open_quarter_hour() -> Result<()> {
        let schedule = GymSchedule::default();
        // Monday 10:07 → 10:15; 10:15 itself → 10:30.
        assert_eq!(
            next_publish(&schedule, berlin(17, 10, 7)?),
            Some(berlin(17, 10, 15)?)
        );
        assert_eq!(
            next_publish(&schedule, berlin(17, 10, 15)?),
            Some(berlin(17, 10, 30)?)
        );
        // After closing: the first quarter hour after opening next morning.
        let next = next_publish(&schedule, berlin(17, 23, 30)?).context("next")?;
        assert!(
            next > berlin(18, 5, 0)? && next <= berlin(18, 7, 0)?,
            "{next}"
        );
        Ok(())
    }

    #[test]
    fn test_describe_idle_and_busy() -> Result<()> {
        let tz = GymSchedule::default().timezone();
        let gyms = [("ffb", 46), ("gauting", 0), ("thegym", 3)];
        let idle = describe(None, &gyms, Some(berlin(18, 10, 30)?), tz);
        assert_eq!(
            idle,
            "models: ffb 46, gauting –, thegym 3 · next forecasts 10:30"
        );
        let running = describe(Some(("Gauting", Activity::Run)), &gyms, None, tz);
        assert_eq!(
            running,
            "Gauting: forecast run in progress · models: ffb 46, gauting –, thegym 3"
        );
        let backfilling = describe(Some(("FFB", Activity::Backfill)), &[], None, tz);
        assert_eq!(
            backfilling,
            "FFB: history backfill in progress · models: none"
        );
        Ok(())
    }

    #[test]
    fn test_next_publish_of_several_gyms_is_the_earliest() -> Result<()> {
        let weekday = GymSchedule::default();
        let always = GymSchedule::with_hours(
            weekday.timezone(),
            hardy_core::config::ScheduleHours::ALL_DAY,
            hardy_core::config::ScheduleHours::ALL_DAY,
        );
        let night = berlin(17, 23, 30)?;
        assert_eq!(
            earliest_publish([&weekday, &always], night),
            Some(berlin(17, 23, 45)?)
        );
        assert_eq!(earliest_publish([], night), None);
        Ok(())
    }
}
