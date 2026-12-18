//! Data Repair Module
//!
//! This module provides functionality to repair gaps and outliers in occupancy
//! data:
//! - Deletes data outside working hours
//! - Sets opening (e.g. 06:00) and closing time (e.g. 23:00) to 0%
//! - Fills gaps up to 5 minutes with linear interpolation
//! - Replaces huge outliers and spikes
//! - Smooths data using a moving average

mod nightly;
mod steps;

use std::sync::Arc;

use anyhow::{Context, Result};
use chrono::{DateTime, Duration, NaiveDate, Utc};
use futures::{StreamExt, stream};
pub use nightly::{
    AFTER_CLOSE, MAX_CATCH_UP_DAYS, NightlyRepair, RETRY_AFTER, repair_due, run_nightly_repair,
};
use tokio::sync::mpsc;

use crate::{
    db::{DataSource, Database, OccupancyLog},
    gym::GymId,
    schedule::GymSchedule,
};

const CONCURRENT_DAYS: usize = 4;

/// Progress report sent while a range is repaired.
#[derive(Debug, Clone)]
pub struct RepairProgress {
    pub current_day: NaiveDate,
    pub total_days: u32,
    pub processed_days: u32,
}

/// What a repair changed.
#[derive(Debug, Clone, Default)]
pub struct RepairSummary {
    pub days_processed: u32,
    pub gaps_filled: u32,
    pub records_deleted: u32,
    pub records_smoothed: u32,
    pub boundary_entries_added: u32,
}

#[derive(Debug, Default)]
struct DayRepairResult {
    gaps_filled: u32,
    records_deleted: u32,
    records_smoothed: u32,
    boundary_entries_added: u32,
}

/// Repairs stored readings day by day (see the module docs for the steps).
pub struct DataRepairer {
    db: Arc<Database>,
    gym: GymId,
    schedule: GymSchedule,
}

impl DataRepairer {
    /// Repairer of `gym`'s readings, writing through `db` and using
    /// `schedule` (the gym's) for opening hours.
    pub fn new(db: Arc<Database>, gym: GymId, schedule: GymSchedule) -> Self {
        Self { db, gym, schedule }
    }

    /// Repairs every gym-local day from `start` to `end` (inclusive), a
    /// few days concurrently; progress goes to `progress_tx` when given.
    ///
    /// Days whose closing time is after `now` are skipped: a closing anchor
    /// would lie in the future and the day's data is still coming in.
    pub async fn repair_date_range(
        &self,
        start: NaiveDate,
        end: NaiveDate,
        now: DateTime<Utc>,
        progress_tx: Option<mpsc::UnboundedSender<RepairProgress>>,
    ) -> Result<RepairSummary> {
        let has_closed = |day: NaiveDate| {
            self.schedule
                .next_closing_after(self.schedule.opening_time_on(day))
                <= now
        };
        let dates: Vec<NaiveDate> = {
            let mut dates = Vec::new();
            let mut current = start;
            while current <= end && has_closed(current) {
                dates.push(current);
                current += Duration::days(1);
            }
            dates
        };

        let total_days = u32::try_from(dates.len()).context("date range too large for repair")?;

        let results: Vec<Result<(NaiveDate, DayRepairResult)>> = stream::iter(dates)
            .map(|date| async move {
                let result = self.repair_day(date).await?;
                Ok((date, result))
            })
            .buffer_unordered(CONCURRENT_DAYS)
            .collect()
            .await;

        let mut summary = RepairSummary {
            days_processed: 0,
            gaps_filled: 0,
            records_deleted: 0,
            records_smoothed: 0,
            boundary_entries_added: 0,
        };

        for result in results {
            let (date, day_result) = result?;

            summary.days_processed += 1;
            summary.gaps_filled += day_result.gaps_filled;
            summary.records_deleted += day_result.records_deleted;
            summary.records_smoothed += day_result.records_smoothed;
            summary.boundary_entries_added += day_result.boundary_entries_added;

            if let Some(ref tx) = progress_tx {
                let _ = tx.send(RepairProgress {
                    current_day: date,
                    total_days,
                    processed_days: summary.days_processed,
                });
            }
        }

        Ok(summary)
    }

    async fn repair_day(&self, date: NaiveDate) -> Result<DayRepairResult> {
        let mut result = DayRepairResult::default();
        let day = DaySpan::of(&self.schedule, date);

        let records = self.span_records(&day).await?;
        let (deleted, zeroed) = self.clean_outside_hours(&records, &day).await?;
        result.records_deleted = deleted;
        if zeroed > 0 {
            result.records_smoothed += zeroed;
        }

        // A day the daemon never collected stays empty: zero anchors would
        // look like a closed or deserted gym. Anchors an earlier repair left
        // on such a day are removed.
        let records = self.span_records(&day).await?;
        let in_hours = |r: &&OccupancyLog| day.contains(r.timestamp);
        let has_readings = records
            .iter()
            .filter(in_hours)
            .any(|r| r.source != DataSource::Boundary);
        if !has_readings {
            let stale: Vec<i64> = records
                .iter()
                .filter(in_hours)
                .filter(|r| r.source == DataSource::Boundary)
                .map(|r| r.id)
                .collect();
            if !stale.is_empty() {
                let removed = self.db.batch_delete(&stale).await?;
                result.records_deleted += u32::try_from(removed).unwrap_or(u32::MAX);
            }
            return Ok(result);
        }

        for anchor in day.anchors() {
            if self.ensure_boundary_entry(&records, anchor).await? {
                result.boundary_entries_added += 1;
            }
        }

        let records = self.span_records(&day).await?;
        result.gaps_filled = self.fill_gaps(&records, &day).await?;

        let records = self.span_records(&day).await?;
        let in_hours: Vec<OccupancyLog> = records
            .into_iter()
            .filter(|r| day.contains(r.timestamp))
            .collect();
        result.records_smoothed += self.smooth_and_filter(&in_hours).await?;

        Ok(result)
    }

    /// The day's readings: its local calendar day, plus a closing minute
    /// that falls on the next day (a midnight closing).
    async fn span_records(&self, day: &DaySpan) -> Result<Vec<OccupancyLog>> {
        self.db
            .get_history_range(self.gym, day.fetch_from, day.fetch_until)
            .await
            .with_context(|| format!("failed to load readings of {}", day.date))
    }
}

/// One gym-local day as the repair sees it.
#[derive(Debug, Clone, Copy)]
pub(super) struct DaySpan {
    date: NaiveDate,
    /// When the gym opens (or the day starts, for a gym open around the
    /// clock).
    opening: DateTime<Utc>,
    /// When it closes (or the day ends); the closing minute counts as open.
    closing: DateTime<Utc>,
    /// Whether opening / closing are real, i.e. get a 0 % anchor.
    opens: bool,
    closes: bool,
    fetch_from: DateTime<Utc>,
    fetch_until: DateTime<Utc>,
}

impl DaySpan {
    fn of(schedule: &GymSchedule, date: NaiveDate) -> Self {
        let tz = schedule.timezone();
        let opening = schedule.opening_time_on(date);
        let closing = schedule.closing_time_on(date);
        let midnight = crate::analytics::midnight_local_as_utc(date, tz);
        let next_midnight = date.succ_opt().map_or(closing, |next| {
            crate::analytics::midnight_local_as_utc(next, tz)
        });
        // SAFETY: Postgres stores microseconds; the instant before the next
        // midnight closes the inclusive range without reaching into it.
        let end_of_day = next_midnight - Duration::microseconds(1);
        Self {
            date,
            opening,
            closing,
            opens: schedule.opens_on(date),
            closes: schedule.closes_on(date),
            fetch_from: midnight.min(opening),
            fetch_until: end_of_day.max(closing),
        }
    }

    /// Whether `t` lies within the day's opening hours.
    fn contains(&self, t: DateTime<Utc>) -> bool {
        (self.opening..=self.closing).contains(&t)
    }

    /// The instants that get a 0 % anchor: real openings and closings only.
    fn anchors(&self) -> impl Iterator<Item = DateTime<Utc>> {
        [(self.opens, self.opening), (self.closes, self.closing)]
            .into_iter()
            .filter_map(|(real, at)| real.then_some(at))
    }

    /// Whether `t` is the gym-local calendar day of this span.
    fn is_own_date(&self, t: DateTime<Utc>, tz: chrono_tz::Tz) -> bool {
        t.with_timezone(&tz).date_naive() == self.date
    }
}

#[cfg(test)]
mod tests {
    use anyhow::Result;

    use super::*;

    #[test]
    fn test_repair_summary_default() {
        let summary = RepairSummary {
            days_processed: 0,
            gaps_filled: 0,
            records_deleted: 0,
            records_smoothed: 0,
            boundary_entries_added: 0,
        };
        assert_eq!(summary.days_processed, 0);
    }

    #[test]
    fn test_repair_progress_creation() -> Result<()> {
        let progress = RepairProgress {
            current_day: NaiveDate::from_ymd_opt(2024, 1, 15)
                .ok_or_else(|| anyhow::anyhow!("Invalid date"))?,
            total_days: 30,
            processed_days: 5,
        };
        assert_eq!(progress.total_days, 30);
        assert_eq!(progress.processed_days, 5);

        Ok(())
    }
}
