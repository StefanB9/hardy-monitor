//! The steps that repair one day, in the order `repair_day` runs them.

use anyhow::{Context, Result};
use chrono::{DateTime, TimeDelta, Utc};

use super::{DataRepairer, DaySpan};
use crate::db::{DataSource, OccupancyLog};

/// Gaps up to this long are filled by interpolation.
const MAX_GAP_MINUTES: i64 = 5;

impl DataRepairer {
    /// Deletes readings of the day's calendar date taken while the gym was
    /// closed, and zeroes the readings at a real opening or closing.
    pub(super) async fn clean_outside_hours(
        &self,
        records: &[OccupancyLog],
        day: &DaySpan,
    ) -> Result<(u32, u32)> {
        let tz = self.schedule.timezone();
        let anchors: Vec<DateTime<Utc>> = day.anchors().collect();

        let mut ids_to_delete = Vec::new();
        let mut ids_to_zero = Vec::new();

        for record in records {
            // `is_open` also keeps a midnight closing minute of the day
            // before, which belongs to that day.
            if day.is_own_date(record.timestamp, tz) && !self.schedule.is_open(&record.timestamp) {
                ids_to_delete.push(record.id);
            } else if anchors.contains(&record.timestamp) && record.percentage != 0.0 {
                ids_to_zero.push(record.id);
            }
        }

        if !ids_to_delete.is_empty() {
            self.db.batch_delete(&ids_to_delete).await?;
        }
        if !ids_to_zero.is_empty() {
            let updates: Vec<(i64, f64)> = ids_to_zero.iter().map(|&id| (id, 0.0)).collect();
            self.db
                .batch_update_percentage(&updates, DataSource::Boundary)
                .await?;
        }

        let deleted_count =
            u32::try_from(ids_to_delete.len()).context("too many records to delete")?;
        let zeroed_count = u32::try_from(ids_to_zero.len()).context("too many records to zero")?;

        Ok((deleted_count, zeroed_count))
    }

    pub(super) async fn smooth_and_filter(&self, records: &[OccupancyLog]) -> Result<u32> {
        if records.len() < 3 {
            return Ok(0);
        }

        let mut values: Vec<f64> = records.iter().map(|r| r.percentage).collect();
        let mut changed = vec![false; values.len()];

        for i in 0..values.len() {
            if values[i] > 100.0 {
                values[i] = 100.0;
                changed[i] = true;
            }
        }

        for i in 1..values.len() - 1 {
            let prev = values[i - 1];
            let next = values[i + 1];
            let curr = values[i];

            let avg_neighbors = f64::midpoint(prev, next);
            if (curr - avg_neighbors).abs() > 30.0 && (prev - next).abs() < 20.0 {
                values[i] = avg_neighbors;
                changed[i] = true;
            }
        }

        let mut prev_original = values[0];
        for i in 1..values.len() - 1 {
            let curr_original = values[i];
            let smoothed = (prev_original + curr_original + values[i + 1]) / 3.0;

            if (values[i] - smoothed).abs() > 1.0 {
                values[i] = smoothed;
                changed[i] = true;
            }
            prev_original = curr_original;
        }

        let updates: Vec<(i64, f64)> = records
            .iter()
            .zip(&values)
            .zip(&changed)
            .filter(|(_, is_changed)| **is_changed)
            .map(|((record, &value), _)| (record.id, value))
            .collect();
        if !updates.is_empty() {
            self.db
                .batch_update_percentage(&updates, DataSource::Smoothed)
                .await?;
        }

        u32::try_from(updates.len()).context("too many records smoothed")
    }

    /// Interpolates gaps of up to [`MAX_GAP_MINUTES`] within the day's
    /// opening hours, minute by minute in real time (so a DST change does not
    /// distort a gap).
    pub(super) async fn fill_gaps(&self, records: &[OccupancyLog], day: &DaySpan) -> Result<u32> {
        let mut data_points: Vec<(DateTime<Utc>, f64)> = records
            .iter()
            .filter(|r| day.contains(r.timestamp))
            .map(|r| (r.timestamp, r.percentage))
            .collect();
        data_points.sort_by_key(|(t, _)| *t);

        let mut inserts: Vec<(DateTime<Utc>, f64)> = Vec::new();
        for pair in data_points.windows(2) {
            let [(t1, v1), (t2, v2)] = pair else { continue };
            let gap_minutes = (*t2 - *t1).num_minutes();
            if gap_minutes <= 1 || gap_minutes > MAX_GAP_MINUTES {
                continue;
            }
            for m in 1..gap_minutes {
                #[allow(clippy::cast_precision_loss)]
                let t = m as f64 / gap_minutes as f64;
                inserts.push((*t1 + TimeDelta::minutes(m), v1 + t * (v2 - v1)));
            }
        }

        if !inserts.is_empty() {
            self.db
                .batch_insert(self.gym, &inserts, DataSource::Interpolated)
                .await?;
        }

        u32::try_from(inserts.len()).context("too many gaps filled")
    }

    /// Adds a 0 % boundary reading at `at` unless one is stored there.
    pub(super) async fn ensure_boundary_entry(
        &self,
        records: &[OccupancyLog],
        at: DateTime<Utc>,
    ) -> Result<bool> {
        if records.iter().any(|r| r.timestamp == at) {
            return Ok(false);
        }
        self.db
            .insert_with_source(self.gym, at, 0.0, DataSource::Boundary)
            .await?;
        Ok(true)
    }
}
