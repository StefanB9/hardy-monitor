//! The gyms the forecaster serves: a forecasting service per gym, of which
//! only one runs (nightly run or history backfill) at a time.

use chrono::{DateTime, Utc};
use hardy_core::{Database, GymId, GymKey, GymSchedule};
use hardy_ml::service::ForecastService;

use crate::forecasts;

/// One gym's forecasting.
pub(crate) struct GymForecaster {
    key: GymKey,
    name: String,
    schedule: GymSchedule,
    service: ForecastService,
    /// The history backfill waits for its turn.
    backfill_queued: bool,
}

impl GymForecaster {
    /// `service` forecasts the gym `key` called `name`, open per
    /// `schedule`.
    pub(crate) fn new(
        key: GymKey,
        name: String,
        schedule: GymSchedule,
        service: ForecastService,
    ) -> Self {
        Self {
            key,
            name,
            schedule,
            service,
            backfill_queued: false,
        }
    }

    pub(crate) fn gym(&self) -> GymId {
        self.service.gym()
    }

    pub(crate) fn key(&self) -> &str {
        self.key.as_str()
    }

    pub(crate) fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn schedule(&self) -> &GymSchedule {
        &self.schedule
    }

    pub(crate) fn service(&self) -> &ForecastService {
        &self.service
    }

    /// Whether its nightly run or backfill is in progress.
    pub(crate) fn is_busy(&self) -> bool {
        self.service.is_running() || self.service.is_backfilling()
    }
}

/// Every gym's forecasting, in config order.
pub(crate) struct Forecasters {
    gyms: Vec<GymForecaster>,
}

impl Forecasters {
    pub(crate) fn new(gyms: Vec<GymForecaster>) -> Self {
        Self { gyms }
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = &GymForecaster> {
        self.gyms.iter()
    }

    /// Runs `gym`'s history backfill when no other gym is busy.
    pub(crate) fn queue_backfill(&mut self, gym: GymId) {
        if let Some(forecaster) = self.gyms.iter_mut().find(|g| g.gym() == gym) {
            forecaster.backfill_queued = true;
        }
    }

    /// Whether a backfill still waits for its turn.
    #[cfg(test)]
    pub(crate) fn has_queued(&self) -> bool {
        self.gyms.iter().any(|g| g.backfill_queued)
    }

    /// The gym that is busy and what it does, if any.
    pub(crate) fn activity(&self) -> Option<(&str, Activity)> {
        self.gyms.iter().find_map(|g| {
            if g.service.is_backfilling() {
                Some((g.name(), Activity::Backfill))
            } else if g.service.is_running() {
                Some((g.name(), Activity::Run))
            } else {
                None
            }
        })
    }

    /// Collects finished work and starts the next: a queued backfill
    /// first, then a due nightly run, in config order, only while no
    /// other gym is busy. Failures are logged only.
    pub(crate) async fn tick(&mut self, database: &Database, now: DateTime<Utc>) {
        for i in 0..self.gyms.len() {
            let others_busy = self
                .gyms
                .iter()
                .enumerate()
                .any(|(j, g)| j != i && g.is_busy());
            let Some(gym) = self.gyms.get_mut(i) else {
                continue;
            };
            if gym.backfill_queued && !others_busy && !gym.is_busy() {
                gym.backfill_queued = false;
                gym.service.start_backfill(database, now);
            }
            if let Err(e) = gym.service.tick(database, now, !others_busy).await {
                tracing::warn!(gym = %gym.name, error = %format!("{e:#}"), "forecast run failed");
            }
        }
    }

    /// Publishes each gym's forecasts at a quarter hour while it is open
    /// (every gym with `force`). Failures are logged only.
    pub(crate) async fn publish(
        &mut self,
        database: &Database,
        slot: DateTime<Utc>,
        log_hours: u32,
        force: bool,
    ) {
        for gym in &mut self.gyms {
            if !force && !forecasts::should_publish(&gym.schedule, slot) {
                continue;
            }
            match forecasts::publish(database, &mut gym.service, slot, log_hours).await {
                Ok(logged) => {
                    tracing::debug!(gym = %gym.name, %slot, logged, "published forecasts");
                }
                Err(e) => tracing::warn!(
                    gym = %gym.name,
                    error = %format!("{e:#}"),
                    "failed to publish forecasts"
                ),
            }
        }
    }
}

/// What a busy gym is doing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Activity {
    Run,
    Backfill,
}

#[cfg(test)]
#[path = "../../hardy-core/tests/common/mod.rs"]
mod common;

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use anyhow::{Context, Result};
    use chrono::{DateTime, TimeDelta, TimeZone, Utc};
    use hardy_core::{Database, GymId, GymSchedule, MlConfig, db::DataSource};
    use hardy_ml::{service::ForecastService, suite::ModelId};

    use super::*;

    const MODELS: [ModelId; 2] = [ModelId::Naive, ModelId::DailySeasonalNaive];

    /// 2024-06-03 (Monday) + `days`, `h:00` Berlin.
    fn local(days: i64, h: u32) -> Result<DateTime<Utc>> {
        Ok(GymSchedule::default()
            .timezone()
            .with_ymd_and_hms(2024, 6, 3, h, 0, 0)
            .single()
            .context("unambiguous local time")?
            .with_timezone(&Utc)
            + TimeDelta::days(days))
    }

    /// Three days of readings every 5 minutes while open.
    async fn insert_days(db: &Database, gym: GymId) -> Result<()> {
        let schedule = GymSchedule::default();
        let start = local(0, 0)?;
        let rows: Vec<_> = (0..3 * 24 * 60)
            .step_by(5)
            .map(|minute| start + TimeDelta::minutes(minute))
            .filter(|t| schedule.is_open(t))
            .map(|t| (t, 20.0))
            .collect();
        db.batch_insert(gym, &rows, DataSource::Measured)
            .await
            .context("insert history")?;
        Ok(())
    }

    async fn forecaster(db: &Database, gym: GymId, key: &str, name: &str) -> Result<GymForecaster> {
        let schedule = GymSchedule::default();
        let mut service =
            ForecastService::with_models(&MlConfig::default(), gym, schedule.clone(), &MODELS);
        service.load(db).await?;
        Ok(GymForecaster::new(
            key.parse()?,
            name.to_string(),
            schedule,
            service,
        ))
    }

    #[tokio::test]
    async fn test_forecasters_run_one_gym_at_a_time() -> Result<()> {
        let tdb = common::TestDatabase::new().await?;
        let ffb = GymId::FUERSTENFELDBRUCK;
        let gauting = GymId::new(4).context("gym id")?;
        insert_days(&tdb.db, ffb).await?;
        insert_days(&tdb.db, gauting).await?;
        let mut forecasters = Forecasters::new(vec![
            forecaster(&tdb.db, ffb, "ffb", "Fürstenfeldbruck").await?,
            forecaster(&tdb.db, gauting, "gauting", "Gauting").await?,
        ]);
        forecasters.queue_backfill(gauting);
        let now = local(3, 12)?;

        // Both gyms have new models, so both runs are due; Gauting's
        // backfill is queued as well.
        forecasters.tick(&tdb.db, now).await;
        let busy: Vec<bool> = forecasters.iter().map(GymForecaster::is_busy).collect();
        let activity = forecasters.activity().map(|(name, _)| name.to_string());

        let finished = tokio::time::timeout(Duration::from_secs(120), async {
            let mut most_busy = 0;
            while forecasters.iter().any(GymForecaster::is_busy) || forecasters.has_queued() {
                tokio::time::sleep(Duration::from_millis(50)).await;
                forecasters.tick(&tdb.db, now).await;
                most_busy = most_busy.max(forecasters.iter().filter(|g| g.is_busy()).count());
            }
            most_busy
        })
        .await;
        let ffb_run = tdb.db.latest_benchmark(ffb).await?;
        let gauting_run = tdb.db.latest_benchmark(gauting).await?;
        let gauting_history = tdb.db.has_forecast_history(gauting).await?;
        tdb.cleanup().await;

        assert_eq!(busy, [true, false], "the first gym runs, the second waits");
        assert_eq!(activity.as_deref(), Some("Fürstenfeldbruck"));
        assert_eq!(finished.context("runs finish")?, 1, "never two at once");
        assert!(ffb_run.is_some() && gauting_run.is_some(), "both gyms ran");
        assert!(gauting_history, "the queued backfill ran");
        Ok(())
    }
}
