//! The Forecasts tab: loading a period's performance data, the sub-page,
//! which numbers the leaderboard shows, the model picked for its detail,
//! and the charts' caches.

use chrono::NaiveDate;
use hardy_core::{error::AppError, schedule::GymSchedule};
use hardy_ml::{live::SELECTED, suite::ModelId};
use iced::Task;

use super::{
    HardyMonitorApp, Message, RequestId,
    loads::{ErrorSource, LatestOnly},
    tasks::db_err,
};
use crate::{
    performance::{ModelDetail, Performance, PerformanceData, Period, Source, Tab, detail},
    views::forecasts::{Caches, error_grid},
    widgets::heatmap::WeekGrid,
};

/// The Forecasts tab's state (this session only).
#[derive(Default)]
pub(crate) struct ForecastsPage {
    pub tab: Tab,
    pub period: Period,
    pub source: Source,
    /// The model whose detail is open.
    pub picked: Option<ModelId>,
    /// The day charted on Misses & days.
    pub day: Option<NaiveDate>,
    requests: LatestOnly,
    pub performance: Option<Performance>,
    pub detail: Option<ModelDetail>,
    /// The default forecast's error per weekday and hour, with the opening
    /// hours, for the heatmap.
    pub error_grid: WeekGrid,
    pub caches: Caches,
}

impl ForecastsPage {
    fn refresh_detail(&mut self) {
        self.detail = self
            .picked
            .zip(self.performance.as_ref())
            .map(|(id, p)| detail(id, &p.nights, &p.model_errors));
        self.caches.clear_detail();
    }

    /// Picks `id`, or closes its detail if it is open.
    fn pick(&mut self, id: ModelId) {
        self.picked = (self.picked != Some(id)).then_some(id);
        self.refresh_detail();
    }

    /// Charts `day`, or closes its chart if it is open.
    fn pick_day(&mut self, day: NaiveDate) {
        self.day = (self.day != Some(day)).then_some(day);
        self.caches.day.clear();
    }

    fn apply(&mut self, performance: Performance, schedule: &GymSchedule) {
        // A day outside the new period has nothing to chart.
        if self
            .day
            .is_some_and(|day| !performance.daily.iter().any(|d| d.day == day))
        {
            self.day = None;
        }
        self.error_grid = WeekGrid::from_values(error_grid(&performance.grid), schedule);
        self.performance = Some(performance);
        self.caches.clear_all();
        self.refresh_detail();
    }
}

impl HardyMonitorApp {
    /// Loads the performance data of the chosen period.
    pub(super) fn load_performance(&mut self) -> Task<Message> {
        let now = self.clock.now_utc();
        let tz = self.schedule.timezone();
        let window = self
            .forecasts
            .period
            .window(now, tz, self.data.first_reading);
        let id = self.forecasts.requests.issue();
        let db = self.db.clone();
        let gym = self.gym;
        self.load(
            async move {
                let (history, model_errors, nights, outcomes) = tokio::join!(
                    db.scored_forecast_history(gym, window.load_from(), now, tz),
                    db.model_forecast_errors(gym, window.since, now, tz),
                    db.benchmark_history(gym, window.since),
                    db.logged_outcomes(gym, SELECTED, window.since, now),
                );
                let data = PerformanceData {
                    window,
                    history: history?,
                    model_errors: model_errors?,
                    nights: nights?,
                    outcomes: outcomes?,
                };
                // Off the UI thread: "All" can be a year of forecasts.
                anyhow::Ok(Box::new(Performance::build(data, tz)))
            },
            move |r| Message::PerformanceLoaded(id, r.map_err(db_err("load_performance"))),
        )
    }

    /// Sub-page, period, leaderboard numbers, model picked and loaded data.
    pub(super) fn update_forecasts(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::ForecastsTabSelected(tab) => self.forecasts.tab = tab,
            Message::ForecastsPeriodSelected(period) => {
                self.forecasts.period = period;
                return self.load_performance();
            }
            Message::LeaderboardSourceSelected(source) => self.forecasts.source = source,
            Message::ModelPicked(id) => self.forecasts.pick(id),
            Message::PerformanceDayPicked(day) => self.forecasts.pick_day(day),
            Message::PerformanceLoaded(id, result) => self.apply_performance(id, result),
            _ => {}
        }
        Task::none()
    }

    fn apply_performance(&mut self, id: RequestId, result: Result<Box<Performance>, AppError>) {
        // A newer load for another period is on its way.
        if self.forecasts.requests.is_current(id)
            && let Some(performance) = self.errors.record(ErrorSource::Performance, result)
        {
            self.forecasts.apply(*performance, &self.schedule);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_picking_a_model_again_closes_its_detail() {
        let mut page = ForecastsPage::default();
        page.pick(ModelId::Naive);
        assert_eq!(page.picked, Some(ModelId::Naive));
        // No data yet: nothing to show in the detail.
        assert_eq!(page.detail, None);
        page.pick(ModelId::Theta);
        assert_eq!(page.picked, Some(ModelId::Theta));
        page.pick(ModelId::Theta);
        assert_eq!(page.picked, None);
    }

    #[test]
    fn test_picking_a_day_again_closes_its_chart() {
        let mut page = ForecastsPage::default();
        let day = NaiveDate::MIN;
        page.pick_day(day);
        assert_eq!(page.day, Some(day));
        page.pick_day(day);
        assert_eq!(page.day, None);
    }
}
