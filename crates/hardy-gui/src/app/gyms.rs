//! The Gyms overview and switching between gyms.

use std::collections::HashMap;

use chrono::{DateTime, Utc};
use hardy_core::{GymId, db::OccupancyLog, error::AppError};
use iced::Task;

use super::{
    HardyMonitorApp, Message, MonitorState, ViewMode, forecasts,
    loads::{ErrorSource, Reload},
    tasks::db_err,
};
use crate::{
    gui_settings::{self, GuiSettings},
    gym_cards::{GymCard, gym_cards, window_title},
};

/// What the overview shows of every gym.
#[derive(Debug, Default)]
pub(super) struct Overview {
    /// Each gym's newest reading.
    latest: Vec<(GymId, OccupancyLog)>,
    /// Each gym's readings of today so far.
    today: HashMap<GymId, Vec<(DateTime<Utc>, f64)>>,
}

impl HardyMonitorApp {
    /// The window title, naming the gym the views show.
    pub fn title(&self) -> String {
        window_title((self.ui.current_view != ViewMode::Gyms).then_some(self.gym_name.as_str()))
    }

    /// The overview's cards at the current time.
    pub(super) fn gym_cards(&self) -> Vec<GymCard> {
        gym_cards(
            &self.config.gyms,
            self.config.schedule.timezone,
            &self.overview.latest,
            &self.overview.today,
            self.clock.now_utc(),
        )
    }

    /// Shows `gym` in every view: forgets the old gym's data, remembers the
    /// choice and loads the new gym's data. The Now view opens.
    pub(super) fn select_gym(&mut self, gym: GymId) -> Task<Message> {
        self.ui.current_view = ViewMode::Now;
        if gym == self.gym {
            return Task::none();
        }
        let Some(config) = self.config.gym(gym) else {
            tracing::warn!(%gym, "selected gym is not configured");
            return Task::none();
        };
        tracing::info!(%gym, name = %config.name, "gym selected");
        self.gym = gym;
        self.gym_name.clone_from(&config.name);
        self.schedule = config.schedule(self.config.schedule.timezone);
        self.data = MonitorState::new(&self.config);
        self.alerts.switch_gym();
        self.forecasts = forecasts::ForecastsPage::default();
        self.errors.clear_all();
        self.ui.chart_offset = 0;
        self.ui.data_offset = 0;
        self.ui.clear_caches();
        if let Some(path) = &self.gui_settings_path
            && let Err(e) = gui_settings::save(path, GuiSettings { gym: Some(gym) })
        {
            tracing::warn!(error = %format!("{e:#}"), "could not remember the selected gym");
        }
        self.update_tray();
        Task::batch([self.start(), self.load_suite_status(Reload::Always)])
    }

    /// Every gym's newest reading.
    pub(super) fn load_gyms_overview(&mut self) -> Task<Message> {
        let db = self.db.clone();
        self.load(async move { db.latest_readings_all().await }, |r| {
            Message::GymsLoaded(r.map_err(db_err("latest_readings_all")))
        })
    }

    /// Every gym's readings since it opened today (local midnight for a
    /// gym open all day).
    pub(super) fn load_gym_days(&mut self) -> Task<Message> {
        let db = self.db.clone();
        let now = self.clock.now_utc();
        let tz = self.config.schedule.timezone;
        let today = now.with_timezone(&tz).date_naive();
        let ranges: Vec<(GymId, DateTime<Utc>)> = self
            .config
            .gyms
            .iter()
            .map(|gym| (gym.id, gym.schedule(tz).opening_time_on(today)))
            .collect();
        self.load(
            async move {
                let mut days = Vec::with_capacity(ranges.len());
                for (gym, opened) in ranges {
                    days.push((gym, db.get_history_range(gym, opened, now).await?));
                }
                anyhow::Ok(days)
            },
            |r| Message::GymDaysLoaded(r.map_err(db_err("get_history_range"))),
        )
    }

    /// The overview's loads and the gym picked on it.
    pub(super) fn update_gyms(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::GymSelected(gym) => self.select_gym(gym),
            Message::GymsLoaded(result) => {
                if let Some(latest) = self.errors.record(ErrorSource::Gyms, result) {
                    self.overview.latest = latest;
                }
                Task::none()
            }
            Message::GymDaysLoaded(result) => {
                self.set_gym_days(result);
                Task::none()
            }
            _ => Task::none(),
        }
    }

    fn set_gym_days(&mut self, result: Result<Vec<(GymId, Vec<OccupancyLog>)>, AppError>) {
        if let Some(days) = self.errors.record(ErrorSource::Gyms, result) {
            self.overview.today = days
                .into_iter()
                .map(|(gym, logs)| {
                    let points = logs.iter().map(|l| (l.timestamp, l.percentage)).collect();
                    (gym, points)
                })
                .collect();
        }
    }

    /// The overview's loads, while it is shown.
    pub(super) fn poll_gyms(&mut self) -> Task<Message> {
        if self.ui.current_view == ViewMode::Gyms {
            Task::batch([self.load_gyms_overview(), self.load_gym_days()])
        } else {
            Task::none()
        }
    }
}
