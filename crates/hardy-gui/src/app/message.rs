//! What the app reacts to, and the views it can show.

use chrono::{DateTime, NaiveDate, Utc};
use hardy_core::{
    GymId,
    alert::{AlertDuration, AlertSettings},
    db::{
        ForecastHistoryEntry, HorizonAccuracy, HourlyAverage, LiveForecast, LiveForecastsVersion,
        OccupancyLog, QuarterHourAverage, SchemaStatus, SuiteVersion,
    },
    error::AppError,
    repair::RepairSummary,
};
use hardy_ml::suite::{Family, ModelId};

use super::loads::RequestId;
use crate::{
    data_table::DataPeriod,
    forecasting::{ForecastChoice, ModelOption, SuiteStatus},
    leaderboard::SortKey,
    performance::{Performance, Period, Source, Tab},
    plan_settings::VisitLength,
    planner::{RangeEnd, RangeKind},
    time_range::{AnalyticsRange, ChartRange, Step},
    tray::TrayAction,
};

/// What the chart shows of one range.
#[derive(Debug, Clone, Default)]
pub struct ChartData {
    pub readings: Vec<OccupancyLog>,
    /// The hour-ahead forecast of past slots (week and month views only).
    pub past_forecasts: Vec<ForecastHistoryEntry>,
}

/// The top-level views.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ViewMode {
    #[default]
    Now,
    Week,
    /// Every stored reading of a day or week, as a table.
    Data,
    Insights,
    /// When to go on one of the next seven days.
    Plan,
    /// How good the forecasts are.
    Forecasts,
    /// Data repair and export.
    Maintenance,
    /// Every gym at a glance; picks the gym the other views show.
    Gyms,
}

impl ViewMode {
    /// All views in sidebar order.
    pub const ALL: [ViewMode; 7] = [
        ViewMode::Now,
        ViewMode::Week,
        ViewMode::Data,
        ViewMode::Insights,
        ViewMode::Plan,
        ViewMode::Forecasts,
        ViewMode::Maintenance,
    ];

    /// Page title shown in the header and sidebar.
    pub fn title(self) -> &'static str {
        match self {
            ViewMode::Now => "Now",
            ViewMode::Week => "Week",
            ViewMode::Data => "Data",
            ViewMode::Insights => "Insights",
            ViewMode::Plan => "Plan",
            ViewMode::Forecasts => "Forecasts",
            ViewMode::Maintenance => "Maintenance",
            ViewMode::Gyms => "Gyms",
        }
    }

    /// Sidebar icon glyph.
    pub fn icon(self) -> &'static str {
        match self {
            ViewMode::Now => "◉",
            ViewMode::Week => "▦",
            ViewMode::Data => "≡",
            ViewMode::Insights => "✦",
            ViewMode::Plan => "◷",
            ViewMode::Forecasts => "◈",
            ViewMode::Maintenance => "⚙",
            ViewMode::Gyms => "⌂",
        }
    }
}

/// Date presets for Data Repair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepairPreset {
    Last7Days,
    Last30Days,
    AllData,
}

/// Everything the application reacts to.
#[derive(Debug, Clone)]
pub enum Message {
    Tick,
    FetchTick,
    FetchAlignmentComplete,
    RefreshNow,

    /// Newest stored reading: when it was taken and its value.
    FetchCompleted(Result<Option<(DateTime<Utc>, f64)>, AppError>),
    /// Chart data; applied only if `RequestId` is the newest chart load.
    HistoryLoaded(RequestId, Result<ChartData, AppError>),
    /// Hourly averages; applied only if `RequestId` is the newest one.
    AnalyticsLoaded(RequestId, Result<Vec<HourlyAverage>, AppError>),
    InsightsDataLoaded {
        current: Result<Vec<HourlyAverage>, AppError>,
        baseline: Result<Vec<HourlyAverage>, AppError>,
    },

    NotificationThresholdChanged(f64),
    NotificationThresholdReleased,
    NotificationToggled(bool),
    NotificationDurationSelected(AlertDuration),
    AlertSettingsLoaded(Result<AlertSettings, AppError>),
    NotificationSent,

    SwitchView(ViewMode),
    SwitchAnalyticsRange(AnalyticsRange),
    ChartRangeSelected(ChartRange),
    /// A leaderboard column header clicked: sort by it (again: reverse).
    LeaderboardSorted(SortKey),
    /// The leaderboard narrowed to a family (`None`: every model).
    LeaderboardFiltered(Option<Family>),
    CustomStartChanged(String),
    CustomEndChanged(String),
    ApplyCustomRange,
    /// Arrow button or key: show the previous or next period.
    ChartStep(Step),
    /// Oldest reading, the limit for stepping back.
    FirstReadingLoaded(Result<Option<DateTime<Utc>>, AppError>),

    /// The Data tab shows a day or a week.
    DataPeriodSelected(DataPeriod),
    /// The Data tab's table scrolled: offset from the top and visible
    /// height, in logical pixels.
    DataScrolled {
        offset: f32,
        height: f32,
    },
    /// Readings of the Data tab's period; applied only if `RequestId` is the
    /// newest load.
    DataLoaded(RequestId, Result<Vec<OccupancyLog>, AppError>),

    ExportCsv,
    ExportCompleted(Result<String, AppError>),
    ClearExportStatus,
    /// A tray click or menu entry.
    Tray(TrayAction),
    WindowCloseRequested,

    RepairStartDateChanged(String),
    RepairEndDateChanged(String),
    RepairPresetSelected(RepairPreset),
    StartRepairJob,
    RepairCompleted(Result<RepairSummary, AppError>),

    /// New rows for the forecasting history.
    ForecastHistoryLoaded(Result<Vec<OccupancyLog>, AppError>),
    /// The forecast models' states, benchmark and selection with their
    /// version; `None` if unchanged since the version held.
    SuiteStatusLoaded(Result<Option<(SuiteVersion, SuiteStatus)>, AppError>),
    /// Every forecast the forecaster published, with its version; `None` if
    /// unchanged since the version held.
    PublishedForecastLoaded(Result<Option<(LiveForecastsVersion, Vec<LiveForecast>)>, AppError>),
    ForecastRunRequested,
    /// Which forecast the chart and the quiet hour use.
    ForecastChoiceSelected(ForecastChoice),
    /// A model added to or removed from the chart's comparison lines.
    OverlayAdded(ModelOption),
    OverlayRemoved(ModelOption),
    AccuracyLoaded(Result<Vec<HorizonAccuracy>, AppError>),

    ForecastsTabSelected(Tab),
    ForecastsPeriodSelected(Period),
    /// The leaderboard shows the backtest's or the live forecasts' numbers.
    LeaderboardSourceSelected(Source),
    /// A model's name clicked: open its detail (again: close it).
    ModelPicked(ModelId),
    /// A day clicked on Misses & days: chart it (again: close it).
    PerformanceDayPicked(NaiveDate),
    /// The Forecasts tab's figures; applied only if `RequestId` is the
    /// newest load.
    PerformanceLoaded(RequestId, Result<Box<Performance>, AppError>),

    /// Quarter-hour averages of the last 28 days, for the Plan tab.
    PlanAveragesLoaded(Result<Vec<QuarterHourAverage>, AppError>),
    /// A day chip clicked (0: today).
    PlanDaySelected(usize),
    PlanLengthSelected(VisitLength),
    /// One end of the workday or weekend time range moved to an hour.
    PlanRangeChanged(RangeKind, RangeEnd, u32),

    /// Result of comparing the database schema with this build.
    SchemaChecked(Result<SchemaStatus, AppError>),
    RetrySchemaCheck,

    /// A load's result, with the gym it was loaded for.
    ForGym(GymId, Box<Message>),
    /// A gym card clicked: show that gym.
    GymSelected(GymId),
    /// Every gym's newest reading, for the overview.
    GymsLoaded(Result<Vec<(GymId, OccupancyLog)>, AppError>),
    /// Every gym's readings of today so far, for the overview's cards.
    GymDaysLoaded(Result<Vec<(GymId, Vec<OccupancyLog>)>, AppError>),
}

impl Message {
    /// Whether this delivers the result of a database load counted as
    /// pending. Every counted load produces exactly one such message.
    pub(crate) fn finishes_load(&self) -> bool {
        match self {
            Message::FetchCompleted(_)
            | Message::HistoryLoaded(..)
            | Message::AnalyticsLoaded(..)
            | Message::InsightsDataLoaded { .. }
            | Message::AlertSettingsLoaded(_)
            | Message::ExportCompleted(_)
            | Message::RepairCompleted(_)
            | Message::ForecastHistoryLoaded(_)
            | Message::SuiteStatusLoaded(_)
            | Message::PublishedForecastLoaded(_)
            | Message::AccuracyLoaded(_)
            | Message::PerformanceLoaded(..)
            | Message::FirstReadingLoaded(_)
            | Message::PlanAveragesLoaded(_)
            | Message::DataLoaded(..)
            | Message::GymsLoaded(_)
            | Message::GymDaysLoaded(_) => true,
            Message::ForGym(_, inner) => inner.finishes_load(),
            Message::Tick
            | Message::FetchTick
            | Message::FetchAlignmentComplete
            | Message::RefreshNow
            | Message::NotificationThresholdChanged(_)
            | Message::NotificationThresholdReleased
            | Message::NotificationToggled(_)
            | Message::NotificationDurationSelected(_)
            | Message::NotificationSent
            | Message::SwitchView(_)
            | Message::SwitchAnalyticsRange(_)
            | Message::ChartRangeSelected(_)
            | Message::LeaderboardSorted(_)
            | Message::LeaderboardFiltered(_)
            | Message::CustomStartChanged(_)
            | Message::CustomEndChanged(_)
            | Message::ApplyCustomRange
            | Message::ChartStep(_)
            | Message::DataPeriodSelected(_)
            | Message::DataScrolled { .. }
            | Message::ExportCsv
            | Message::ClearExportStatus
            | Message::Tray(_)
            | Message::WindowCloseRequested
            | Message::RepairStartDateChanged(_)
            | Message::RepairEndDateChanged(_)
            | Message::RepairPresetSelected(_)
            | Message::StartRepairJob
            | Message::ForecastRunRequested
            | Message::ForecastChoiceSelected(_)
            | Message::OverlayAdded(_)
            | Message::OverlayRemoved(_)
            | Message::ForecastsTabSelected(_)
            | Message::ForecastsPeriodSelected(_)
            | Message::LeaderboardSourceSelected(_)
            | Message::ModelPicked(_)
            | Message::PerformanceDayPicked(_)
            | Message::PlanDaySelected(_)
            | Message::PlanLengthSelected(_)
            | Message::PlanRangeChanged(..)
            | Message::SchemaChecked(_)
            | Message::RetrySchemaCheck
            | Message::GymSelected(_) => false,
        }
    }

    /// Whether this is a result loaded for a gym other than `current`, to
    /// be dropped: the user switched gyms while it loaded. Results of
    /// actions the user started (export, repair) and of the overview's
    /// loads (every gym) always apply.
    pub(crate) fn is_stale_for(&self, current: GymId) -> bool {
        match self {
            Message::ForGym(gym, inner) => {
                *gym != current
                    && inner.finishes_load()
                    && !matches!(
                        **inner,
                        Message::ExportCompleted(_)
                            | Message::RepairCompleted(_)
                            | Message::GymsLoaded(_)
                            | Message::GymDaysLoaded(_)
                    )
            }
            _ => false,
        }
    }

    /// The message itself, without the gym it was loaded for.
    pub(crate) fn without_gym(self) -> Message {
        match self {
            Message::ForGym(_, inner) => inner.without_gym(),
            other => other,
        }
    }
}

#[cfg(test)]
mod tests {
    use hardy_core::error::AppError;

    use super::*;

    fn failed<T>() -> Result<T, AppError> {
        Err(AppError::validation("x"))
    }

    #[test]
    fn test_message_finishes_load_only_for_load_results() {
        let results = [
            Message::FetchCompleted(failed()),
            Message::HistoryLoaded(RequestId::default(), failed()),
            Message::AnalyticsLoaded(RequestId::default(), failed()),
            Message::InsightsDataLoaded {
                current: failed(),
                baseline: failed(),
            },
            Message::AlertSettingsLoaded(failed()),
            Message::ExportCompleted(failed()),
            Message::RepairCompleted(failed()),
            Message::ForecastHistoryLoaded(failed()),
            Message::SuiteStatusLoaded(failed()),
            Message::PublishedForecastLoaded(failed()),
            Message::AccuracyLoaded(failed()),
            Message::PerformanceLoaded(RequestId::default(), failed()),
            Message::FirstReadingLoaded(failed()),
            Message::PlanAveragesLoaded(failed()),
            Message::DataLoaded(RequestId::default(), failed()),
        ];
        assert!(results.iter().all(Message::finishes_load));

        let others = [
            Message::Tick,
            Message::RefreshNow,
            Message::ApplyCustomRange,
            Message::ChartStep(Step::Back),
            Message::SchemaChecked(failed()),
            Message::NotificationSent,
            Message::LeaderboardSorted(SortKey::Name),
            Message::LeaderboardFiltered(None),
            Message::DataPeriodSelected(DataPeriod::Week),
            Message::DataScrolled {
                offset: 0.0,
                height: 0.0,
            },
            Message::PlanDaySelected(1),
            Message::ForecastsTabSelected(Tab::Models),
            Message::ForecastsPeriodSelected(Period::All),
            Message::LeaderboardSourceSelected(Source::Live),
            Message::ModelPicked(ModelId::Naive),
            Message::PerformanceDayPicked(NaiveDate::MIN),
            Message::PlanLengthSelected(VisitLength::OneHour),
            Message::PlanRangeChanged(RangeKind::Workday, RangeEnd::Earliest, 17),
        ];
        assert!(!others.iter().any(Message::finishes_load));
    }

    #[test]
    fn test_results_loaded_for_another_gym_are_stale() -> anyhow::Result<()> {
        let (ffb, gauting) = (GymId::FUERSTENFELDBRUCK, GymId::new(4)?);
        let for_gauting = |m: Message| Message::ForGym(gauting, Box::new(m));

        assert!(for_gauting(Message::FetchCompleted(failed())).is_stale_for(ffb));
        assert!(!for_gauting(Message::FetchCompleted(failed())).is_stale_for(gauting));
        assert!(for_gauting(Message::AlertSettingsLoaded(failed())).is_stale_for(ffb));
        // Results of actions the user started are always shown.
        assert!(!for_gauting(Message::RepairCompleted(failed())).is_stale_for(ffb));
        assert!(!for_gauting(Message::ExportCompleted(failed())).is_stale_for(ffb));
        // So are the overview's loads, which cover every gym.
        assert!(!for_gauting(Message::GymsLoaded(failed())).is_stale_for(ffb));
        assert!(!Message::Tick.is_stale_for(ffb));

        // A wrapped result still finishes its load.
        assert!(for_gauting(Message::FetchCompleted(failed())).finishes_load());
        assert!(!for_gauting(Message::Tick).finishes_load());
        assert!(Message::GymsLoaded(failed()).finishes_load());
        assert!(!Message::GymSelected(ffb).finishes_load());
        Ok(())
    }

    #[test]
    fn test_views_in_sidebar_order() {
        let titles: Vec<_> = ViewMode::ALL.iter().map(|m| m.title()).collect();
        assert_eq!(
            titles,
            vec![
                "Now",
                "Week",
                "Data",
                "Insights",
                "Plan",
                "Forecasts",
                "Maintenance"
            ]
        );
        assert_eq!(ViewMode::Gyms.title(), "Gyms");
        assert!(
            !ViewMode::ALL.contains(&ViewMode::Gyms),
            "the overview has its own entry"
        );
        assert_eq!(ViewMode::Forecasts.icon(), "◈");
        assert_eq!(ViewMode::Plan.icon(), "◷");
    }
}
