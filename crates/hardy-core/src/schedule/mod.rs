mod holidays;
mod hours;

use chrono::{DateTime, Datelike, NaiveDate, Timelike, Utc};
use chrono_tz::Tz;
pub use holidays::is_bavarian_holiday;

use crate::config::{LocalTime, ScheduleConfig, ScheduleHours};

/// Opening hours of the gym, evaluated in the gym's own timezone.
#[derive(Debug, Clone)]
pub struct GymSchedule {
    timezone: Tz,
    weekday: ScheduleHours,
    weekend: ScheduleHours,
}

impl GymSchedule {
    /// Schedule with the given weekday and weekend (and holiday) hours.
    pub fn with_hours(timezone: Tz, weekday: ScheduleHours, weekend: ScheduleHours) -> Self {
        Self {
            timezone,
            weekday,
            weekend,
        }
    }

    /// Timezone in which opening hours, holidays and local aggregates are
    /// defined.
    pub fn timezone(&self) -> Tz {
        self.timezone
    }

    /// The opening hours that apply on `date` (a gym-local calendar day);
    /// holidays use weekend hours.
    pub fn hours_on(&self, date: NaiveDate) -> ScheduleHours {
        if is_bavarian_holiday(date) || date.weekday().number_from_monday() > 5 {
            self.weekend
        } else {
            self.weekday
        }
    }

    /// Whether the gym never closes. Its days still end at local midnight,
    /// which then serves as the "closing" for day-based work (repair,
    /// nightly runs).
    pub fn always_open(&self) -> bool {
        self.weekday.is_all_day() && self.weekend.is_all_day()
    }

    /// Whether the gym is open at the given instant, judged by the wall clock
    /// in the gym's timezone. The closing minute itself counts as open; for a
    /// midnight closing that minute is 00:00 of the next day.
    pub fn is_open(&self, time: &DateTime<Utc>) -> bool {
        let time = time.with_timezone(&self.timezone);
        let date = time.date_naive();
        let minute = time.hour() * 60 + time.minute();
        let hours = self.hours_on(date);

        if (hours.open().minutes()..=hours.close().minutes()).contains(&minute) {
            return true;
        }
        minute == 0
            && date
                .pred_opt()
                .is_some_and(|previous| self.hours_on(previous).close() == LocalTime::END_OF_DAY)
    }
}

impl Default for GymSchedule {
    /// Fürstenfeldbruck's hours (06:00–23:00, weekends 09:00–21:00) in the
    /// default timezone.
    fn default() -> Self {
        Self::with_hours(
            ScheduleConfig::default().timezone,
            ScheduleHours::DEFAULT_WEEKDAY,
            ScheduleHours::DEFAULT_WEEKEND,
        )
    }
}

#[cfg(test)]
mod tests {

    use anyhow::{Context, Result};
    use chrono::{TimeZone, Utc};
    use chrono_tz::{Europe::Berlin, Tz};

    use super::*;

    /// Builds a gym-local (`Europe/Berlin`) wall-clock time and returns the
    /// UTC instant, which is what callers hand to `is_open`.
    fn make_local_datetime(year: i32, month: u32, day: u32, hour: u32, min: u32) -> DateTime<Utc> {
        make_datetime_in(Berlin, year, month, day, hour, min)
    }

    fn make_datetime_in(
        tz: Tz,
        year: i32,
        month: u32,
        day: u32,
        hour: u32,
        min: u32,
    ) -> DateTime<Utc> {
        tz.with_ymd_and_hms(year, month, day, hour, min, 0)
            .single()
            .map_or_else(
                || unreachable!("test time must exist exactly once in {tz}"),
                |dt| dt.with_timezone(&Utc),
            )
    }

    fn make_utc(year: i32, month: u32, day: u32, hour: u32, min: u32) -> DateTime<Utc> {
        make_datetime_in(Tz::UTC, year, month, day, hour, min)
    }

    #[test]
    fn test_schedule_default_timezone_is_europe_berlin() {
        assert_eq!(GymSchedule::default().timezone(), Berlin);
    }

    #[test]
    fn test_schedule_with_hours_uses_the_timezone() {
        let schedule = GymSchedule::default();
        let other = GymSchedule::with_hours(
            chrono_tz::America::New_York,
            schedule.weekday,
            schedule.weekend,
        );
        assert_eq!(other.timezone(), chrono_tz::America::New_York);
    }

    #[test]
    fn test_is_open_interprets_utc_in_gym_timezone_summer() {
        let schedule = GymSchedule::default();
        // CEST = UTC+2: 04:30 UTC is 06:30 in the gym, 03:30 UTC is 05:30.
        assert!(schedule.is_open(&make_utc(2024, 7, 15, 4, 30)));
        assert!(!schedule.is_open(&make_utc(2024, 7, 15, 3, 30)));
        // 21:30 UTC is 23:30 in the gym — closed, although 21:30 itself is
        // within opening hours.
        assert!(!schedule.is_open(&make_utc(2024, 7, 15, 21, 30)));
    }

    #[test]
    fn test_is_open_interprets_utc_in_gym_timezone_winter() {
        let schedule = GymSchedule::default();
        // CET = UTC+1: 05:30 UTC is 06:30 in the gym, 04:30 UTC is 05:30.
        assert!(schedule.is_open(&make_utc(2024, 1, 15, 5, 30)));
        assert!(!schedule.is_open(&make_utc(2024, 1, 15, 4, 30)));
        assert!(!schedule.is_open(&make_utc(2024, 1, 15, 22, 30)));
    }

    #[test]
    fn test_is_open_respects_configured_timezone() {
        let default = GymSchedule::default();
        let schedule = GymSchedule::with_hours(
            chrono_tz::America::New_York,
            default.weekday,
            default.weekend,
        );
        // EDT = UTC-4: 10:30 UTC is 06:30 local, 09:30 UTC is 05:30 local.
        assert!(schedule.is_open(&make_utc(2024, 7, 15, 10, 30)));
        assert!(!schedule.is_open(&make_utc(2024, 7, 15, 9, 30)));
    }

    #[test]
    fn test_is_open_holiday_decided_by_gym_local_date() {
        let schedule = GymSchedule::default();
        // 2024-12-24 23:30 UTC is already 2024-12-25 00:30 in the gym; by
        // 07:30 UTC (08:30 local) the holiday's weekend hours still apply.
        assert!(!schedule.is_open(&make_utc(2024, 12, 25, 7, 30)));
        assert!(schedule.is_open(&make_utc(2024, 12, 25, 8, 30)));
    }

    #[test]
    fn test_schedule_default_values() -> Result<()> {
        let schedule = GymSchedule::default();
        assert_eq!(schedule.weekday, hours(6, 0, 23, 0)?);
        assert_eq!(schedule.weekend, hours(9, 0, 21, 0)?);
        assert!(!schedule.always_open());
        Ok(())
    }

    fn hours(open_h: u32, open_m: u32, close_h: u32, close_m: u32) -> Result<ScheduleHours> {
        let open = LocalTime::new(open_h, open_m).context("open")?;
        let close = LocalTime::new(close_h, close_m).context("close")?;
        ScheduleHours::new(open, close).context("hours")
    }

    #[test]
    fn test_hours_on_uses_weekend_hours_on_weekends_and_holidays() -> Result<()> {
        let schedule = GymSchedule::default();
        let day = |m, d| NaiveDate::from_ymd_opt(2024, m, d).context("date");
        assert_eq!(schedule.hours_on(day(2, 12)?), hours(6, 0, 23, 0)?);
        assert_eq!(schedule.hours_on(day(2, 17)?), hours(9, 0, 21, 0)?);
        assert_eq!(schedule.hours_on(day(12, 25)?), hours(9, 0, 21, 0)?);
        Ok(())
    }

    #[test]
    fn test_is_open_at_half_hour_opening_and_closing() -> Result<()> {
        // Greifenberg opens 06:30, Gauting closes 22:30 on weekdays.
        let schedule = GymSchedule::with_hours(Berlin, hours(6, 30, 22, 30)?, hours(9, 0, 21, 0)?);
        assert!(!schedule.is_open(&make_local_datetime(2024, 2, 12, 6, 29)));
        assert!(schedule.is_open(&make_local_datetime(2024, 2, 12, 6, 30)));
        assert!(schedule.is_open(&make_local_datetime(2024, 2, 12, 22, 30)));
        assert!(!schedule.is_open(&make_local_datetime(2024, 2, 12, 22, 31)));
        Ok(())
    }

    #[test]
    fn test_is_open_with_midnight_closing() -> Result<()> {
        // Germering: 06:00–24:00 every day.
        let all = hours(6, 0, 24, 0)?;
        let schedule = GymSchedule::with_hours(Berlin, all, all);
        assert!(schedule.is_open(&make_local_datetime(2024, 2, 12, 23, 59)));
        // The closing minute is 00:00 of the next day.
        assert!(schedule.is_open(&make_local_datetime(2024, 2, 13, 0, 0)));
        assert!(!schedule.is_open(&make_local_datetime(2024, 2, 13, 0, 1)));
        assert!(!schedule.is_open(&make_local_datetime(2024, 2, 13, 5, 59)));
        Ok(())
    }

    #[test]
    fn test_midnight_after_an_earlier_closing_stays_closed() {
        // Default hours close at 23:00 / 21:00, so 00:00 is never open.
        let schedule = GymSchedule::default();
        assert!(!schedule.is_open(&make_local_datetime(2024, 2, 13, 0, 0)));
    }

    #[test]
    fn test_always_open_gym_is_open_around_the_clock() {
        // The Gym: 00:00–24:00 every day, across DST changes.
        let schedule =
            GymSchedule::with_hours(Berlin, ScheduleHours::ALL_DAY, ScheduleHours::ALL_DAY);
        assert!(schedule.always_open());
        for (m, d, h, mi) in [
            (2, 12, 0, 0),
            (2, 12, 3, 17),
            (2, 17, 23, 59),
            (3, 31, 3, 0),
            (10, 27, 1, 30),
        ] {
            assert!(schedule.is_open(&make_local_datetime(2024, m, d, h, mi)));
        }
    }

    #[test]
    fn test_always_open_requires_both_kinds_of_day() -> Result<()> {
        let schedule = GymSchedule::with_hours(Berlin, ScheduleHours::ALL_DAY, hours(6, 0, 24, 0)?);
        assert!(!schedule.always_open());
        Ok(())
    }

    #[test]
    fn test_weekday_open_during_hours() {
        let schedule = GymSchedule::default();
        let time = make_local_datetime(2024, 2, 14, 10, 0);
        assert!(schedule.is_open(&time));
    }

    #[test]
    fn test_weekday_open_at_opening() {
        let schedule = GymSchedule::default();
        let time = make_local_datetime(2024, 2, 12, 6, 0);
        assert!(schedule.is_open(&time));
    }

    #[test]
    fn test_weekday_open_at_closing() {
        let schedule = GymSchedule::default();
        let time = make_local_datetime(2024, 2, 12, 23, 0);
        assert!(schedule.is_open(&time));
    }

    #[test]
    fn test_weekday_closed_before_opening() {
        let schedule = GymSchedule::default();
        let time = make_local_datetime(2024, 2, 12, 5, 30);
        assert!(!schedule.is_open(&time));
    }

    #[test]
    fn test_weekday_closed_after_closing() {
        let schedule = GymSchedule::default();
        let time = make_local_datetime(2024, 2, 12, 23, 1);
        assert!(!schedule.is_open(&time));
    }

    #[test]
    fn test_weekend_open_during_hours() {
        let schedule = GymSchedule::default();
        let time = make_local_datetime(2024, 2, 17, 14, 0);
        assert!(schedule.is_open(&time));
    }

    #[test]
    fn test_weekend_closed_before_opening() {
        let schedule = GymSchedule::default();
        let time = make_local_datetime(2024, 2, 18, 8, 0);
        assert!(!schedule.is_open(&time));
    }

    #[test]
    fn test_holiday_uses_weekend_schedule() {
        let schedule = GymSchedule::default();
        let time = make_local_datetime(2024, 12, 25, 8, 0);
        assert!(!schedule.is_open(&time));
        let time = make_local_datetime(2024, 12, 25, 10, 0);
        assert!(schedule.is_open(&time));
    }

    #[test]
    fn test_spring_forward_just_before_transition() {
        let schedule = GymSchedule::default();
        let time = make_local_datetime(2024, 3, 31, 1, 59);
        assert!(!schedule.is_open(&time));
    }

    #[test]
    fn test_spring_forward_just_after_transition() {
        let schedule = GymSchedule::default();
        let time = make_local_datetime(2024, 3, 31, 3, 0);
        assert!(!schedule.is_open(&time));
    }

    #[test]
    fn test_spring_forward_during_open_hours() {
        let schedule = GymSchedule::default();
        let time = make_local_datetime(2024, 3, 31, 10, 0);
        assert!(schedule.is_open(&time));
    }

    #[test]
    fn test_fall_back_early_morning() {
        let schedule = GymSchedule::default();
        let time = make_local_datetime(2024, 10, 27, 1, 59);
        assert!(!schedule.is_open(&time));
    }

    #[test]
    fn test_fall_back_during_open_hours() {
        let schedule = GymSchedule::default();
        let time = make_local_datetime(2024, 10, 27, 15, 0);
        assert!(schedule.is_open(&time));
    }

    #[test]
    fn test_fall_back_at_closing() {
        let schedule = GymSchedule::default();
        let time = make_local_datetime(2024, 10, 27, 21, 0);
        assert!(schedule.is_open(&time));
    }

    #[test]
    fn test_dst_day_before_spring_forward() {
        let schedule = GymSchedule::default();
        let time = make_local_datetime(2024, 3, 30, 20, 0);
        assert!(schedule.is_open(&time));
    }

    #[test]
    fn test_dst_day_after_fall_back() {
        let schedule = GymSchedule::default();
        let time = make_local_datetime(2024, 10, 28, 7, 0);
        assert!(schedule.is_open(&time));
    }

    #[test]
    fn test_spring_forward_2025() {
        let schedule = GymSchedule::default();
        let morning_before_open = make_local_datetime(2025, 3, 30, 8, 0);
        let during_open = make_local_datetime(2025, 3, 30, 12, 0);
        let after_close = make_local_datetime(2025, 3, 30, 22, 0);

        assert!(!schedule.is_open(&morning_before_open));
        assert!(schedule.is_open(&during_open));
        assert!(!schedule.is_open(&after_close));
    }

    #[test]
    fn test_fall_back_2025() {
        let schedule = GymSchedule::default();
        let morning_before_open = make_local_datetime(2025, 10, 26, 8, 30);
        let during_open = make_local_datetime(2025, 10, 26, 14, 0);
        let at_closing = make_local_datetime(2025, 10, 26, 21, 0);

        assert!(!schedule.is_open(&morning_before_open));
        assert!(schedule.is_open(&during_open));
        assert!(schedule.is_open(&at_closing));
    }
}
