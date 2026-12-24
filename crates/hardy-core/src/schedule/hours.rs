//! Opening and closing instants of a gym-local day.

use chrono::{DateTime, NaiveDate, NaiveTime, TimeDelta, TimeZone, Utc};

use super::GymSchedule;
use crate::config::LocalTime;

impl GymSchedule {
    /// Schedule in Europe/Berlin with the given whole hours.
    #[cfg(test)]
    pub fn new_for_test(
        weekday_open: u32,
        weekday_close: u32,
        weekend_open: u32,
        weekend_close: u32,
    ) -> Self {
        let hours = |open: u32, close: u32| {
            LocalTime::new(open, 0)
                .and_then(|open| LocalTime::new(close, 0).map(|close| (open, close)))
                .and_then(|(open, close)| crate::config::ScheduleHours::new(open, close))
                .unwrap_or(crate::config::ScheduleHours::ALL_DAY)
        };
        Self::with_hours(
            chrono_tz::Europe::Berlin,
            hours(weekday_open, weekday_close),
            hours(weekend_open, weekend_close),
        )
    }

    /// The instant the gym opens on `date` (a gym-local calendar day).
    pub fn opening_time_on(&self, date: NaiveDate) -> DateTime<Utc> {
        self.local_time_on(date, self.hours_on(date).open())
    }

    /// The instant the gym closes on `date` (a gym-local calendar day); a
    /// `24:00` closing is the midnight after `date`.
    pub fn closing_time_on(&self, date: NaiveDate) -> DateTime<Utc> {
        self.local_time_on(date, self.hours_on(date).close())
    }

    /// Whether the gym really opens on `date`, rather than running on from a
    /// midnight closing of the day before (a gym open around the clock).
    pub fn opens_on(&self, date: NaiveDate) -> bool {
        self.hours_on(date).open() != LocalTime::MIDNIGHT
            || date
                .pred_opt()
                .is_none_or(|previous| self.hours_on(previous).close() != LocalTime::END_OF_DAY)
    }

    /// Whether the gym really closes at the end of `date`'s hours, rather
    /// than running on past midnight into the next day.
    pub fn closes_on(&self, date: NaiveDate) -> bool {
        self.hours_on(date).close() != LocalTime::END_OF_DAY
            || date
                .succ_opt()
                .is_none_or(|next| self.hours_on(next).open() != LocalTime::MIDNIGHT)
    }

    /// The first closing instant strictly after `now`: today's closing time,
    /// or tomorrow's once today's has passed.
    pub fn next_closing_after(&self, now: DateTime<Utc>) -> DateTime<Utc> {
        let today = now.with_timezone(&self.timezone).date_naive();
        let close_today = self.closing_time_on(today);
        if close_today > now {
            return close_today;
        }
        let tomorrow = today.succ_opt().unwrap_or(today);
        self.closing_time_on(tomorrow)
    }

    /// The latest closing instant at or before `now`.
    pub fn last_closing_at_or_before(&self, now: DateTime<Utc>) -> DateTime<Utc> {
        // Two days back always precedes at least one closing.
        let mut closing = self.next_closing_after(now - chrono::TimeDelta::days(2));
        loop {
            let next = self.next_closing_after(closing);
            if next > now {
                return closing;
            }
            closing = next;
        }
    }

    /// `time` gym-local on `date` as UTC; `24:00` is the midnight after
    /// `date`.
    fn local_time_on(&self, date: NaiveDate, time: LocalTime) -> DateTime<Utc> {
        let (date, time) = if time == LocalTime::END_OF_DAY {
            (date.succ_opt().unwrap_or(date), LocalTime::MIDNIGHT)
        } else {
            (date, time)
        };
        let naive = date.and_time(
            NaiveTime::from_hms_opt(time.hour(), time.minute(), 0).unwrap_or(NaiveTime::MIN),
        );
        // SAFETY: a time skipped by the spring-forward change (02:00–03:00)
        // happens an hour later on the wall clock; a repeated one in autumn
        // takes its first occurrence. Both keep the result total.
        self.timezone
            .from_local_datetime(&naive)
            .earliest()
            .or_else(|| {
                self.timezone
                    .from_local_datetime(&(naive + TimeDelta::hours(1)))
                    .earliest()
            })
            .map_or_else(|| naive.and_utc(), |t| t.with_timezone(&Utc))
    }
}

#[cfg(test)]
mod tests {
    use chrono::{NaiveDate, TimeZone, Utc};
    use chrono_tz::Tz;

    use super::*;
    use crate::config::ScheduleHours;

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
    fn test_opening_time_on_uses_gym_timezone() {
        let schedule = GymSchedule::default();
        let monday = NaiveDate::from_ymd_opt(2024, 6, 17).unwrap_or_default();
        let saturday = NaiveDate::from_ymd_opt(2024, 6, 15).unwrap_or_default();
        // 06:00 / 09:00 CEST.
        assert_eq!(
            schedule.opening_time_on(monday),
            make_utc(2024, 6, 17, 4, 0)
        );
        assert_eq!(
            schedule.opening_time_on(saturday),
            make_utc(2024, 6, 15, 7, 0)
        );
    }

    #[test]
    fn test_closing_time_on_uses_the_days_hours() {
        let schedule = GymSchedule::default();
        let monday = NaiveDate::from_ymd_opt(2024, 6, 17).unwrap_or_default();
        let saturday = NaiveDate::from_ymd_opt(2024, 6, 15).unwrap_or_default();
        // 23:00 / 21:00 CEST.
        assert_eq!(
            schedule.closing_time_on(monday),
            make_utc(2024, 6, 17, 21, 0)
        );
        assert_eq!(
            schedule.closing_time_on(saturday),
            make_utc(2024, 6, 15, 19, 0)
        );
    }

    #[test]
    fn test_last_closing_at_or_before() {
        let schedule = GymSchedule::default();
        // Monday 10:00 CEST → Sunday 21:00 CEST (weekend hours).
        assert_eq!(
            schedule.last_closing_at_or_before(make_utc(2024, 6, 17, 8, 0)),
            make_utc(2024, 6, 16, 19, 0)
        );
        // Exactly at Monday's closing (23:00 CEST) → that closing.
        assert_eq!(
            schedule.last_closing_at_or_before(make_utc(2024, 6, 17, 21, 0)),
            make_utc(2024, 6, 17, 21, 0)
        );
    }

    #[test]
    fn test_next_closing_after_same_day() {
        let schedule = GymSchedule::default();
        // Monday 10:00 CEST → closes 23:00 CEST.
        assert_eq!(
            schedule.next_closing_after(make_utc(2024, 6, 17, 8, 0)),
            make_utc(2024, 6, 17, 21, 0)
        );
    }

    #[test]
    fn test_next_closing_after_closing_rolls_to_next_day() {
        let schedule = GymSchedule::default();
        // Monday 23:30 CEST → Tuesday 23:00 CEST.
        assert_eq!(
            schedule.next_closing_after(make_utc(2024, 6, 17, 21, 30)),
            make_utc(2024, 6, 18, 21, 0)
        );
        // Exactly at closing → the next day's closing.
        assert_eq!(
            schedule.next_closing_after(make_utc(2024, 6, 17, 21, 0)),
            make_utc(2024, 6, 18, 21, 0)
        );
    }

    #[test]
    fn test_next_closing_after_handles_midnight_close() {
        let schedule = GymSchedule::new_for_test(6, 24, 9, 24);
        // Monday 22:00 CEST, closing hour 24 → Tuesday 00:00 CEST.
        assert_eq!(
            schedule.next_closing_after(make_utc(2024, 6, 17, 20, 0)),
            make_utc(2024, 6, 17, 22, 0)
        );
    }

    fn hours(open: &str, close: &str) -> anyhow::Result<ScheduleHours> {
        Ok(ScheduleHours::new(open.parse()?, close.parse()?)?)
    }

    #[test]
    fn test_opening_and_closing_at_half_hours() -> anyhow::Result<()> {
        let schedule = GymSchedule::with_hours(
            chrono_tz::Europe::Berlin,
            hours("06:30", "22:30")?,
            hours("09:00", "21:00")?,
        );
        let monday = NaiveDate::from_ymd_opt(2024, 6, 17).unwrap_or_default();
        // 06:30 / 22:30 CEST.
        assert_eq!(
            schedule.opening_time_on(monday),
            make_utc(2024, 6, 17, 4, 30)
        );
        assert_eq!(
            schedule.closing_time_on(monday),
            make_utc(2024, 6, 17, 20, 30)
        );
        Ok(())
    }

    #[test]
    fn test_always_open_days_end_at_local_midnight() {
        let schedule = GymSchedule::with_hours(
            chrono_tz::Europe::Berlin,
            ScheduleHours::ALL_DAY,
            ScheduleHours::ALL_DAY,
        );
        let monday = NaiveDate::from_ymd_opt(2024, 6, 17).unwrap_or_default();
        // 00:00 CEST Monday and Tuesday.
        assert_eq!(
            schedule.opening_time_on(monday),
            make_utc(2024, 6, 16, 22, 0)
        );
        assert_eq!(
            schedule.closing_time_on(monday),
            make_utc(2024, 6, 17, 22, 0)
        );
        assert_eq!(
            schedule.next_closing_after(make_utc(2024, 6, 17, 8, 0)),
            make_utc(2024, 6, 17, 22, 0)
        );
        assert_eq!(
            schedule.last_closing_at_or_before(make_utc(2024, 6, 17, 8, 0)),
            make_utc(2024, 6, 16, 22, 0)
        );
    }

    #[test]
    fn test_time_skipped_by_dst_moves_an_hour_later() -> anyhow::Result<()> {
        // 2024-03-31 02:30 does not exist in Berlin; it reads as 03:30 CEST.
        let schedule = GymSchedule::with_hours(
            chrono_tz::Europe::Berlin,
            hours("02:30", "22:00")?,
            hours("02:30", "22:00")?,
        );
        let sunday = NaiveDate::from_ymd_opt(2024, 3, 31).unwrap_or_default();
        assert_eq!(
            schedule.opening_time_on(sunday),
            make_utc(2024, 3, 31, 1, 30)
        );
        Ok(())
    }

    #[test]
    fn test_opens_on_and_closes_on() -> anyhow::Result<()> {
        let monday = NaiveDate::from_ymd_opt(2024, 6, 17).unwrap_or_default();
        let berlin = chrono_tz::Europe::Berlin;
        let regular = GymSchedule::default();
        assert!(regular.opens_on(monday) && regular.closes_on(monday));
        // Germering closes at midnight but opens again at 06:00.
        let midnight = hours("06:00", "24:00")?;
        let germering = GymSchedule::with_hours(berlin, midnight, midnight);
        assert!(germering.opens_on(monday) && germering.closes_on(monday));
        // The Gym never opens or closes.
        let the_gym =
            GymSchedule::with_hours(berlin, ScheduleHours::ALL_DAY, ScheduleHours::ALL_DAY);
        assert!(!the_gym.opens_on(monday) && !the_gym.closes_on(monday));
        // Open from midnight after a day that closed earlier: a real opening.
        let mixed =
            GymSchedule::with_hours(berlin, ScheduleHours::ALL_DAY, hours("09:00", "21:00")?);
        let saturday = NaiveDate::from_ymd_opt(2024, 6, 15).unwrap_or_default();
        let sunday = NaiveDate::from_ymd_opt(2024, 6, 16).unwrap_or_default();
        assert!(mixed.closes_on(sunday) && mixed.opens_on(monday));
        assert!(mixed.opens_on(saturday));
        Ok(())
    }
}
