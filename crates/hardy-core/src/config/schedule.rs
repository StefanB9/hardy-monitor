//! Opening hours and the gym's timezone.

use std::{fmt, str::FromStr};

use chrono_tz::Tz;
use serde::{Deserialize, Deserializer};

use crate::error::AppError;

/// Minutes in a day; [`LocalTime::END_OF_DAY`] is `24:00`.
const MINUTES_PER_DAY: u16 = 24 * 60;

/// A gym-local time of day at minute resolution. `24:00` exists and means the
/// end of the day (midnight after it), so a gym can close at midnight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LocalTime(u16);

impl LocalTime {
    /// `24:00`, the end of the day.
    pub const END_OF_DAY: Self = Self(MINUTES_PER_DAY);
    /// `00:00`, the start of the day.
    pub const MIDNIGHT: Self = Self(0);

    /// `hour:minute` for compile-time defaults; the caller guarantees a
    /// valid time (checked by the defaults' tests).
    pub(super) const fn fixed(hour: u16, minute: u16) -> Self {
        Self(hour * 60 + minute)
    }

    /// `hour:minute`; `24:00` is the only time with hour 24.
    pub fn new(hour: u32, minute: u32) -> Result<Self, AppError> {
        if minute >= 60 || hour > 24 || (hour == 24 && minute > 0) {
            return Err(AppError::Config(format!(
                "invalid time of day {hour:02}:{minute:02} (00:00–24:00)"
            )));
        }
        // SAFETY: hour <= 24 and minute < 60 keep the sum at most 1440.
        let minutes = u16::try_from(hour * 60 + minute).unwrap_or(MINUTES_PER_DAY);
        Ok(Self(minutes))
    }

    /// Minutes since the start of the day, `0..=1440`.
    pub fn minutes(self) -> u32 {
        u32::from(self.0)
    }

    /// The hour, `0..=24`.
    pub fn hour(self) -> u32 {
        self.minutes() / 60
    }

    /// The minute within the hour.
    pub fn minute(self) -> u32 {
        self.minutes() % 60
    }
}

impl FromStr for LocalTime {
    type Err = AppError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let invalid = || AppError::Config(format!("invalid time of day {text:?}, expected HH:MM"));
        let (hour, minute) = text.split_once(':').ok_or_else(invalid)?;
        if hour.len() != 2 || minute.len() != 2 {
            return Err(invalid());
        }
        let hour = hour.parse::<u32>().map_err(|_| invalid())?;
        let minute = minute.parse::<u32>().map_err(|_| invalid())?;
        Self::new(hour, minute)
    }
}

impl fmt::Display for LocalTime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:02}:{:02}", self.hour(), self.minute())
    }
}

impl<'de> Deserialize<'de> for LocalTime {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        text.parse().map_err(serde::de::Error::custom)
    }
}

/// Opening hours of one kind of day: open from `open` to `close`, where the
/// closing minute itself still counts as open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScheduleHours {
    open: LocalTime,
    close: LocalTime,
}

impl ScheduleHours {
    /// Open all day, `00:00`–`24:00`.
    pub const ALL_DAY: Self = Self {
        open: LocalTime::MIDNIGHT,
        close: LocalTime::END_OF_DAY,
    };
    /// 06:00–23:00, Fürstenfeldbruck's weekday hours.
    pub(crate) const DEFAULT_WEEKDAY: Self =
        Self::fixed(LocalTime::fixed(6, 0), LocalTime::fixed(23, 0));
    /// 09:00–21:00, Fürstenfeldbruck's weekend and holiday hours.
    pub(crate) const DEFAULT_WEEKEND: Self =
        Self::fixed(LocalTime::fixed(9, 0), LocalTime::fixed(21, 0));

    /// Hours for compile-time defaults; the caller guarantees
    /// `open < close` (checked by the defaults' tests).
    pub(super) const fn fixed(open: LocalTime, close: LocalTime) -> Self {
        Self { open, close }
    }

    /// Hours from `open` to `close`; `open` must come before `close`.
    pub fn new(open: LocalTime, close: LocalTime) -> Result<Self, AppError> {
        if open >= close {
            return Err(AppError::Config(format!(
                "opening time {open} must be before closing time {close}"
            )));
        }
        Ok(Self { open, close })
    }

    /// When the gym opens.
    pub fn open(self) -> LocalTime {
        self.open
    }

    /// When the gym closes.
    pub fn close(self) -> LocalTime {
        self.close
    }

    /// Whether these hours span the whole day.
    pub fn is_all_day(self) -> bool {
        self == Self::ALL_DAY
    }
}

impl<'de> Deserialize<'de> for ScheduleHours {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Raw {
            open: LocalTime,
            close: LocalTime,
        }
        let raw = Raw::deserialize(deserializer)?;
        Self::new(raw.open, raw.close).map_err(serde::de::Error::custom)
    }
}

/// Settings shared by all gyms' opening hours.
#[derive(Debug, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct ScheduleConfig {
    /// IANA timezone the gyms operate in. Opening hours, holidays and all
    /// local-time aggregation are interpreted in this zone, so results do not
    /// depend on the timezone of the host running the binary.
    #[serde(default = "default_gym_timezone")]
    pub timezone: Tz,
}

fn default_gym_timezone() -> Tz {
    chrono_tz::Europe::Berlin
}

impl Default for ScheduleConfig {
    fn default() -> Self {
        Self {
            timezone: default_gym_timezone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use anyhow::{Context, Result};
    use proptest::prelude::*;

    use super::*;

    fn time(hour: u32, minute: u32) -> Result<LocalTime> {
        LocalTime::new(hour, minute).context("valid time")
    }

    #[test]
    fn test_local_time_new_accepts_the_day_and_its_end() -> Result<()> {
        assert_eq!(time(0, 0)?, LocalTime::MIDNIGHT);
        assert_eq!(time(6, 30)?.minutes(), 390);
        assert_eq!(time(24, 0)?, LocalTime::END_OF_DAY);
        assert_eq!(time(24, 0)?.minutes(), 1440);
        Ok(())
    }

    #[test]
    fn test_local_time_new_rejects_impossible_times() {
        assert!(LocalTime::new(24, 1).is_err());
        assert!(LocalTime::new(25, 0).is_err());
        assert!(LocalTime::new(6, 60).is_err());
    }

    #[test]
    fn test_local_time_parses_hh_mm() -> Result<()> {
        assert_eq!("06:30".parse::<LocalTime>()?, time(6, 30)?);
        assert_eq!("24:00".parse::<LocalTime>()?, LocalTime::END_OF_DAY);
        for bad in ["6:30", "06:3", "0630", "06:30:00", "aa:bb", "24:30", ""] {
            assert!(bad.parse::<LocalTime>().is_err(), "{bad:?} must not parse");
        }
        Ok(())
    }

    #[test]
    fn test_local_time_hour_minute_and_display() -> Result<()> {
        let t = time(22, 30)?;
        assert_eq!((t.hour(), t.minute()), (22, 30));
        assert_eq!(t.to_string(), "22:30");
        assert_eq!(LocalTime::END_OF_DAY.to_string(), "24:00");
        Ok(())
    }

    #[test]
    fn test_schedule_hours_new_requires_open_before_close() -> Result<()> {
        assert!(ScheduleHours::new(time(9, 0)?, time(9, 0)?).is_err());
        assert!(ScheduleHours::new(time(22, 0)?, time(6, 0)?).is_err());
        let hours = ScheduleHours::new(time(6, 0)?, time(22, 30)?)?;
        assert_eq!((hours.open(), hours.close()), (time(6, 0)?, time(22, 30)?));
        Ok(())
    }

    #[test]
    fn test_schedule_hours_all_day() -> Result<()> {
        assert!(ScheduleHours::ALL_DAY.is_all_day());
        assert!(ScheduleHours::new(time(0, 0)?, time(24, 0)?)?.is_all_day());
        assert!(!ScheduleHours::new(time(6, 0)?, time(24, 0)?)?.is_all_day());
        Ok(())
    }

    #[test]
    fn test_schedule_hours_deserialize_validates() -> Result<()> {
        let hours: ScheduleHours = toml::from_str(
            r#"open = "06:30"
close = "23:00""#,
        )?;
        assert_eq!(hours.open(), time(6, 30)?);
        let inverted: Result<ScheduleHours, _> = toml::from_str(
            r#"open = "23:00"
close = "06:00""#,
        );
        assert!(inverted.is_err());
        Ok(())
    }

    #[test]
    fn test_schedule_config_default_timezone_is_europe_berlin() {
        let config = ScheduleConfig::default();
        assert_eq!(config.timezone, chrono_tz::Europe::Berlin);
    }

    #[test]
    fn test_schedule_config_deserialize_timezone() -> Result<()> {
        let toml_str = r#"
            timezone = "America/New_York"
        "#;

        let config: ScheduleConfig = toml::from_str(toml_str)?;
        assert_eq!(config.timezone, chrono_tz::America::New_York);
        Ok(())
    }

    #[test]
    fn test_schedule_config_deserialize_without_timezone_uses_default() -> Result<()> {
        let config: ScheduleConfig = toml::from_str("")?;
        assert_eq!(config.timezone, chrono_tz::Europe::Berlin);
        Ok(())
    }

    #[test]
    fn test_schedule_config_rejects_unknown_timezone() {
        let toml_str = r#"
            timezone = "Mars/Olympus_Mons"
        "#;

        let result: Result<ScheduleConfig, _> = toml::from_str(toml_str);
        assert!(result.is_err());
    }

    #[test]
    fn test_schedule_config_rejects_hours_moved_to_the_gyms() {
        // Hours used to live here; they are per gym now.
        let old = r#"weekday = { open = "06:00", close = "23:00" }"#;
        assert!(toml::from_str::<ScheduleConfig>(old).is_err());
    }

    #[test]
    fn test_fixed_matches_new() -> Result<()> {
        assert_eq!(LocalTime::fixed(22, 30), time(22, 30)?);
        assert_eq!(LocalTime::fixed(24, 0), LocalTime::END_OF_DAY);
        let fixed = ScheduleHours::fixed(LocalTime::fixed(6, 30), LocalTime::fixed(23, 0));
        assert_eq!(fixed, ScheduleHours::new(time(6, 30)?, time(23, 0)?)?);
        Ok(())
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(1000))]

        #[test]
        fn local_time_display_round_trips(minutes in 0_u32..=1440) {
            let t = LocalTime::new(minutes / 60, minutes % 60)
                .map_err(|e| TestCaseError::fail(e.to_string()))?;
            let parsed: LocalTime = t.to_string().parse()
                .map_err(|e: AppError| TestCaseError::fail(e.to_string()))?;
            prop_assert_eq!(parsed, t);
            prop_assert_eq!(t.minutes(), minutes);
        }

        #[test]
        fn local_time_parse_never_panics(text in ".{0,8}") {
            let _ = text.parse::<LocalTime>();
        }
    }
}
