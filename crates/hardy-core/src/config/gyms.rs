//! The gyms to follow: where their occupancy comes from and when they open.

use std::collections::HashSet;

use chrono_tz::Tz;
use serde::Deserialize;

use super::schedule::{LocalTime, ScheduleHours};
use crate::{
    alert::RESERVED_KEYS,
    error::AppError,
    gym::{GymId, GymKey},
    schedule::GymSchedule,
};

/// One gym: its id (the endpoint's `stud_nr`), short key, display name,
/// occupancy endpoint and opening hours. Holidays use the weekend hours.
#[derive(Debug, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
pub struct GymConfig {
    pub id: GymId,
    pub key: GymKey,
    pub name: String,
    pub api_url: String,
    pub weekday: ScheduleHours,
    pub weekend: ScheduleHours,
}

impl GymConfig {
    /// The gym's opening hours, read in `timezone`.
    pub fn schedule(&self, timezone: Tz) -> GymSchedule {
        GymSchedule::with_hours(timezone, self.weekday, self.weekend)
    }
}

const fn hours(open: (u16, u16), close: (u16, u16)) -> ScheduleHours {
    ScheduleHours::fixed(
        LocalTime::fixed(open.0, open.1),
        LocalTime::fixed(close.0, close.1),
    )
}

/// The six Hardy's gyms, by id.
pub fn default_gyms() -> Vec<GymConfig> {
    // (id, key, name, mandant, weekday hours, weekend and holiday hours)
    let gyms: [(i16, &str, &str, &str, ScheduleHours, ScheduleHours); 6] = [
        (
            1,
            "greifenberg",
            "Greifenberg",
            "202300178_greifenberg",
            hours((6, 30), (23, 0)),
            hours((9, 0), (21, 0)),
        ),
        (
            2,
            "landsberg",
            "Landsberg",
            "202300182_landsberg",
            hours((6, 0), (23, 0)),
            hours((9, 0), (21, 0)),
        ),
        (
            3,
            "ffb",
            "Fürstenfeldbruck",
            "202300180_fuerstenfeldbruck",
            hours((6, 0), (23, 0)),
            hours((9, 0), (21, 0)),
        ),
        (
            4,
            "gauting",
            "Gauting",
            "202300183_gauting",
            hours((6, 0), (22, 30)),
            hours((6, 0), (21, 0)),
        ),
        (
            5,
            "thegym",
            "FFB \"The Gym\"",
            "202300181_thegym",
            ScheduleHours::ALL_DAY,
            ScheduleHours::ALL_DAY,
        ),
        (
            6,
            "germering",
            "Germering",
            "202400017_germering",
            hours((6, 0), (24, 0)),
            hours((6, 0), (24, 0)),
        ),
    ];
    let mut configs = Vec::with_capacity(gyms.len());
    for (id, key, name, mandant, weekday, weekend) in gyms {
        // SAFETY: the ids and keys above are valid literals (checked by
        // `test_default_gyms_are_the_six_gyms`), so nothing is skipped.
        let (Ok(id), Ok(key)) = (GymId::new(id), key.parse::<GymKey>()) else {
            continue;
        };
        configs.push(GymConfig {
            id,
            key,
            name: name.to_owned(),
            api_url: format!(
                "https://portal.aidoo-online.de/workload?mandant={mandant}&stud_nr={id}&jsonResponse=1"
            ),
            weekday,
            weekend,
        });
    }
    configs
}

/// Rejects an empty list, duplicate ids or keys, keys that phone commands
/// would read as a keyword (`all`, `closing`, …), empty names and endpoints
/// that are not http(s) URLs.
pub(super) fn validate_gyms(gyms: &[GymConfig]) -> Result<(), AppError> {
    if gyms.is_empty() {
        return Err(AppError::Config(
            "at least one [[gyms]] entry is required".to_string(),
        ));
    }
    let mut ids = HashSet::with_capacity(gyms.len());
    let mut keys = HashSet::with_capacity(gyms.len());
    for gym in gyms {
        if !ids.insert(gym.id) {
            return Err(AppError::Config(format!("gym id {} is used twice", gym.id)));
        }
        if !keys.insert(&gym.key) {
            return Err(AppError::Config(format!(
                "gym key {} is used twice",
                gym.key
            )));
        }
        if RESERVED_KEYS.contains(&gym.key.as_str()) {
            return Err(AppError::Config(format!(
                "gym key {} is a command word; pick another",
                gym.key
            )));
        }
        if gym.name.trim().is_empty() {
            return Err(AppError::Config(format!("gym {} needs a name", gym.key)));
        }
        let url_ok = reqwest::Url::parse(&gym.api_url)
            .is_ok_and(|url| matches!(url.scheme(), "http" | "https"));
        if !url_ok {
            return Err(AppError::Config(format!(
                "gym {}: api_url {:?} is not an http(s) URL",
                gym.key, gym.api_url
            )));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use anyhow::{Context, Result};
    use chrono::{TimeZone, Utc};

    use super::*;

    fn gym(id: i16, key: &str) -> Result<GymConfig> {
        Ok(GymConfig {
            id: GymId::new(id)?,
            key: key.parse()?,
            name: key.to_uppercase(),
            api_url: format!("https://example.com/workload?stud_nr={id}"),
            weekday: ScheduleHours::ALL_DAY,
            weekend: ScheduleHours::ALL_DAY,
        })
    }

    fn at(hours: ScheduleHours) -> (String, String) {
        (hours.open().to_string(), hours.close().to_string())
    }

    #[test]
    fn test_default_gyms_are_the_six_gyms() -> Result<()> {
        let gyms = default_gyms();
        let keys: Vec<(i16, &str)> = gyms.iter().map(|g| (g.id.get(), g.key.as_str())).collect();
        assert_eq!(
            keys,
            [
                (1, "greifenberg"),
                (2, "landsberg"),
                (3, "ffb"),
                (4, "gauting"),
                (5, "thegym"),
                (6, "germering"),
            ]
        );
        validate_gyms(&gyms)?;
        let ffb = gyms.get(2).context("ffb")?;
        assert_eq!(ffb.id, GymId::FUERSTENFELDBRUCK);
        assert_eq!(
            ffb.api_url,
            "https://portal.aidoo-online.de/workload?mandant=202300180_fuerstenfeldbruck&stud_nr=3&jsonResponse=1"
        );
        Ok(())
    }

    #[test]
    fn test_default_gyms_opening_hours() -> Result<()> {
        let gyms = default_gyms();
        let hours: Vec<((String, String), (String, String))> = gyms
            .iter()
            .map(|g| (at(g.weekday), at(g.weekend)))
            .collect();
        let s = |a: &str, b: &str| (a.to_owned(), b.to_owned());
        assert_eq!(
            hours,
            [
                (s("06:30", "23:00"), s("09:00", "21:00")),
                (s("06:00", "23:00"), s("09:00", "21:00")),
                (s("06:00", "23:00"), s("09:00", "21:00")),
                (s("06:00", "22:30"), s("06:00", "21:00")),
                (s("00:00", "24:00"), s("00:00", "24:00")),
                (s("06:00", "24:00"), s("06:00", "24:00")),
            ]
        );
        for g in &gyms {
            // Every default must also pass the checked constructor.
            ScheduleHours::new(g.weekday.open(), g.weekday.close())?;
            ScheduleHours::new(g.weekend.open(), g.weekend.close())?;
        }
        Ok(())
    }

    #[test]
    fn test_gym_schedule_uses_the_gyms_hours() -> Result<()> {
        let gyms = default_gyms();
        let the_gym = gyms.get(4).context("thegym")?;
        assert!(the_gym.schedule(chrono_tz::Europe::Berlin).always_open());
        let greifenberg = gyms.first().context("greifenberg")?;
        let schedule = greifenberg.schedule(chrono_tz::Europe::Berlin);
        // Monday 06:15 CEST is before Greifenberg's 06:30 opening.
        let early = Utc
            .with_ymd_and_hms(2024, 6, 17, 4, 15, 0)
            .single()
            .context("time")?;
        assert!(!schedule.is_open(&early));
        Ok(())
    }

    #[test]
    fn test_validate_gyms_rejects_bad_lists() -> Result<()> {
        assert!(validate_gyms(&[]).is_err());
        assert!(validate_gyms(&[gym(1, "a")?, gym(1, "b")?]).is_err());
        assert!(validate_gyms(&[gym(1, "a")?, gym(2, "a")?]).is_err());
        let mut nameless = gym(1, "a")?;
        nameless.name = "  ".to_string();
        assert!(validate_gyms(&[nameless]).is_err());
        let mut bad_url = gym(1, "a")?;
        bad_url.api_url = "ftp://example.com".to_string();
        assert!(validate_gyms(&[bad_url]).is_err());
        bad_url = gym(1, "a")?;
        bad_url.api_url = "not a url".to_string();
        assert!(validate_gyms(&[bad_url]).is_err());
        for keyword in ["all", "always", "closing", "close"] {
            assert!(
                validate_gyms(&[gym(1, keyword)?]).is_err(),
                "{keyword} reads as a command word"
            );
        }
        validate_gyms(&[gym(1, "a")?, gym(2, "b")?])?;
        Ok(())
    }

    #[test]
    fn test_gym_config_deserializes_from_toml() -> Result<()> {
        let toml_str = r#"
            id = 4
            key = "gauting"
            name = "Gauting"
            api_url = "https://example.com/workload?stud_nr=4"
            weekday = { open = "06:00", close = "22:30" }
            weekend = { open = "06:00", close = "21:00" }
        "#;
        let gym: GymConfig = toml::from_str(toml_str)?;
        assert_eq!(gym.id.get(), 4);
        assert_eq!(gym.weekday.close().to_string(), "22:30");
        let unknown = format!("{toml_str}\nextra = 1");
        assert!(toml::from_str::<GymConfig>(&unknown).is_err());
        Ok(())
    }

    #[test]
    fn test_example_config_lists_the_default_gyms() -> Result<()> {
        #[derive(Deserialize)]
        struct Example {
            gyms: Vec<GymConfig>,
        }
        let example: Example = toml::from_str(include_str!("../../../../config.toml"))?;
        let describe = |gyms: &[GymConfig]| -> Vec<String> {
            gyms.iter()
                .map(|g| {
                    format!(
                        "{} {} {} {} {:?} {:?}",
                        g.id,
                        g.key,
                        g.name,
                        g.api_url,
                        at(g.weekday),
                        at(g.weekend)
                    )
                })
                .collect()
        };
        assert_eq!(describe(&example.gyms), describe(&default_gyms()));
        Ok(())
    }
}
