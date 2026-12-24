//! Which gym a reading, forecast or setting belongs to.

use std::{fmt, str::FromStr};

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::error::AppError;

/// A gym's id: the `stud_nr` of its occupancy endpoint, which the endpoint
/// also reports back as `gym`. Stored as `SMALLINT` in every per-gym table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GymId(i16);

impl GymId {
    /// Hardy's Fürstenfeldbruck, the gym all readings before multi-gym
    /// support belong to.
    pub const FUERSTENFELDBRUCK: Self = Self(3);

    /// The gym with id `id`; ids are positive.
    pub fn new(id: i16) -> Result<Self, AppError> {
        if id <= 0 {
            return Err(AppError::Config(format!("gym id must be > 0, got {id}")));
        }
        Ok(Self(id))
    }

    /// The id as stored in the database.
    pub fn get(self) -> i16 {
        self.0
    }
}

impl fmt::Display for GymId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl Serialize for GymId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for GymId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let id = i16::deserialize(deserializer)?;
        Self::new(id).map_err(serde::de::Error::custom)
    }
}

/// A gym's short name, as typed in phone commands (`on ffb 25`): lowercase
/// ASCII letters and digits, 1–16 characters.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GymKey(String);

impl GymKey {
    const MAX_LEN: usize = 16;

    /// The key as text.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl FromStr for GymKey {
    type Err = AppError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        let valid = !text.is_empty()
            && text.len() <= Self::MAX_LEN
            && text
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit());
        if valid {
            Ok(Self(text.to_owned()))
        } else {
            Err(AppError::Config(format!(
                "gym key {text:?} must be 1–{} lowercase letters or digits",
                Self::MAX_LEN
            )))
        }
    }
}

impl fmt::Display for GymKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl<'de> Deserialize<'de> for GymKey {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        text.parse().map_err(serde::de::Error::custom)
    }
}

#[cfg(test)]
mod tests {
    use anyhow::Result;
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn test_gym_id_new_accepts_positive_ids() -> Result<()> {
        assert_eq!(GymId::new(3)?, GymId::FUERSTENFELDBRUCK);
        assert_eq!(GymId::new(6)?.get(), 6);
        Ok(())
    }

    #[test]
    fn test_gym_id_new_rejects_zero_and_negative_ids() {
        assert!(GymId::new(0).is_err());
        assert!(GymId::new(-1).is_err());
    }

    #[test]
    fn test_gym_id_display_and_deserialize() -> Result<()> {
        #[derive(Deserialize)]
        struct Wrapper {
            id: GymId,
        }
        assert_eq!(GymId::FUERSTENFELDBRUCK.to_string(), "3");
        let wrapper: Wrapper = toml::from_str("id = 5")?;
        assert_eq!(wrapper.id.get(), 5);
        assert!(toml::from_str::<Wrapper>("id = 0").is_err());
        Ok(())
    }

    #[test]
    fn test_gym_id_serializes_as_its_number() -> Result<()> {
        let json = serde_json::to_string(&GymId::FUERSTENFELDBRUCK)?;
        assert_eq!(json, "3");
        assert_eq!(
            serde_json::from_str::<GymId>(&json)?,
            GymId::FUERSTENFELDBRUCK
        );
        Ok(())
    }

    #[test]
    fn test_gym_key_parses_lowercase_letters_and_digits() -> Result<()> {
        assert_eq!("ffb".parse::<GymKey>()?.as_str(), "ffb");
        assert_eq!("thegym".parse::<GymKey>()?.to_string(), "thegym");
        assert_eq!("gym2".parse::<GymKey>()?.as_str(), "gym2");
        Ok(())
    }

    #[test]
    fn test_gym_key_rejects_other_text() {
        for bad in [
            "",
            "FFB",
            "the gym",
            "the-gym",
            "fürstenfeldbruck",
            "abcdefghijklmnopq",
        ] {
            assert!(bad.parse::<GymKey>().is_err(), "{bad:?} must not parse");
        }
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(1000))]

        #[test]
        fn gym_key_parse_never_panics(text in ".{0,20}") {
            let _ = text.parse::<GymKey>();
        }

        #[test]
        fn gym_key_round_trips(text in "[a-z0-9]{1,16}") {
            let key: GymKey = text.parse().map_err(|e: AppError| TestCaseError::fail(e.to_string()))?;
            prop_assert_eq!(key.as_str(), text.as_str());
        }
    }
}
