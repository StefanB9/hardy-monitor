//! Commands sent from the phone to the ntfy control topic.
//!
//! Grammar (case-insensitive; the gym comes right after the verb, the rest in
//! any order): `on <gym|all> [<0-100>[%]] [closing | always | <1-12>h]`,
//! `off <gym|all>`, `status [<gym|all>]`.

use std::fmt;

use super::settings::AlertDuration;
use crate::{error::AppError, gym::GymKey};

/// The gyms a command is about.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    /// Every configured gym.
    All,
    /// One gym, by key. Whether it is configured is checked when applied.
    Gym(GymKey),
}

/// A parsed control command.
#[derive(Debug, Clone, PartialEq)]
pub enum ControlCommand {
    /// Arm alerts; `threshold_percent` `None` keeps each gym's threshold.
    On {
        target: Target,
        threshold_percent: Option<f64>,
        duration: AlertDuration,
    },
    Off {
        target: Target,
    },
    /// The state of the gyms; all of them when no gym is named.
    Status {
        target: Target,
    },
}

/// The keyword standing for every gym.
const ALL: &str = "all";

/// Words a gym key may not be, since commands would read them otherwise.
pub const RESERVED_KEYS: [&str; 4] = [ALL, "always", "closing", "close"];

/// Reply sent for text that is not a command, naming the gym keys.
pub fn usage(keys: &[GymKey]) -> String {
    let mut text = String::with_capacity(96 + keys.len() * 12);
    text.push_str("Commands: on <gym> [25] [2h|always|closing], off <gym>, status [gym]. Gyms: ");
    for key in keys {
        text.push_str(key.as_str());
        text.push_str(", ");
    }
    text.push_str(ALL);
    text
}

impl ControlCommand {
    /// Parses a control message.
    pub fn parse(text: &str) -> Result<Self, AppError> {
        let lowered = text.trim().to_lowercase();
        let mut tokens = lowered.split_whitespace();
        let command = match tokens.next() {
            Some("on") => {
                let target = parse_target(tokens.next())?;
                let mut threshold_percent = None;
                let mut duration = None;
                for token in tokens {
                    if let Some(parsed) = parse_duration(token)? {
                        set_once(&mut duration, parsed, "duration")?;
                    } else {
                        set_once(&mut threshold_percent, parse_threshold(token)?, "threshold")?;
                    }
                }
                return Ok(ControlCommand::On {
                    target,
                    threshold_percent,
                    duration: duration.unwrap_or(AlertDuration::UntilClosing),
                });
            }
            Some("off") => ControlCommand::Off {
                target: parse_target(tokens.next())?,
            },
            Some("status") => ControlCommand::Status {
                target: match tokens.next() {
                    None => Target::All,
                    token => parse_target(token)?,
                },
            },
            _ => return Err(AppError::validation(format!("unknown command {text:?}"))),
        };
        match tokens.next() {
            None => Ok(command),
            Some(extra) => Err(AppError::validation(format!(
                "unexpected argument {extra:?}"
            ))),
        }
    }
}

impl fmt::Display for Target {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Target::All => f.write_str(ALL),
            Target::Gym(key) => write!(f, "{key}"),
        }
    }
}

impl fmt::Display for ControlCommand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ControlCommand::On {
                target,
                threshold_percent,
                duration,
            } => {
                write!(f, "on {target}")?;
                if let Some(t) = threshold_percent {
                    write!(f, " {t}")?;
                }
                write!(f, " {duration}")
            }
            ControlCommand::Off { target } => write!(f, "off {target}"),
            ControlCommand::Status { target } => write!(f, "status {target}"),
        }
    }
}

/// The gym token: `all` or a key. A missing gym is an error, so `on 25`
/// is never read as a gym called "25" silently armed nowhere.
fn parse_target(token: Option<&str>) -> Result<Target, AppError> {
    match token {
        None => Err(AppError::validation("name a gym, or all")),
        Some(ALL) => Ok(Target::All),
        Some(token) => {
            if token
                .bytes()
                .all(|b| b.is_ascii_digit() || b == b'.' || b == b'%')
                || parse_duration(token).is_ok_and(|d| d.is_some())
            {
                return Err(AppError::validation(format!(
                    "{token:?} is not a gym; the gym comes first"
                )));
            }
            token
                .parse()
                .map(Target::Gym)
                .map_err(|_| AppError::validation(format!("invalid gym {token:?}")))
        }
    }
}

fn set_once<T>(slot: &mut Option<T>, value: T, what: &str) -> Result<(), AppError> {
    if slot.replace(value).is_some() {
        Err(AppError::validation(format!("{what} given twice")))
    } else {
        Ok(())
    }
}

/// `Ok(None)` when the token is not a duration at all.
fn parse_duration(token: &str) -> Result<Option<AlertDuration>, AppError> {
    match token {
        "closing" | "close" => Ok(Some(AlertDuration::UntilClosing)),
        "always" => Ok(Some(AlertDuration::Always)),
        _ => match token.strip_suffix('h') {
            Some(hours) => {
                let hours: u8 = hours
                    .parse()
                    .map_err(|_| AppError::validation(format!("invalid duration {token:?}")))?;
                AlertDuration::hours(hours).map(Some)
            }
            None => Ok(None),
        },
    }
}

fn parse_threshold(token: &str) -> Result<f64, AppError> {
    let number = token.strip_suffix('%').unwrap_or(token);
    let value: f64 = number
        .parse()
        .map_err(|_| AppError::validation(format!("invalid threshold {token:?}")))?;
    if (0.0..=100.0).contains(&value) {
        Ok(value)
    } else {
        Err(AppError::validation(format!(
            "threshold must be within 0–100%, got {token:?}"
        )))
    }
}

#[cfg(test)]
mod tests {
    use anyhow::Result;
    use proptest::prelude::*;

    use super::*;
    use crate::alert::settings::MAX_ARM_HOURS;

    fn gym(key: &str) -> Result<Target> {
        Ok(Target::Gym(key.parse()?))
    }

    fn on(
        target: Target,
        threshold_percent: Option<f64>,
        duration: AlertDuration,
    ) -> ControlCommand {
        ControlCommand::On {
            target,
            threshold_percent,
            duration,
        }
    }

    #[test]
    fn test_control_command_parses_valid_forms() -> Result<()> {
        let cases = [
            ("on ffb", on(gym("ffb")?, None, AlertDuration::UntilClosing)),
            ("ON FFB", on(gym("ffb")?, None, AlertDuration::UntilClosing)),
            (
                "on gauting 25",
                on(gym("gauting")?, Some(25.0), AlertDuration::UntilClosing),
            ),
            (
                "on ffb 25%",
                on(gym("ffb")?, Some(25.0), AlertDuration::UntilClosing),
            ),
            (
                "on ffb 25 2h",
                on(gym("ffb")?, Some(25.0), AlertDuration::Hours(2)),
            ),
            (
                "on ffb 2h 25",
                on(gym("ffb")?, Some(25.0), AlertDuration::Hours(2)),
            ),
            (
                "on all always",
                on(Target::All, None, AlertDuration::Always),
            ),
            (
                "  on   thegym  17.5   closing ",
                on(gym("thegym")?, Some(17.5), AlertDuration::UntilClosing),
            ),
            (
                "off ffb",
                ControlCommand::Off {
                    target: gym("ffb")?,
                },
            ),
            (
                "off all",
                ControlCommand::Off {
                    target: Target::All,
                },
            ),
            (
                "Status",
                ControlCommand::Status {
                    target: Target::All,
                },
            ),
            (
                "status all",
                ControlCommand::Status {
                    target: Target::All,
                },
            ),
            (
                "status germering",
                ControlCommand::Status {
                    target: gym("germering")?,
                },
            ),
        ];
        for (text, expected) in cases {
            assert_eq!(ControlCommand::parse(text)?, expected, "{text:?}");
        }
        Ok(())
    }

    #[test]
    fn test_control_command_rejects_invalid_input() {
        for text in [
            "",
            "hello",
            "on",
            "off",
            "on 25",
            "on 2h",
            "on ffb 120",
            "on ffb -5",
            "on ffb 0h",
            "on ffb 13h",
            "on ffb xh",
            "on ffb 25 30",
            "on ffb 2h always",
            "on ffb banana",
            "off ffb now",
            "status ffb please",
            "on ffb-1",
        ] {
            assert!(
                matches!(ControlCommand::parse(text), Err(AppError::Validation(_))),
                "{text:?} should be rejected"
            );
        }
    }

    #[test]
    fn test_usage_names_the_gym_keys() -> Result<()> {
        let keys: Vec<GymKey> = vec!["ffb".parse()?, "gauting".parse()?];
        assert_eq!(
            usage(&keys),
            "Commands: on <gym> [25] [2h|always|closing], off <gym>, status [gym]. Gyms: ffb, \
             gauting, all"
        );
        Ok(())
    }

    fn arb_duration() -> impl Strategy<Value = AlertDuration> {
        prop_oneof![
            Just(AlertDuration::UntilClosing),
            Just(AlertDuration::Always),
            (1..=MAX_ARM_HOURS).prop_map(AlertDuration::Hours),
        ]
    }

    fn arb_target() -> impl Strategy<Value = Target> {
        prop_oneof![
            Just(Target::All),
            "[a-z][a-z0-9]{0,15}"
                .prop_filter("not a keyword", |key| !RESERVED_KEYS
                    .contains(&key.as_str()))
                .prop_filter_map("valid key", |key| key.parse().ok().map(Target::Gym)),
        ]
    }

    fn arb_command() -> impl Strategy<Value = ControlCommand> {
        prop_oneof![
            arb_target().prop_map(|target| ControlCommand::Off { target }),
            arb_target().prop_map(|target| ControlCommand::Status { target }),
            (arb_target(), prop::option::of(0u32..=100), arb_duration()).prop_map(
                |(target, t, duration)| ControlCommand::On {
                    target,
                    threshold_percent: t.map(f64::from),
                    duration,
                }
            ),
        ]
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(1000))]

        #[test]
        fn control_command_display_round_trips(command in arb_command()) {
            let parsed = ControlCommand::parse(&command.to_string())
                .map_err(|e| TestCaseError::fail(e.to_string()))?;
            prop_assert_eq!(parsed, command);
        }

        #[test]
        fn control_command_parse_never_panics(text in ".{0,40}") {
            let _ = ControlCommand::parse(&text);
        }
    }
}
