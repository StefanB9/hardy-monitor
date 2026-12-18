mod connection;
mod display;
mod gyms;
mod ml;
mod notifications;
mod schedule;
mod secret;
mod validation;

use std::path::PathBuf;

use anyhow::{Context, Result};
use config::{Config, Environment, File};
pub use connection::{DatabaseConfig, NetworkConfig};
use connection::{
    default_acquire_timeout_secs, default_max_connections, default_statement_timeout_secs,
};
pub use display::{RefreshConfig, ThresholdsConfig, WindowConfig};
pub use gyms::{GymConfig, default_gyms};
pub use ml::MlConfig;
pub use notifications::NotificationConfig;
pub use schedule::{LocalTime, ScheduleConfig, ScheduleHours};
pub use secret::SecretString;
use serde::Deserialize;
use tracing::warn;

use crate::gym::GymId;

/// The whole configuration: defaults, then `config.toml`, then `HARDY__…`
/// environment variables.
#[derive(Debug, Deserialize, Clone)]
pub struct AppConfig {
    pub database: DatabaseConfig,
    /// The gyms to follow; the six Hardy's gyms unless configured.
    #[serde(default = "default_gyms")]
    pub gyms: Vec<GymConfig>,
    /// The single-gym `[gym]` section of earlier versions, kept only to
    /// reject it with a hint rather than ignore it.
    #[serde(default, rename = "gym")]
    legacy_gym: Option<serde::de::IgnoredAny>,
    pub network: NetworkConfig,
    pub window: WindowConfig,
    pub refresh: RefreshConfig,
    pub notifications: NotificationConfig,
    pub thresholds: ThresholdsConfig,
    pub schedule: ScheduleConfig,
    pub ml: MlConfig,
}

impl AppConfig {
    /// The configured gym with id `id`.
    pub fn gym(&self, id: GymId) -> Option<&GymConfig> {
        self.gyms.iter().find(|gym| gym.id == id)
    }

    /// The gym single-gym code paths follow: Fürstenfeldbruck when it is
    /// configured, else the first gym.
    pub fn primary_gym(&self) -> Result<&GymConfig> {
        self.gym(GymId::FUERSTENFELDBRUCK)
            .or_else(|| self.gyms.first())
            .context("no gyms configured")
    }

    /// Loads and validates the configuration.
    pub fn load() -> Result<Self> {
        let _ = dotenvy::dotenv();

        let database_url = std::env::var("DATABASE_URL")
            .context("DATABASE_URL must be set (via .env file or environment variable)")?;

        let config_dir = dirs::config_dir()
            .unwrap_or_else(|| {
                warn!("could not determine OS config directory, skipping user config file");
                PathBuf::from(".")
            })
            .join("hardy-monitor");

        let builder = Config::builder()
            .set_default("database.url", database_url)?
            .set_default("database.max_connections", default_max_connections())?
            .set_default(
                "database.acquire_timeout_secs",
                default_acquire_timeout_secs(),
            )?
            .set_default(
                "database.statement_timeout_secs",
                default_statement_timeout_secs(),
            )?
            .set_default("network.request_timeout_secs", 30)?
            .set_default("network.connect_timeout_secs", 10)?
            .set_default("window.title", "Hardy's Gym Monitor")?
            .set_default("window.width", 1200.0)?
            .set_default("window.height", 850.0)?
            .set_default("window.sidebar_width", 250.0)?
            .set_default("refresh.ui_interval_secs", 30)?
            .set_default("refresh.data_fetch_interval_secs", 60)?
            .set_default("notifications.ntfy_topic", None::<String>)?
            .set_default("notifications.ntfy_server", "https://ntfy.sh")?
            .set_default("notifications.cooldown_secs", 300)?
            .set_default("thresholds.low_occupancy_percent", 40.0)?
            .set_default("thresholds.high_occupancy_percent", 75.0)?
            .set_default("schedule.timezone", "Europe/Berlin")?
            .set_default("ml.enabled", true)?
            .set_default("ml.training_window_days", 56_i64)?
            .set_default("ml.prediction_horizon_hours", 6_i64)?
            .set_default("ml.benchmark_days", 28_i64)?
            .add_source(File::from(PathBuf::from("config.toml")).required(false))
            .add_source(File::from(config_dir.join("config.toml")).required(false))
            .add_source(Environment::with_prefix("HARDY").separator("__"));

        let s = builder.build()?;
        let config: Self = s.try_deserialize()?;
        config.validate()?;
        Ok(config)
    }
}

#[cfg(test)]
mod tests {
    use approx::assert_relative_eq;

    use super::*;

    #[test]
    fn test_config_load_with_defaults() {
        let result = AppConfig::load();
        assert!(result.is_ok());
    }

    #[test]
    fn test_loaded_config_has_expected_structure() -> Result<()> {
        let config = AppConfig::load()?;

        assert_eq!(config.gyms.len(), 6);
        assert!(config.network.request_timeout_secs > 0);
        assert!(config.window.width > 0.0);
        assert!(config.refresh.data_fetch_interval_secs > 0);
        assert!(config.thresholds.high_occupancy_percent > config.thresholds.low_occupancy_percent);

        Ok(())
    }

    #[test]
    fn test_config_structs_are_clone() {
        let network = NetworkConfig::default();
        let cloned = network.clone();
        assert_eq!(cloned.request_timeout_secs, network.request_timeout_secs);

        let thresholds = ThresholdsConfig::default();
        let cloned = thresholds.clone();
        assert_relative_eq!(
            cloned.low_occupancy_percent,
            thresholds.low_occupancy_percent
        );
    }

    #[test]
    fn test_config_structs_are_debug() {
        let config = NetworkConfig::default();
        let debug_str = format!("{config:?}");
        assert!(debug_str.contains("NetworkConfig"));
        assert!(debug_str.contains("request_timeout_secs"));
    }

    #[test]
    fn test_primary_gym_is_fuerstenfeldbruck() -> Result<()> {
        let mut config = AppConfig::load()?;
        assert_eq!(config.primary_gym()?.id, GymId::FUERSTENFELDBRUCK);
        assert_eq!(
            config.gym(GymId::new(6)?).map(|g| g.key.as_str()),
            Some("germering")
        );
        config.gyms.retain(|g| g.id != GymId::FUERSTENFELDBRUCK);
        assert_eq!(config.primary_gym()?.id.get(), 1);
        config.gyms.clear();
        assert!(config.primary_gym().is_err());
        Ok(())
    }

    #[test]
    fn test_env_var_overrides_network_timeout() -> Result<()> {
        let env_key = "HARDY__NETWORK__REQUEST_TIMEOUT_SECS";

        temp_env::with_var(env_key, Some("120"), || -> Result<()> {
            let config = AppConfig::load()?;
            assert_eq!(
                config.network.request_timeout_secs, 120,
                "Environment variable should override network.request_timeout_secs"
            );
            Ok(())
        })?;

        Ok(())
    }

    #[test]
    fn test_env_var_overrides_thresholds() -> Result<()> {
        temp_env::with_vars(
            vec![
                ("HARDY__THRESHOLDS__LOW_OCCUPANCY_PERCENT", Some("25.0")),
                ("HARDY__THRESHOLDS__HIGH_OCCUPANCY_PERCENT", Some("85.0")),
            ],
            || -> Result<()> {
                let config = AppConfig::load()?;
                assert_relative_eq!(config.thresholds.low_occupancy_percent, 25.0);
                assert_relative_eq!(config.thresholds.high_occupancy_percent, 85.0);
                Ok(())
            },
        )?;

        Ok(())
    }

    #[test]
    fn test_env_var_overrides_notifications() -> Result<()> {
        temp_env::with_vars(
            vec![
                ("HARDY__NOTIFICATIONS__NTFY_TOKEN", Some("tk_from_env")),
                ("HARDY__NOTIFICATIONS__CONTROL_TOPIC", Some("ctl-from-env")),
            ],
            || -> Result<()> {
                let config = AppConfig::load()?;
                assert_eq!(
                    config
                        .notifications
                        .ntfy_token
                        .as_ref()
                        .map(SecretString::expose),
                    Some("tk_from_env")
                );
                assert_eq!(
                    config.notifications.control_topic.as_deref(),
                    Some("ctl-from-env")
                );
                Ok(())
            },
        )?;

        Ok(())
    }

    #[test]
    fn test_config_default_values_are_reasonable() {
        let network = NetworkConfig::default();
        assert!(network.request_timeout_secs > 0);
        assert!(network.connect_timeout_secs > 0);
        assert!(network.request_timeout_secs >= network.connect_timeout_secs);

        let thresholds = ThresholdsConfig::default();
        assert!(thresholds.low_occupancy_percent < thresholds.high_occupancy_percent);
        assert!(thresholds.low_occupancy_percent >= 0.0);
        assert!(thresholds.high_occupancy_percent <= 100.0);

        for gym in default_gyms() {
            assert!(gym.weekday.open() < gym.weekday.close());
            assert!(gym.weekend.open() < gym.weekend.close());
        }
    }

    #[test]
    fn test_config_threshold_relationship() -> Result<()> {
        let config = AppConfig::load()?;

        assert!(
            config.thresholds.low_occupancy_percent <= config.thresholds.high_occupancy_percent,
            "Low threshold ({}) should be <= high threshold ({})",
            config.thresholds.low_occupancy_percent,
            config.thresholds.high_occupancy_percent
        );

        Ok(())
    }

    #[test]
    fn test_config_refresh_intervals_are_positive() -> Result<()> {
        let config = AppConfig::load()?;

        assert!(config.refresh.ui_interval_secs > 0);
        assert!(config.refresh.data_fetch_interval_secs > 0);

        Ok(())
    }

    // ── MlConfig tests ──────────────────────────────────────────────
}
