//! Runs alerts in the daemon: applies phone commands to the shared settings
//! and delivers alerts via ntfy.

use chrono::{DateTime, Utc};
use chrono_tz::Tz;

use super::{
    command::{ControlCommand, Target, usage},
    engine::{Alert, AlertEngine, AlertRules},
    settings::{AlertSettings, SettingsSource},
};
use crate::{
    config::{GymConfig, NetworkConfig, NotificationConfig},
    db::Database,
    error::AppError,
    gym::{GymId, GymKey},
    health::{HEALTH_TITLE, HealthEvent},
    ntfy::{NtfyClient, PollSince},
    schedule::GymSchedule,
};

/// One gym's alert state: its hours and its own dip and cooldown tracking.
#[derive(Debug)]
struct GymAlerts {
    id: GymId,
    key: GymKey,
    name: String,
    schedule: GymSchedule,
    engine: AlertEngine,
}

/// Alert state for one daemon process, covering every configured gym.
#[derive(Debug)]
pub struct AlertService {
    gyms: Vec<GymAlerts>,
    timezone: Tz,
    ntfy: Option<NtfyClient>,
    alert_topic: Option<String>,
    control_topic: Option<String>,
    control_cursor: PollSince,
}

impl AlertService {
    /// Alerts for `gyms`, whose hours are in `timezone`. `now` is the start
    /// time: commands sent before it are never replayed.
    pub fn new(
        gyms: &[GymConfig],
        timezone: Tz,
        config: &NotificationConfig,
        network: &NetworkConfig,
        now: DateTime<Utc>,
    ) -> Result<Self, AppError> {
        let rules = AlertRules::new(
            config.cooldown_secs,
            config.opening_grace_minutes,
            config.windows.clone(),
        )?;
        let ntfy = if config.ntfy_topic.is_some() || config.control_topic.is_some() {
            let token = config.ntfy_token.as_ref().map(|t| t.expose().to_string());
            Some(NtfyClient::new(&config.ntfy_server, token, network)?)
        } else {
            None
        };
        let gyms = gyms
            .iter()
            .map(|gym| GymAlerts {
                id: gym.id,
                key: gym.key.clone(),
                name: gym.name.clone(),
                schedule: gym.schedule(timezone),
                engine: AlertEngine::new(rules.clone()),
            })
            .collect();
        Ok(Self {
            gyms,
            timezone,
            ntfy,
            alert_topic: config.ntfy_topic.clone(),
            control_topic: config.control_topic.clone(),
            control_cursor: PollSince::Time(now),
        })
    }

    /// Fetches new phone commands, applies them and replies on the alert
    /// topic. Returns the number of commands applied.
    #[tracing::instrument(skip_all)]
    pub async fn process_commands(
        &mut self,
        db: &Database,
        now: DateTime<Utc>,
    ) -> Result<usize, AppError> {
        let (Some(ntfy), Some(control_topic)) = (&self.ntfy, &self.control_topic) else {
            return Ok(0);
        };
        let messages = ntfy.poll(control_topic, &self.control_cursor).await?;

        let mut applied = 0;
        for message in messages {
            let parsed = ControlCommand::parse(&message.message)
                .and_then(|command| self.targets(&command).map(|gyms| (command, gyms)));
            let reply = match parsed {
                Ok((command, gyms)) => {
                    tracing::info!(%command, "applying phone command");
                    let mut lines = Vec::with_capacity(gyms.len());
                    for index in gyms {
                        let settings = self.apply(db, index, &command, now).await?;
                        let gym = &self.gyms[index];
                        lines.push(format!(
                            "{}: {}",
                            gym.name,
                            settings.describe(now, &gym.schedule)
                        ));
                    }
                    applied += 1;
                    lines.join("\n")
                }
                Err(e) => {
                    tracing::warn!(error = %e, "ignoring invalid phone command");
                    self.usage()
                }
            };
            self.publish(&reply).await;
            // Advance only once handled: if applying fails above, the next
            // poll retries this command.
            self.control_cursor = PollSince::Id(message.id);
        }
        Ok(applied)
    }

    /// Indexes of the gyms `command` is about; an unknown key is an error.
    fn targets(&self, command: &ControlCommand) -> Result<Vec<usize>, AppError> {
        let (ControlCommand::On { target, .. }
        | ControlCommand::Off { target }
        | ControlCommand::Status { target }) = command;
        match target {
            Target::All => Ok((0..self.gyms.len()).collect()),
            Target::Gym(key) => self
                .gyms
                .iter()
                .position(|gym| gym.key == *key)
                .map(|index| vec![index])
                .ok_or_else(|| AppError::validation(format!("unknown gym {key}"))),
        }
    }

    fn usage(&self) -> String {
        let keys: Vec<GymKey> = self.gyms.iter().map(|gym| gym.key.clone()).collect();
        usage(&keys)
    }

    async fn apply(
        &self,
        db: &Database,
        index: usize,
        command: &ControlCommand,
        now: DateTime<Utc>,
    ) -> Result<AlertSettings, AppError> {
        let gym = &self.gyms[index];
        let current = load_settings(db, gym.id).await?;
        let updated = match *command {
            ControlCommand::On {
                threshold_percent,
                duration,
                ..
            } => AlertSettings::armed(
                threshold_percent.unwrap_or(current.threshold_percent()),
                duration,
                now,
                &gym.schedule,
                SettingsSource::Phone,
            )?,
            ControlCommand::Off { .. } => current.disarmed(now, SettingsSource::Phone),
            ControlCommand::Status { .. } => return Ok(current),
        };
        db.save_alert_settings(gym.id, &updated)
            .await
            .map_err(|e| AppError::from_anyhow_sqlx(&e, "save_alert_settings"))?;
        Ok(updated)
    }

    /// Feeds a stored reading of `gym` to that gym's engine and publishes
    /// the alert it produces, if any, starting with the gym's name. Readings
    /// of a gym that is not configured are ignored.
    #[tracing::instrument(skip(self, db))]
    pub async fn process_reading(
        &mut self,
        db: &Database,
        gym: GymId,
        percentage: f64,
        now: DateTime<Utc>,
    ) -> Result<Option<Alert>, AppError> {
        let Some(index) = self.gyms.iter().position(|g| g.id == gym) else {
            return Ok(None);
        };
        let settings = load_settings(db, gym).await?;
        let alerts = &mut self.gyms[index];
        let alert = alerts
            .engine
            .observe(percentage, now, &settings, &alerts.schedule);
        if let Some(alert) = alert {
            tracing::info!(percentage, "sending low-occupancy alert");
            let body = format!("{}: {}", self.gyms[index].name, alert.body());
            self.publish(&body).await;
        }
        Ok(alert)
    }

    /// Sends a data-collection health message to the alert topic, with times
    /// in the gym's timezone.
    #[tracing::instrument(skip(self))]
    pub async fn publish_health(&self, event: &HealthEvent) {
        self.publish_titled(HEALTH_TITLE, &event.body(self.timezone))
            .await;
    }

    /// Sends a health message about one gym's readings, starting with the
    /// gym's name so outages at different gyms can be told apart.
    #[tracing::instrument(skip(self, event))]
    pub async fn publish_gym_health(&self, gym_name: &str, event: &HealthEvent) {
        let body = format!("{gym_name}: {}", event.body(self.timezone));
        self.publish_titled(HEALTH_TITLE, &body).await;
    }

    /// Delivery failures are logged, never propagated: alerts must not
    /// disturb data collection.
    async fn publish(&self, body: &str) {
        self.publish_titled(Alert::TITLE, body).await;
    }

    async fn publish_titled(&self, title: &str, body: &str) {
        let (Some(ntfy), Some(topic)) = (&self.ntfy, &self.alert_topic) else {
            return;
        };
        if let Err(e) = ntfy.publish(topic, title, body).await {
            tracing::warn!(error = %e, "failed to publish to ntfy");
        }
    }
}

async fn load_settings(db: &Database, gym: GymId) -> Result<AlertSettings, AppError> {
    db.get_alert_settings(gym)
        .await
        .map_err(|e| AppError::from_anyhow_sqlx(&e, "get_alert_settings"))
}
