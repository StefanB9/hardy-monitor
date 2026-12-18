//! The monitored gyms: each with its endpoint, opening hours and the
//! daemon's per-gym state (outage tracking, nightly repair).

use chrono::{DateTime, Utc};
use hardy_core::{
    GymId, GymSchedule, Tz,
    api::GymApiClient,
    config::{GymConfig, NetworkConfig},
    health::{HealthEvent, HealthMonitor},
    repair::NightlyRepair,
};

use crate::cycle::{Outcome, Stored, log_outcome};

/// One monitored gym.
pub(crate) struct Gym {
    pub(crate) name: String,
    pub(crate) client: GymApiClient,
    pub(crate) schedule: GymSchedule,
    pub(crate) health: HealthMonitor,
    pub(crate) nightly: NightlyRepair,
}

impl Gym {
    /// A gym as configured; outages are reported after
    /// `health_after_minutes` failed cycles.
    pub(crate) fn from_config(
        config: &GymConfig,
        timezone: Tz,
        network: &NetworkConfig,
        health_after_minutes: u32,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            name: config.name.clone(),
            client: GymApiClient::new(config.id, config.api_url.clone(), network)?,
            schedule: config.schedule(timezone),
            health: HealthMonitor::new(health_after_minutes),
            nightly: NightlyRepair::new(config.id),
        })
    }

    pub(crate) fn id(&self) -> GymId {
        self.client.gym()
    }
}

/// What a cycle's outcomes call for.
#[derive(Debug, Default)]
pub(crate) struct Recorded {
    /// Health messages to send, with the gym's name.
    pub(crate) health: Vec<(String, HealthEvent)>,
    /// The alert gym's newly stored reading.
    pub(crate) alert_reading: Option<f64>,
}

/// Logs each gym's outcome for `slot` and feeds it to the gym's outage
/// tracking; a newly stored reading of `alert_gym` is passed on for alerts.
pub(crate) fn record_outcomes(
    gyms: &mut [Gym],
    outcomes: &[(GymId, Outcome)],
    slot: DateTime<Utc>,
    alert_gym: GymId,
) -> Recorded {
    let mut recorded = Recorded::default();
    for (id, outcome) in outcomes {
        let Some(gym) = gyms.iter_mut().find(|gym| gym.id() == *id) else {
            continue;
        };
        log_outcome(&gym.name, slot, outcome);
        let event = match outcome {
            Outcome::Stored(stored) => {
                if let Stored::Inserted(percentage) = stored
                    && *id == alert_gym
                {
                    recorded.alert_reading = Some(*percentage);
                }
                gym.health.success(slot)
            }
            Outcome::Failed(e) => gym.health.failure(slot, &e.to_string()),
            Outcome::TimedOut => gym.health.failure(slot, "fetch cycle timed out"),
        };
        if let Some(event) = event {
            recorded.health.push((gym.name.clone(), event));
        }
    }
    recorded
}

/// Whether any of `gyms` is open at `at`.
pub(crate) fn any_open(gyms: &[Gym], at: DateTime<Utc>) -> bool {
    gyms.iter().any(|gym| gym.schedule.is_open(&at))
}

#[cfg(test)]
mod tests {
    use anyhow::{Context, Result};
    use chrono::TimeZone;
    use hardy_core::{AppError, config::default_gyms};

    use super::*;

    const BERLIN: Tz = Tz::Europe__Berlin;

    fn network() -> NetworkConfig {
        NetworkConfig {
            request_timeout_secs: 10,
            connect_timeout_secs: 5,
        }
    }

    fn gyms() -> Result<Vec<Gym>> {
        default_gyms()
            .iter()
            .map(|config| Gym::from_config(config, BERLIN, &network(), 5))
            .collect()
    }

    /// Monday 2024-06-17, `h:mi` in Berlin.
    fn monday(h: u32, mi: u32) -> Result<DateTime<Utc>> {
        Ok(BERLIN
            .with_ymd_and_hms(2024, 6, 17, h, mi, 0)
            .single()
            .context("unambiguous local time")?
            .with_timezone(&Utc))
    }

    #[test]
    fn test_gym_from_config_keeps_its_id_and_hours() -> Result<()> {
        let gyms = gyms()?;
        let ids: Vec<i16> = gyms.iter().map(|gym| gym.id().get()).collect();
        assert_eq!(ids, [1, 2, 3, 4, 5, 6]);

        let greifenberg = gyms.first().context("Greifenberg")?;
        assert_eq!(greifenberg.name, "Greifenberg");
        assert!(!greifenberg.schedule.is_open(&monday(6, 15)?));
        assert!(greifenberg.schedule.is_open(&monday(6, 30)?));

        let germering = gyms.get(5).context("Germering")?;
        assert!(germering.schedule.is_open(&monday(23, 45)?));
        assert_eq!(germering.nightly.gym(), germering.id());
        Ok(())
    }

    #[test]
    fn test_record_outcomes_tracks_health_and_alert_reading_per_gym() -> Result<()> {
        // Outages are reported after one failed cycle.
        let mut gyms: Vec<Gym> = default_gyms()
            .iter()
            .map(|config| Gym::from_config(config, BERLIN, &network(), 1))
            .collect::<Result<_>>()?;
        let ffb = GymId::FUERSTENFELDBRUCK;
        let gauting = GymId::new(4).context("gym id")?;
        let germering = GymId::new(6).context("gym id")?;
        let slot = monday(10, 0)?;

        let outcomes = [
            (ffb, Outcome::Stored(Stored::Inserted(40.0))),
            (
                gauting,
                Outcome::Failed(AppError::Validation("bad".to_string())),
            ),
            (germering, Outcome::TimedOut),
        ];
        let recorded = record_outcomes(&mut gyms, &outcomes, slot, ffb);
        assert_eq!(recorded.alert_reading, Some(40.0));
        let names: Vec<&str> = recorded
            .health
            .iter()
            .map(|(name, _)| name.as_str())
            .collect();
        assert_eq!(names, ["Gauting", "Germering"]);

        // Gauting is back; FFB's minute was already filled, which alerts
        // nothing but keeps its health.
        let outcomes = [
            (ffb, Outcome::Stored(Stored::SlotTaken(40.0))),
            (gauting, Outcome::Stored(Stored::Inserted(20.0))),
        ];
        let recorded = record_outcomes(
            &mut gyms,
            &outcomes,
            slot + chrono::TimeDelta::minutes(1),
            ffb,
        );
        assert_eq!(recorded.alert_reading, None);
        assert!(matches!(
            recorded.health.as_slice(),
            [(name, HealthEvent::Recovered { .. })] if name == "Gauting"
        ));
        Ok(())
    }

    #[test]
    fn test_any_open_while_one_gym_is_open() -> Result<()> {
        let all = gyms()?;
        let without_the_gym: Vec<Gym> = gyms()?
            .into_iter()
            .filter(|gym| gym.id().get() != 5)
            .collect();

        // 02:00: only the always-open gym.
        assert!(any_open(&all, monday(2, 0)?));
        assert!(!any_open(&without_the_gym, monday(2, 0)?));
        assert!(any_open(&without_the_gym, monday(23, 30)?));
        assert!(!any_open(&[], monday(12, 0)?));
        Ok(())
    }
}
