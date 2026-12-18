//! The Gyms overview's cards: each configured gym's newest reading, opening
//! state and today's readings.

use std::collections::HashMap;

use chrono::{DateTime, Utc};
use hardy_core::{GymId, Tz, config::GymConfig, db::OccupancyLog};

use crate::{
    freshness::{Freshness, freshness},
    views::opening::opening_status,
};

/// The window title without a gym.
const APP_TITLE: &str = "Hardy's Gym Monitor";

/// One gym's card.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GymCard {
    pub(crate) id: GymId,
    pub(crate) name: String,
    /// The newest reading while the gym is open.
    pub(crate) occupancy: Option<f64>,
    pub(crate) freshness: Freshness,
    /// "Open · closes 23:00", "Open 24/7", …
    pub(crate) opening: String,
    /// Today's readings so far, oldest first.
    pub(crate) today: Vec<(DateTime<Utc>, f64)>,
    /// Today's opening (local midnight when open all day) to now.
    pub(crate) span: (DateTime<Utc>, DateTime<Utc>),
}

/// A card per configured gym, in config order, from each gym's newest
/// reading and today's readings at `now`.
pub(crate) fn gym_cards(
    gyms: &[GymConfig],
    tz: Tz,
    latest: &[(GymId, OccupancyLog)],
    today: &HashMap<GymId, Vec<(DateTime<Utc>, f64)>>,
    now: DateTime<Utc>,
) -> Vec<GymCard> {
    gyms.iter()
        .map(|gym| {
            let schedule = gym.schedule(tz);
            let reading = latest
                .iter()
                .find(|(id, _)| *id == gym.id)
                .map(|(_, log)| log);
            GymCard {
                id: gym.id,
                name: gym.name.clone(),
                occupancy: reading
                    .filter(|_| schedule.is_open(&now))
                    .map(|log| log.percentage),
                freshness: freshness(reading.map(|log| log.timestamp), now, &schedule),
                opening: opening_status(now, &schedule),
                today: today.get(&gym.id).cloned().unwrap_or_default(),
                span: (
                    schedule.opening_time_on(now.with_timezone(&tz).date_naive()),
                    now,
                ),
            }
        })
        .collect()
}

/// The window title, naming the selected gym.
pub(crate) fn window_title(gym: Option<&str>) -> String {
    gym.map_or_else(
        || APP_TITLE.to_string(),
        |name| format!("{APP_TITLE} — {name}"),
    )
}

#[cfg(test)]
mod tests {
    use anyhow::{Context, Result};
    use chrono::TimeZone;
    use hardy_core::{config::default_gyms, db::DataSource};

    use super::*;

    const BERLIN: Tz = Tz::Europe__Berlin;

    /// Monday 2024-06-17, `h:mi` in Berlin.
    fn monday(h: u32, mi: u32) -> Result<DateTime<Utc>> {
        Ok(BERLIN
            .with_ymd_and_hms(2024, 6, 17, h, mi, 0)
            .single()
            .context("unambiguous local time")?
            .with_timezone(&Utc))
    }

    fn reading(id: i16, at: DateTime<Utc>, percentage: f64) -> Result<(GymId, OccupancyLog)> {
        Ok((
            GymId::new(id)?,
            OccupancyLog {
                id: 0,
                timestamp: at,
                percentage,
                source: DataSource::Measured,
            },
        ))
    }

    #[test]
    fn test_gym_cards_while_gyms_are_open() -> Result<()> {
        let latest = [
            reading(3, monday(11, 59)?, 40.0)?,
            reading(4, monday(11, 30)?, 20.0)?,
        ];
        let today = HashMap::from([(GymId::FUERSTENFELDBRUCK, vec![(monday(11, 59)?, 40.0)])]);

        let cards = gym_cards(&default_gyms(), BERLIN, &latest, &today, monday(12, 0)?);

        let names: Vec<&str> = cards.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "Greifenberg",
                "Landsberg",
                "Fürstenfeldbruck",
                "Gauting",
                "FFB \"The Gym\"",
                "Germering"
            ]
        );
        let ffb = cards.get(2).context("FFB")?;
        assert_eq!(ffb.id, GymId::FUERSTENFELDBRUCK);
        assert_eq!(ffb.occupancy, Some(40.0));
        assert_eq!(ffb.freshness, Freshness::Live);
        assert_eq!(ffb.opening, "Open · closes 23:00");
        assert_eq!(ffb.today, [(monday(11, 59)?, 40.0)]);
        assert_eq!(
            ffb.span,
            (monday(6, 0)?, monday(12, 0)?),
            "today since opening"
        );
        let gauting = cards.get(3).context("Gauting")?;
        assert_eq!(gauting.freshness, Freshness::Stale(monday(11, 30)?));
        assert_eq!(gauting.today, []);
        let germering = cards.get(5).context("Germering")?;
        assert_eq!(
            (germering.occupancy, germering.freshness),
            (None, Freshness::Missing)
        );
        Ok(())
    }

    #[test]
    fn test_gym_cards_at_night_show_only_the_open_gym() -> Result<()> {
        let latest = [
            reading(1, monday(22, 59)?, 15.0)?,
            reading(5, monday(1, 59)?, 8.0)?,
        ];
        let now = monday(2, 0)?;

        let cards = gym_cards(&default_gyms(), BERLIN, &latest, &HashMap::new(), now);

        let greifenberg = cards.first().context("Greifenberg")?;
        assert_eq!(greifenberg.occupancy, None, "closed: no current occupancy");
        assert_eq!(greifenberg.opening, "Closed · opens 06:30");
        let the_gym = cards.get(4).context("The Gym")?;
        assert_eq!(the_gym.occupancy, Some(8.0));
        assert_eq!(the_gym.opening, "Open 24/7");
        assert_eq!(the_gym.span, (monday(0, 0)?, now), "since midnight");
        Ok(())
    }

    #[test]
    fn test_window_title_names_the_selected_gym() {
        assert_eq!(
            window_title(Some("Gauting")),
            "Hardy's Gym Monitor — Gauting"
        );
        assert_eq!(window_title(None), "Hardy's Gym Monitor");
    }
}
