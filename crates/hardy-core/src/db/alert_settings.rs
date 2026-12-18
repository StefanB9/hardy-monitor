//! Persistence of each gym's `alert_settings` row.

use anyhow::{Context, Result};

use super::Database;
use crate::{
    alert::{AlertSettings, SettingsSource},
    gym::GymId,
};

impl Database {
    /// Loads `gym`'s alert settings (the migration and
    /// [`Database::upsert_gyms`] guarantee the row exists).
    #[tracing::instrument(skip_all, fields(db.operation = "get_alert_settings", %gym))]
    pub async fn get_alert_settings(&self, gym: GymId) -> Result<AlertSettings> {
        let row = sqlx::query!(
            r#"
            SELECT
                enabled,
                threshold_percent,
                active_until,
                updated_at,
                updated_by as "updated_by: SettingsSource"
            FROM alert_settings
            WHERE gym_id = $1
            "#,
            gym.get()
        )
        .fetch_one(&self.pool)
        .await
        .with_context(|| format!("Failed to load alert settings of gym {gym}"))?;

        AlertSettings::new(
            row.enabled,
            row.threshold_percent,
            row.active_until,
            row.updated_at,
            row.updated_by,
        )
        .context("Stored alert settings are invalid")
    }

    /// Replaces `gym`'s alert settings; the last writer wins.
    #[tracing::instrument(skip_all, fields(
        db.operation = "save_alert_settings",
        %gym,
        enabled = settings.enabled(),
        updated_by = settings.updated_by().as_str(),
    ))]
    pub async fn save_alert_settings(&self, gym: GymId, settings: &AlertSettings) -> Result<()> {
        sqlx::query!(
            r#"
            UPDATE alert_settings
            SET enabled = $1,
                threshold_percent = $2,
                active_until = $3,
                updated_at = $4,
                updated_by = $5
            WHERE gym_id = $6
            "#,
            settings.enabled(),
            settings.threshold_percent(),
            settings.active_until(),
            settings.updated_at(),
            settings.updated_by().as_str(),
            gym.get()
        )
        .execute(&self.pool)
        .await
        .context("Failed to save alert settings")?;
        Ok(())
    }
}
