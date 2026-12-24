//! The `gyms` table: which gyms rows may belong to.

use anyhow::{Context, Result};

use super::Database;
use crate::{
    config::GymConfig,
    gym::{GymId, GymKey},
};

impl Database {
    /// Makes the configured gyms known to the database: adds new ones (with
    /// a disarmed alert setting and empty repair and forecasting states),
    /// updates keys and
    /// names, and leaves gyms no longer configured and all settings as they
    /// are. Runs at the daemon's start-up, so it must be idempotent.
    #[tracing::instrument(skip_all, fields(db.operation = "upsert_gyms", count = gyms.len()))]
    pub async fn upsert_gyms(&self, gyms: &[GymConfig]) -> Result<()> {
        let ids: Vec<i16> = gyms.iter().map(|g| g.id.get()).collect();
        let keys: Vec<String> = gyms.iter().map(|g| g.key.to_string()).collect();
        let names: Vec<String> = gyms.iter().map(|g| g.name.clone()).collect();
        let mut tx = self
            .pool
            .begin()
            .await
            .context("failed to begin transaction")?;
        sqlx::query!(
            r#"
            INSERT INTO gyms (id, key, name)
            SELECT * FROM UNNEST($1::int2[], $2::text[], $3::text[])
            ON CONFLICT (id) DO UPDATE SET key = EXCLUDED.key, name = EXCLUDED.name
            "#,
            &ids,
            &keys,
            &names
        )
        .execute(&mut *tx)
        .await
        .context("failed to store the gyms")?;
        sqlx::query!(
            r#"
            INSERT INTO alert_settings (gym_id, enabled, threshold_percent, updated_by)
            SELECT id, false, 30, 'migration' FROM UNNEST($1::int2[]) AS g(id)
            ON CONFLICT (gym_id) DO NOTHING
            "#,
            &ids
        )
        .execute(&mut *tx)
        .await
        .context("failed to add the gyms' alert settings")?;
        sqlx::query!(
            r#"
            INSERT INTO repair_state (gym_id)
            SELECT id FROM UNNEST($1::int2[]) AS g(id)
            ON CONFLICT (gym_id) DO NOTHING
            "#,
            &ids
        )
        .execute(&mut *tx)
        .await
        .context("failed to add the gyms' repair state")?;
        sqlx::query!(
            r#"
            INSERT INTO ml_state (gym_id)
            SELECT id FROM UNNEST($1::int2[]) AS g(id)
            ON CONFLICT (gym_id) DO NOTHING
            "#,
            &ids
        )
        .execute(&mut *tx)
        .await
        .context("failed to add the gyms' forecasting state")?;
        tx.commit().await.context("failed to commit the gyms")?;
        Ok(())
    }

    /// Every gym the database knows, as (id, key, name), by id.
    #[tracing::instrument(skip_all, fields(db.operation = "gyms"))]
    pub async fn gyms(&self) -> Result<Vec<(GymId, GymKey, String)>> {
        let rows = sqlx::query!("SELECT id, key, name FROM gyms ORDER BY id")
            .fetch_all(&self.pool)
            .await
            .context("failed to load the gyms")?;
        rows.into_iter()
            .map(|r| {
                let id = GymId::new(r.id).context("stored gym id")?;
                let key = r.key.parse().context("stored gym key")?;
                Ok((id, key, r.name))
            })
            .collect()
    }
}
