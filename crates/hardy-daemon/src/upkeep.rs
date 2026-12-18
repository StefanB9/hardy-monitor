//! Work besides fetching: the nightly repair and the schema check.
//! Forecasting runs in `hardy-forecaster`.

use std::time::{Duration, Instant};

use chrono::Utc;
use hardy_core::{Database, alert::AlertService, db::SchemaStatus, health::HealthEvent};

use crate::gyms::Gym;

/// Longest the nightly repairs may hold up the fetch loop in one tick; a
/// repair continues on a later tick (after the retry delay) if this runs
/// out.
const REPAIR_BUDGET: Duration = Duration::from_secs(30);

/// Fetch cycles between schema version checks (about ten minutes).
const SCHEMA_CHECK_ITERATIONS: u64 = 10;

/// Repairs each gym's day that just closed (and any missed days), one gym
/// at a time to keep the pool small, all within one budget. Each repair
/// saves progress per day, so the caller may drop this on shutdown. The
/// database is read only for gyms whose remembered state says a repair is
/// due.
pub(crate) async fn run_repairs(database: &Database, gyms: &mut [Gym]) {
    let start = Instant::now();
    for gym in gyms {
        let budget = budget_left(start, Instant::now());
        if budget.is_zero() {
            return;
        }
        run_repair(database, gym, budget).await;
    }
}

fn budget_left(start: Instant, now: Instant) -> Duration {
    REPAIR_BUDGET.saturating_sub(now.saturating_duration_since(start))
}

async fn run_repair(database: &Database, gym: &mut Gym, budget: Duration) {
    match gym
        .nightly
        .run(database, &gym.schedule, Utc::now(), budget)
        .await
    {
        Ok(Some(((first, last), summary))) => tracing::info!(
            gym = %gym.name,
            %first,
            %last,
            gaps_filled = summary.gaps_filled,
            records_deleted = summary.records_deleted,
            records_smoothed = summary.records_smoothed,
            boundary_entries_added = summary.boundary_entries_added,
            "nightly data repair done"
        ),
        Ok(None) => {}
        Err(e) => tracing::warn!(
            gym = %gym.name,
            error = %format!("{e:#}"),
            "nightly data repair failed"
        ),
    }
}

/// Whether fetch cycle `iteration` checks the schema: every tenth while a
/// gym is open. A newer schema matters only to the fetches, and one that
/// arrived while all gyms were closed is still reported within ten minutes
/// of the first opening.
pub(crate) fn schema_check_due(iteration: u64, any_gym_open: bool) -> bool {
    iteration.is_multiple_of(SCHEMA_CHECK_ITERATIONS) && any_gym_open
}

/// Reports once if a newer build migrated the database while this daemon
/// runs. It keeps running: additive migrations may still work, and real
/// breakage shows up as a health outage.
pub(crate) async fn check_schema(database: &Database, alerts: &AlertService, reported: &mut bool) {
    match database.schema_status().await {
        Ok(SchemaStatus::DbNewer { db, app }) if !*reported => {
            tracing::error!(
                db,
                app,
                "database schema is newer than this daemon; update it"
            );
            alerts
                .publish_health(&HealthEvent::SchemaAhead { db, app })
                .await;
            *reported = true;
        }
        Ok(_) => {}
        Err(e) => tracing::warn!(error = %e, "could not check the database schema"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_schema_check_due_every_tenth_cycle_while_a_gym_is_open() {
        assert!(schema_check_due(10, true));
        assert!(schema_check_due(20, true));
        assert!(!schema_check_due(11, true));
        assert!(!schema_check_due(10, false));
    }

    #[test]
    fn test_repair_budget_left_shrinks_to_nothing() {
        let start = std::time::Instant::now();
        assert_eq!(budget_left(start, start), REPAIR_BUDGET);
        assert_eq!(
            budget_left(start, start + REPAIR_BUDGET / 2),
            REPAIR_BUDGET / 2
        );
        assert!(budget_left(start, start + REPAIR_BUDGET * 2).is_zero());
    }
}
