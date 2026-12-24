//! One fetch cycle: fetch every open gym's reading at once, store each in
//! its minute slot, log the outcomes.

use std::time::Duration;

use hardy_core::{AppError, Database, GymId, RetryPolicy, api::GymApiClient, retry};
use tokio::task::JoinSet;

use crate::Worker;

/// How long in-flight fetches may continue after a shutdown request; stays
/// below Docker's default 10 s stop timeout.
const SHUTDOWN_GRACE: Duration = Duration::from_secs(5);

/// What one gym's fetch came to.
#[derive(Debug)]
pub(crate) enum Outcome {
    Stored(Stored),
    Failed(AppError),
    /// It did not finish within the cycle budget (or the shutdown grace).
    TimedOut,
}

/// What happened to a fetched reading.
#[derive(Debug)]
pub(crate) enum Stored {
    Inserted(f64),
    SlotTaken(f64),
}

/// Fetches and stores one reading per client, all at once, each within the
/// cycle budget: a slow or failing gym never holds up another. On shutdown
/// the in-flight fetches get a short grace period; `true` means stop
/// afterwards. Returns one outcome per client, ordered by gym.
pub(crate) async fn run_cycles(
    worker: &Worker<'_>,
    clients: impl IntoIterator<Item = GymApiClient>,
    slot: chrono::DateTime<chrono::Utc>,
    mut shutdown: std::pin::Pin<&mut impl std::future::Future<Output = ()>>,
) -> (Vec<(GymId, Outcome)>, bool) {
    let mut outcomes: Vec<(GymId, Outcome)> = Vec::new();
    let mut tasks = JoinSet::new();
    for client in clients {
        let gym = client.gym();
        outcomes.push((gym, Outcome::TimedOut));
        let database = worker.database.clone();
        let (policy, budget) = (worker.fetch_policy, worker.cycle_budget);
        tasks.spawn(async move {
            let outcome = match tokio::time::timeout(
                budget,
                fetch_and_store(&database, &policy, &client, slot),
            )
            .await
            {
                Ok(Ok(stored)) => Outcome::Stored(stored),
                Ok(Err(e)) => Outcome::Failed(e),
                Err(_) => Outcome::TimedOut,
            };
            (gym, outcome)
        });
    }
    outcomes.sort_by_key(|(gym, _)| *gym);

    let stop = {
        let collect = collect_into(&mut tasks, &mut outcomes);
        tokio::pin!(collect);
        tokio::select! {
            () = &mut collect => false,
            () = &mut shutdown => {
                tracing::info!("shutdown requested, finishing in-flight fetches");
                // SAFETY: fetches still running when the grace period
                // expires are aborted when `tasks` drops. A single INSERT
                // commits atomically or not at all and the minute slot is
                // unique per gym, so no partial or duplicate row can result.
                let _ = tokio::time::timeout(SHUTDOWN_GRACE, &mut collect).await;
                true
            }
        }
    };
    (outcomes, stop)
}

/// Fills in each finished task's outcome; ones that never finish stay
/// `TimedOut`.
async fn collect_into(tasks: &mut JoinSet<(GymId, Outcome)>, outcomes: &mut [(GymId, Outcome)]) {
    while let Some(joined) = tasks.join_next().await {
        match joined {
            Ok((gym, outcome)) => {
                if let Some(slot) = outcomes.iter_mut().find(|(g, _)| *g == gym) {
                    slot.1 = outcome;
                }
            }
            Err(e) => tracing::error!(error = %e, "fetch task failed"),
        }
    }
}

pub(crate) fn log_outcome(gym: &str, slot: chrono::DateTime<chrono::Utc>, outcome: &Outcome) {
    match outcome {
        Outcome::Stored(Stored::Inserted(percentage)) => {
            tracing::info!(gym, %slot, occupancy_pct = percentage, "recorded occupancy");
        }
        Outcome::Stored(Stored::SlotTaken(percentage)) => {
            tracing::debug!(gym, %slot, occupancy_pct = percentage, "minute slot already filled");
        }
        Outcome::Failed(AppError::Validation(reason)) => {
            tracing::warn!(gym, %slot, %reason, "rejected invalid reading");
        }
        Outcome::Failed(e) => {
            tracing::error!(gym, %slot, error = %e, "failed to fetch/store data");
        }
        Outcome::TimedOut => {
            tracing::error!(gym, %slot, "fetch cycle timed out");
        }
    }
}

#[tracing::instrument(skip_all, fields(gym = %client.gym(), %slot))]
async fn fetch_and_store(
    database: &Database,
    policy: &RetryPolicy,
    client: &GymApiClient,
    slot: chrono::DateTime<chrono::Utc>,
) -> Result<Stored, AppError> {
    let response = retry(policy, "fetch_occupancy", || client.fetch_occupancy()).await?;
    let percentage = response.occupancy_percentage()?;

    let inserted = retry(policy, "insert_record", || async {
        database
            .insert_record(client.gym(), slot, percentage)
            .await
            .map_err(|e| AppError::from_anyhow_sqlx(&e, "insert_record"))
    })
    .await?;

    Ok(if inserted.is_some() {
        Stored::Inserted(percentage)
    } else {
        Stored::SlotTaken(percentage)
    })
}

#[cfg(test)]
#[path = "../../hardy-core/tests/common/mod.rs"]
mod common;

#[cfg(test)]
mod tests {
    use std::future::Future;

    use anyhow::{Context, Result, bail};
    use chrono::{TimeZone, Utc};
    use hardy_core::{GymId, RetryPolicy, api::GymApiClient, config::NetworkConfig};
    use wiremock::{
        Mock, MockServer, ResponseTemplate,
        matchers::{method, path},
    };

    use super::*;

    fn gym(id: i16) -> Result<GymId> {
        GymId::new(id).context("valid gym id")
    }

    /// An endpoint for gym `id` answering after `delay` with `status` and
    /// `numval`.
    async fn endpoint(
        server: &MockServer,
        id: i16,
        status: u16,
        numval: &str,
        delay: Duration,
    ) -> Result<GymApiClient> {
        let body =
            format!(r#"{{"gym": {id}, "name": "Gym {id}", "workload": "", "numval": "{numval}"}}"#);
        Mock::given(method("GET"))
            .and(path(format!("/{id}")))
            .respond_with(
                ResponseTemplate::new(status)
                    .set_body_string(body)
                    .set_delay(delay),
            )
            .mount(server)
            .await;
        let network = NetworkConfig {
            request_timeout_secs: 10,
            connect_timeout_secs: 5,
        };
        Ok(GymApiClient::new(
            gym(id)?,
            format!("{}/{id}", server.uri()),
            &network,
        )?)
    }

    fn worker(database: &hardy_core::Database, budget: Duration) -> Result<Worker<'_>> {
        Ok(Worker {
            database,
            fetch_policy: RetryPolicy::new(
                1,
                Duration::from_millis(10),
                Duration::from_millis(10),
            )?,
            cycle_budget: budget,
        })
    }

    fn slot() -> Result<chrono::DateTime<Utc>> {
        Utc.with_ymd_and_hms(2024, 6, 17, 10, 0, 0)
            .single()
            .context("slot")
    }

    async fn stored(database: &hardy_core::Database, id: i16) -> Result<Option<f64>> {
        Ok(database
            .get_latest_record(gym(id)?)
            .await?
            .map(|log| log.percentage))
    }

    async fn within_ten_seconds<T>(work: impl Future<Output = T>) -> Result<T> {
        tokio::time::timeout(Duration::from_secs(10), work)
            .await
            .context("cycle took longer than ten seconds")
    }

    #[tokio::test]
    async fn test_run_cycles_stores_each_gym_even_when_another_fails() -> Result<()> {
        let tdb = common::TestDatabase::new().await?;
        let server = MockServer::start().await;
        let clients = vec![
            endpoint(&server, 3, 200, "45.5", Duration::ZERO).await?,
            endpoint(&server, 4, 500, "", Duration::ZERO).await?,
        ];
        let worker = worker(&tdb.db, Duration::from_secs(5))?;

        let (outcomes, stop) = within_ten_seconds(run_cycles(
            &worker,
            clients,
            slot()?,
            std::pin::pin!(std::future::pending::<()>()),
        ))
        .await?;

        assert!(!stop);
        let [
            (first, Outcome::Stored(Stored::Inserted(pct))),
            (second, Outcome::Failed(_)),
        ] = outcomes.as_slice()
        else {
            bail!("unexpected outcomes: {outcomes:?}");
        };
        assert_eq!((first.get(), second.get()), (3, 4));
        assert!((pct - 45.5).abs() < f64::EPSILON);
        assert_eq!(stored(&tdb.db, 3).await?, Some(45.5));
        assert_eq!(stored(&tdb.db, 4).await?, None);
        tdb.cleanup().await;
        Ok(())
    }

    #[tokio::test]
    async fn test_run_cycles_times_out_a_slow_gym_without_holding_up_the_others() -> Result<()> {
        let tdb = common::TestDatabase::new().await?;
        let server = MockServer::start().await;
        let clients = vec![
            endpoint(&server, 6, 200, "60", Duration::from_secs(5)).await?,
            endpoint(&server, 1, 200, "12", Duration::ZERO).await?,
        ];
        let worker = worker(&tdb.db, Duration::from_millis(500))?;

        let (outcomes, stop) = within_ten_seconds(run_cycles(
            &worker,
            clients,
            slot()?,
            std::pin::pin!(std::future::pending::<()>()),
        ))
        .await?;

        assert!(!stop);
        let [(first, Outcome::Stored(_)), (second, Outcome::TimedOut)] = outcomes.as_slice() else {
            bail!("unexpected outcomes: {outcomes:?}");
        };
        assert_eq!((first.get(), second.get()), (1, 6));
        assert_eq!(stored(&tdb.db, 1).await?, Some(12.0));
        assert_eq!(stored(&tdb.db, 6).await?, None);
        tdb.cleanup().await;
        Ok(())
    }

    #[tokio::test]
    async fn test_run_cycles_finishes_in_flight_fetches_on_shutdown() -> Result<()> {
        let tdb = common::TestDatabase::new().await?;
        let server = MockServer::start().await;
        let clients = vec![endpoint(&server, 2, 200, "30", Duration::from_millis(200)).await?];
        let worker = worker(&tdb.db, Duration::from_secs(5))?;

        let (outcomes, stop) = within_ten_seconds(run_cycles(
            &worker,
            clients,
            slot()?,
            std::pin::pin!(std::future::ready(())),
        ))
        .await?;

        assert!(stop);
        assert!(matches!(outcomes.as_slice(), [(_, Outcome::Stored(_))]));
        assert_eq!(stored(&tdb.db, 2).await?, Some(30.0));
        tdb.cleanup().await;
        Ok(())
    }
}
