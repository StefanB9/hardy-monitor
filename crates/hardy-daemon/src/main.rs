#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod connect;
mod cycle;
mod gyms;
mod logging;
mod timing;
mod upkeep;

use std::time::Duration;

use anyhow::{Context, Result};
use hardy_core::{
    GymId, RetryPolicy,
    alert::AlertService,
    config::AppConfig,
    db::{Database, minute_slot},
    health::HealthMonitor,
};

use crate::{
    cycle::run_cycles,
    gyms::{Gym, any_open, record_outcomes},
    timing::{new_interval, realign_if_drifted, wait_for_minute_alignment},
};

const ALIGNMENT_CHECK_ITERATIONS: u64 = 60;

/// Per-tick retries: three attempts, waiting 2 s then 4 s.
const FETCH_ATTEMPTS: u32 = 3;
const FETCH_RETRY_INITIAL: Duration = Duration::from_secs(2);
const FETCH_RETRY_MAX: Duration = Duration::from_secs(4);

/// Startup connection retries continue until shutdown, backing off to 60 s.
const CONNECT_RETRY_INITIAL: Duration = Duration::from_secs(1);
const CONNECT_RETRY_MAX: Duration = Duration::from_secs(60);

/// Head-room left in each fetch interval so a slow cycle never overlaps the
/// next tick.
const CYCLE_HEADROOM: Duration = Duration::from_secs(5);

fn main() -> Result<()> {
    let options = hardy_core::cli::Options::parse("hardy-daemon", std::env::args().skip(1))?;
    let _log_guard = logging::setup_logging(options.console);

    let config = AppConfig::load().context("Failed to load configuration")?;

    let rt = tokio::runtime::Runtime::new().context("Failed to create tokio runtime")?;

    rt.block_on(run(&config))
}

async fn run(config: &AppConfig) -> Result<()> {
    tracing::info!("Starting Hardy Monitor in daemon mode");

    let shutdown = shutdown_signal();
    tokio::pin!(shutdown);

    let timezone = config.schedule.timezone;
    let mut gyms = config
        .gyms
        .iter()
        .map(|gym| {
            Gym::from_config(
                gym,
                timezone,
                &config.network,
                config.notifications.health_after_minutes,
            )
            .with_context(|| format!("failed to set up gym {}", gym.key))
        })
        .collect::<Result<Vec<_>>>()?;
    // Alerts and phone commands cover the primary gym until they learn
    // about the others.
    let primary = config.primary_gym()?;
    let alerts = AlertService::new(
        primary.id,
        &config.notifications,
        &config.network,
        primary.schedule(timezone),
        chrono::Utc::now(),
    )?;
    // Database outages concern every gym; fetch outages are tracked per gym.
    let mut health = HealthMonitor::new(config.notifications.health_after_minutes);

    let connect_policy = RetryPolicy::new(u32::MAX, CONNECT_RETRY_INITIAL, CONNECT_RETRY_MAX)?;
    tracing::info!("Connecting to database...");
    let Some(database) = connect::connect_database(
        &config.database,
        &connect_policy,
        &gyms,
        &alerts,
        &mut health,
        shutdown.as_mut(),
    )
    .await
    .context("Failed to connect to database")?
    else {
        tracing::info!("shutdown requested before the database connected");
        return Ok(());
    };
    tracing::info!("Database connected successfully");
    database
        .upsert_gyms(&config.gyms)
        .await
        .context("failed to register the configured gyms")?;

    for gym in &config.gyms {
        tracing::info!(
            gym = %gym.key,
            id = %gym.id,
            name = %gym.name,
            timezone = %timezone,
            weekday_open = %gym.weekday.open(),
            weekday_close = %gym.weekday.close(),
            weekend_open = %gym.weekend.open(),
            weekend_close = %gym.weekend.close(),
            "gym configured"
        );
    }

    let fetch_policy = RetryPolicy::new(FETCH_ATTEMPTS, FETCH_RETRY_INITIAL, FETCH_RETRY_MAX)?;
    let worker = Worker {
        database: &database,
        fetch_policy,
        cycle_budget: Duration::from_secs(config.refresh.data_fetch_interval_secs)
            .saturating_sub(CYCLE_HEADROOM)
            .max(Duration::from_secs(1)),
    };

    let mut alerts = alerts;
    tracing::info!(
        alert_topic = config.notifications.ntfy_topic.is_some(),
        control_topic = config.notifications.control_topic.is_some(),
        alert_gym = %primary.key,
        "alerts configured"
    );

    fetch_loop(
        &worker,
        &mut gyms,
        (&mut alerts, primary.id),
        config.refresh.data_fetch_interval_secs,
        shutdown.as_mut(),
    )
    .await;

    tracing::info!("closing database pool");
    database.close().await;
    tracing::info!("daemon stopped");
    Ok(())
}

/// What every fetch cycle shares, borrowed for the daemon's lifetime.
struct Worker<'a> {
    database: &'a Database,
    fetch_policy: RetryPolicy,
    cycle_budget: Duration,
}

/// Runs fetch cycles aligned to full minutes until `shutdown` completes.
async fn fetch_loop(
    worker: &Worker<'_>,
    gyms: &mut [Gym],
    (alerts, alert_gym): (&mut AlertService, GymId),
    interval_secs: u64,
    mut shutdown: std::pin::Pin<&mut impl std::future::Future<Output = ()>>,
) {
    tokio::select! {
        () = wait_for_minute_alignment() => {}
        () = &mut shutdown => {
            tracing::info!("shutdown requested during startup alignment");
            return;
        }
    }
    tracing::info!(interval_secs, gyms = gyms.len(), "starting fetch loop");

    let mut interval = new_interval(interval_secs);
    let mut iteration_count: u64 = 0;
    let mut schema_reported = false;

    loop {
        tokio::select! {
            _ = interval.tick() => {}
            () = &mut shutdown => {
                tracing::info!("shutdown requested");
                return;
            }
        }
        iteration_count += 1;

        if iteration_count.is_multiple_of(ALIGNMENT_CHECK_ITERATIONS) && realign_if_drifted().await
        {
            interval = new_interval(interval_secs);
            interval.tick().await;
        }

        if upkeep::schema_check_due(iteration_count, any_open(gyms, chrono::Utc::now())) {
            upkeep::check_schema(worker.database, alerts, &mut schema_reported).await;
        }

        // The slot is fixed when the tick fires, so retries store the reading
        // in the minute it belongs to.
        let slot = minute_slot(chrono::Utc::now());

        // Phone commands are handled even while the gym is closed, so alerts
        // can be armed ahead of time.
        tokio::select! {
            result = alerts.process_commands(worker.database, chrono::Utc::now()) => {
                if let Err(e) = result {
                    tracing::warn!(error = %e, "failed to process phone commands");
                }
            }
            () = &mut shutdown => {
                tracing::info!("shutdown requested");
                return;
            }
        }

        // A gym's nightly repair runs while it is closed, so the repairs
        // come before the closed check.
        tokio::select! {
            () = upkeep::run_repairs(worker.database, gyms) => {}
            () = &mut shutdown => {
                tracing::info!("shutdown requested during upkeep");
                return;
            }
        }

        let open: Vec<_> = gyms
            .iter()
            .filter(|gym| gym.schedule.is_open(&slot))
            .map(|gym| gym.client.clone())
            .collect();
        if open.is_empty() {
            tracing::debug!(%slot, "every gym is closed, skipping fetch");
            continue;
        }

        let (outcomes, stop) = run_cycles(worker, open, slot, shutdown.as_mut()).await;
        let recorded = record_outcomes(gyms, &outcomes, slot, alert_gym);
        if stop {
            return;
        }
        for (name, event) in &recorded.health {
            tokio::select! {
                () = alerts.publish_gym_health(name, event) => {}
                () = &mut shutdown => {
                    tracing::info!("shutdown requested");
                    return;
                }
            }
        }

        if let Some(percentage) = recorded.alert_reading {
            tokio::select! {
                result = alerts.process_reading(worker.database, percentage, slot) => {
                    if let Err(e) = result {
                        tracing::warn!(error = %e, "failed to evaluate alert");
                    }
                }
                () = &mut shutdown => {
                    tracing::info!("shutdown requested");
                    return;
                }
            }
        }
    }
}

/// Completes on Ctrl-C or, on Unix, SIGTERM (sent by `docker stop`).
async fn shutdown_signal() {
    let ctrl_c = async {
        if let Err(e) = tokio::signal::ctrl_c().await {
            tracing::error!(error = %e, "failed to listen for Ctrl-C");
            std::future::pending::<()>().await;
        }
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut signal) => {
                signal.recv().await;
            }
            Err(e) => {
                tracing::error!(error = %e, "failed to listen for SIGTERM");
                std::future::pending::<()>().await;
            }
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        () = ctrl_c => tracing::info!("received Ctrl-C"),
        () = terminate => tracing::info!("received SIGTERM"),
    }
}
