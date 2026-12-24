//! The forecaster: runs the forecasting suite for every configured gym
//! against the shared database, on a machine strong enough for it. It
//! publishes every model's forecast every quarter hour while a gym is open,
//! logs the default forecast every full hour, and refits and benchmarks
//! every model after each gym's closing, one gym at a time. Once per gym,
//! while no history is stored (or with `--backfill`), it backfills the
//! default forecast of every past day as it would have been made.
//! Readings come from the daemon, which also migrates the database.

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod args;
mod forecasts;
mod gyms;
mod lease;
mod logging;
mod progress;
mod status;

use std::{sync::Arc, time::Duration};

use anyhow::{Context, Result, bail};
use chrono::Utc;
use hardy_core::{
    config::AppConfig,
    db::{Database, Migrations, SchemaStatus, minute_slot},
};
use hardy_ml::{progress::Progress, service::ForecastService};
use indicatif::MultiProgress;

use crate::{
    gyms::{Forecasters, GymForecaster},
    progress::{GymProgress, Terminal},
};

/// How long to wait before checking the schema again while the daemon has
/// not migrated the database yet.
const SCHEMA_RETRY: Duration = Duration::from_secs(60);

fn main() -> Result<()> {
    let args = args::parse(std::env::args().skip(1))?;
    let terminal = Arc::new(Terminal::new(MultiProgress::new()));
    let _log_guard = logging::setup_logging(args.options.console, terminal.log_writer());
    let config = AppConfig::load().context("Failed to load configuration")?;
    let runtime = tokio::runtime::Runtime::new().context("Failed to create tokio runtime")?;
    let result = runtime.block_on(run(&config, &terminal, args.backfill));
    terminal.close();
    // A nightly run may still be computing on a blocking thread; it has
    // stored nothing yet and reruns at the next start.
    runtime.shutdown_background();
    if let Err(e) = &result {
        tracing::error!(error = %format!("{e:#}"), "forecaster stopped");
    }
    result
}

async fn run(config: &AppConfig, terminal: &Arc<Terminal>, backfill: bool) -> Result<()> {
    let shutdown = shutdown_signal();
    tokio::pin!(shutdown);

    terminal.status("connecting to the database…".to_string());
    let database = Database::connect(&config.database, Migrations::Verify)
        .await
        .context("Failed to connect to the database")?;
    if !wait_for_schema(&database, terminal, shutdown.as_mut()).await? {
        return Ok(());
    }
    let holder = lease::holder_id(Utc::now());
    let Some(lease) = database
        .claim_forecaster_lease(&holder, lease::STALE_AFTER)
        .await?
    else {
        bail!(
            "another hardy-forecaster is already running against this database (one that crashed \
             frees it within 5 minutes)"
        );
    };
    let mut keeper = lease::Keeper::new(Utc::now());
    tracing::info!(holder = lease.holder(), "forecaster lease claimed");

    let timezone = config.schedule.timezone;
    let log_hours = u32::try_from(config.ml.prediction_horizon_hours)
        .context("ml.prediction_horizon_hours out of range")?;
    let mut gyms = Vec::with_capacity(config.gyms.len());
    for gym in &config.gyms {
        terminal.status(format!("loading the stored models of {}…", gym.name));
        let schedule = gym.schedule(timezone);
        let progress: Arc<dyn Progress> = Arc::new(GymProgress::new(&gym.name, terminal.clone()));
        let mut service =
            ForecastService::new(&config.ml, gym.id, schedule.clone()).with_progress(progress);
        if let Err(e) = service.load(&database).await {
            tracing::warn!(
                gym = %gym.key,
                error = %format!("{e:#}"),
                "could not read the stored forecast models"
            );
        }
        gyms.push(GymForecaster::new(
            gym.key.clone(),
            gym.name.clone(),
            schedule,
            service,
        ));
    }
    let mut forecasters = Forecasters::new(gyms);
    tracing::info!(gyms = config.gyms.len(), "forecaster started");

    // Fresh forecasts at once rather than at the next quarter hour.
    terminal.status("publishing forecasts…".to_string());
    forecasters
        .publish(&database, minute_slot(Utc::now()), log_hours, true)
        .await;
    for gym in &config.gyms {
        match database.has_forecast_history(gym.id).await {
            Ok(stored) if backfill || !stored => forecasters.queue_backfill(gym.id),
            Ok(_) => {}
            Err(e) => tracing::warn!(
                gym = %gym.key,
                error = %format!("{e:#}"),
                "could not check the forecast history"
            ),
        }
    }
    loop {
        // After the tick, so a run that just started shows at once.
        terminal.status(status::line(&forecasters, timezone, Utc::now()));
        tokio::select! {
            () = sleep_until_next_minute() => {}
            () = &mut shutdown => break,
        }
        let now = Utc::now();
        let renewal = database.renew_forecaster_lease(&lease).await.map_err(|e| {
            tracing::warn!(error = %format!("{e:#}"), "could not renew the forecaster lease");
        });
        if let Err(lost) = keeper.renewed(now, renewal) {
            // SAFETY: the lease is gone or may be, so another forecaster can
            // be running; stopping keeps them from both publishing.
            bail!("stopping: {}", lost.reason());
        }
        let was_busy = forecasters.activity().is_some();
        forecasters.tick(&database, now).await;
        if was_busy && forecasters.activity().is_none() {
            terminal.clear_run();
        }
        forecasters
            .publish(&database, minute_slot(now), log_hours, false)
            .await;
    }
    tracing::info!("forecaster stopped");
    if let Err(e) = database.release_forecaster_lease(lease).await {
        tracing::warn!(error = %format!("{e:#}"), "could not release the forecaster lease");
    }
    database.close().await;
    Ok(())
}

/// Waits until the database schema matches this build; `false` if
/// shutdown came first. A newer schema is an error: update the forecaster.
async fn wait_for_schema(
    database: &Database,
    terminal: &Terminal,
    mut shutdown: std::pin::Pin<&mut impl std::future::Future<Output = ()>>,
) -> Result<bool> {
    loop {
        match database.schema_status().await? {
            SchemaStatus::Current => return Ok(true),
            SchemaStatus::DbNewer { db, app } => {
                bail!("the database schema ({db}) is newer than this forecaster ({app}); update it")
            }
            SchemaStatus::DbOlder { db, app } => {
                tracing::warn!(?db, app, "waiting for the daemon to migrate the database");
                terminal.status("waiting for the daemon to migrate the database…".to_string());
                tokio::select! {
                    () = tokio::time::sleep(SCHEMA_RETRY) => {}
                    () = &mut shutdown => return Ok(false),
                }
            }
        }
    }
}

async fn sleep_until_next_minute() {
    let into_minute = Utc::now().timestamp().rem_euclid(60);
    let wait = u64::try_from(60 - into_minute).unwrap_or(60);
    tokio::time::sleep(Duration::from_secs(wait)).await;
}

/// Completes on Ctrl-C or, on Unix, SIGTERM.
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
