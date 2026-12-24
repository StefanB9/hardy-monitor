//! Integration tests for `AlertService`: phone commands and alert delivery
//! against a real database and a mocked ntfy server.
#![allow(clippy::float_cmp)]

mod common;

use anyhow::{Context, Result};
use chrono::{DateTime, TimeDelta, TimeZone, Utc};
use hardy_core::{
    GymId, GymSchedule,
    alert::{AlertDuration, AlertService, AlertSettings, SettingsSource},
    config::{NetworkConfig, NotificationConfig, default_gyms},
    health::{HEALTH_TITLE, HealthEvent},
};
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{body_string_contains, header, method, path, query_param},
};

/// Monday 2024-06-17 at `h:mi` CEST, as UTC.
fn local(h: u32, mi: u32) -> Result<DateTime<Utc>> {
    Ok(chrono_tz::Europe::Berlin
        .with_ymd_and_hms(2024, 6, 17, h, mi, 0)
        .single()
        .context("unambiguous local time")?
        .with_timezone(&Utc))
}

fn config(server: &MockServer, control: bool) -> NotificationConfig {
    NotificationConfig {
        ntfy_topic: Some("alerts".to_string()),
        ntfy_server: server.uri(),
        control_topic: control.then(|| "ctl".to_string()),
        cooldown_secs: 0,
        opening_grace_minutes: 60,
        ..NotificationConfig::default()
    }
}

fn service(server: &MockServer, control: bool, now: DateTime<Utc>) -> Result<AlertService> {
    AlertService::new(
        &default_gyms(),
        chrono_tz::Europe::Berlin,
        &config(server, control),
        &NetworkConfig::default(),
        now,
    )
    .context("alert service should build")
}

fn ndjson(messages: &[(&str, &str)]) -> String {
    messages
        .iter()
        .map(|(id, text)| {
            format!(r#"{{"id":"{id}","time":1718611200,"event":"message","topic":"ctl","message":"{text}"}}"#)
        })
        .collect::<Vec<_>>()
        .join("\n")
}

async fn mock_poll(server: &MockServer, since: &str, messages: &[(&str, &str)]) {
    Mock::given(method("GET"))
        .and(path("/ctl/json"))
        .and(query_param("since", since))
        .respond_with(ResponseTemplate::new(200).set_body_string(ndjson(messages)))
        .expect(1)
        .mount(server)
        .await;
}

#[tokio::test]
async fn test_alert_service_on_command_arms_and_replies() -> Result<()> {
    let tdb = common::TestDatabase::new().await?;
    let server = MockServer::start().await;
    let start = local(10, 0)?;
    mock_poll(
        &server,
        &start.timestamp().to_string(),
        &[("m1", "on ffb 25 2h")],
    )
    .await;
    Mock::given(method("POST"))
        .and(path("/alerts"))
        .and(body_string_contains(
            "Fürstenfeldbruck: On below 25% until 12:01",
        ))
        .respond_with(ResponseTemplate::new(200))
        .expect(1)
        .mount(&server)
        .await;

    let mut svc = service(&server, true, start)?;
    let applied = svc
        .process_commands(&tdb.db, local(10, 1)?)
        .await
        .context("commands processed")?;
    assert_eq!(applied, 1);

    let settings = tdb.db.get_alert_settings(common::GYM).await?;
    assert!(settings.is_active(local(12, 0)?));
    assert!(!settings.is_active(local(12, 1)?));
    assert_eq!(settings.threshold_percent(), 25.0);
    assert_eq!(settings.updated_by(), SettingsSource::Phone);

    tdb.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_alert_service_off_and_status_commands() -> Result<()> {
    let tdb = common::TestDatabase::new().await?;
    let server = MockServer::start().await;
    let start = local(10, 0)?;
    let armed = AlertSettings::armed(
        40.0,
        AlertDuration::Always,
        start,
        &GymSchedule::default(),
        SettingsSource::Gui,
    )?;
    tdb.db.save_alert_settings(common::GYM, &armed).await?;

    mock_poll(
        &server,
        &start.timestamp().to_string(),
        &[("m1", "status ffb"), ("m2", "off ffb")],
    )
    .await;
    Mock::given(method("POST"))
        .and(body_string_contains(
            "Fürstenfeldbruck: On below 40% (no expiry)",
        ))
        .respond_with(ResponseTemplate::new(200))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(body_string_contains(
            "Fürstenfeldbruck: Off (threshold 40%)",
        ))
        .respond_with(ResponseTemplate::new(200))
        .expect(1)
        .mount(&server)
        .await;

    let mut svc = service(&server, true, start)?;
    assert_eq!(svc.process_commands(&tdb.db, local(10, 1)?).await?, 2);
    assert!(!tdb.db.get_alert_settings(common::GYM).await?.enabled());

    tdb.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_alert_service_invalid_command_replies_usage_and_keeps_settings() -> Result<()> {
    let tdb = common::TestDatabase::new().await?;
    let server = MockServer::start().await;
    let start = local(10, 0)?;
    mock_poll(
        &server,
        &start.timestamp().to_string(),
        &[("m1", "turn it on")],
    )
    .await;
    Mock::given(method("POST"))
        .and(body_string_contains("Commands:"))
        .respond_with(ResponseTemplate::new(200))
        .expect(1)
        .mount(&server)
        .await;

    let before = tdb.db.get_alert_settings(common::GYM).await?;
    let mut svc = service(&server, true, start)?;
    assert_eq!(svc.process_commands(&tdb.db, local(10, 1)?).await?, 0);
    assert_eq!(tdb.db.get_alert_settings(common::GYM).await?, before);

    tdb.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_alert_service_polls_from_last_seen_message() -> Result<()> {
    let tdb = common::TestDatabase::new().await?;
    let server = MockServer::start().await;
    let start = local(10, 0)?;
    mock_poll(&server, &start.timestamp().to_string(), &[("m1", "status")]).await;
    mock_poll(&server, "m1", &[]).await;
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200))
        .mount(&server)
        .await;

    let mut svc = service(&server, true, start)?;
    svc.process_commands(&tdb.db, local(10, 1)?).await?;
    svc.process_commands(&tdb.db, local(10, 2)?).await?;

    tdb.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_alert_service_without_control_topic_does_not_poll() -> Result<()> {
    let tdb = common::TestDatabase::new().await?;
    let server = MockServer::start().await;

    let mut svc = service(&server, false, local(10, 0)?)?;
    assert_eq!(svc.process_commands(&tdb.db, local(10, 1)?).await?, 0);
    assert!(
        server
            .received_requests()
            .await
            .unwrap_or_default()
            .is_empty()
    );

    tdb.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_alert_service_publishes_alert_once_per_dip() -> Result<()> {
    let tdb = common::TestDatabase::new().await?;
    let server = MockServer::start().await;
    let armed = AlertSettings::armed(
        30.0,
        AlertDuration::UntilClosing,
        local(9, 0)?,
        &GymSchedule::default(),
        SettingsSource::Gui,
    )?;
    tdb.db.save_alert_settings(common::GYM, &armed).await?;
    Mock::given(method("POST"))
        .and(path("/alerts"))
        .and(body_string_contains(
            "Fürstenfeldbruck: Quiet now: 20% (below 30%)",
        ))
        .respond_with(ResponseTemplate::new(200))
        .expect(1)
        .mount(&server)
        .await;

    let mut svc = service(&server, false, local(9, 0)?)?;
    let now = local(10, 0)?;
    assert!(
        svc.process_reading(&tdb.db, common::GYM, 45.0, now)
            .await?
            .is_none()
    );
    assert!(
        svc.process_reading(&tdb.db, common::GYM, 20.0, now + TimeDelta::minutes(1))
            .await?
            .is_some()
    );
    assert!(
        svc.process_reading(&tdb.db, common::GYM, 18.0, now + TimeDelta::minutes(2))
            .await?
            .is_none()
    );

    tdb.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_alert_service_no_alert_when_disarmed() -> Result<()> {
    let tdb = common::TestDatabase::new().await?;
    let server = MockServer::start().await;

    let mut svc = service(&server, false, local(9, 0)?)?;
    assert!(
        svc.process_reading(&tdb.db, common::GYM, 1.0, local(12, 0)?)
            .await?
            .is_none()
    );
    assert!(
        server
            .received_requests()
            .await
            .unwrap_or_default()
            .is_empty()
    );

    tdb.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_alert_service_names_the_gym_in_its_health_events() -> Result<()> {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/alerts"))
        .and(header("Title", HEALTH_TITLE))
        .and(body_string_contains(
            "Gauting: No readings stored since 20:39",
        ))
        .respond_with(ResponseTemplate::new(200))
        .expect(1)
        .mount(&server)
        .await;

    let svc = service(&server, false, local(20, 0)?)?;
    svc.publish_gym_health(
        "Gauting",
        &HealthEvent::Down {
            since: local(20, 39)?,
            reason: "insert failed".to_string(),
        },
    )
    .await;
    Ok(())
}

#[tokio::test]
async fn test_alert_service_publishes_health_events_in_gym_time() -> Result<()> {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/alerts"))
        .and(header("Title", HEALTH_TITLE))
        .and(body_string_contains("No readings stored since 20:39"))
        .respond_with(ResponseTemplate::new(200))
        .expect(1)
        .mount(&server)
        .await;

    let svc = service(&server, false, local(20, 0)?)?;
    svc.publish_health(&HealthEvent::Down {
        since: local(20, 39)?,
        reason: "insert failed".to_string(),
    })
    .await;
    Ok(())
}

/// Gauting, id 4.
fn gauting() -> Result<GymId> {
    GymId::new(4).context("Gauting's id")
}

async fn mock_reply(server: &MockServer, text: &str) {
    Mock::given(method("POST"))
        .and(path("/alerts"))
        .and(body_string_contains(text))
        .respond_with(ResponseTemplate::new(200))
        .expect(1)
        .mount(server)
        .await;
}

#[tokio::test]
async fn test_alert_service_on_all_arms_every_gym() -> Result<()> {
    let tdb = common::TestDatabase::new().await?;
    let server = MockServer::start().await;
    let start = local(10, 0)?;
    mock_poll(
        &server,
        &start.timestamp().to_string(),
        &[("m1", "on all 30 always")],
    )
    .await;
    mock_reply(
        &server,
        "Greifenberg: On below 30% (no expiry)\nLandsberg: On below 30% (no expiry)",
    )
    .await;

    let mut svc = service(&server, true, start)?;
    assert_eq!(svc.process_commands(&tdb.db, local(10, 1)?).await?, 1);
    for gym in default_gyms() {
        let settings = tdb.db.get_alert_settings(gym.id).await?;
        assert!(settings.is_active(local(23, 0)?), "{} armed", gym.key);
        assert_eq!(settings.threshold_percent(), 30.0);
    }

    tdb.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_alert_service_status_without_gym_lists_every_gym() -> Result<()> {
    let tdb = common::TestDatabase::new().await?;
    let server = MockServer::start().await;
    let start = local(10, 0)?;
    let armed = AlertSettings::armed(
        40.0,
        AlertDuration::Always,
        start,
        &GymSchedule::default(),
        SettingsSource::Gui,
    )?;
    tdb.db.save_alert_settings(gauting()?, &armed).await?;
    mock_poll(&server, &start.timestamp().to_string(), &[("m1", "status")]).await;
    mock_reply(
        &server,
        "Gauting: On below 40% (no expiry)\nFFB \"The Gym\": Off",
    )
    .await;

    let mut svc = service(&server, true, start)?;
    assert_eq!(svc.process_commands(&tdb.db, local(10, 1)?).await?, 1);
    let replies = server.received_requests().await.unwrap_or_default();
    let reply = replies
        .iter()
        .find(|r| r.method.as_str() == "POST")
        .context("a reply")?;
    let text = String::from_utf8(reply.body.clone())?;
    assert_eq!(text.lines().count(), 6, "one line per gym: {text}");

    tdb.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_alert_service_on_thegym_until_closing_means_midnight() -> Result<()> {
    let tdb = common::TestDatabase::new().await?;
    let server = MockServer::start().await;
    let start = local(10, 0)?;
    mock_poll(
        &server,
        &start.timestamp().to_string(),
        &[("m1", "on thegym 30 closing")],
    )
    .await;
    mock_reply(&server, "FFB \"The Gym\": On below 30% until 00:00").await;

    let mut svc = service(&server, true, start)?;
    assert_eq!(svc.process_commands(&tdb.db, local(10, 1)?).await?, 1);
    let the_gym = GymId::new(5)?;
    assert!(
        tdb.db
            .get_alert_settings(the_gym)
            .await?
            .is_active(local(23, 59)?)
    );
    assert!(!tdb.db.get_alert_settings(common::GYM).await?.enabled());

    tdb.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_alert_service_commands_without_a_known_gym_reply_with_the_keys() -> Result<()> {
    let tdb = common::TestDatabase::new().await?;
    let server = MockServer::start().await;
    let start = local(10, 0)?;
    mock_poll(
        &server,
        &start.timestamp().to_string(),
        &[("m1", "on 25"), ("m2", "off nowhere")],
    )
    .await;
    Mock::given(method("POST"))
        .and(body_string_contains("Gyms: greifenberg, landsberg, ffb"))
        .respond_with(ResponseTemplate::new(200))
        .expect(2)
        .mount(&server)
        .await;

    let mut svc = service(&server, true, start)?;
    assert_eq!(svc.process_commands(&tdb.db, local(10, 1)?).await?, 0);

    tdb.cleanup().await;
    Ok(())
}

#[tokio::test]
async fn test_alert_service_tracks_each_gyms_dip_separately() -> Result<()> {
    let tdb = common::TestDatabase::new().await?;
    let server = MockServer::start().await;
    let armed = AlertSettings::armed(
        30.0,
        AlertDuration::Always,
        local(9, 0)?,
        &GymSchedule::default(),
        SettingsSource::Gui,
    )?;
    tdb.db.save_alert_settings(common::GYM, &armed).await?;
    tdb.db.save_alert_settings(gauting()?, &armed).await?;
    mock_reply(&server, "Fürstenfeldbruck: Quiet now: 20%").await;
    mock_reply(&server, "Gauting: Quiet now: 25%").await;

    let mut svc = service(&server, false, local(9, 0)?)?;
    let now = local(10, 0)?;
    assert!(
        svc.process_reading(&tdb.db, common::GYM, 20.0, now)
            .await?
            .is_some()
    );
    assert!(
        svc.process_reading(&tdb.db, gauting()?, 25.0, now)
            .await?
            .is_some()
    );
    assert!(
        svc.process_reading(&tdb.db, gauting()?, 24.0, now + TimeDelta::minutes(1))
            .await?
            .is_none(),
        "still the same dip at Gauting"
    );

    tdb.cleanup().await;
    Ok(())
}
