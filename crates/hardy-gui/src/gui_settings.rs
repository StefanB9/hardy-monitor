//! The GUI's remembered choices: the selected gym, kept in `gui.json` next
//! to the user `config.toml` (per computer).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use hardy_core::{GymId, config::GymConfig};
use serde::{Deserialize, Serialize};

/// What the GUI remembers between starts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct GuiSettings {
    /// The gym chosen last.
    pub(crate) gym: Option<GymId>,
}

impl GuiSettings {
    /// The gym to open on: the remembered one while it is still
    /// configured, else none (the overview opens).
    pub(crate) fn start_gym(self, gyms: &[GymConfig]) -> Option<GymId> {
        self.gym.filter(|id| gyms.iter().any(|gym| gym.id == *id))
    }
}

/// `gui.json` in the user config directory (`None` if the OS has none).
pub(crate) fn default_path() -> Option<PathBuf> {
    dirs::config_dir().map(|dir| dir.join("hardy-monitor").join("gui.json"))
}

/// The settings in `path`; defaults if the file is missing or unreadable.
pub(crate) fn load(path: &Path) -> GuiSettings {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return GuiSettings::default(),
        Err(e) => {
            tracing::warn!(path = %path.display(), "GUI settings unreadable, using defaults: {e}");
            return GuiSettings::default();
        }
    };
    serde_json::from_str(&text).unwrap_or_else(|e| {
        tracing::warn!(path = %path.display(), "GUI settings invalid, using defaults: {e}");
        GuiSettings::default()
    })
}

/// Writes `settings` to `path`, creating its directory.
pub(crate) fn save(path: &Path, settings: GuiSettings) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("Failed to create {}", dir.display()))?;
    }
    let json = serde_json::to_string_pretty(&settings).context("Failed to encode GUI settings")?;
    std::fs::write(path, json).with_context(|| format!("Failed to write {}", path.display()))
}

#[cfg(test)]
mod tests {
    use anyhow::{Context, Result};
    use hardy_core::config::default_gyms;

    use super::*;

    /// A fresh, empty directory for one test.
    fn temp_dir(name: &str) -> Result<std::path::PathBuf> {
        let dir =
            std::env::temp_dir().join(format!("hardy-gui-settings-{name}-{}", std::process::id()));
        if dir.exists() {
            std::fs::remove_dir_all(&dir).context("clear temp dir")?;
        }
        Ok(dir)
    }

    #[test]
    fn test_gui_settings_survive_a_save_and_load() -> Result<()> {
        let path = temp_dir("roundtrip")?.join("nested").join("gui.json");
        let settings = GuiSettings {
            gym: Some(GymId::new(6)?),
        };
        save(&path, settings)?;
        assert_eq!(load(&path), settings);
        Ok(())
    }

    #[test]
    fn test_missing_or_broken_gui_settings_give_defaults() -> Result<()> {
        let dir = temp_dir("broken")?;
        assert_eq!(load(&dir.join("gui.json")), GuiSettings::default());
        std::fs::create_dir_all(&dir).context("create dir")?;
        let path = dir.join("gui.json");
        std::fs::write(&path, "{ not json").context("write")?;
        assert_eq!(load(&path), GuiSettings::default());
        std::fs::write(&path, r#"{"gym": 0}"#).context("write")?;
        assert_eq!(load(&path), GuiSettings::default());
        Ok(())
    }

    #[test]
    fn test_start_gym_is_the_remembered_gym_while_configured() -> Result<()> {
        let gyms = default_gyms();
        let germering = GymId::new(6)?;
        let remembered = |gym| GuiSettings { gym: Some(gym) };
        assert_eq!(remembered(germering).start_gym(&gyms), Some(germering));
        // Gone from the config, or never chosen: the overview opens.
        assert_eq!(remembered(GymId::new(42)?).start_gym(&gyms), None);
        assert_eq!(GuiSettings::default().start_gym(&gyms), None);
        Ok(())
    }
}
