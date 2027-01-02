use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Clone, Serialize, Deserialize, Debug)]
#[serde(default)]
pub struct DefaultGameSettings {
    /// Users that are eligible for all permissions
    pub super_users: Vec<String>,
    pub spawn_location: (f64, f64, f64),
    pub enable_test_snow_timer: bool,
    /// Use the experimental AI-authored mapgen from `perovskite_ai_mapgen` instead of the default handwritten mapgen.
    /// Not fully ready, but looks cool already.
    ///
    /// Note that this feature was essentially written by Gemini Neon from a fairly vague prompt (write a new mapgen, consider
    /// a geologically informed structure), so it represents agent-driven initiative rather than human design. If you feel
    /// strongly about ensuring human creative control over all aspects of the game you play, you should leave this set to false.
    pub use_ai_mapgen: bool,
    /// Whether to use creative mode.
    /// The inventory provides infinite items in this mode. This is highly recommended because non-creative is missing most of
    /// its crafting recipes.
    pub creative_mode: bool,
}

pub const SETTINGS_FILENAME: &str = "settings.ron";

impl Default for DefaultGameSettings {
    fn default() -> Self {
        Self {
            super_users: Vec::new(),
            // arbitrary, and not always meaningful
            // todo ask the mapgen?
            spawn_location: (5.0, 100.0, 5.0),
            enable_test_snow_timer: false,
            use_ai_mapgen: false,
            creative_mode: true,
        }
    }
}

pub(crate) fn load(data_dir: &Path) -> Result<DefaultGameSettings> {
    let config_file = data_dir.join(SETTINGS_FILENAME);
    log::info!("Loading settings from {}", config_file.display());
    if !config_file.exists() {
        log::info!("No settings found; using defaults");
        return Ok(Default::default());
    }
    let config =
        ron::from_str::<DefaultGameSettings>(&std::fs::read_to_string(&config_file)?).unwrap();
    log::info!("Loaded settings from {}", config_file.display());
    Ok(config)
}
