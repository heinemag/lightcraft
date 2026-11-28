//! AI deblur: recover photos softened by missed focus, camera shake or subject motion.
//!
//! Runs Restormer ([`restormer`]) in pure Rust on candle: on the GPU through Metal on macOS,
//! on the CPU elsewhere. Two released checkpoints (MIT, swz30/Restormer v1.0) are used, one per
//! [`Mode`]; they are not part of LightCraft and are downloaded only when the user asks
//! ([`fetch`]). Without them every other feature works and AI deblur reports that the model is
//! not installed.
//!
//! [`Deblur::run`] restores an sRGB-encoded RGB image in overlapping tiles. Telephoto softness on
//! a 20+ MP sensor is wider than the blur the networks saw in training, so by default the network
//! runs on a copy reduced by [`Params::scale`] and only the detail it recovers is added back at
//! full size (this is also faster by the square of the scale).
#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

#[cfg(not(target_arch = "wasm32"))]
pub mod fetch;
#[cfg(not(target_arch = "wasm32"))]
#[cfg(target_os = "macos")]
mod metal_dw;
mod restormer;
pub mod tiles;

#[cfg(not(target_arch = "wasm32"))]
pub use restormer::{Config, Restormer};

/// What kind of blur to remove.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    /// Missed focus (the defocus checkpoint).
    Focus,
    /// Camera shake and subject motion (the motion checkpoint).
    Motion,
    /// Focus, then motion.
    Both,
}

impl Mode {
    pub fn id(self) -> &'static str {
        match self {
            Mode::Focus => "focus",
            Mode::Motion => "motion",
            Mode::Both => "both",
        }
    }

    pub fn from_id(s: &str) -> Option<Self> {
        match s {
            "focus" => Some(Mode::Focus),
            "motion" => Some(Mode::Motion),
            "both" => Some(Mode::Both),
            _ => None,
        }
    }
}

/// How to run the network over a photo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Params {
    pub mode: Mode,
    /// Work scale: 1 = full size; 2 (default) suits telephoto softness; 3–4 very soft photos.
    pub scale: usize,
    /// Tile edge in network pixels (a multiple of 8).
    pub tile: usize,
    /// Tile overlap in network pixels.
    pub overlap: usize,
}

impl Default for Params {
    fn default() -> Self {
        Self { mode: Mode::Focus, scale: 2, tile: 512, overlap: 48 }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("AI deblur model: {0}")]
    Model(String),
    #[error("AI deblur was cancelled")]
    Cancelled,
    #[cfg(not(target_arch = "wasm32"))]
    #[error("AI deblur: {0}")]
    Candle(#[from] candle_core::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

#[cfg(not(target_arch = "wasm32"))]
mod native;
#[cfg(not(target_arch = "wasm32"))]
pub use native::{Deblur, best_device, device_name};
