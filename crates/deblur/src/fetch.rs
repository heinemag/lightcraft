//! Downloading the deblur checkpoints, only when the user asks. The downloader (mirrors,
//! resuming, size and SHA-256 checks) is `lightcraft-fetch`.
//!
//! The files are the official Restormer v1.0 release assets (MIT), pinned to the exact bytes
//! checked on 2026-11-27.

pub use lightcraft_fetch::*;

use std::path::Path;

use crate::Mode;

/// File name of the defocus (missed focus) checkpoint.
pub const FOCUS_FILE: &str = "single_image_defocus_deblurring.pth";
/// File name of the motion (shake and subject motion) checkpoint.
pub const MOTION_FILE: &str = "motion_deblurring.pth";

const SIZE: u64 = 104_700_429;

pub const FOCUS: FileSpec<'static> =
    FileSpec { name: FOCUS_FILE, size: Some(SIZE), sha256: Some("7dce451f33f8f5e0faf7c4e3996e5dcc1bd425ecd1ada99b0f9750e490fd4c9e"), max: SIZE };

pub const MOTION: FileSpec<'static> =
    FileSpec { name: MOTION_FILE, size: Some(SIZE), sha256: Some("194e38fb5b607c9dc5a5b3e08e65b2e79ee2bf0ef5048e0612f6b2ff2f79da31"), max: SIZE };

/// The checkpoints a mode needs.
pub fn files(mode: Mode) -> &'static [FileSpec<'static>] {
    match mode {
        Mode::Focus => std::slice::from_ref(&FOCUS),
        Mode::Motion => std::slice::from_ref(&MOTION),
        Mode::Both => &[FOCUS, MOTION],
    }
}

/// Every checkpoint.
pub const ALL: &[FileSpec<'static>] = &[FOCUS, MOTION];

/// The official release; file `f` is at `<base>/<f>`.
pub const DEFAULT_MIRRORS: &[&str] = &["https://github.com/swz30/Restormer/releases/download/v1.0"];

/// Environment variable with extra mirrors, tried before the default.
pub const MIRRORS_ENV: &str = "LIGHTCRAFT_DEBLUR_MIRRORS";

/// The mirrors to try, in order: the environment variable's, the mirrors file's, the default.
pub fn mirrors(env: Option<&str>, file: Option<&Path>) -> Vec<String> {
    lightcraft_fetch::mirrors(env, file, DEFAULT_MIRRORS)
}
