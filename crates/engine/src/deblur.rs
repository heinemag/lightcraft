//! AI Deblur, the engine's side: the optional Restormer checkpoints (where they live, downloading them), and the
//! render step that mixes the deblurred picture into a photo by the AI Deblur amount (`enhance.deblur`).
//!
//! The network runs on the decoded source picture (linear Rec.2020), before any develop step, so every slider
//! applies on top of the recovered detail just as it would on a sharper photo. It is trained on sRGB-encoded
//! pictures, so the source is encoded with the sRGB transfer curve for it and only the *detail it adds* is decoded
//! and added back to the linear picture: highlights above white and the colours of the photo stay its own.
//!
//! The deblurred picture is kept in memory for the last few sources ([`MAX_CACHED_BYTES`]), so dragging any other
//! slider never runs the network again. Without the checkpoints (or in a build without the `deblur` feature) a
//! render is the plain picture, and [`status`] says why.

use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};

use lightcraft_develop::DevelopSettings;
use lightcraft_raster::Rgb32f;

/// Whether this build can run AI Deblur.
pub const AVAILABLE: bool = cfg!(all(feature = "deblur", not(target_arch = "wasm32")));

/// Where the checkpoints are kept: `$LIGHTCRAFT_DEBLUR_DIR` if set, else `<config>/models/deblur`.
pub fn model_dir() -> Option<PathBuf> {
    std::env::var_os("LIGHTCRAFT_DEBLUR_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| crate::config::config_dir().map(|d| d.join("models").join("deblur")))
}

/// Deblurred pictures kept for reuse, in bytes (a 24 MP export source is about 290 MB).
pub const MAX_CACHED_BYTES: usize = 900 << 20;

/// The last run, for [`status`].
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct LastRun {
    pub mode: String,
    pub width: usize,
    pub height: usize,
    pub ms: u64,
    pub error: Option<String>,
}

struct Cached {
    source: Arc<Rgb32f>,
    mode: lightcraft_develop::DeblurMode,
    scale: usize,
    deblurred: Arc<Rgb32f>,
    /// The last mix asked for: amount in thousandths, and the picture.
    mix: Option<(u32, Arc<Rgb32f>)>,
}

static CACHE: Mutex<Vec<Cached>> = Mutex::new(Vec::new());
static LAST: Mutex<Option<LastRun>> = Mutex::new(None);

fn bytes(i: &Rgb32f) -> usize {
    i.data.len() * 12
}

/// The picture a render develops: `src` itself when AI Deblur is off, else `src` with the deblurred detail mixed
/// in by the amount. Never fails: when the model is missing or fails, the plain picture is used and [`status`]
/// reports the error.
pub fn apply(src: &Arc<Rgb32f>, settings: &DevelopSettings) -> Arc<Rgb32f> {
    let amount = settings.deblur_amount();
    if !AVAILABLE || amount <= 0.0 || src.width < 16 || src.height < 16 {
        return src.clone();
    }
    let mode = settings.enhance.deblur_mode;
    let scale = settings.enhance.deblur_scale();
    let thousandths = (amount * 1000.0).round().clamp(1.0, 1000.0) as u32;
    {
        let mut cache = CACHE.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(c) = cache.iter_mut().find(|c| Arc::ptr_eq(&c.source, src) && c.mode == mode && c.scale == scale) {
            return mixed(c, thousandths);
        }
    }
    let started = web_time::Instant::now();
    let r = run(src, mode, scale);
    let ms = started.elapsed().as_millis() as u64;
    let error = r.as_ref().err().cloned();
    if let Some(e) = &error {
        log::warn!("AI Deblur: {e}");
    } else {
        log::info!("AI Deblur ({}, scale {scale}) on {} x {} took {ms} ms", mode.id(), src.width, src.height);
    }
    *LAST.lock().unwrap_or_else(PoisonError::into_inner) = Some(LastRun { mode: mode.id().into(), width: src.width, height: src.height, ms, error });
    let Ok(deblurred) = r else { return src.clone() };
    let mut cache = CACHE.lock().unwrap_or_else(PoisonError::into_inner);
    cache.retain(|c| !(Arc::ptr_eq(&c.source, src) && c.mode == mode && c.scale == scale));
    cache.push(Cached { source: src.clone(), mode, scale, deblurred: Arc::new(deblurred), mix: None });
    // drop the oldest until the rest fit (the newest always stays)
    while cache.len() > 1 && cache.iter().map(|c| bytes(&c.deblurred) * 2).sum::<usize>() > MAX_CACHED_BYTES {
        cache.remove(0);
    }
    let last = cache.len() - 1;
    mixed(&mut cache[last], thousandths)
}

fn mixed(c: &mut Cached, thousandths: u32) -> Arc<Rgb32f> {
    if thousandths >= 1000 {
        return c.deblurred.clone();
    }
    if let Some((t, img)) = &c.mix
        && *t == thousandths
    {
        return img.clone();
    }
    let a = thousandths as f32 / 1000.0;
    let mut out = (*c.source).clone();
    for (o, d) in out.data.iter_mut().zip(&c.deblurred.data) {
        for k in 0..3 {
            o[k] += a * (d[k] - o[k]);
        }
    }
    let out = Arc::new(out);
    c.mix = Some((thousandths, out.clone()));
    out
}

fn encode(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.003_130_8 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
}

fn decode(v: f32) -> f32 {
    if v <= 0.040_45 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

#[cfg(all(feature = "deblur", not(target_arch = "wasm32")))]
static MODEL: Mutex<Option<lightcraft_deblur::Deblur>> = Mutex::new(None);

#[cfg(all(feature = "deblur", not(target_arch = "wasm32")))]
fn run(src: &Rgb32f, mode: lightcraft_develop::DeblurMode, scale: usize) -> Result<Rgb32f, String> {
    use lightcraft_deblur::{Deblur, Mode, Params};
    let mode = match mode {
        lightcraft_develop::DeblurMode::Focus => Mode::Focus,
        lightcraft_develop::DeblurMode::Motion => Mode::Motion,
        lightcraft_develop::DeblurMode::Both => Mode::Both,
    };
    let dir = model_dir().ok_or("there is no folder for the AI Deblur model")?;
    if !Deblur::installed(&dir, mode) {
        return Err("the AI Deblur model is not installed (Download it in the Detail panel, or run deblur.model.download)".into());
    }
    let (w, h) = (src.width, src.height);
    let enc: Vec<f32> = src.data.iter().flat_map(|p| p.map(encode)).collect();
    let mut model = MODEL.lock().unwrap_or_else(PoisonError::into_inner);
    let net = model.get_or_insert_with(|| Deblur::new(&dir, lightcraft_deblur::best_device()));
    let params = Params { mode, scale, ..Params::default() };
    let cancel = std::sync::atomic::AtomicBool::new(false);
    let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| net.run(&enc, w, h, &params, &cancel, &mut |_, _| {})))
        .map_err(|_| "the AI Deblur model failed unexpectedly".to_string())?
        .map_err(|e| e.to_string())?;
    drop(model);
    let mut img = src.clone();
    for (i, p) in img.data.iter_mut().enumerate() {
        for k in 0..3 {
            let e = enc[i * 3 + k];
            p[k] += decode(out[i * 3 + k]) - decode(e);
        }
    }
    Ok(img)
}

#[cfg(not(all(feature = "deblur", not(target_arch = "wasm32"))))]
fn run(_: &Rgb32f, _: lightcraft_develop::DeblurMode, _: usize) -> Result<Rgb32f, String> {
    Err("this build has no AI Deblur".into())
}

/// Which checkpoints are installed: (missed focus, motion).
pub fn installed() -> (bool, bool) {
    #[cfg(all(feature = "deblur", not(target_arch = "wasm32")))]
    if let Some(dir) = model_dir() {
        use lightcraft_deblur::fetch::{FOCUS_FILE, MOTION_FILE};
        return (dir.join(FOCUS_FILE).is_file(), dir.join(MOTION_FILE).is_file());
    }
    (false, false)
}

/// What `deblur.model.status` reports.
pub fn status() -> serde_json::Value {
    let (focus, motion) = installed();
    // made once: opening a Metal device for every status query would be wasteful
    #[cfg(all(feature = "deblur", not(target_arch = "wasm32")))]
    let device = {
        static NAME: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        NAME.get_or_init(|| lightcraft_deblur::device_name(&lightcraft_deblur::best_device())).clone()
    };
    #[cfg(not(all(feature = "deblur", not(target_arch = "wasm32"))))]
    let device = String::new();
    serde_json::json!({
        "available": AVAILABLE,
        "installed": {"focus": focus, "motion": motion},
        "dir": model_dir().map(|d| d.display().to_string()),
        "device": device,
        "sizeBytes": 2 * 104_700_429u64,
        "license": "MIT (Restormer, Syed Waqas Zamir and contributors)",
        "last": LAST.lock().unwrap_or_else(PoisonError::into_inner).clone(),
        "download": download::status(),
    })
}

/// Forget the deblurred pictures (after the model changes).
pub fn clear_cache() {
    CACHE.lock().unwrap_or_else(PoisonError::into_inner).clear();
}

pub mod download {
    //! The checkpoint download as a background task (progress in atomics, never blocking the session).
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Debug, Default, serde::Serialize)]
    pub struct Status {
        pub running: bool,
        pub done: u64,
        pub total: u64,
        pub error: Option<String>,
        pub finished: bool,
    }

    static RUNNING: AtomicBool = AtomicBool::new(false);
    static FINISHED: AtomicBool = AtomicBool::new(false);
    static DONE: AtomicU64 = AtomicU64::new(0);
    static TOTAL: AtomicU64 = AtomicU64::new(0);
    static ERROR: Mutex<Option<String>> = Mutex::new(None);
    static CANCEL: std::sync::OnceLock<Arc<AtomicBool>> = std::sync::OnceLock::new();

    fn cancel_flag() -> Arc<AtomicBool> {
        CANCEL.get_or_init(|| Arc::new(AtomicBool::new(false))).clone()
    }

    pub fn status() -> Status {
        Status {
            running: RUNNING.load(Ordering::SeqCst),
            done: DONE.load(Ordering::SeqCst),
            total: TOTAL.load(Ordering::SeqCst),
            error: ERROR.try_lock().ok().and_then(|e| e.clone()),
            finished: FINISHED.load(Ordering::SeqCst),
        }
    }

    pub fn cancel() -> bool {
        let running = RUNNING.load(Ordering::SeqCst);
        if running {
            cancel_flag().store(true, Ordering::SeqCst);
        }
        running
    }

    /// Start downloading both checkpoints in the background, shown in the activity stack. False when one is running.
    #[cfg(all(feature = "deblur", not(target_arch = "wasm32")))]
    pub fn start(activity: &crate::activity::Activity) -> Result<bool, String> {
        use crate::activity::{Cancel, Unit};
        use lightcraft_deblur::fetch;
        let dir = super::model_dir().ok_or("there is no folder for the AI Deblur model")?;
        if RUNNING.swap(true, Ordering::SeqCst) {
            return Ok(false);
        }
        let cancel = cancel_flag();
        cancel.store(false, Ordering::SeqCst);
        FINISHED.store(false, Ordering::SeqCst);
        DONE.store(0, Ordering::SeqCst);
        let total: u64 = fetch::ALL.iter().filter_map(|f| f.size).sum();
        TOTAL.store(total, Ordering::SeqCst);
        *ERROR.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        let task = activity.start("download", "Downloading model", Cancel::Flag(cancel.clone()));
        task.set_unit(Unit::Bytes);
        task.detail("AI Deblur");
        task.progress(0, total);
        let mirrors = fetch::mirrors(std::env::var(fetch::MIRRORS_ENV).ok().as_deref(), None);
        let spawned = std::thread::Builder::new().name("deblur-download".into()).spawn(move || {
            let mut on_progress = |p: &fetch::Progress| {
                DONE.store(p.done, Ordering::SeqCst);
                TOTAL.store(p.total, Ordering::SeqCst);
                task.progress(p.done, p.total);
            };
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                fetch::download(fetch::ALL, &mirrors, &dir, &fetch::Options::default(), &cancel, &mut on_progress)
            }));
            let error = match r {
                Ok(Ok(())) => {
                    FINISHED.store(true, Ordering::SeqCst);
                    log::info!("AI Deblur model downloaded to {}", dir.display());
                    None
                }
                Ok(Err(e)) => Some(e.to_string()),
                Err(_) => Some("the download failed unexpectedly".to_string()),
            };
            if let Some(e) = &error {
                log::warn!("AI Deblur download: {e}");
            }
            *ERROR.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = error;
            RUNNING.store(false, Ordering::SeqCst);
        });
        spawned.map(|_| true).map_err(|e| {
            RUNNING.store(false, Ordering::SeqCst);
            format!("could not start the download: {e}")
        })
    }

    #[cfg(not(all(feature = "deblur", not(target_arch = "wasm32"))))]
    pub fn start(_: &crate::activity::Activity) -> Result<bool, String> {
        Err("this build has no AI Deblur".into())
    }
}
