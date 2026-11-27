//! Loading the checkpoints and running the network over a photo.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;

use crate::fetch::{FOCUS_FILE, MOTION_FILE};
use crate::restormer::{Config, Restormer};
use crate::tiles::{Blend, crop, downscale, origins, upscale};
use crate::{Error, Mode, Params, Result};

/// The GPU through Metal on macOS when available, else the CPU.
pub fn best_device() -> Device {
    #[cfg(target_os = "macos")]
    if let Ok(d) = Device::new_metal(0) {
        return d;
    }
    Device::Cpu
}

pub fn device_name(device: &Device) -> String {
    match device {
        Device::Cpu => "CPU".into(),
        Device::Metal(_) => "Metal GPU".into(),
        Device::Cuda(_) => "CUDA GPU".into(),
    }
}

/// The loaded networks (each loaded the first time a mode needs it).
pub struct Deblur {
    dir: std::path::PathBuf,
    device: Device,
    nets: HashMap<&'static str, Restormer>,
}

impl Deblur {
    /// Uses the checkpoints in `dir` (see [`crate::fetch`]); nothing is read until [`Self::run`].
    pub fn new(dir: &Path, device: Device) -> Self {
        Self { dir: dir.to_path_buf(), device, nets: HashMap::new() }
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Whether the checkpoints `mode` needs are in the folder.
    pub fn installed(dir: &Path, mode: Mode) -> bool {
        crate::fetch::files(mode).iter().all(|f| dir.join(f.name).is_file())
    }

    fn net(&mut self, file: &'static str) -> Result<&Restormer> {
        if !self.nets.contains_key(file) {
            let path = self.dir.join(file);
            if !path.is_file() {
                return Err(Error::Model(format!("{} is not installed", path.display())));
            }
            // the release checkpoints are PyTorch zip archives with the tensors under "params"
            let tensors =
                candle_core::pickle::read_all_with_key(&path, Some("params")).map_err(|e| Error::Model(format!("{}: {e}", path.display())))?;
            let map: HashMap<String, Tensor> = tensors.into_iter().collect();
            let vb = VarBuilder::from_tensors(map, DType::F32, &self.device);
            let net = Restormer::new(vb, &Config::default()).map_err(|e| Error::Model(format!("{}: {e}", path.display())))?;
            self.nets.insert(file, net);
        }
        self.nets.get(file).ok_or_else(|| Error::Model(file.into()))
    }

    /// Restore an interleaved sRGB-encoded RGB image (`w * h * 3`, values 0..1). The result
    /// has the same size. `progress` gets (tiles done, tiles in all).
    pub fn run(
        &mut self,
        rgb: &[f32],
        w: usize,
        h: usize,
        p: &Params,
        cancel: &AtomicBool,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Vec<f32>> {
        if rgb.len() != w * h * 3 || w == 0 || h == 0 {
            return Err(Error::Model("image size does not match its pixels".into()));
        }
        let scale = p.scale.clamp(1, 8).min(w.min(h) / 16).max(1);
        let files: &[&'static str] = match p.mode {
            Mode::Focus => &[FOCUS_FILE],
            Mode::Motion => &[MOTION_FILE],
            Mode::Both => &[FOCUS_FILE, MOTION_FILE],
        };
        let (small, sw, sh) = if scale > 1 { downscale(rgb, w, h, scale) } else { (rgb.to_vec(), w, h) };
        let tile = (p.tile.max(64) / 8) * 8;
        let (xs, ys) = (origins(sw, tile, p.overlap), origins(sh, tile, p.overlap));
        let total = xs.len() * ys.len() * files.len();
        let mut done = 0;
        let mut cur = small.clone();
        for &file in files {
            let device = self.device.clone();
            let net = self.net(file)?;
            let mut blend = Blend::new(sw, sh, p.overlap);
            for &y in &ys {
                for &x in &xs {
                    if cancel.load(Ordering::Relaxed) {
                        return Err(Error::Cancelled);
                    }
                    let (tw, th) = (tile.min(sw), tile.min(sh));
                    let out = run_tile(net, &device, &crop(&cur, sw, x, y, tw, th), tw, th)?;
                    blend.add(&out, x, y, tw, th);
                    done += 1;
                    progress(done, total);
                }
            }
            cur = blend.finish();
        }
        if scale == 1 {
            return Ok(cur);
        }
        // add back only the detail the network recovered at the reduced size
        let fixed = upscale(&cur, sw, sh, w, h);
        let base = upscale(&small, sw, sh, w, h);
        Ok(rgb.iter().zip(fixed.iter().zip(&base)).map(|(o, (f, b))| (o + f - b).clamp(0.0, 1.0)).collect())
    }
}

/// One tile through the network; sides that aren't multiples of 8 are padded by mirroring.
fn run_tile(net: &Restormer, device: &Device, rgb: &[f32], w: usize, h: usize) -> Result<Vec<f32>> {
    let (pw, ph) = (w.div_ceil(8) * 8, h.div_ceil(8) * 8);
    let mut planar = vec![0f32; 3 * pw * ph];
    for y in 0..ph {
        let sy = if y < h { y } else { (2 * h).saturating_sub(y + 2).min(h - 1) };
        for x in 0..pw {
            let sx = if x < w { x } else { (2 * w).saturating_sub(x + 2).min(w - 1) };
            for c in 0..3 {
                planar[c * pw * ph + y * pw + x] = rgb[(sy * w + sx) * 3 + c];
            }
        }
    }
    let t = Tensor::from_vec(planar, (1, 3, ph, pw), device)?;
    let out = net.forward(&t)?.clamp(0f32, 1f32)?.to_device(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
    let mut rgb = vec![0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            for c in 0..3 {
                rgb[(y * w + x) * 3 + c] = out[c * pw * ph + y * pw + x];
            }
        }
    }
    Ok(rgb)
}
