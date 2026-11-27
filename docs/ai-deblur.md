# AI Deblur

Edit ▸ Detail ▸ **AI Deblur** recovers detail lost to missed focus, camera shake or subject
motion. It is an amount slider (0–100) with three choices of blur and a **Blur Width**:

- **Missed Focus** (default): the Restormer single-image defocus deblurring checkpoint.
- **Motion**: the Restormer motion deblurring checkpoint (camera shake and subject motion).
- **Both**: focus, then motion.
- **Blur Width** (1–4, default 2): the network runs on a copy of the picture reduced by this
  factor, and only the detail it recovers is added back at full size. Softness from a long lens
  on a 20+ MP sensor is wider than the blur the networks were trained on; 2 suits it (and is four
  times faster than 1). Use 1 for slight blur, 3–4 for very soft photos.

It is non-destructive and per photo like every other develop setting (`enhance.deblur`,
`enhance.deblurScale`, `enhance.deblur_mode`), and copies, syncs and goes into presets with them.

## How it works

`crates/deblur` is Restormer (Zamir et al., CVPR 2022) translated to Rust on candle, from the
MIT-licensed reference implementation; it reads the released `.pth` checkpoints unchanged
(output matches the PyTorch reference to within 1e-6 on a test tile). It runs on the GPU through
Metal on macOS and on the CPU elsewhere, in overlapping 512 px tiles with feathered seams.

The engine (`crates/engine/src/deblur.rs`) applies it to the decoded source picture (linear
Rec.2020, after AI Denoise and before every develop step), so all the sliders work on top of the
recovered detail. The network was trained on sRGB-encoded pictures: the source is encoded with the
sRGB curve for it and only the detail it adds is decoded and added back, so highlights above white
and the photo's colours stay its own. The deblurred picture is kept in memory for the last few
sources (900 MB), so moving any other slider does not run the network again; changing the amount
only re-mixes.

The first render after turning it on (or changing the blur) runs the network on the render
thread: a few seconds for a screen-size preview on Apple Silicon, longer for a full-size export,
and much longer on a CPU.

## The model

**No weights are bundled.** The Detail panel offers **Download** (about 210 MB, MIT licence);
`deblur.model.download {acknowledged: true}` does the same from the CLI or MCP. The two files
come from the official release (`https://github.com/swz30/Restormer/releases/download/v1.0`),
pinned by size and SHA-256 (`crates/deblur/src/fetch.rs`), into `<config>/models/deblur`
(`LIGHTCRAFT_DEBLUR_DIR` overrides it; `LIGHTCRAFT_DEBLUR_MIRRORS` adds mirrors).
`deblur.model.status` reports what is installed, where it runs, the last run's time or error and
the download's progress. Without the model a render is the plain picture and the panel says why.

## Limits

- Not in the web build.
- A render cached while the model was missing stays plain until a setting changes.
- Restormer was trained on synthetic motion blur (GoPro) and dual-pixel defocus (DPDD) pairs: it
  recovers moderate blur well and cannot invent detail that is entirely gone.
