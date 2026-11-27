//! AI Deblur in the Detail panel: the Amount and Blur Width sliders (ordinary develop controls, `enhance.deblur` and
//! `enhance.deblurScale`), the kind of blur, and the model's state (Download when it is missing, the last error).
//! The model is fetched only when the user presses Download.

use egui::RichText;
use lightcraft_develop::{DeblurMode, DevelopSettings};
use serde_json::{Value, json};

use super::edit::sliders::{control, sub_title};
use crate::LightcraftApp;
use crate::i18n::{tr, tr_format};
use crate::theme::Tokens;
use crate::widgets::register;

/// How long a status read is reused.
const REFRESH_SECS: f64 = 1.0;

#[derive(Default)]
pub struct Ui {
    status: Option<(f64, Value)>,
}

fn status(app: &mut LightcraftApp) -> Value {
    let now = app.tick_now();
    if let Some((at, v)) = &app.caches.deblur.status
        && now - at < REFRESH_SECS
    {
        return v.clone();
    }
    let v = app.session.execute("deblur.model.status", &json!({})).unwrap_or(Value::Null);
    app.caches.deblur.status = Some((now, v.clone()));
    v
}

pub fn detail(app: &mut LightcraftApp, ui: &mut egui::Ui, d: &DevelopSettings) {
    let st = status(app);
    if st["available"] != true {
        return;
    }
    sub_title(ui, tr("AI Deblur"));
    let t = Tokens::get(ui.ctx());
    let pad = egui::Margin { left: 24, right: 22, top: 2, bottom: 4 };
    let note = |ui: &mut egui::Ui, text: &str, color: egui::Color32| {
        ui.add(egui::Label::new(RichText::new(text).size(11.0).color(color)).wrap());
    };
    let mode = d.enhance.deblur_mode;
    let needs_motion = mode != DeblurMode::Focus;
    let needs_focus = mode != DeblurMode::Motion;
    let installed = (!needs_focus || st["installed"]["focus"] == true) && (!needs_motion || st["installed"]["motion"] == true);
    let download = &st["download"];
    if !installed {
        egui::Frame::NONE.inner_margin(pad).show(ui, |ui| {
            if download["running"] == true {
                let (done, total) = (download["done"].as_u64().unwrap_or(0), download["total"].as_u64().unwrap_or(1).max(1));
                ui.add(egui::ProgressBar::new(done as f32 / total as f32).desired_height(6.0));
                note(ui, &tr_format!("Downloading the AI Deblur model ({mb} of {all} MB)…", mb = done >> 20, all = total >> 20), t.text_dim);
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(200));
            } else {
                note(
                    ui,
                    tr("Recovers detail lost to missed focus, camera shake or subject motion. It needs a model of about 210 MB (Restormer, MIT licence), downloaded once."),
                    t.text_dim,
                );
                if let Some(e) = download["error"].as_str() {
                    note(ui, e, t.caution);
                }
                ui.add_space(2.0);
                let r = ui.small_button(tr("Download"));
                register(ui, "deblur:download", r.rect);
                if r.clicked() {
                    let _ = app.run("deblur.model.download", json!({"acknowledged": true}));
                    app.caches.deblur.status = None;
                }
            }
        });
        return;
    }
    control(app, ui, d, "enhance.deblur", true);
    let on = d.enhance.deblur > 0.0;
    egui::Frame::NONE.inner_margin(pad).show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(RichText::new(tr("Blur")).size(11.0).color(t.text_dim));
            for (m, label) in [(DeblurMode::Focus, "Missed Focus"), (DeblurMode::Motion, "Motion"), (DeblurMode::Both, "Both")] {
                let r = ui.add_enabled(on, egui::Button::selectable(mode == m, tr(label)).small());
                register(ui, format!("deblur:mode:{}", m.id()), r.rect);
                if r.clicked() && mode != m {
                    let _ = app.run("develop.merge", json!({"settings": {"enhance": {"deblur_mode": m.id()}}, "label": "AI Deblur"}));
                    app.caches.deblur.status = None;
                }
            }
        });
    });
    control(app, ui, d, "enhance.deblurScale", on);
    if on {
        egui::Frame::NONE.inner_margin(pad).show(ui, |ui| {
            let last = &st["last"];
            if let Some(e) = last["error"].as_str() {
                note(ui, e, t.caution);
            } else if let Some(ms) = last["ms"].as_u64() {
                let device = st["device"].as_str().unwrap_or("");
                note(
                    ui,
                    &tr_format!("On the {device}; the last picture took {secs} s", device = device, secs = format!("{:.1}", ms as f64 / 1000.0)),
                    t.text_dim,
                );
            }
        });
    }
}
