//! AI Deblur commands (`deblur.*`): the optional model's status and download. The amount (`enhance.deblur`), the
//! blur width (`enhance.deblurScale`) and the kind of blur (`develop.merge` with `{enhance: {deblur_mode}}`) are
//! ordinary develop settings; the render step is [`crate::deblur`].

use serde_json::{Value, json};

use super::{CommandSpec, always, bad, cmd};
use crate::EngineError;

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            query "deblur.model.status",
            "AI Deblur Model Status",
            [],
            None,
            "{} — whether this build has AI Deblur, which checkpoints are installed (focus, motion) and where, where it runs, the last run (mode, size, ms, error) and the download's progress → {available, installed: {focus, motion}, dir, device, sizeBytes, license, last, download: {running, done, total, error, finished}}",
            always,
            |_, _| Ok(crate::deblur::status())
        ),
        cmd!(
            query "deblur.model.download",
            "Download AI Deblur Model",
            [],
            None,
            "{acknowledged: true} — download the two Restormer checkpoints (missed focus and motion, about 210 MB, MIT) from the official release in the background, only after the user agreed. Watch deblur.model.status; deblur.model.cancel stops it → {started, downloading}",
            always,
            |s, p| {
                let c = "deblur.model.download";
                if p.get("acknowledged").and_then(Value::as_bool) != Some(true) {
                    return Err(bad(c, "the AI Deblur model is a 210 MB download (MIT): pass `acknowledged: true` once the user has agreed to download it"));
                }
                let started = crate::deblur::download::start(&s.activity).map_err(EngineError::Other)?;
                crate::deblur::clear_cache();
                Ok(json!({"started": started, "downloading": crate::deblur::download::status().running}))
            }
        ),
        cmd!(
            query "deblur.model.cancel",
            "Cancel AI Deblur Model Download",
            [],
            None,
            "{} — stop the AI Deblur download (what has arrived is kept and resumed later) → {cancelled}",
            always,
            |_, _| Ok(json!({"cancelled": crate::deblur::download::cancel()}))
        ),
    ]
}
