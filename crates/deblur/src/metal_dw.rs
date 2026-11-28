//! Direct depthwise 3×3 convolution kernel for Metal (see `restormer::DwConv3`).

use std::sync::OnceLock;

use candle_core::backend::BackendStorage;
use candle_core::{CpuStorage, CustomOp2, DType, Layout, MetalStorage, Result, Shape, Tensor};
use candle_metal_kernels::metal::{ComputeCommandEncoder, ComputePipeline, Device};
use objc2_metal::MTLSize;

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// x: [planes = b*c, h, w] contiguous, k: [c, 9], y like x. dims = (c, h, w, total).
kernel void dwconv3_f32(
    device const float* x [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant uint4& dims [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
    if (gid >= dims.w) return;
    const int H = int(dims.y);
    const int W = int(dims.z);
    const int px = int(gid % dims.z);
    const uint t = gid / dims.z;
    const int py = int(t % dims.y);
    const uint plane = t / dims.y;
    device const float* xp = x + plane * dims.y * dims.z;
    device const float* kp = k + (plane % dims.x) * 9;
    float acc = 0.0f;
    for (int i = 0; i < 3; i++) {
        const int yy = py + i - 1;
        if (yy < 0 || yy >= H) continue;
        for (int j = 0; j < 3; j++) {
            const int xx = px + j - 1;
            if (xx < 0 || xx >= W) continue;
            acc = fma(xp[yy * W + xx], kp[i * 3 + j], acc);
        }
    }
    y[gid] = acc;
}
"#;

static PIPELINE: OnceLock<std::result::Result<ComputePipeline, String>> = OnceLock::new();

fn pipeline(device: &Device) -> Result<&'static ComputePipeline> {
    let built = PIPELINE.get_or_init(|| {
        let lib = device.new_library_with_source(SOURCE, None).map_err(|e| e.to_string())?;
        let f = lib.get_function("dwconv3_f32", None).map_err(|e| e.to_string())?;
        device.new_compute_pipeline_state_with_function(&f).map_err(|e| e.to_string())
    });
    built.as_ref().map_err(|e| candle_core::Error::Msg(format!("deblur: Metal dwconv3 kernel: {e}")))
}

struct Dw3;

impl CustomOp2 for Dw3 {
    fn name(&self) -> &'static str {
        "deblur-dwconv3"
    }

    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        candle_core::bail!("deblur-dwconv3 runs on Metal only")
    }

    fn metal_fwd(&self, x: &MetalStorage, xl: &Layout, k: &MetalStorage, kl: &Layout) -> Result<(MetalStorage, Shape)> {
        if x.dtype() != DType::F32 || k.dtype() != DType::F32 {
            candle_core::bail!("deblur-dwconv3: f32 only");
        }
        if !xl.is_contiguous() || !kl.is_contiguous() {
            candle_core::bail!("deblur-dwconv3: contiguous inputs only");
        }
        let (_, c, h, w) = xl.shape().dims4()?;
        let (kc, _, kh, kw) = kl.shape().dims4()?;
        if kc != c || kh != 3 || kw != 3 {
            candle_core::bail!("deblur-dwconv3: weight {:?} does not fit {c} channels", kl.shape());
        }
        let n = xl.shape().elem_count();
        let dims: [u32; 4] = [c as u32, h as u32, w as u32, n as u32];
        if n > u32::MAX as usize {
            candle_core::bail!("deblur-dwconv3: tensor too large");
        }

        let device = x.device();
        let pipeline = pipeline(device.metal_device())?;
        let out = device.new_buffer_builder().with_size_for(n, DType::F32).with_label("dwconv3").build()?;
        let guard = device.command_encoder()?;
        let encoder: &ComputeCommandEncoder = guard.as_ref();
        encoder.set_label("dwconv3");
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_input_buffer(0, Some(x.buffer()), xl.start_offset() * 4);
        encoder.set_input_buffer(1, Some(k.buffer()), kl.start_offset() * 4);
        encoder.set_output_buffer(2, Some(&out), 0);
        encoder.set_bytes(3, &dims);
        let width = pipeline.max_total_threads_per_threadgroup().clamp(1, 256);
        encoder.dispatch_thread_groups(MTLSize { width: n.div_ceil(width), height: 1, depth: 1 }, MTLSize { width, height: 1, depth: 1 });
        drop(guard);
        Ok((MetalStorage::new(out, device.clone(), n, DType::F32), xl.shape().clone()))
    }
}

/// `x` `[b, c, h, w]` convolved per channel with `weight` `[c, 1, 3, 3]`, zero padding 1.
pub fn dwconv3(x: &Tensor, weight: &Tensor) -> Result<Tensor> {
    x.contiguous()?.apply_op2_no_bwd(&weight.contiguous()?, &Dw3)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn metal_dwconv3_matches_candle_grouped_conv() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else { return Ok(()) };
        let x = Tensor::randn(0f32, 1., (1, 7, 37, 53), &dev)?;
        let k = Tensor::randn(0f32, 1., (7, 1, 3, 3), &dev)?;
        let want = x.conv2d(&k, 1, 1, 1, 7)?;
        let got = dwconv3(&x, &k)?;
        let diff = (want - got)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-4, "max diff {diff}");
        Ok(())
    }
}
