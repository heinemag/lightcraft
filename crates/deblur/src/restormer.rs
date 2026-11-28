//! Restormer (Zamir et al., "Restormer: Efficient Transformer for High-Resolution Image
//! Restoration", CVPR 2022) on candle.
//!
//! Translated from the MIT-licensed reference implementation
//! (`basicsr/models/archs/restormer_arch.py` in swz30/Restormer, Copyright (c) 2022 Syed Waqas
//! Zamir and contributors); see NOTICE. Tensor names match the released checkpoints, so the
//! official `motion_deblurring.pth` and `single_image_defocus_deblurring.pth` load unchanged.

use candle_core::{D, Module, Result, Tensor};
use candle_nn::{Conv2d, Conv2dConfig, VarBuilder, conv2d_no_bias};

/// Network size of both released deblurring checkpoints.
pub struct Config {
    pub dim: usize,
    pub num_blocks: [usize; 4],
    pub num_refinement_blocks: usize,
    pub heads: [usize; 4],
    pub ffn_expansion_factor: f64,
}

impl Default for Config {
    fn default() -> Self {
        Self { dim: 48, num_blocks: [4, 6, 6, 8], num_refinement_blocks: 4, heads: [1, 2, 4, 8], ffn_expansion_factor: 2.66 }
    }
}

fn conv(vb: VarBuilder, cin: usize, cout: usize, k: usize, groups: usize) -> Result<Conv2d> {
    let cfg = Conv2dConfig { padding: k / 2, groups, ..Default::default() };
    conv2d_no_bias(cin, cout, k, cfg, vb)
}

/// Depthwise 3×3 convolution (one filter per channel, no bias).
///
/// candle runs a grouped convolution as one convolution per channel, which on Metal means
/// hundreds of tiny im2col + matmul dispatches per layer. On Metal this uses a direct kernel
/// instead; elsewhere it keeps candle's convolution.
struct DwConv3 {
    conv: Conv2d,
}

impl DwConv3 {
    fn new(vb: VarBuilder, c: usize) -> Result<Self> {
        Ok(Self { conv: conv(vb, c, c, 3, c)? })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        #[cfg(target_os = "macos")]
        if x.device().is_metal() {
            return crate::metal_dw::dwconv3(x, self.conv.weight());
        }
        self.conv.forward(x)
    }
}

/// 1×1 convolution as a plain matrix product over the pixels (no im2col copy).
struct Conv1x1 {
    weight: Tensor,
}

impl Conv1x1 {
    fn new(vb: VarBuilder, cin: usize, cout: usize) -> Result<Self> {
        Ok(Self { weight: vb.get((cout, cin, 1, 1), "weight")?.reshape((cout, cin))? })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let cout = self.weight.dim(0)?;
        if b == 1 {
            return self.weight.matmul(&x.reshape((c, h * w))?)?.reshape((1, cout, h, w));
        }
        self.weight.broadcast_matmul(&x.reshape((b, c, h * w))?)?.reshape((b, cout, h, w))
    }
}

/// Layer norm across channels at every pixel ("WithBias" variant).
struct ChannelNorm {
    weight: Tensor,
    bias: Tensor,
}

impl ChannelNorm {
    fn new(vb: VarBuilder, dim: usize) -> Result<Self> {
        let vb = vb.pp("body");
        Ok(Self { weight: vb.get(dim, "weight")?.reshape((1, dim, 1, 1))?, bias: vb.get(dim, "bias")?.reshape((1, dim, 1, 1))? })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        #[cfg(target_os = "macos")]
        if x.device().is_metal() {
            return crate::metal_dw::channel_norm(x, &self.weight, &self.bias);
        }
        let mu = x.mean_keepdim(1)?;
        let xc = x.broadcast_sub(&mu)?;
        let var = xc.sqr()?.mean_keepdim(1)?;
        xc.broadcast_div(&(var + 1e-5)?.sqrt()?)?.broadcast_mul(&self.weight)?.broadcast_add(&self.bias)
    }
}

struct FeedForward {
    project_in: Conv1x1,
    dwconv: DwConv3,
    project_out: Conv1x1,
}

impl FeedForward {
    fn new(vb: VarBuilder, dim: usize, factor: f64) -> Result<Self> {
        let hidden = (dim as f64 * factor) as usize;
        Ok(Self {
            project_in: Conv1x1::new(vb.pp("project_in"), dim, hidden * 2)?,
            dwconv: DwConv3::new(vb.pp("dwconv"), hidden * 2)?,
            project_out: Conv1x1::new(vb.pp("project_out"), hidden, dim)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = self.dwconv.forward(&self.project_in.forward(x)?)?;
        let parts = x.chunk(2, 1)?;
        let [x1, x2] = &parts[..] else { candle_core::bail!("feed-forward: expected two halves") };
        self.project_out.forward(&(x1.gelu_erf()? * x2)?)
    }
}

/// Multi-Dconv head transposed attention: attention across channels, linear in the pixel count.
struct Attention {
    heads: usize,
    temperature: Tensor,
    qkv: Conv1x1,
    qkv_dwconv: DwConv3,
    project_out: Conv1x1,
}

impl Attention {
    fn new(vb: VarBuilder, dim: usize, heads: usize) -> Result<Self> {
        Ok(Self {
            heads,
            temperature: vb.get((heads, 1, 1), "temperature")?,
            qkv: Conv1x1::new(vb.pp("qkv"), dim, dim * 3)?,
            qkv_dwconv: DwConv3::new(vb.pp("qkv_dwconv"), dim * 3)?,
            project_out: Conv1x1::new(vb.pp("project_out"), dim, dim)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let qkv = self.qkv_dwconv.forward(&self.qkv.forward(x)?)?;
        let shape = (b, self.heads, c / self.heads, h * w);
        let q = l2_normalize(&qkv.narrow(1, 0, c)?.reshape(shape)?)?;
        let k = l2_normalize(&qkv.narrow(1, c, c)?.reshape(shape)?)?;
        let v = qkv.narrow(1, 2 * c, c)?.reshape(shape)?.contiguous()?;
        let attn = gram(&q, &k)?.broadcast_mul(&self.temperature)?;
        let attn = candle_nn::ops::softmax_last_dim(&attn)?;
        self.project_out.forward(&attn.matmul(&v)?.reshape((b, c, h, w))?)
    }
}

/// Pixels per slice when splitting the channel-attention reduction.
const GRAM_CHUNK: usize = 4096;

/// `q · kᵀ` over the pixel axis, `[b, h, d, n] → [b, h, d, d]`.
///
/// The output is tiny (d ≤ 48) while `n` is every pixel of the tile, so a
/// plain matmul gives the GPU a handful of threadgroups that each walk the
/// whole image. Splitting `n` into slices and summing the partial products
/// spreads the same work across many threadgroups. Zero padding adds nothing
/// to the dot products.
fn gram(q: &Tensor, k: &Tensor) -> Result<Tensor> {
    let (b, h, d, n) = q.dims4()?;
    if n <= GRAM_CHUNK {
        return q.matmul(&k.t()?.contiguous()?);
    }
    let s = n.div_ceil(GRAM_CHUNK);
    let split = |x: &Tensor| -> Result<Tensor> {
        let x = if s * GRAM_CHUNK > n { x.pad_with_zeros(3, 0, s * GRAM_CHUNK - n)? } else { x.clone() };
        x.reshape((b * h, d, s, GRAM_CHUNK))?.transpose(1, 2)?.contiguous()?.reshape((b * h * s, d, GRAM_CHUNK))
    };
    let qs = split(q)?;
    let ks = split(k)?.t()?.contiguous()?;
    qs.matmul(&ks)?.reshape((b * h, s, d, d))?.sum(1)?.reshape((b, h, d, d))
}

fn l2_normalize(x: &Tensor) -> Result<Tensor> {
    let n = x.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?.clamp(1e-12, f64::MAX)?;
    x.broadcast_div(&n)?.contiguous()
}

struct Block {
    norm1: ChannelNorm,
    attn: Attention,
    norm2: ChannelNorm,
    ffn: FeedForward,
}

impl Block {
    fn new(vb: VarBuilder, dim: usize, heads: usize, factor: f64) -> Result<Self> {
        Ok(Self {
            norm1: ChannelNorm::new(vb.pp("norm1"), dim)?,
            attn: Attention::new(vb.pp("attn"), dim, heads)?,
            norm2: ChannelNorm::new(vb.pp("norm2"), dim)?,
            ffn: FeedForward::new(vb.pp("ffn"), dim, factor)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = (x + self.attn.forward(&self.norm1.forward(x)?)?)?;
        &x + self.ffn.forward(&self.norm2.forward(&x)?)?
    }
}

struct Stage(Vec<Block>);

impl Stage {
    fn new(vb: VarBuilder, n: usize, dim: usize, heads: usize, factor: f64) -> Result<Self> {
        (0..n).map(|i| Block::new(vb.pp(i), dim, heads, factor)).collect::<Result<_>>().map(Self)
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.0.iter().try_fold(x.clone(), |x, b| b.forward(&x))
    }
}

/// `Conv(n → n/2)` then pixel-unshuffle (halves the size, doubles the channels).
struct Down(Conv2d);
/// `Conv(n → 2n)` then pixel-shuffle (doubles the size, halves the channels).
struct Up(Conv2d);

impl Down {
    fn new(vb: VarBuilder, n: usize) -> Result<Self> {
        Ok(Self(conv(vb.pp("body").pp(0), n, n / 2, 3, 1)?))
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        candle_nn::ops::pixel_unshuffle(&self.0.forward(x)?, 2)
    }
}

impl Up {
    fn new(vb: VarBuilder, n: usize) -> Result<Self> {
        Ok(Self(conv(vb.pp("body").pp(0), n, n * 2, 3, 1)?))
    }
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        candle_nn::ops::pixel_shuffle(&self.0.forward(x)?, 2)
    }
}

/// The four-level encoder-decoder; input and output are `[1, 3, H, W]` sRGB-encoded in 0..1,
/// with H and W multiples of 8.
pub struct Restormer {
    patch_embed: Conv2d,
    enc1: Stage,
    down1_2: Down,
    enc2: Stage,
    down2_3: Down,
    enc3: Stage,
    down3_4: Down,
    latent: Stage,
    up4_3: Up,
    reduce3: Conv1x1,
    dec3: Stage,
    up3_2: Up,
    reduce2: Conv1x1,
    dec2: Stage,
    up2_1: Up,
    dec1: Stage,
    refinement: Stage,
    output: Conv2d,
}

impl Restormer {
    pub fn new(vb: VarBuilder, cfg: &Config) -> Result<Self> {
        let (d, f, nb, h) = (cfg.dim, cfg.ffn_expansion_factor, cfg.num_blocks, cfg.heads);
        Ok(Self {
            patch_embed: conv(vb.pp("patch_embed").pp("proj"), 3, d, 3, 1)?,
            enc1: Stage::new(vb.pp("encoder_level1"), nb[0], d, h[0], f)?,
            down1_2: Down::new(vb.pp("down1_2"), d)?,
            enc2: Stage::new(vb.pp("encoder_level2"), nb[1], d * 2, h[1], f)?,
            down2_3: Down::new(vb.pp("down2_3"), d * 2)?,
            enc3: Stage::new(vb.pp("encoder_level3"), nb[2], d * 4, h[2], f)?,
            down3_4: Down::new(vb.pp("down3_4"), d * 4)?,
            latent: Stage::new(vb.pp("latent"), nb[3], d * 8, h[3], f)?,
            up4_3: Up::new(vb.pp("up4_3"), d * 8)?,
            reduce3: Conv1x1::new(vb.pp("reduce_chan_level3"), d * 8, d * 4)?,
            dec3: Stage::new(vb.pp("decoder_level3"), nb[2], d * 4, h[2], f)?,
            up3_2: Up::new(vb.pp("up3_2"), d * 4)?,
            reduce2: Conv1x1::new(vb.pp("reduce_chan_level2"), d * 4, d * 2)?,
            dec2: Stage::new(vb.pp("decoder_level2"), nb[1], d * 2, h[1], f)?,
            up2_1: Up::new(vb.pp("up2_1"), d * 2)?,
            dec1: Stage::new(vb.pp("decoder_level1"), nb[0], d * 2, h[0], f)?,
            refinement: Stage::new(vb.pp("refinement"), cfg.num_refinement_blocks, d * 2, h[0], f)?,
            output: conv(vb.pp("output"), d * 2, 3, 3, 1)?,
        })
    }

    pub fn forward(&self, img: &Tensor) -> Result<Tensor> {
        let e1 = self.enc1.forward(&self.patch_embed.forward(img)?)?;
        let e2 = self.enc2.forward(&self.down1_2.forward(&e1)?)?;
        let e3 = self.enc3.forward(&self.down2_3.forward(&e2)?)?;
        let lat = self.latent.forward(&self.down3_4.forward(&e3)?)?;
        let d3 = self.dec3.forward(&self.reduce3.forward(&Tensor::cat(&[&self.up4_3.forward(&lat)?, &e3], 1)?)?)?;
        let d2 = self.dec2.forward(&self.reduce2.forward(&Tensor::cat(&[&self.up3_2.forward(&d3)?, &e2], 1)?)?)?;
        let d1 = self.dec1.forward(&Tensor::cat(&[&self.up2_1.forward(&d2)?, &e1], 1)?)?;
        self.output.forward(&self.refinement.forward(&d1)?)? + img
    }
}

#[cfg(test)]
mod gram_tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn split_gram_matches_plain_matmul() -> Result<()> {
        let dev = Device::Cpu;
        let n = GRAM_CHUNK * 2 + 777;
        let q = Tensor::randn(0f32, 1., (1, 2, 5, n), &dev)?;
        let k = Tensor::randn(0f32, 1., (1, 2, 5, n), &dev)?;
        let want = q.matmul(&k.t()?.contiguous()?)?;
        let got = gram(&q, &k)?;
        let diff = (want - got)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff < 1e-2, "max diff {diff}");
        Ok(())
    }
}
