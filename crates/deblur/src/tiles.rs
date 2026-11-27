//! Overlapping tiles with feathered blending, and the reduced-scale detail transfer.
//! Images are interleaved RGB `f32` rows (`w * h * 3`).

/// Tile origins along one axis: every `tile - overlap`, with the last flush to the end.
pub fn origins(len: usize, tile: usize, overlap: usize) -> Vec<usize> {
    if len <= tile {
        return vec![0];
    }
    let step = tile.saturating_sub(overlap).max(1);
    let mut v: Vec<usize> = (0..len - tile).step_by(step).collect();
    v.push(len - tile);
    v
}

/// Blend weight at offset `i` of a tile of length `n`: ramps over `overlap` at both ends,
/// never zero, so every pixel is covered.
pub fn ramp(i: usize, n: usize, overlap: usize) -> f32 {
    let o = overlap.max(1) as f32;
    let a = (i + 1) as f32 / o;
    let b = (n - i) as f32 / o;
    a.min(b).min(1.0)
}

/// Copy a `tw × th` window at `(x, y)` out of an RGB image `w` wide.
pub fn crop(img: &[f32], w: usize, x: usize, y: usize, tw: usize, th: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(tw * th * 3);
    for r in y..y + th {
        let s = (r * w + x) * 3;
        out.extend_from_slice(&img[s..s + tw * 3]);
    }
    out
}

/// Accumulates weighted tiles into a full image.
pub struct Blend {
    w: usize,
    sum: Vec<f32>,
    weight: Vec<f32>,
    overlap: usize,
}

impl Blend {
    pub fn new(w: usize, h: usize, overlap: usize) -> Self {
        Self { w, sum: vec![0.0; w * h * 3], weight: vec![0.0; w * h], overlap }
    }

    pub fn add(&mut self, tile: &[f32], x: usize, y: usize, tw: usize, th: usize) {
        for r in 0..th {
            let wy = ramp(r, th, self.overlap);
            for c in 0..tw {
                let k = wy * ramp(c, tw, self.overlap);
                let p = (y + r) * self.w + x + c;
                self.weight[p] += k;
                for ch in 0..3 {
                    self.sum[p * 3 + ch] += k * tile[(r * tw + c) * 3 + ch];
                }
            }
        }
    }

    pub fn finish(mut self) -> Vec<f32> {
        for (p, k) in self.weight.iter().enumerate() {
            let k = k.max(1e-8);
            for ch in 0..3 {
                self.sum[p * 3 + ch] /= k;
            }
        }
        self.sum
    }
}

/// Box-filter reduction by an integer factor (sizes rounded down).
pub fn downscale(img: &[f32], w: usize, h: usize, s: usize) -> (Vec<f32>, usize, usize) {
    let (sw, sh) = (w / s, h / s);
    let mut out = vec![0.0; sw * sh * 3];
    let n = (s * s) as f32;
    for y in 0..sh {
        for x in 0..sw {
            for dy in 0..s {
                for dx in 0..s {
                    let p = ((y * s + dy) * w + x * s + dx) * 3;
                    for ch in 0..3 {
                        out[(y * sw + x) * 3 + ch] += img[p + ch] / n;
                    }
                }
            }
        }
    }
    (out, sw, sh)
}

/// Bilinear enlargement of a `sw × sh` image to `w × h` (pixel centres aligned).
pub fn upscale(img: &[f32], sw: usize, sh: usize, w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0; w * h * 3];
    let fx = sw as f32 / w as f32;
    let fy = sh as f32 / h as f32;
    for y in 0..h {
        let sy = ((y as f32 + 0.5) * fy - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let ty = sy - y0 as f32;
        for x in 0..w {
            let sx = ((x as f32 + 0.5) * fx - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let tx = sx - x0 as f32;
            for ch in 0..3 {
                let g = |xx: usize, yy: usize| img[(yy * sw + xx) * 3 + ch];
                let top = g(x0, y0) * (1.0 - tx) + g(x1, y0) * tx;
                let bot = g(x0, y1) * (1.0 - tx) + g(x1, y1) * tx;
                out[(y * w + x) * 3 + ch] = top * (1.0 - ty) + bot * ty;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_tiles_rebuild_the_image() {
        let (w, h) = (300, 170);
        let img: Vec<f32> = (0..w * h * 3).map(|i| ((i * 7919) % 1000) as f32 / 1000.0).collect();
        let mut b = Blend::new(w, h, 16);
        for &y in &origins(h, 64, 16) {
            for &x in &origins(w, 64, 16) {
                let (tw, th) = (64.min(w), 64.min(h));
                b.add(&crop(&img, w, x, y, tw, th), x, y, tw, th);
            }
        }
        let out = b.finish();
        assert!(out.iter().zip(&img).all(|(a, b)| (a - b).abs() < 1e-4));
    }
}
