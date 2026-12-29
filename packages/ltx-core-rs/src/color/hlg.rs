//! Scene-linear HDR frames to BT.2020 / HLG / 10-bit YUV conversion.
//!
//! Port of `ltx_core/color/hlg.py`.
//! HLG = Hybrid Log-Gamma (ITU-R BT.2100 / ARIB STD-B67).

use std::fmt;

use super::primaries::{Mat3, Primaries, apply_primaries_matrix};
use super::yuv::{ColorRange, ColorSpace, rgb_to_yuv420p10};

// ARIB STD-B67 / BT.2100 HLG OETF constants.
const HLG_A: f64 = 0.17883277;
const HLG_B: f64 = 1.0 - 4.0 * HLG_A;
// c = 0.5 - a * ln(4 * a)
const HLG_C: f64 = 0.55991073;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HlgError(pub String);

impl fmt::Display for HlgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for HlgError {}

/// Inverse HLG OETF: signal `[0, 1]` -> scene-linear `[0, 1]`.
pub fn hlg_inverse_oetf(v: f64) -> f64 {
    if v <= 0.5 {
        (v * v) / 3.0
    } else {
        (((v - HLG_C) / HLG_A).exp() + HLG_B) / 12.0
    }
}

/// HLG OETF on scene-linear `x` -> `[0, 1]`.
#[inline]
pub fn hlg_oetf(x: f32) -> f32 {
    let x = x as f64;
    let out = if x <= 1.0 / 12.0 {
        (3.0 * x).max(0.0).sqrt()
    } else {
        HLG_A * (12.0 * x - HLG_B).max(1e-12).ln() + HLG_C
    };
    (out as f32).clamp(0.0, 1.0)
}

#[derive(Debug, Clone)]
pub struct HlgConverter {
    pub prim_mat: Mat3,
    pub white_x: f64,
    pub roll_k: f64,
}

impl HlgConverter {
    pub fn create(primaries: Primaries, white_signal: f64, rolloff_k: Option<f64>) -> Self {
        let white_x = hlg_inverse_oetf(white_signal);
        let roll_k = rolloff_k.unwrap_or_else(|| white_x / (1.0 - white_x));
        Self {
            prim_mat: primaries.matrix_to_rec2020(),
            white_x,
            roll_k,
        }
    }

    /// `[F, 3, H, W]` scene-linear -> HLG signal `[0, 1]`.
    pub fn to_hlg_signal(
        &self,
        rgb_linear_chw: &[f32],
        num_frames: usize,
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>, HlgError> {
        let mut lin = apply_primaries_matrix(rgb_linear_chw, num_frames, height, width, &self.prim_mat)
            .map_err(|e| HlgError(e.0))?;

        let wx = self.white_x as f32;
        let rk = self.roll_k as f32;
        for v in lin.iter_mut() {
            let c = if v.is_nan() || *v < 0.0 { 0.0 } else { *v };
            let x = if c <= 1.0 {
                c * wx
            } else {
                1.0 - (1.0 - wx) * (-rk * (c - 1.0)).exp()
            };
            *v = hlg_oetf(x);
        }
        Ok(lin)
    }

    /// `[F, H, W, 3]` scene-linear -> planar `u16` Y, U, V (BT.2020 / HLG / MPEG limited).
    pub fn convert_frames_fhwc(
        &self,
        frames_fhwc: &[f32],
        num_frames: usize,
        height: usize,
        width: usize,
    ) -> Result<(Vec<u16>, Vec<u16>, Vec<u16>), HlgError> {
        let hw = height * width;
        let expected = num_frames * hw * 3;
        if frames_fhwc.len() != expected {
            return Err(HlgError(format!(
                "expected [{num_frames}, {height}, {width}, 3] ({expected}), got {}",
                frames_fhwc.len()
            )));
        }

        // Permute [F, H, W, 3] -> [F, 3, H, W].
        let mut chw = vec![0.0f32; expected];
        for f in 0..num_frames {
            let src_f = &frames_fhwc[f * hw * 3..(f + 1) * hw * 3];
            let dst_base = f * 3 * hw;
            for i in 0..hw {
                chw[dst_base + i] = src_f[3 * i];
                chw[dst_base + hw + i] = src_f[3 * i + 1];
                chw[dst_base + 2 * hw + i] = src_f[3 * i + 2];
            }
        }

        let hlg = self.to_hlg_signal(&chw, num_frames, height, width)?;
        rgb_to_yuv420p10(
            &hlg,
            num_frames,
            height,
            width,
            ColorSpace::Bt2020Ncl,
            ColorRange::Mpeg,
        )
        .map_err(|e| HlgError(e.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hlg_oetf_inverse_roundtrip() {
        for &sig in &[0.0, 0.25, 0.5, 0.75, 1.0] {
            let lin = hlg_inverse_oetf(sig);
            let back = hlg_oetf(lin as f32) as f64;
            assert!((sig - back).abs() < 1e-5, "{sig} -> {lin} -> {back}");
        }
    }

    #[test]
    fn diffuse_white_maps_to_white_signal() {
        let conv = HlgConverter::create(Primaries::Rec709, 0.75, None);
        // 1 frame, 2x2 diffuse white [1, 1, 1]
        let frames = vec![1.0f32; 4 * 3];
        let (y, u, v) = conv.convert_frames_fhwc(&frames, 1, 2, 2).unwrap();
        // 0.75 * 876 + 64 = 721
        assert_eq!(y, vec![721, 721, 721, 721]);
        assert_eq!(u, vec![512]);
        assert_eq!(v, vec![512]);
    }
}
