//! RGB -> YUV420 packing for video encode (SDR 8-bit and HDR 10-bit).
//!
//! Port of `ltx_core/color/yuv.py`.

use std::fmt;

use super::primaries::Mat3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColorSpace {
    Bt709,
    Bt2020Ncl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColorRange {
    Mpeg,
    Jpeg,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PixelFormat {
    Rgb24,
    Yuv420p,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct YuvError(pub String);

impl fmt::Display for YuvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for YuvError {}

const CUBLAS_INT32_MAX: usize = (1usize << 31) - 1;

const fn rgb_to_ycbcr_from_kr_kb(kr: f64, kb: f64) -> Mat3 {
    let kg = 1.0 - kr - kb;
    let cb_denom = 2.0 * (1.0 - kb);
    let cr_denom = 2.0 * (1.0 - kr);
    [
        [kr as f32, kg as f32, kb as f32],
        [
            (-kr / cb_denom) as f32,
            (-kg / cb_denom) as f32,
            ((1.0 - kb) / cb_denom) as f32,
        ],
        [
            ((1.0 - kr) / cr_denom) as f32,
            (-kg / cr_denom) as f32,
            (-kb / cr_denom) as f32,
        ],
    ]
}

const BT709_RGB_TO_YCBCR: Mat3 = rgb_to_ycbcr_from_kr_kb(0.2126, 0.0722);
const BT2020_RGB_TO_YCBCR: Mat3 = rgb_to_ycbcr_from_kr_kb(0.2627, 0.0593);

impl ColorSpace {
    pub fn as_str(self) -> &'static str {
        match self {
            ColorSpace::Bt709 => "bt709",
            ColorSpace::Bt2020Ncl => "bt2020ncl",
        }
    }

    /// FFmpeg `AVCOL_SPC_*` for `codec_context.colorspace`.
    pub const fn av_colorspace(self) -> i32 {
        match self {
            ColorSpace::Bt709 => 1,
            ColorSpace::Bt2020Ncl => 9,
        }
    }

    /// Float RGB -> Y'CbCr (full range, no code levels), float32 3x3.
    pub const fn rgb_to_ycbcr_matrix(self) -> Mat3 {
        match self {
            ColorSpace::Bt709 => BT709_RGB_TO_YCBCR,
            ColorSpace::Bt2020Ncl => BT2020_RGB_TO_YCBCR,
        }
    }
}

impl ColorRange {
    pub fn as_str(self) -> &'static str {
        match self {
            ColorRange::Mpeg => "mpeg",
            ColorRange::Jpeg => "jpeg",
        }
    }

    /// FFmpeg `AVCOL_RANGE_*` for `codec_context.color_range`.
    pub const fn av_color_range(self) -> i32 {
        match self {
            ColorRange::Mpeg => 1,
            ColorRange::Jpeg => 2,
        }
    }
}

impl PixelFormat {
    pub const fn av_format(self) -> &'static str {
        match self {
            PixelFormat::Rgb24 => "rgb24",
            PixelFormat::Yuv420p => "yuv420p",
        }
    }
}

pub fn frames_per_yuv_gemm(height: usize, width: usize) -> usize {
    let limit = if height == 0 || width == 0 {
        CUBLAS_INT32_MAX
    } else {
        CUBLAS_INT32_MAX / height / width
    };
    if limit <= 1 { 1 } else { limit - 1 }
}

/// RGB `[0, 1]` planar `[F, 3, H, W]` -> YUV `[F, 3, H, W]` (float, no code levels).
pub fn rgb_to_yuv(
    image_fchw: &[f32],
    num_frames: usize,
    height: usize,
    width: usize,
    color_space: ColorSpace,
) -> Result<Vec<f32>, YuvError> {
    let hw = height * width;
    let expected = num_frames * 3 * hw;
    if image_fchw.len() != expected {
        return Err(YuvError(format!(
            "Input size must match [{num_frames}, 3, {height}, {width}] ({expected}), got {}",
            image_fchw.len()
        )));
    }
    let mat = color_space.rgb_to_ycbcr_matrix();
    let mut out = vec![0.0f32; expected];

    for f in 0..num_frames {
        let base = f * 3 * hw;
        let r_in = &image_fchw[base..base + hw];
        let g_in = &image_fchw[base + hw..base + 2 * hw];
        let b_in = &image_fchw[base + 2 * hw..base + 3 * hw];

        let (y_out, rest) = out[base..base + 3 * hw].split_at_mut(hw);
        let (u_out, v_out) = rest.split_at_mut(hw);

        for i in 0..hw {
            let r = r_in[i];
            let g = g_in[i];
            let b = b_in[i];
            y_out[i] = mat[0][0] * r + mat[0][1] * g + mat[0][2] * b;
            u_out[i] = mat[1][0] * r + mat[1][1] * g + mat[1][2] * b;
            v_out[i] = mat[2][0] * r + mat[2][1] * g + mat[2][2] * b;
        }
    }
    Ok(out)
}

/// Scale float Y/UV to 8- or 10-bit code levels in-place.
pub fn apply_color_range_in_place(
    y: &mut [f32],
    uv: &mut [f32],
    color_range: ColorRange,
    bits: u8,
) -> Result<(), YuvError> {
    if bits != 8 && bits != 10 {
        return Err(YuvError(format!("Unsupported bit depth: {bits}")));
    }
    let factor = (1u32 << (bits - 8)) as f32;
    match color_range {
        ColorRange::Mpeg => {
            let y_scale = 219.0 * factor;
            let y_bias = 16.0 * factor;
            let uv_scale = 224.0 * factor;
            let uv_bias = 128.0 * factor;
            for v in y.iter_mut() {
                *v = *v * y_scale + y_bias;
            }
            for v in uv.iter_mut() {
                *v = *v * uv_scale + uv_bias;
            }
        }
        ColorRange::Jpeg => {
            let max_code = ((1u32 << bits) - 1) as f32;
            for v in y.iter_mut() {
                *v *= max_code;
            }
            for v in uv.iter_mut() {
                *v = (*v + 0.5) * max_code;
            }
        }
    }
    Ok(())
}

pub fn apply_color_range_10bit_in_place(
    y: &mut [f32],
    uv: &mut [f32],
    color_range: ColorRange,
) -> Result<(), YuvError> {
    apply_color_range_in_place(y, uv, color_range, 10)
}

fn rgb_to_yuv420_unit(
    image_fchw: &[f32],
    num_frames: usize,
    height: usize,
    width: usize,
    color_space: ColorSpace,
) -> Result<(Vec<f32>, Vec<f32>), YuvError> {
    if height % 2 != 0 || width % 2 != 0 {
        return Err(YuvError(format!(
            "Input H and W must be divisible by 2. Got {height}x{width}"
        )));
    }
    let yuv = rgb_to_yuv(image_fchw, num_frames, height, width, color_space)?;
    let hw = height * width;
    let half_h = height / 2;
    let half_w = width / 2;
    let half_hw = half_h * half_w;

    let mut y_out = Vec::with_capacity(num_frames * hw);
    let mut uv_out = vec![0.0f32; num_frames * 2 * half_hw];

    for f in 0..num_frames {
        let base = f * 3 * hw;
        y_out.extend_from_slice(&yuv[base..base + hw]);
        let u_src = &yuv[base + hw..base + 2 * hw];
        let v_src = &yuv[base + 2 * hw..base + 3 * hw];

        let uv_base = f * 2 * half_hw;
        let (u_dst, v_dst) = uv_out[uv_base..uv_base + 2 * half_hw].split_at_mut(half_hw);

        for r in 0..half_h {
            let r0 = (2 * r) * width;
            let r1 = (2 * r + 1) * width;
            for c in 0..half_w {
                let c0 = 2 * c;
                let c1 = c0 + 1;
                let idx = r * half_w + c;
                u_dst[idx] =
                    0.25 * (u_src[r0 + c0] + u_src[r0 + c1] + u_src[r1 + c0] + u_src[r1 + c1]);
                v_dst[idx] =
                    0.25 * (v_src[r0 + c0] + v_src[r0 + c1] + v_src[r1 + c0] + v_src[r1 + c1]);
            }
        }
    }
    Ok((y_out, uv_out))
}

/// RGB `[F, 3, H, W]` -> 8-bit-level Y (`[F, H, W]`) and UV (`[F, 2, H/2, W/2]`).
pub fn rgb_to_yuv420(
    image_fchw: &[f32],
    num_frames: usize,
    height: usize,
    width: usize,
    color_space: ColorSpace,
    color_range: ColorRange,
) -> Result<(Vec<f32>, Vec<f32>), YuvError> {
    let (mut y, mut uv) = rgb_to_yuv420_unit(image_fchw, num_frames, height, width, color_space)?;
    apply_color_range_in_place(&mut y, &mut uv, color_range, 8)?;
    Ok((y, uv))
}

/// Split 10-bit Y/UV code levels into planar `u16` Y, U, V.
pub fn yuv420_planes_u16(
    y: &[f32],
    uv: &[f32],
    num_frames: usize,
    height: usize,
    width: usize,
) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    let half_hw = (height / 2) * (width / 2);
    let y16: Vec<u16> = y
        .iter()
        .map(|&v| v.round().clamp(0.0, 1023.0) as u16)
        .collect();
    let mut u16_buf = Vec::with_capacity(num_frames * half_hw);
    let mut v16_buf = Vec::with_capacity(num_frames * half_hw);
    for f in 0..num_frames {
        let base = f * 2 * half_hw;
        u16_buf.extend(
            uv[base..base + half_hw]
                .iter()
                .map(|&v| v.round().clamp(0.0, 1023.0) as u16),
        );
        v16_buf.extend(
            uv[base + half_hw..base + 2 * half_hw]
                .iter()
                .map(|&v| v.round().clamp(0.0, 1023.0) as u16),
        );
    }
    (y16, u16_buf, v16_buf)
}

/// RGB float `[0, 1]` `[F, 3, H, W]` -> planar `u16` Y, U, V (`yuv420p10`).
pub fn rgb_to_yuv420p10(
    image_fchw: &[f32],
    num_frames: usize,
    height: usize,
    width: usize,
    color_space: ColorSpace,
    color_range: ColorRange,
) -> Result<(Vec<u16>, Vec<u16>, Vec<u16>), YuvError> {
    let (mut y, mut uv) = rgb_to_yuv420_unit(image_fchw, num_frames, height, width, color_space)?;
    apply_color_range_in_place(&mut y, &mut uv, color_range, 10)?;
    Ok(yuv420_planes_u16(&y, &uv, num_frames, height, width))
}

/// Straight RGBA float `[0, 1]` `[F, 4, H, W]` -> planar `u16` Y, U, V, A `[F, 4, H, W]`.
pub fn rgba_to_yuva444p10(
    image_fchw: &[f32],
    num_frames: usize,
    height: usize,
    width: usize,
    color_space: ColorSpace,
    color_range: ColorRange,
) -> Result<Vec<u16>, YuvError> {
    let hw = height * width;
    let expected = num_frames * 4 * hw;
    if image_fchw.len() != expected {
        return Err(YuvError(format!(
            "Expected [{num_frames}, 4, {height}, {width}] RGBA ({expected}), got {}",
            image_fchw.len()
        )));
    }
    let mut rgb_only = Vec::with_capacity(num_frames * 3 * hw);
    for f in 0..num_frames {
        let base = f * 4 * hw;
        rgb_only.extend_from_slice(&image_fchw[base..base + 3 * hw]);
    }
    let yuv = rgb_to_yuv(&rgb_only, num_frames, height, width, color_space)?;
    let mut out = vec![0u16; expected];

    for f in 0..num_frames {
        let src_yuv = &yuv[f * 3 * hw..(f + 1) * 3 * hw];
        let mut y = src_yuv[..hw].to_vec();
        let mut uv = src_yuv[hw..3 * hw].to_vec();
        apply_color_range_in_place(&mut y, &mut uv, color_range, 10)?;

        let a_src = &image_fchw[f * 4 * hw + 3 * hw..(f + 1) * 4 * hw];
        let dst = &mut out[f * 4 * hw..(f + 1) * 4 * hw];

        for i in 0..hw {
            dst[i] = y[i].round().clamp(0.0, 1023.0) as u16;
            dst[hw + i] = uv[i].round().clamp(0.0, 1023.0) as u16;
            dst[2 * hw + i] = uv[hw + i].round().clamp(0.0, 1023.0) as u16;
            dst[3 * hw + i] = (a_src[i] * 1023.0).round().clamp(0.0, 1023.0) as u16;
        }
    }
    Ok(out)
}

/// Pack Y + UV into I420 `[F, H * 3 / 2, W]` `u8`.
pub fn pack_i420(y: &[f32], uv: &[f32], num_frames: usize, height: usize, width: usize) -> Vec<u8> {
    let hw = height * width;
    let half_hw = (height / 2) * (width / 2);
    let frame_bytes = hw + 2 * half_hw;
    let mut out = Vec::with_capacity(num_frames * frame_bytes);

    for f in 0..num_frames {
        for &v in &y[f * hw..(f + 1) * hw] {
            out.push(v.clamp(0.0, 255.0) as u8);
        }
        let uv_base = f * 2 * half_hw;
        for &v in &uv[uv_base..uv_base + 2 * half_hw] {
            out.push(v.clamp(0.0, 255.0) as u8);
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FrameConverter {
    Rgb24,
    Yuv420pBt709,
}

impl FrameConverter {
    pub fn convert(
        self,
        frames_fchw: &[f32],
        num_frames: usize,
        height: usize,
        width: usize,
    ) -> Result<Vec<u8>, YuvError> {
        match self {
            FrameConverter::Rgb24 => {
                let hw = height * width;
                let expected = num_frames * 3 * hw;
                if frames_fchw.len() != expected {
                    return Err(YuvError(format!(
                        "expected {expected} floats, got {}",
                        frames_fchw.len()
                    )));
                }
                let mut out = Vec::with_capacity(expected);
                for f in 0..num_frames {
                    let base = f * 3 * hw;
                    let r = &frames_fchw[base..base + hw];
                    let g = &frames_fchw[base + hw..base + 2 * hw];
                    let b = &frames_fchw[base + 2 * hw..base + 3 * hw];
                    for i in 0..hw {
                        out.push((r[i].clamp(0.0, 1.0) * 255.0) as u8);
                        out.push((g[i].clamp(0.0, 1.0) * 255.0) as u8);
                        out.push((b[i].clamp(0.0, 1.0) * 255.0) as u8);
                    }
                }
                Ok(out)
            }
            FrameConverter::Yuv420pBt709 => {
                let (y, uv) = rgb_to_yuv420(
                    frames_fchw,
                    num_frames,
                    height,
                    width,
                    ColorSpace::Bt709,
                    ColorRange::Mpeg,
                )?;
                Ok(pack_i420(&y, &uv, num_frames, height, width))
            }
        }
    }

    pub const fn pixel_format(self) -> PixelFormat {
        match self {
            FrameConverter::Rgb24 => PixelFormat::Rgb24,
            FrameConverter::Yuv420pBt709 => PixelFormat::Yuv420p,
        }
    }

    pub const fn color_space(self) -> Option<ColorSpace> {
        match self {
            FrameConverter::Rgb24 => None,
            FrameConverter::Yuv420pBt709 => Some(ColorSpace::Bt709),
        }
    }

    pub const fn color_range(self) -> Option<ColorRange> {
        match self {
            FrameConverter::Rgb24 => None,
            FrameConverter::Yuv420pBt709 => Some(ColorRange::Mpeg),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn black_and_white_bt709_mpeg_10bit() {
        // 1 frame, 2x2 black
        let black = vec![0.0f32; 3 * 4];
        let (y, u, v) =
            rgb_to_yuv420p10(&black, 1, 2, 2, ColorSpace::Bt709, ColorRange::Mpeg).unwrap();
        assert_eq!(y, vec![64, 64, 64, 64]);
        assert_eq!(u, vec![512]);
        assert_eq!(v, vec![512]);

        // 1 frame, 2x2 white
        let white = vec![1.0f32; 3 * 4];
        let (y, u, v) =
            rgb_to_yuv420p10(&white, 1, 2, 2, ColorSpace::Bt709, ColorRange::Mpeg).unwrap();
        assert_eq!(y, vec![940, 940, 940, 940]);
        assert_eq!(u, vec![512]);
        assert_eq!(v, vec![512]);
    }
}
