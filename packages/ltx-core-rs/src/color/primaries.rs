//! Linear primaries: gamut basis, conversion, and EXR chromaticity tags.
//!
//! Port of `ltx_core/color/primaries.py`.
//! Matrices and chromaticities follow `colour-science` (Bradford CAT).

use std::fmt;
use std::sync::OnceLock;

pub type Mat3 = [[f32; 3]; 3];
type Mat3F64 = [[f64; 3]; 3];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Primaries {
    Rec709,
    Ap1,
    Ap0,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrimariesError(pub String);

impl fmt::Display for PrimariesError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for PrimariesError {}

#[derive(Clone, Copy)]
struct RgbColourspace {
    primaries: [[f64; 2]; 3],
    whitepoint: [f64; 2],
}

const CS_ACES2065_1: RgbColourspace = RgbColourspace {
    primaries: [[0.73470, 0.26530], [0.00000, 1.00000], [0.00010, -0.07700]],
    whitepoint: [0.32168, 0.33767],
};

const CS_ACESCG: RgbColourspace = RgbColourspace {
    primaries: [[0.713, 0.293], [0.165, 0.830], [0.128, 0.044]],
    whitepoint: [0.32168, 0.33767],
};

const CS_REC709: RgbColourspace = RgbColourspace {
    primaries: [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]],
    whitepoint: [0.3127, 0.3290],
};

const CS_REC2020: RgbColourspace = RgbColourspace {
    primaries: [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]],
    whitepoint: [0.3127, 0.3290],
};

const BRADFORD: Mat3F64 = [
    [0.8951000, 0.2664000, -0.1614000],
    [-0.7502000, 1.7135000, 0.0367000],
    [0.0389000, -0.0685000, 1.0296000],
];

fn xy_to_xyz(xy: [f64; 2]) -> [f64; 3] {
    let [x, y] = xy;
    [x / y, 1.0, (1.0 - x - y) / y]
}

fn mat3_mul_vec(m: &Mat3F64, v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn mat3_mul(a: &Mat3F64, b: &Mat3F64) -> Mat3F64 {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
        }
    }
    out
}

fn mat3_inv(m: &Mat3F64) -> Mat3F64 {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let c10 = m[0][2] * m[2][1] - m[0][1] * m[2][2];
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = m[0][1] * m[2][0] - m[0][0] * m[2][1];
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = m[0][2] * m[1][0] - m[0][0] * m[1][2];
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];

    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    let inv_det = 1.0 / det;
    [
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ]
}

fn npm(cs: &RgbColourspace) -> Mat3F64 {
    let r = xy_to_xyz(cs.primaries[0]);
    let g = xy_to_xyz(cs.primaries[1]);
    let b = xy_to_xyz(cs.primaries[2]);
    let p = [
        [r[0], g[0], b[0]],
        [r[1], g[1], b[1]],
        [r[2], g[2], b[2]],
    ];
    let w = xy_to_xyz(cs.whitepoint);
    let s = mat3_mul_vec(&mat3_inv(&p), w);
    [
        [p[0][0] * s[0], p[0][1] * s[1], p[0][2] * s[2]],
        [p[1][0] * s[0], p[1][1] * s[1], p[1][2] * s[2]],
        [p[2][0] * s[0], p[2][1] * s[1], p[2][2] * s[2]],
    ]
}

fn bradford_cat(src_wp: [f64; 2], dst_wp: [f64; 2]) -> Mat3F64 {
    let src_lms = mat3_mul_vec(&BRADFORD, xy_to_xyz(src_wp));
    let dst_lms = mat3_mul_vec(&BRADFORD, xy_to_xyz(dst_wp));
    let diag = [
        [dst_lms[0] / src_lms[0], 0.0, 0.0],
        [0.0, dst_lms[1] / src_lms[1], 0.0],
        [0.0, 0.0, dst_lms[2] / src_lms[2]],
    ];
    let bradford_inv = mat3_inv(&BRADFORD);
    mat3_mul(&bradford_inv, &mat3_mul(&diag, &BRADFORD))
}

fn rgb_to_rgb_f64(src: &RgbColourspace, dst: &RgbColourspace) -> Mat3F64 {
    let m_src = npm(src);
    let m_dst_inv = mat3_inv(&npm(dst));
    if src.whitepoint == dst.whitepoint {
        mat3_mul(&m_dst_inv, &m_src)
    } else {
        let cat = bradford_cat(src.whitepoint, dst.whitepoint);
        mat3_mul(&m_dst_inv, &mat3_mul(&cat, &m_src))
    }
}

fn to_f32_mat(m: Mat3F64) -> Mat3 {
    [
        [m[0][0] as f32, m[0][1] as f32, m[0][2] as f32],
        [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32],
        [m[2][0] as f32, m[2][1] as f32, m[2][2] as f32],
    ]
}

struct PrimariesMatrices {
    acescg_to_srgb: Mat3,
    srgb_to_acescg: Mat3,
    acescg_to_aces2065_1: Mat3,
    aces2065_1_to_acescg: Mat3,
    aces2065_1_to_srgb: Mat3,
    srgb_to_aces2065_1: Mat3,
    rec709_to_2020: Mat3,
    acescg_to_2020: Mat3,
    aces2065_1_to_2020: Mat3,
}

fn matrices() -> &'static PrimariesMatrices {
    static MATRICES: OnceLock<PrimariesMatrices> = OnceLock::new();
    MATRICES.get_or_init(|| {
        let acescg_to_srgb = rgb_to_rgb_f64(&CS_ACESCG, &CS_REC709);
        let acescg_to_aces2065_1 = rgb_to_rgb_f64(&CS_ACESCG, &CS_ACES2065_1);
        let aces2065_1_to_srgb = rgb_to_rgb_f64(&CS_ACES2065_1, &CS_REC709);

        PrimariesMatrices {
            acescg_to_srgb: to_f32_mat(acescg_to_srgb),
            srgb_to_acescg: to_f32_mat(mat3_inv(&acescg_to_srgb)),
            acescg_to_aces2065_1: to_f32_mat(acescg_to_aces2065_1),
            aces2065_1_to_acescg: to_f32_mat(mat3_inv(&acescg_to_aces2065_1)),
            aces2065_1_to_srgb: to_f32_mat(aces2065_1_to_srgb),
            srgb_to_aces2065_1: to_f32_mat(mat3_inv(&aces2065_1_to_srgb)),
            rec709_to_2020: to_f32_mat(rgb_to_rgb_f64(&CS_REC709, &CS_REC2020)),
            acescg_to_2020: to_f32_mat(rgb_to_rgb_f64(&CS_ACESCG, &CS_REC2020)),
            aces2065_1_to_2020: to_f32_mat(rgb_to_rgb_f64(&CS_ACES2065_1, &CS_REC2020)),
        }
    })
}

/// Apply a 3x3 primaries matrix to a planar `[F, 3, H, W]` buffer (or `[3, H, W]` with `num_frames = 1`).
pub fn apply_primaries_matrix(
    video_chw: &[f32],
    num_frames: usize,
    height: usize,
    width: usize,
    mat: &Mat3,
) -> Result<Vec<f32>, PrimariesError> {
    let hw = height * width;
    let expected = num_frames * 3 * hw;
    if video_chw.len() != expected {
        return Err(PrimariesError(format!(
            "expected {expected} floats for [{num_frames}, 3, {height}, {width}], got {}",
            video_chw.len()
        )));
    }
    let mut out = vec![0.0f32; expected];
    for f in 0..num_frames {
        let base = f * 3 * hw;
        let r_in = &video_chw[base..base + hw];
        let g_in = &video_chw[base + hw..base + 2 * hw];
        let b_in = &video_chw[base + 2 * hw..base + 3 * hw];

        let (r_out, rest) = out[base..base + 3 * hw].split_at_mut(hw);
        let (g_out, b_out) = rest.split_at_mut(hw);

        for i in 0..hw {
            let r = r_in[i];
            let g = g_in[i];
            let b = b_in[i];
            r_out[i] = mat[0][0] * r + mat[0][1] * g + mat[0][2] * b;
            g_out[i] = mat[1][0] * r + mat[1][1] * g + mat[1][2] * b;
            b_out[i] = mat[2][0] * r + mat[2][1] * g + mat[2][2] * b;
        }
    }
    Ok(out)
}

impl Primaries {
    pub fn as_str(self) -> &'static str {
        match self {
            Primaries::Rec709 => "rec709",
            Primaries::Ap1 => "ap1",
            Primaries::Ap0 => "ap0",
        }
    }

    const fn colourspace(self) -> &'static RgbColourspace {
        match self {
            Primaries::Rec709 => &CS_REC709,
            Primaries::Ap1 => &CS_ACESCG,
            Primaries::Ap0 => &CS_ACES2065_1,
        }
    }

    /// CIE 1931 (x, y) whitepoint coordinates.
    pub fn whitepoint(self) -> (f64, f64) {
        let w = self.colourspace().whitepoint;
        (w[0], w[1])
    }

    /// EXR `chromaticities` header order: `(Rx, Ry, Gx, Gy, Bx, By, Wx, Wy)`.
    pub fn exr_chromaticities(self) -> [f64; 8] {
        let cs = self.colourspace();
        [
            cs.primaries[0][0],
            cs.primaries[0][1],
            cs.primaries[1][0],
            cs.primaries[1][1],
            cs.primaries[2][0],
            cs.primaries[2][1],
            cs.whitepoint[0],
            cs.whitepoint[1],
        ]
    }

    /// 3x3 linear map from this basis to Rec.2020 (for HLG).
    pub fn matrix_to_rec2020(self) -> Mat3 {
        let m = matrices();
        match self {
            Primaries::Rec709 => m.rec709_to_2020,
            Primaries::Ap1 => m.acescg_to_2020,
            Primaries::Ap0 => m.aces2065_1_to_2020,
        }
    }

    /// Convert linear light from this basis into `target`.
    pub fn to(
        self,
        target: Primaries,
        video_chw: &[f32],
        num_frames: usize,
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>, PrimariesError> {
        if self == target {
            let expected = num_frames * 3 * height * width;
            if video_chw.len() != expected {
                return Err(PrimariesError(format!(
                    "expected {expected} floats, got {}",
                    video_chw.len()
                )));
            }
            return Ok(video_chw.to_vec());
        }
        let m = matrices();
        let mat = match (self, target) {
            (Primaries::Rec709, Primaries::Ap1) => &m.srgb_to_acescg,
            (Primaries::Ap1, Primaries::Rec709) => &m.acescg_to_srgb,
            (Primaries::Ap1, Primaries::Ap0) => &m.acescg_to_aces2065_1,
            (Primaries::Ap0, Primaries::Ap1) => &m.aces2065_1_to_acescg,
            (Primaries::Rec709, Primaries::Ap0) => &m.srgb_to_aces2065_1,
            (Primaries::Ap0, Primaries::Rec709) => &m.aces2065_1_to_srgb,
            _ => unreachable!(),
        };
        apply_primaries_matrix(video_chw, num_frames, height, width, mat)
    }

    /// Linear light in this basis -> Rec.2020 (HLG master space).
    pub fn to_rec2020(
        self,
        video_chw: &[f32],
        num_frames: usize,
        height: usize,
        width: usize,
    ) -> Result<Vec<f32>, PrimariesError> {
        let mat = self.matrix_to_rec2020();
        apply_primaries_matrix(video_chw, num_frames, height, width, &mat)
    }
}

/// Linear ACEScg (AP1) -> linear sRGB/Rec.709 primaries.
pub fn apply_acescg_to_srgb(
    video_chw: &[f32],
    num_frames: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>, PrimariesError> {
    Primaries::Ap1.to(Primaries::Rec709, video_chw, num_frames, height, width)
}

/// Linear sRGB/Rec.709 -> linear ACEScg (AP1) primaries.
pub fn apply_srgb_to_acescg(
    video_chw: &[f32],
    num_frames: usize,
    height: usize,
    width: usize,
) -> Result<Vec<f32>, PrimariesError> {
    Primaries::Rec709.to(Primaries::Ap1, video_chw, num_frames, height, width)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_rec709_ap1_ap0() {
        let rgb = vec![0.5f32, 0.25, 0.75];
        let ap1 = apply_srgb_to_acescg(&rgb, 1, 1, 1).unwrap();
        let back = apply_acescg_to_srgb(&ap1, 1, 1, 1).unwrap();
        for (a, b) in rgb.iter().zip(back.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} != {b}");
        }

        let ap0 = Primaries::Ap1.to(Primaries::Ap0, &ap1, 1, 1, 1).unwrap();
        let back709 = Primaries::Ap0.to(Primaries::Rec709, &ap0, 1, 1, 1).unwrap();
        for (a, b) in rgb.iter().zip(back709.iter()) {
            assert!((a - b).abs() < 1e-5, "{a} != {b}");
        }
    }

    #[test]
    fn d65_white_preserved_to_rec2020() {
        let white = vec![1.0f32, 1.0, 1.0];
        let out = Primaries::Rec709.to_rec2020(&white, 1, 1, 1).unwrap();
        for v in out {
            assert!((v - 1.0).abs() < 1e-5, "expected ~1.0, got {v}");
        }
    }
}
