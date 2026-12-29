//! Tensor utility functions (RMSNorm, velocity <-> denoised conversions).
//!
//! Port of `ltx_core/utils.py`.

use candle_core::{DType, Result, Tensor, D};

/// Root-mean-square (RMS) normalize `x` over its last dimension.
pub fn rms_norm(x: &Tensor, weight: Option<&Tensor>, eps: f64) -> Result<Tensor> {
    let orig_dtype = x.dtype();
    let x_f32 = x.to_dtype(DType::F32)?;
    let sq_mean = x_f32.sqr()?.mean_keepdim(D::Minus1)?;
    let rsqrt = (sq_mean + eps)?.sqrt()?.recip()?;
    let mut normed = x_f32.broadcast_mul(&rsqrt)?.to_dtype(orig_dtype)?;
    if let Some(w) = weight {
        normed = normed.broadcast_mul(w)?;
    }
    Ok(normed)
}

/// Convert sample and its denoised version to velocity: `(sample - denoised) / sigma`.
pub fn to_velocity(sample: &Tensor, sigma: f64, denoised_sample: &Tensor) -> Result<Tensor> {
    if sigma == 0.0 {
        candle_core::bail!("Sigma can't be 0.0");
    }
    let orig_dtype = sample.dtype();
    let s = sample.to_dtype(DType::F32)?;
    let d = denoised_sample.to_dtype(DType::F32)?;
    ((s - d)? / sigma)?.to_dtype(orig_dtype)
}

/// Convert sample and its denoising velocity to denoised sample: `sample - velocity * sigma`.
pub fn to_denoised(sample: &Tensor, velocity: &Tensor, sigma: f64) -> Result<Tensor> {
    let orig_dtype = sample.dtype();
    let s = sample.to_dtype(DType::F32)?;
    let v = velocity.to_dtype(DType::F32)?;
    (s - (v * sigma)?)?.to_dtype(orig_dtype)
}

/// Tensor-sigma overload of `to_denoised` supporting per-token / per-batch sigmas.
pub fn to_denoised_tensor(sample: &Tensor, velocity: &Tensor, sigma: &Tensor) -> Result<Tensor> {
    let orig_dtype = sample.dtype();
    let s = sample.to_dtype(DType::F32)?;
    let v = velocity.to_dtype(DType::F32)?;
    let sig = sigma.to_dtype(DType::F32)?;
    (s - v.broadcast_mul(&sig)?)?.to_dtype(orig_dtype)
}
