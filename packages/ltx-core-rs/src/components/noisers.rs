//! Deterministic seeded Gaussian noiser.
//!
//! Port of `ltx_core/components/noisers.py`.

use candle_core::{DType, Device, Result, Tensor};
use rand::Rng;
use rand_chacha::rand_core::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::types::LatentState;

/// Generate standard normal tensor using deterministic ChaCha8Rng.
pub fn randn_seeded(shape: &[usize], seed: u64, dtype: DType, device: &Device) -> Result<Tensor> {
    let n: usize = shape.iter().product();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut data = Vec::with_capacity(n);
    // Box-Muller transform for standard normal samples.
    while data.len() < n {
        let u1: f64 = rng.random::<f64>().max(1e-12);
        let u2: f64 = rng.random::<f64>();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        data.push((r * theta.cos()) as f32);
        if data.len() < n {
            data.push((r * theta.sin()) as f32);
        }
    }
    Tensor::from_vec(data, shape, device)?.to_dtype(dtype)
}

#[derive(Debug, Clone, Copy)]
pub struct GaussianNoiser {
    pub seed: u64,
}

impl GaussianNoiser {
    pub fn new(seed: u64) -> Self {
        Self { seed }
    }

    pub fn add_noise(&self, state: &LatentState, noise_scale: f64) -> Result<LatentState> {
        let dims = state.latent.dims().to_vec();
        let noise = randn_seeded(&dims, self.seed, state.latent.dtype(), state.latent.device())?;
        let scaled_noise = (noise * noise_scale)?;
        let one_minus_mask = (1.0 - &state.denoise_mask)?;
        let latent = (scaled_noise.broadcast_mul(&state.denoise_mask)?
            + state.latent.broadcast_mul(&one_minus_mask)?)?;
        Ok(LatentState {
            latent,
            denoise_mask: state.denoise_mask.clone(),
            positions: state.positions.clone(),
            clean_latent: state.clean_latent.clone(),
        })
    }
}
