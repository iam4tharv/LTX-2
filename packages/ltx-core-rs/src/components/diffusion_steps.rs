//! Euler and Ancestral Euler diffusion steps.
//!
//! Port of `ltx_core/components/diffusion_steps.py`.

use candle_core::{DType, Result, Tensor};

use crate::utils::to_velocity;

#[derive(Debug, Clone, Copy, Default)]
pub struct EulerDiffusionStep;

impl EulerDiffusionStep {
    pub fn step(
        &self,
        sample: &Tensor,
        denoised_sample: &Tensor,
        sigmas: &[f32],
        step_index: usize,
    ) -> Result<Tensor> {
        let sigma = sigmas[step_index] as f64;
        let sigma_next = sigmas[step_index + 1] as f64;
        let dt = sigma_next - sigma;
        let velocity = to_velocity(sample, sigma, denoised_sample)?;
        let orig_dtype = sample.dtype();
        (sample.to_dtype(DType::F32)? + (velocity.to_dtype(DType::F32)? * dt)?)?
            .to_dtype(orig_dtype)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct EulerAncestralDiffusionStep {
    pub eta: f64,
    pub s_noise: f64,
}

impl Default for EulerAncestralDiffusionStep {
    fn default() -> Self {
        Self {
            eta: 1.0,
            s_noise: 1.0,
        }
    }
}

impl EulerAncestralDiffusionStep {
    pub fn step(
        &self,
        sample: &Tensor,
        denoised_sample: &Tensor,
        sigmas: &[f32],
        step_index: usize,
        noise: Option<&Tensor>,
    ) -> Result<Tensor> {
        let sigma = sigmas[step_index] as f64;
        let sigma_next = sigmas[step_index + 1] as f64;
        let orig_dtype = sample.dtype();
        if sigma_next == 0.0 {
            return denoised_sample.to_dtype(orig_dtype);
        }
        if self.eta > 0.0 && noise.is_none() {
            candle_core::bail!("EulerAncestralDiffusionStep requires noise when eta > 0");
        }

        let x = sample.to_dtype(DType::F32)?;
        let denoised = denoised_sample.to_dtype(DType::F32)?;

        let downstep_ratio = 1.0 + (sigma_next / sigma - 1.0) * self.eta;
        let sigma_down = sigma_next * downstep_ratio;
        let sigma_down_ratio = sigma_down / sigma;

        let mut x_next = ((x * sigma_down_ratio)? + (denoised * (1.0 - sigma_down_ratio))?)?;

        if self.eta > 0.0 {
            let alpha_next = 1.0 - sigma_next;
            let alpha_down = 1.0 - sigma_down;
            let renoise_coeff = (sigma_next * sigma_next
                - sigma_down * sigma_down * (alpha_next * alpha_next) / (alpha_down * alpha_down))
                .max(0.0)
                .sqrt();
            let n = noise.unwrap().to_dtype(DType::F32)?;
            x_next = ((x_next * (alpha_next / alpha_down))? + (n * (self.s_noise * renoise_coeff))?)?;
        }
        x_next.to_dtype(orig_dtype)
    }
}
