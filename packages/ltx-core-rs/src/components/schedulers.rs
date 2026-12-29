//! Diffusion noise schedulers and distilled sigma schedules.
//!
//! Port of `ltx_core/components/schedulers.py` and distilled sigma constants.

use candle_core::{Device, Result, Tensor};

pub const BASE_SHIFT_ANCHOR: usize = 1024;
pub const MAX_SHIFT_ANCHOR: usize = 4096;

pub const DISTILLED_SIGMA_VALUES: [f32; 9] = [
    1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0,
];

pub const STAGE_2_DISTILLED_SIGMA_VALUES: [f32; 4] = [0.909375, 0.725, 0.421875, 0.0];

pub fn distilled_sigmas(device: &Device) -> Result<Tensor> {
    Tensor::from_slice(&DISTILLED_SIGMA_VALUES, DISTILLED_SIGMA_VALUES.len(), device)
}

pub fn stage_2_distilled_sigmas(device: &Device) -> Result<Tensor> {
    Tensor::from_slice(
        &STAGE_2_DISTILLED_SIGMA_VALUES,
        STAGE_2_DISTILLED_SIGMA_VALUES.len(),
        device,
    )
}

#[derive(Debug, Clone, Copy)]
pub struct LTX2Scheduler {
    pub max_shift: f64,
    pub base_shift: f64,
    pub stretch: bool,
    pub terminal: f64,
}

impl Default for LTX2Scheduler {
    fn default() -> Self {
        Self {
            max_shift: 2.05,
            base_shift: 0.95,
            stretch: true,
            terminal: 0.1,
        }
    }
}

impl LTX2Scheduler {
    pub fn execute(&self, steps: usize, tokens: Option<usize>, device: &Device) -> Result<Tensor> {
        let tokens = tokens.unwrap_or(MAX_SHIFT_ANCHOR);
        let x1 = BASE_SHIFT_ANCHOR as f64;
        let x2 = MAX_SHIFT_ANCHOR as f64;
        let mm = (self.max_shift - self.base_shift) / (x2 - x1);
        let b = self.base_shift - mm * x1;
        let sigma_shift = (tokens as f64) * mm + b;
        let exp_shift = sigma_shift.exp();

        let mut sigmas = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            let s = 1.0 - (i as f64) / (steps as f64);
            let val = if s != 0.0 {
                exp_shift / (exp_shift + (1.0 / s - 1.0))
            } else {
                0.0
            };
            sigmas.push(val);
        }

        if self.stretch {
            let last_non_zero = sigmas
                .iter()
                .rev()
                .find(|&&v| v != 0.0)
                .copied()
                .unwrap_or(1.0);
            let scale_factor = (1.0 - last_non_zero) / (1.0 - self.terminal);
            for v in sigmas.iter_mut() {
                if *v != 0.0 {
                    *v = 1.0 - ((1.0 - *v) / scale_factor);
                }
            }
        }

        let sigmas_f32: Vec<f32> = sigmas.into_iter().map(|v| v as f32).collect();
        Tensor::from_vec(sigmas_f32, steps + 1, device)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scheduler_endpoints() {
        let sched = LTX2Scheduler::default();
        let sigmas = sched.execute(8, Some(4096), &Device::Cpu).unwrap();
        let v: Vec<f32> = sigmas.to_vec1().unwrap();
        assert_eq!(v.len(), 9);
        assert!((v[0] - 1.0).abs() < 1e-6);
        assert!((v[7] - 0.1).abs() < 1e-5);
        assert_eq!(v[8], 0.0);
    }
}
