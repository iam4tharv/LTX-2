//! Two-stage Distilled Audio-Video Pipeline.
//!
//! Port of `ltx_pipelines/distilled.py`.

use candle_core::{DType, Device, Result, Tensor};

use crate::components::diffusion_steps::EulerAncestralDiffusionStep;
use crate::components::noisers::randn_seeded;
use crate::components::patchifiers::{get_pixel_coords, AudioPatchifier, VideoLatentPatchifier};
use crate::components::schedulers::{DISTILLED_SIGMA_VALUES, STAGE_2_DISTILLED_SIGMA_VALUES};
use crate::model::transformer::model::{Modality, X0Model};
use crate::model::upsampler::model::LatentUpsampler;
use crate::types::{
    AudioLatentShape, LatentState, VideoLatentShape, VideoPixelShape, VIDEO_SCALE_FACTORS,
};

pub const ANCESTRAL_NOISE_SEED_OFFSET: u64 = 10000;
pub const ANCESTRAL_STAGE_2_NOISE_SEED_OFFSET: u64 = 20000;

/// Run an ancestral Euler denoising loop over `sigmas` for joint video + audio latents.
pub fn euler_ancestral_denoising_loop(
    sigmas: &[f32],
    mut video_state: Option<LatentState>,
    mut audio_state: Option<LatentState>,
    model: &X0Model,
    v_context: Option<&Tensor>,
    a_context: Option<&Tensor>,
    seed: u64,
    eta: f64,
    s_noise: f64,
) -> Result<(Option<LatentState>, Option<LatentState>)> {
    let stepper = EulerAncestralDiffusionStep { eta, s_noise };
    let num_steps = sigmas.len().saturating_sub(1);

    for step_idx in 0..num_steps {
        let sigma = sigmas[step_idx];
        let v_mod = match (&video_state, v_context) {
            (Some(vs), Some(ctx)) => {
                let b = vs.latent.dim(0)?;
                let n = vs.latent.dim(1)?;
                let ts = Tensor::full(sigma, (b, n), vs.latent.device())?;
                let sig = Tensor::full(sigma, (b, 1, 1), vs.latent.device())?;
                Some(Modality {
                    latent: vs.latent.clone(),
                    timesteps: ts,
                    positions: vs.positions.clone(),
                    context: ctx.clone(),
                    context_mask: None,
                    sigma: sig,
                })
            }
            _ => None,
        };

        let a_mod = match (&audio_state, a_context) {
            (Some(aus), Some(ctx)) => {
                let b = aus.latent.dim(0)?;
                let n = aus.latent.dim(1)?;
                let ts = Tensor::full(sigma, (b, n), aus.latent.device())?;
                let sig = Tensor::full(sigma, (b, 1, 1), aus.latent.device())?;
                Some(Modality {
                    latent: aus.latent.clone(),
                    timesteps: ts,
                    positions: aus.positions.clone(),
                    context: ctx.clone(),
                    context_mask: None,
                    sigma: sig,
                })
            }
            _ => None,
        };

        let (vx0, ax0) = model.forward(v_mod.as_ref(), a_mod.as_ref())?;

        if let (Some(vs), Some(denoised)) = (&mut video_state, vx0) {
            let noise = if eta > 0.0 && sigmas[step_idx + 1] > 0.0 {
                Some(randn_seeded(
                    vs.latent.dims(),
                    seed + step_idx as u64,
                    vs.latent.dtype(),
                    vs.latent.device(),
                )?)
            } else {
                None
            };
            vs.latent = stepper.step(&vs.latent, &denoised, sigmas, step_idx, noise.as_ref())?;
        }

        if let (Some(aus), Some(denoised)) = (&mut audio_state, ax0) {
            let noise = if eta > 0.0 && sigmas[step_idx + 1] > 0.0 {
                Some(randn_seeded(
                    aus.latent.dims(),
                    seed + 1000 + step_idx as u64,
                    aus.latent.dtype(),
                    aus.latent.device(),
                )?)
            } else {
                None
            };
            aus.latent = stepper.step(&aus.latent, &denoised, sigmas, step_idx, noise.as_ref())?;
        }
    }

    Ok((video_state, audio_state))
}

/// Initialize noisy `LatentState` for video at stage 1.
pub fn init_video_latent_state(
    pixel_shape: VideoPixelShape,
    latent_channels: usize,
    seed: u64,
    dtype: DType,
    device: &Device,
) -> Result<(LatentState, VideoLatentShape)> {
    let patchifier = VideoLatentPatchifier::new(1);
    let latent_shape =
        VideoLatentShape::from_pixel_shape(pixel_shape, latent_channels, VIDEO_SCALE_FACTORS);
    let n_tokens = patchifier.get_token_count(latent_shape);
    let bounds = patchifier.get_patch_grid_bounds(latent_shape, device)?;
    let pixel_bounds = get_pixel_coords(&bounds, VIDEO_SCALE_FACTORS, true)?;
    let positions = pixel_bounds.mean(3)?;
    let latent = randn_seeded(
        &[pixel_shape.batch, n_tokens, latent_channels],
        seed,
        dtype,
        device,
    )?;
    let mask = Tensor::ones((pixel_shape.batch, n_tokens, 1), dtype, device)?;
    let clean = Tensor::zeros((pixel_shape.batch, n_tokens, latent_channels), dtype, device)?;
    Ok((LatentState::new(latent, mask, positions, clean), latent_shape))
}

/// Initialize noisy `LatentState` for audio at stage 1.
pub fn init_audio_latent_state(
    pixel_shape: VideoPixelShape,
    channels: usize,
    mel_bins: usize,
    seed: u64,
    dtype: DType,
    device: &Device,
) -> Result<(LatentState, AudioLatentShape)> {
    let patchifier = AudioPatchifier::new(1, 16000, 160, 4, true);
    let latent_shape =
        AudioLatentShape::from_video_pixel_shape(pixel_shape, channels, mel_bins, 16000, 160, 4);
    let n_tokens = patchifier.get_token_count(latent_shape);
    let bounds = patchifier.get_patch_grid_bounds(latent_shape, device)?;
    let positions = bounds.mean(3)?;
    let feat_dim = channels * mel_bins;
    let latent = randn_seeded(&[pixel_shape.batch, n_tokens, feat_dim], seed, dtype, device)?;
    let mask = Tensor::ones((pixel_shape.batch, n_tokens, 1), dtype, device)?;
    let clean = Tensor::zeros((pixel_shape.batch, n_tokens, feat_dim), dtype, device)?;
    Ok((LatentState::new(latent, mask, positions, clean), latent_shape))
}

/// Run the full 2-stage distilled latent denoising + 2x spatial upsampling.
pub fn run_distilled_stages(
    pixel_shape: VideoPixelShape,
    model: &X0Model,
    upsampler: &LatentUpsampler,
    v_context: &Tensor,
    a_context: &Tensor,
    seed: u64,
    dtype: DType,
    device: &Device,
) -> Result<(Tensor, Tensor)> {
    let half_shape = VideoPixelShape {
        height: pixel_shape.height / 2,
        width: pixel_shape.width / 2,
        ..pixel_shape
    };
    let v_channels = model.velocity_model.config.in_channels;
    let (v_state_1, v_shape_1) =
        init_video_latent_state(half_shape, v_channels, seed, dtype, device)?;
    let (a_state_1, a_shape_1) =
        init_audio_latent_state(half_shape, 8, 16, seed + 1, dtype, device)?;

    // Stage 1: 8-step ancestral Euler at half resolution
    let (v_s1, a_s1) = euler_ancestral_denoising_loop(
        &DISTILLED_SIGMA_VALUES,
        Some(v_state_1),
        Some(a_state_1),
        model,
        Some(v_context),
        Some(a_context),
        seed + ANCESTRAL_NOISE_SEED_OFFSET,
        1.0,
        1.0,
    )?;

    let patchifier = VideoLatentPatchifier::new(1);
    let v_latent_1 = patchifier.unpatchify(&v_s1.unwrap().latent, v_shape_1)?;
    let v_latent_up = upsampler.forward(&v_latent_1)?;

    // Stage 2: 3-step refinement at full resolution
    let v_shape_2 =
        VideoLatentShape::from_pixel_shape(pixel_shape, v_channels, VIDEO_SCALE_FACTORS);
    let v_patched_up = patchifier.patchify(&v_latent_up)?;
    let s2_sigma = STAGE_2_DISTILLED_SIGMA_VALUES[0] as f64;
    let s2_noise = randn_seeded(v_patched_up.dims(), seed + 2, dtype, device)?;
    let v_noisy_2 = ((v_patched_up * (1.0 - s2_sigma))? + (s2_noise * s2_sigma)?)?;

    let bounds_2 = patchifier.get_patch_grid_bounds(v_shape_2, device)?;
    let pos_2 = get_pixel_coords(&bounds_2, VIDEO_SCALE_FACTORS, true)?.mean(3)?;
    let n_tokens_2 = patchifier.get_token_count(v_shape_2);
    let v_state_2 = LatentState::new(
        v_noisy_2,
        Tensor::ones((pixel_shape.batch, n_tokens_2, 1), dtype, device)?,
        pos_2,
        Tensor::zeros_like(&v_latent_up)?,
    );

    let (v_s2, a_s2) = euler_ancestral_denoising_loop(
        &STAGE_2_DISTILLED_SIGMA_VALUES,
        Some(v_state_2),
        a_s1,
        model,
        Some(v_context),
        Some(a_context),
        seed + ANCESTRAL_STAGE_2_NOISE_SEED_OFFSET,
        1.0,
        1.0,
    )?;

    let v_out = patchifier.unpatchify(&v_s2.unwrap().latent, v_shape_2)?;
    let a_patchifier = AudioPatchifier::new(1, 16000, 160, 4, true);
    let a_out = a_patchifier.unpatchify(&a_s2.unwrap().latent, a_shape_1)?;
    Ok((v_out, a_out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::transformer::model::{LTXModel, LTXModelConfig};
    use candle_nn::{VarBuilder, VarMap};

    #[test]
    fn tiny_distilled_two_stage_pipeline() {
        let dev = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);

        let cfg = LTXModelConfig {
            num_attention_heads: 2,
            attention_head_dim: 16,
            in_channels: 8,
            out_channels: 8,
            num_layers: 1,
            cross_attention_dim: 16,
            audio_num_attention_heads: 2,
            audio_attention_head_dim: 8,
            audio_in_channels: 128,
            audio_out_channels: 128,
            audio_cross_attention_dim: 16,
            ..Default::default()
        };
        let model = X0Model::new(LTXModel::load(cfg, vb.pp("dit")).unwrap());
        let upsampler = LatentUpsampler::load(8, 32, 1, vb.pp("upsampler")).unwrap();

        let pixel_shape = VideoPixelShape {
            batch: 1,
            frames: 9,
            height: 64,
            width: 64,
            fps: 24.0,
        };
        let v_ctx = Tensor::zeros((1, 2, 16), DType::F32, &dev).unwrap();
        let a_ctx = Tensor::zeros((1, 2, 16), DType::F32, &dev).unwrap();

        let (v_out, a_out) =
            run_distilled_stages(pixel_shape, &model, &upsampler, &v_ctx, &a_ctx, 42, DType::F32, &dev)
                .unwrap();

        assert_eq!(v_out.dims5().unwrap(), (1, 8, 2, 2, 2));
        assert_eq!(a_out.dims4().unwrap().0, 1);
    }
}
