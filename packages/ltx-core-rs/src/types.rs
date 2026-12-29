//! Core shape and latent state types.
//!
//! Port of `ltx_core/types.py`.

use candle_core::{Device, Result, Tensor};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoPixelShape {
    pub batch: usize,
    pub frames: usize,
    pub height: usize,
    pub width: usize,
    pub fps: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpatioTemporalScaleFactors {
    pub time: usize,
    pub height: usize,
    pub width: usize,
}

impl Default for SpatioTemporalScaleFactors {
    fn default() -> Self {
        Self {
            time: 8,
            height: 32,
            width: 32,
        }
    }
}

pub const VIDEO_SCALE_FACTORS: SpatioTemporalScaleFactors = SpatioTemporalScaleFactors {
    time: 8,
    height: 32,
    width: 32,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoLatentShape {
    pub batch: usize,
    pub channels: usize,
    pub frames: usize,
    pub height: usize,
    pub width: usize,
}

impl VideoLatentShape {
    pub fn to_dims(&self) -> [usize; 5] {
        [self.batch, self.channels, self.frames, self.height, self.width]
    }

    pub fn token_count(&self) -> usize {
        self.frames * self.height * self.width
    }

    pub fn mask_shape(&self) -> Self {
        Self {
            channels: 1,
            ..*self
        }
    }

    pub fn from_pixel_shape(
        shape: VideoPixelShape,
        latent_channels: usize,
        scale_factors: SpatioTemporalScaleFactors,
    ) -> Self {
        let frames = (shape.frames - 1) / scale_factors.time + 1;
        let height = shape.height / scale_factors.height;
        let width = shape.width / scale_factors.width;
        Self {
            batch: shape.batch,
            channels: latent_channels,
            frames,
            height,
            width,
        }
    }

    pub fn upscale(&self, scale_factors: SpatioTemporalScaleFactors) -> Self {
        Self {
            channels: 3,
            frames: (self.frames - 1) * scale_factors.time + 1,
            height: self.height * scale_factors.height,
            width: self.width * scale_factors.width,
            ..*self
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioLatentShape {
    pub batch: usize,
    pub channels: usize,
    pub frames: usize,
    pub mel_bins: usize,
}

impl AudioLatentShape {
    pub fn to_dims(&self) -> [usize; 4] {
        [self.batch, self.channels, self.frames, self.mel_bins]
    }

    pub fn token_count(&self) -> usize {
        self.frames
    }

    pub fn mask_shape(&self) -> Self {
        Self {
            channels: 1,
            mel_bins: 1,
            ..*self
        }
    }

    pub fn from_video_pixel_shape(
        shape: VideoPixelShape,
        channels: usize,
        mel_bins: usize,
        sample_rate: usize,
        hop_length: usize,
        audio_latent_downsample_factor: usize,
    ) -> Self {
        let duration_sec = shape.frames as f64 / shape.fps as f64;
        let latents_per_sec =
            sample_rate as f64 / hop_length as f64 / audio_latent_downsample_factor as f64;
        let audio_frames = (duration_sec * latents_per_sec).round() as usize;
        Self {
            batch: shape.batch,
            channels,
            frames: audio_frames,
            mel_bins,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LatentState {
    pub latent: Tensor,
    pub denoise_mask: Tensor,
    pub positions: Tensor,
    pub clean_latent: Tensor,
}

impl LatentState {
    pub fn new(latent: Tensor, denoise_mask: Tensor, positions: Tensor, clean_latent: Tensor) -> Self {
        Self {
            latent,
            denoise_mask,
            positions,
            clean_latent,
        }
    }

    pub fn clone_to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            latent: self.latent.to_device(device)?,
            denoise_mask: self.denoise_mask.to_device(device)?,
            positions: self.positions.to_device(device)?,
            clean_latent: self.clean_latent.to_device(device)?,
        })
    }
}
