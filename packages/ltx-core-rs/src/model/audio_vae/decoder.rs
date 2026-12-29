//! Audio VAE Decoder (PerChannelStatistics + Causal Conv2D decoder).
//!
//! Port of `ltx_core/model/audio_vae/audio_vae.py`.

use candle_core::{Result, Tensor};
use candle_nn::{conv2d, ops::silu, Conv2d, Conv2dConfig, Module, VarBuilder};

use crate::model::video_vae::decoder::pixel_norm;

pub struct AudioPerChannelStatistics {
    pub mean_of_means: Tensor,
    pub std_of_means: Tensor,
}

impl AudioPerChannelStatistics {
    pub fn load(channels: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            mean_of_means: vb.get(channels, "mean-of-means")?,
            std_of_means: vb.get(channels, "std-of-means")?,
        })
    }

    pub fn un_normalize(&self, x: &Tensor) -> Result<Tensor> {
        let c = self.mean_of_means.dim(0)?;
        let std = self.std_of_means.reshape((1, c, 1, 1))?;
        let mean = self.mean_of_means.reshape((1, c, 1, 1))?;
        x.broadcast_mul(&std)?.broadcast_add(&mean)
    }
}

pub struct AudioDecoder {
    pub per_channel_statistics: AudioPerChannelStatistics,
    pub conv_in: Conv2d,
    pub conv_out: Conv2d,
}

impl AudioDecoder {
    pub fn load(in_channels: usize, mid_channels: usize, out_channels: usize, vb: VarBuilder) -> Result<Self> {
        let cfg = Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        Ok(Self {
            per_channel_statistics: AudioPerChannelStatistics::load(
                in_channels,
                vb.pp("per_channel_statistics"),
            )?,
            conv_in: conv2d(in_channels, mid_channels, 3, cfg, vb.pp("conv_in"))?,
            conv_out: conv2d(mid_channels, out_channels, 3, cfg, vb.pp("conv_out"))?,
        })
    }

    pub fn forward(&self, latents: &Tensor) -> Result<Tensor> {
        let x = self.per_channel_statistics.un_normalize(latents)?;
        let h = silu(&pixel_norm(&self.conv_in.forward(&x)?, 1e-8)?)?;
        self.conv_out.forward(&h)
    }
}
