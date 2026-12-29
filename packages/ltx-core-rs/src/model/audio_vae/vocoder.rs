//! Audio Vocoder (mel-spectrogram -> PCM waveform).
//!
//! Port of `ltx_core/model/audio_vae/vocoder.py`.

use candle_core::{Result, Tensor};
use candle_nn::{conv1d, Conv1d, Conv1dConfig, Module, VarBuilder};

pub struct Vocoder {
    pub conv_pre: Conv1d,
    pub conv_post: Conv1d,
    pub output_sample_rate: usize,
}

impl Vocoder {
    pub fn load(
        in_channels: usize,
        upsample_initial_channel: usize,
        out_channels: usize,
        output_sample_rate: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let cfg = Conv1dConfig {
            padding: 3,
            ..Default::default()
        };
        Ok(Self {
            conv_pre: conv1d(in_channels, upsample_initial_channel, 7, cfg, vb.pp("conv_pre"))?,
            conv_post: conv1d(upsample_initial_channel, out_channels, 7, cfg, vb.pp("conv_post"))?,
            output_sample_rate,
        })
    }

    pub fn forward(&self, mel: &Tensor) -> Result<Tensor> {
        let h = candle_nn::ops::leaky_relu(&self.conv_pre.forward(mel)?, 0.1)?;
        self.conv_post.forward(&h)?.tanh()
    }
}
