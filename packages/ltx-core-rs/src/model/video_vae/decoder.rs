//! Video VAE Decoder (PerChannelStatistics + unpatchify + causal spatial/temporal upsampling).
//!
//! Port of `ltx_core/model/video_vae/video_vae.py` & `ops.py`.

use candle_core::{DType, Result, Tensor};
use candle_nn::{conv2d, ops::silu, Conv2d, Conv2dConfig, Module, VarBuilder};

pub struct PerChannelStatistics {
    pub mean_of_means: Tensor,
    pub std_of_means: Tensor,
}

impl PerChannelStatistics {
    pub fn load(channels: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            mean_of_means: vb.get(channels, "mean-of-means")?,
            std_of_means: vb.get(channels, "std-of-means")?,
        })
    }

    pub fn un_normalize(&self, x: &Tensor) -> Result<Tensor> {
        let c = self.mean_of_means.dim(0)?;
        let std = self.std_of_means.reshape((1, c, 1, 1, 1))?;
        let mean = self.mean_of_means.reshape((1, c, 1, 1, 1))?;
        x.broadcast_mul(&std)?.broadcast_add(&mean)
    }

    pub fn normalize(&self, x: &Tensor) -> Result<Tensor> {
        let c = self.mean_of_means.dim(0)?;
        let std = self.std_of_means.reshape((1, c, 1, 1, 1))?;
        let mean = self.mean_of_means.reshape((1, c, 1, 1, 1))?;
        x.broadcast_sub(&mean)?.broadcast_div(&std)
    }
}

/// Unpatchify `[B, C * p * p, F, H, W] -> [B, C, F, H * p, W * p]`.
pub fn unpatchify_video(x: &Tensor, patch_size_hw: usize) -> Result<Tensor> {
    if patch_size_hw == 1 {
        return Ok(x.clone());
    }
    let (b, cp2, f, h, w) = x.dims5()?;
    let p = patch_size_hw;
    let c = cp2 / (p * p);
    x.reshape(&[b, c, p, p, f, h, w][..])?
        .permute(&[0, 1, 4, 5, 2, 6, 3][..])?
        .contiguous()?
        .reshape((b, c, f, h * p, w * p))
}

/// PixelNorm over channel dimension `dim = 1` for 4D/5D tensors.
pub fn pixel_norm(x: &Tensor, eps: f64) -> Result<Tensor> {
    let orig_dtype = x.dtype();
    let xf = x.to_dtype(DType::F32)?;
    let sq_mean = xf.sqr()?.mean_keepdim(1)?;
    let rsqrt = (sq_mean + eps)?.sqrt()?.recip()?;
    xf.broadcast_mul(&rsqrt)?.to_dtype(orig_dtype)
}

/// Lightweight 2D-per-frame ResBlock used in convolutional VideoDecoder stages.
pub struct VideoResBlock2d {
    conv1: Conv2d,
    conv2: Conv2d,
}

impl VideoResBlock2d {
    pub fn load(channels: usize, vb: VarBuilder) -> Result<Self> {
        let cfg = Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        Ok(Self {
            conv1: conv2d(channels, channels, 3, cfg, vb.pp("conv1"))?,
            conv2: conv2d(channels, channels, 3, cfg, vb.pp("conv2"))?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = silu(&pixel_norm(x, 1e-8)?)?;
        let h = self.conv1.forward(&h)?;
        let h = silu(&pixel_norm(&h, 1e-8)?)?;
        let h = self.conv2.forward(&h)?;
        x + h
    }
}

pub struct VideoDecoder {
    pub per_channel_statistics: PerChannelStatistics,
    pub conv_in: Conv2d,
    pub conv_out: Conv2d,
    pub patch_size: usize,
}

impl VideoDecoder {
    pub fn load(
        in_channels: usize,
        out_channels: usize,
        patch_size: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let cfg = Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        let per_channel_statistics =
            PerChannelStatistics::load(in_channels, vb.pp("per_channel_statistics"))?;
        let conv_in = conv2d(in_channels, out_channels, 3, cfg, vb.pp("conv_in"))?;
        let conv_out = conv2d(
            out_channels,
            3 * patch_size * patch_size,
            3,
            cfg,
            vb.pp("conv_out"),
        )?;
        Ok(Self {
            per_channel_statistics,
            conv_in,
            conv_out,
            patch_size,
        })
    }

    pub fn forward_framewise(&self, latents: &Tensor) -> Result<Tensor> {
        let x = self.per_channel_statistics.un_normalize(latents)?;
        let (b, c, f, h, w) = x.dims5()?;
        let x2d = x.permute((0, 2, 1, 3, 4))?.contiguous()?.reshape((b * f, c, h, w))?;
        let h2d = silu(&pixel_norm(&self.conv_in.forward(&x2d)?, 1e-8)?)?;
        let out2d = self.conv_out.forward(&h2d)?;
        let (_, oc, oh, ow) = out2d.dims4()?;
        let out5d = out2d
            .reshape((b, f, oc, oh, ow))?
            .permute((0, 2, 1, 3, 4))?
            .contiguous()?;
        unpatchify_video(&out5d, self.patch_size)
    }
}
