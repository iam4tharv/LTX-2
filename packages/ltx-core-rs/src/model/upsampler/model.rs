//! Latent 2x Spatial Upsampler.
//!
//! Port of `ltx_core/model/upsampler/model.py` (2D spatial upsampler path).

use candle_core::{Result, Tensor};
use candle_nn::{conv2d, group_norm, ops::silu, Conv2d, Conv2dConfig, GroupNorm, Module, VarBuilder};

pub struct ResBlock2d {
    conv1: Conv2d,
    norm1: GroupNorm,
    conv2: Conv2d,
    norm2: GroupNorm,
}

impl ResBlock2d {
    pub fn load(channels: usize, vb: VarBuilder) -> Result<Self> {
        let cfg = Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        Ok(Self {
            conv1: conv2d(channels, channels, 3, cfg, vb.pp("conv1"))?,
            norm1: group_norm(32, channels, 1e-6, vb.pp("norm1"))?,
            conv2: conv2d(channels, channels, 3, cfg, vb.pp("conv2"))?,
            norm2: group_norm(32, channels, 1e-6, vb.pp("norm2"))?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = silu(&self.norm1.forward(&self.conv1.forward(x)?)?)?;
        let h = self.norm2.forward(&self.conv2.forward(&h)?)?;
        silu(&(x + h)?)
    }
}

/// 2D PixelShuffle (`r = 2`): `[N, C * 4, H, W] -> [N, C, H * 2, W * 2]`.
pub fn pixel_shuffle_2d(x: &Tensor, upscale_factor: usize) -> Result<Tensor> {
    let (n, c_in, h, w) = x.dims4()?;
    let r = upscale_factor;
    let c = c_in / (r * r);
    x.reshape((n, c, r, r, h, w))?
        .permute((0, 1, 4, 2, 5, 3))?
        .contiguous()?
        .reshape((n, c, h * r, w * r))
}

pub struct LatentUpsampler {
    initial_conv: Conv2d,
    initial_norm: GroupNorm,
    res_blocks: Vec<ResBlock2d>,
    upsampler_conv: Conv2d,
    post_upsample_res_blocks: Vec<ResBlock2d>,
    final_conv: Conv2d,
}

impl LatentUpsampler {
    pub fn load(
        in_channels: usize,
        mid_channels: usize,
        num_blocks_per_stage: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let cfg = Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        let initial_conv = conv2d(in_channels, mid_channels, 3, cfg, vb.pp("initial_conv"))?;
        let initial_norm = group_norm(32, mid_channels, 1e-6, vb.pp("initial_norm"))?;

        let mut res_blocks = Vec::with_capacity(num_blocks_per_stage);
        let res_vb = vb.pp("res_blocks");
        for i in 0..num_blocks_per_stage {
            res_blocks.push(ResBlock2d::load(mid_channels, res_vb.pp(i))?);
        }

        let upsampler_conv = conv2d(
            mid_channels,
            4 * mid_channels,
            3,
            cfg,
            vb.pp("upsampler").pp("0"),
        )?;

        let mut post_upsample_res_blocks = Vec::with_capacity(num_blocks_per_stage);
        let post_vb = vb.pp("post_upsample_res_blocks");
        for i in 0..num_blocks_per_stage {
            post_upsample_res_blocks.push(ResBlock2d::load(mid_channels, post_vb.pp(i))?);
        }

        let final_conv = conv2d(mid_channels, in_channels, 3, cfg, vb.pp("final_conv"))?;

        Ok(Self {
            initial_conv,
            initial_norm,
            res_blocks,
            upsampler_conv,
            post_upsample_res_blocks,
            final_conv,
        })
    }

    /// `[B, C, F, H, W] -> [B, C, F, 2*H, 2*W]`
    pub fn forward(&self, latent: &Tensor) -> Result<Tensor> {
        let (b, c, f, h, w) = latent.dims5()?;
        let mut x = latent
            .permute((0, 2, 1, 3, 4))?
            .contiguous()?
            .reshape((b * f, c, h, w))?;

        x = silu(&self.initial_norm.forward(&self.initial_conv.forward(&x)?)?)?;
        for blk in &self.res_blocks {
            x = blk.forward(&x)?;
        }
        x = pixel_shuffle_2d(&self.upsampler_conv.forward(&x)?, 2)?;
        for blk in &self.post_upsample_res_blocks {
            x = blk.forward(&x)?;
        }
        x = self.final_conv.forward(&x)?;

        let (_, c_out, h_out, w_out) = x.dims4()?;
        x.reshape((b, f, c_out, h_out, w_out))?
            .permute((0, 2, 1, 3, 4))?
            .contiguous()
    }
}
