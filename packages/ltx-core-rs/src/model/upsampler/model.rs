//! Latent 2x Spatial Upsampler (2D & 3D Conv3d).
//!
//! Port of `ltx_core/model/upsampler/model.py` & `res_block.py` & `pixel_shuffle.py`.

use std::path::Path;

use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{group_norm, ops::silu, Conv2d, Conv2dConfig, GroupNorm, Module, VarBuilder};
use serde::Deserialize;

use crate::loader::{inspect_safetensors_header, var_builder_from_safetensors};

/// Pure-Candle 3D convolution (`kernel_size = 3`, `padding = 1`, `stride = 1`)
/// implemented via `conv2d` accumulation over the `kd = 3` temporal kernel slices.
pub struct Conv3d {
    slices: [Conv2d; 3],
    bias: Option<Tensor>,
}

impl Conv3d {
    pub fn load(in_channels: usize, out_channels: usize, vb: VarBuilder) -> Result<Self> {
        // Weight shape: [out_channels, in_channels, kd=3, kh=3, kw=3]
        let w = vb.get((out_channels, in_channels, 3, 3, 3), "weight")?;
        let bias = vb.get(out_channels, "bias").ok();
        let cfg = Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        let s0 = Conv2d::new(w.narrow(2, 0, 1)?.squeeze(2)?.contiguous()?, None, cfg);
        let s1 = Conv2d::new(w.narrow(2, 1, 1)?.squeeze(2)?.contiguous()?, None, cfg);
        let s2 = Conv2d::new(w.narrow(2, 2, 1)?.squeeze(2)?.contiguous()?, None, cfg);
        Ok(Self {
            slices: [s0, s1, s2],
            bias,
        })
    }

    /// Forward `[B, C_in, F, H, W] -> [B, C_out, F, H, W]` with temporal padding=1.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (b, _c, f, _h, _w) = x.dims5()?;
        let mut frames = Vec::with_capacity(f);
        for t in 0..f {
            let x_cur = x.narrow(2, t, 1)?.squeeze(2)?;
            let mut acc = self.slices[1].forward(&x_cur)?;
            if t > 0 {
                let x_prev = x.narrow(2, t - 1, 1)?.squeeze(2)?;
                acc = (acc + self.slices[0].forward(&x_prev)?)?;
            }
            if t + 1 < f {
                let x_next = x.narrow(2, t + 1, 1)?.squeeze(2)?;
                acc = (acc + self.slices[2].forward(&x_next)?)?;
            }
            if let Some(bias) = &self.bias {
                let c_out = bias.dim(0)?;
                acc = acc.broadcast_add(&bias.reshape((1, c_out, 1, 1))?)?;
            }
            frames.push(acc.unsqueeze(2)?);
        }
        let refs: Vec<&Tensor> = frames.iter().collect();
        let out = Tensor::cat(&refs, 2)?;
        let _ = b;
        Ok(out)
    }
}

/// GroupNorm over 5D `[B, C, F, H, W]` (normalizing across `[C/groups, F, H, W]`).
fn group_norm_5d(gn: &GroupNorm, x: &Tensor) -> Result<Tensor> {
    let (b, c, f, h, w) = x.dims5()?;
    // Flatten F*H*W into spatial dim so candle_nn::GroupNorm's 4D/ND path applies cleanly.
    let x4 = x.reshape((b, c, f, h * w))?;
    gn.forward(&x4)?.reshape((b, c, f, h, w))
}

pub struct ResBlock3d {
    conv1: Conv3d,
    norm1: GroupNorm,
    conv2: Conv3d,
    norm2: GroupNorm,
}

impl ResBlock3d {
    pub fn load(channels: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            conv1: Conv3d::load(channels, channels, vb.pp("conv1"))?,
            norm1: group_norm(32, channels, 1e-6, vb.pp("norm1"))?,
            conv2: Conv3d::load(channels, channels, vb.pp("conv2"))?,
            norm2: group_norm(32, channels, 1e-6, vb.pp("norm2"))?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = silu(&group_norm_5d(&self.norm1, &self.conv1.forward(x)?)?)?;
        let h = group_norm_5d(&self.norm2, &self.conv2.forward(&h)?)?;
        silu(&(x + h)?)
    }
}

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
            conv1: candle_nn::conv2d(channels, channels, 3, cfg, vb.pp("conv1"))?,
            norm1: group_norm(32, channels, 1e-6, vb.pp("norm1"))?,
            conv2: candle_nn::conv2d(channels, channels, 3, cfg, vb.pp("conv2"))?,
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

#[derive(Debug, Deserialize)]
pub struct UpsamplerConfig {
    #[serde(default = "default_in_channels")]
    pub in_channels: usize,
    #[serde(default = "default_mid_channels")]
    pub mid_channels: usize,
    #[serde(default = "default_blocks")]
    pub num_blocks_per_stage: usize,
    #[serde(default = "default_dims")]
    pub dims: usize,
}

fn default_in_channels() -> usize {
    128
}
fn default_mid_channels() -> usize {
    512
}
fn default_blocks() -> usize {
    4
}
fn default_dims() -> usize {
    3
}

pub enum LatentUpsampler {
    D2 {
        initial_conv: Conv2d,
        initial_norm: GroupNorm,
        res_blocks: Vec<ResBlock2d>,
        upsampler_conv: Conv2d,
        post_upsample_res_blocks: Vec<ResBlock2d>,
        final_conv: Conv2d,
    },
    D3 {
        initial_conv: Conv3d,
        initial_norm: GroupNorm,
        res_blocks: Vec<ResBlock3d>,
        upsampler_conv: Conv2d,
        post_upsample_res_blocks: Vec<ResBlock3d>,
        final_conv: Conv3d,
    },
}

impl LatentUpsampler {
    pub fn load(
        in_channels: usize,
        mid_channels: usize,
        num_blocks_per_stage: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        Self::load_with_dims(in_channels, mid_channels, num_blocks_per_stage, 2, vb)
    }

    pub fn load_with_dims(
        in_channels: usize,
        mid_channels: usize,
        num_blocks_per_stage: usize,
        dims: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        let cfg = Conv2dConfig {
            padding: 1,
            ..Default::default()
        };
        if dims == 3 {
            let initial_conv = Conv3d::load(in_channels, mid_channels, vb.pp("initial_conv"))?;
            let initial_norm = group_norm(32, mid_channels, 1e-6, vb.pp("initial_norm"))?;

            let mut res_blocks = Vec::with_capacity(num_blocks_per_stage);
            let res_vb = vb.pp("res_blocks");
            for i in 0..num_blocks_per_stage {
                res_blocks.push(ResBlock3d::load(mid_channels, res_vb.pp(i))?);
            }

            let upsampler_conv = candle_nn::conv2d(
                mid_channels,
                4 * mid_channels,
                3,
                cfg,
                vb.pp("upsampler").pp("0"),
            )?;

            let mut post_upsample_res_blocks = Vec::with_capacity(num_blocks_per_stage);
            let post_vb = vb.pp("post_upsample_res_blocks");
            for i in 0..num_blocks_per_stage {
                post_upsample_res_blocks.push(ResBlock3d::load(mid_channels, post_vb.pp(i))?);
            }

            let final_conv = Conv3d::load(mid_channels, in_channels, vb.pp("final_conv"))?;

            Ok(Self::D3 {
                initial_conv,
                initial_norm,
                res_blocks,
                upsampler_conv,
                post_upsample_res_blocks,
                final_conv,
            })
        } else {
            let initial_conv =
                candle_nn::conv2d(in_channels, mid_channels, 3, cfg, vb.pp("initial_conv"))?;
            let initial_norm = group_norm(32, mid_channels, 1e-6, vb.pp("initial_norm"))?;

            let mut res_blocks = Vec::with_capacity(num_blocks_per_stage);
            let res_vb = vb.pp("res_blocks");
            for i in 0..num_blocks_per_stage {
                res_blocks.push(ResBlock2d::load(mid_channels, res_vb.pp(i))?);
            }

            let upsampler_conv = candle_nn::conv2d(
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

            let final_conv =
                candle_nn::conv2d(mid_channels, in_channels, 3, cfg, vb.pp("final_conv"))?;

            Ok(Self::D2 {
                initial_conv,
                initial_norm,
                res_blocks,
                upsampler_conv,
                post_upsample_res_blocks,
                final_conv,
            })
        }
    }

    /// Load directly from a pretrained LTX-2.5 spatial upscaler `.safetensors` file.
    pub fn from_safetensors(path: impl AsRef<Path>, dtype: DType, device: &Device) -> Result<Self> {
        let info = inspect_safetensors_header(path.as_ref())?;
        let cfg: UpsamplerConfig = if let Some(cfg_json) = info.metadata.get("config") {
            serde_json::from_str(cfg_json)
                .map_err(|e| candle_core::Error::Msg(format!("upsampler config JSON: {e}")))?
        } else {
            UpsamplerConfig {
                in_channels: 128,
                mid_channels: 1024,
                num_blocks_per_stage: 4,
                dims: 3,
            }
        };
        // SAFETY: immutable checkpoint file.
        let vb = unsafe { var_builder_from_safetensors(&[path.as_ref()], dtype, device)? };
        Self::load_with_dims(
            cfg.in_channels,
            cfg.mid_channels,
            cfg.num_blocks_per_stage,
            cfg.dims,
            vb,
        )
    }

    /// `[B, C, F, H, W] -> [B, C, F, 2*H, 2*W]`
    pub fn forward(&self, latent: &Tensor) -> Result<Tensor> {
        match self {
            Self::D2 {
                initial_conv,
                initial_norm,
                res_blocks,
                upsampler_conv,
                post_upsample_res_blocks,
                final_conv,
            } => {
                let (b, c, f, h, w) = latent.dims5()?;
                let mut x = latent
                    .permute((0, 2, 1, 3, 4))?
                    .contiguous()?
                    .reshape((b * f, c, h, w))?;

                x = silu(&initial_norm.forward(&initial_conv.forward(&x)?)?)?;
                for blk in res_blocks {
                    x = blk.forward(&x)?;
                }
                x = pixel_shuffle_2d(&upsampler_conv.forward(&x)?, 2)?;
                for blk in post_upsample_res_blocks {
                    x = blk.forward(&x)?;
                }
                x = final_conv.forward(&x)?;

                let (_, c_out, h_out, w_out) = x.dims4()?;
                x.reshape((b, f, c_out, h_out, w_out))?
                    .permute((0, 2, 1, 3, 4))?
                    .contiguous()
            }
            Self::D3 {
                initial_conv,
                initial_norm,
                res_blocks,
                upsampler_conv,
                post_upsample_res_blocks,
                final_conv,
            } => {
                let mut x = silu(&group_norm_5d(initial_norm, &initial_conv.forward(latent)?)?)?;
                for blk in res_blocks {
                    x = blk.forward(&x)?;
                }
                let (b, c, f, h, w) = x.dims5()?;
                let x2d = x
                    .permute((0, 2, 1, 3, 4))?
                    .contiguous()?
                    .reshape((b * f, c, h, w))?;
                let up2d = pixel_shuffle_2d(&upsampler_conv.forward(&x2d)?, 2)?;
                let (_, c_up, h_up, w_up) = up2d.dims4()?;
                x = up2d
                    .reshape((b, f, c_up, h_up, w_up))?
                    .permute((0, 2, 1, 3, 4))?
                    .contiguous()?;

                for blk in post_upsample_res_blocks {
                    x = blk.forward(&x)?;
                }
                final_conv.forward(&x)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_and_run_real_ltx25_upsampler_if_present() {
        let p = "/home/antigravity/LTX-2/models/ltx-2.5/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors";
        if Path::new(p).exists() {
            let dev = Device::Cpu;
            // Load BF16 weights on CPU and test with F32 cast or BF16?
            // Candle CPU conv2d runs in F32; loading as F32 casts BF16->F32 on load.
            let upsampler = LatentUpsampler::from_safetensors(p, DType::F32, &dev).unwrap();
            let x = Tensor::zeros((1, 128, 2, 4, 4), DType::F32, &dev).unwrap();
            let y = upsampler.forward(&x).unwrap();
            assert_eq!(y.dims5().unwrap(), (1, 128, 2, 8, 8));
        }
    }
}
