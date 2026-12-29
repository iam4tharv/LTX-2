//! Video and Audio latent patchifiers.
//!
//! Port of `ltx_core/components/patchifiers.py`.

use candle_core::{DType, Device, Result, Tensor};

use crate::types::{AudioLatentShape, SpatioTemporalScaleFactors, VideoLatentShape};

#[derive(Debug, Clone, Copy)]
pub struct VideoLatentPatchifier {
    pub patch_size: (usize, usize, usize),
}

impl VideoLatentPatchifier {
    pub fn new(patch_size: usize) -> Self {
        Self {
            patch_size: (1, patch_size, patch_size),
        }
    }

    pub fn get_token_count(&self, tgt_shape: VideoLatentShape) -> usize {
        (tgt_shape.frames / self.patch_size.0)
            * (tgt_shape.height / self.patch_size.1)
            * (tgt_shape.width / self.patch_size.2)
    }

    /// `[B, C, F, H, W] -> [B, F*H'*W', C*p1*p2*p3]`
    pub fn patchify(&self, latents: &Tensor) -> Result<Tensor> {
        let (b, c, f, h, w) = latents.dims5()?;
        let (p1, p2, p3) = self.patch_size;
        let gf = f / p1;
        let gh = h / p2;
        let gw = w / p3;

        latents
            .reshape(&[b, c, gf, p1, gh, p2, gw, p3][..])?
            .permute(&[0, 2, 4, 6, 1, 3, 5, 7][..])?
            .contiguous()?
            .reshape((b, gf * gh * gw, c * p1 * p2 * p3))
    }

    /// `[B, F*H'*W', C*p2*p3] -> [B, C, F, H, W]`
    pub fn unpatchify(&self, latents: &Tensor, output_shape: VideoLatentShape) -> Result<Tensor> {
        let (p1, p2, p3) = self.patch_size;
        if p1 != 1 {
            candle_core::bail!("Temporal patch size must be 1 for symmetric patchifier");
        }
        let b = output_shape.batch;
        let c = output_shape.channels;
        let gf = output_shape.frames / p1;
        let gh = output_shape.height / p2;
        let gw = output_shape.width / p3;

        latents
            .reshape(&[b, gf, gh, gw, c, p2, p3][..])?
            .permute(&[0, 4, 1, 2, 5, 3, 6][..])?
            .contiguous()?
            .reshape((b, c, gf, gh * p2, gw * p3))
    }

    /// Returns `[batch, 3, num_patches, 2]` i64/f32 bounds `[start, end)`.
    pub fn get_patch_grid_bounds(
        &self,
        output_shape: VideoLatentShape,
        device: &Device,
    ) -> Result<Tensor> {
        let (p1, p2, p3) = self.patch_size;
        let gf = output_shape.frames / p1;
        let gh = output_shape.height / p2;
        let gw = output_shape.width / p3;
        let num_patches = gf * gh * gw;

        let mut data = vec![0f32; 3 * num_patches * 2];
        let mut idx = 0;
        for f in (0..output_shape.frames).step_by(p1) {
            for h in (0..output_shape.height).step_by(p2) {
                for w in (0..output_shape.width).step_by(p3) {
                    // dim 0: frame
                    data[idx * 2] = f as f32;
                    data[idx * 2 + 1] = (f + p1) as f32;
                    // dim 1: height
                    data[(num_patches + idx) * 2] = h as f32;
                    data[(num_patches + idx) * 2 + 1] = (h + p2) as f32;
                    // dim 2: width
                    data[(2 * num_patches + idx) * 2] = w as f32;
                    data[(2 * num_patches + idx) * 2 + 1] = (w + p3) as f32;
                    idx += 1;
                }
            }
        }
        let grid = Tensor::from_vec(data, (1, 3, num_patches, 2), device)?;
        grid.repeat((output_shape.batch, 1, 1, 1))
    }
}

/// Map latent `[start, end)` bounds `(B, 3, N, 2)` to pixel-space coordinates.
pub fn get_pixel_coords(
    latent_coords: &Tensor,
    scale_factors: SpatioTemporalScaleFactors,
    causal_fix: bool,
) -> Result<Tensor> {
    let t = (latent_coords.narrow(1, 0, 1)? * scale_factors.time as f64)?;
    let t = if causal_fix {
        let shift = 1.0 - scale_factors.time as f64;
        (t + shift)?.maximum(0.0)?
    } else {
        t
    };
    let h = (latent_coords.narrow(1, 1, 1)? * scale_factors.height as f64)?;
    let w = (latent_coords.narrow(1, 2, 1)? * scale_factors.width as f64)?;
    Tensor::cat(&[&t, &h, &w], 1)
}

#[derive(Debug, Clone, Copy)]
pub struct AudioPatchifier {
    pub patch_size: usize,
    pub sample_rate: usize,
    pub hop_length: usize,
    pub audio_latent_downsample_factor: usize,
    pub is_causal: bool,
}

impl AudioPatchifier {
    pub fn new(
        patch_size: usize,
        sample_rate: usize,
        hop_length: usize,
        audio_latent_downsample_factor: usize,
        is_causal: bool,
    ) -> Self {
        Self {
            patch_size,
            sample_rate,
            hop_length,
            audio_latent_downsample_factor,
            is_causal,
        }
    }

    pub fn get_token_count(&self, tgt_shape: AudioLatentShape) -> usize {
        tgt_shape.frames
    }

    /// `[B, C, T, M] -> [B, T, C * M]`
    pub fn patchify(&self, audio_latents: &Tensor) -> Result<Tensor> {
        let (b, c, t, m) = audio_latents.dims4()?;
        audio_latents
            .permute((0, 2, 1, 3))?
            .contiguous()?
            .reshape((b, t, c * m))
    }

    /// `[B, T, C * M] -> [B, C, T, M]`
    pub fn unpatchify(&self, audio_latents: &Tensor, output_shape: AudioLatentShape) -> Result<Tensor> {
        let (b, t, _) = audio_latents.dims3()?;
        audio_latents
            .reshape((b, t, output_shape.channels, output_shape.mel_bins))?
            .permute((0, 2, 1, 3))?
            .contiguous()
    }

    fn latent_time_in_sec(&self, idx: usize) -> f32 {
        let mut mel_frame = idx * self.audio_latent_downsample_factor;
        if self.is_causal {
            let causal_offset = 1usize;
            mel_frame = (mel_frame + causal_offset).saturating_sub(self.audio_latent_downsample_factor);
        }
        mel_frame as f32 * self.hop_length as f32 / self.sample_rate as f32
    }

    /// Returns `[batch, 1, frames, 2]` timestamps in seconds `[start, end)`.
    pub fn get_patch_grid_bounds(
        &self,
        output_shape: AudioLatentShape,
        device: &Device,
    ) -> Result<Tensor> {
        let t = output_shape.frames;
        let mut data = Vec::with_capacity(t * 2);
        let start_offset = 1usize;
        for i in 0..t {
            let s = self.latent_time_in_sec(i + start_offset);
            let e = self.latent_time_in_sec(i + start_offset + self.patch_size);
            data.push(s);
            data.push(e);
        }
        let grid = Tensor::from_vec(data, (1, 1, t, 2), device)?.to_dtype(DType::F32)?;
        grid.repeat((output_shape.batch, 1, 1, 1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_patchify_roundtrip() {
        let dev = Device::Cpu;
        let p = VideoLatentPatchifier::new(1);
        let shape = VideoLatentShape {
            batch: 1,
            channels: 4,
            frames: 2,
            height: 3,
            width: 5,
        };
        let x = Tensor::arange(0f32, 120.0, &dev)
            .unwrap()
            .reshape(&shape.to_dims())
            .unwrap();
        let patched = p.patchify(&x).unwrap();
        assert_eq!(patched.dims3().unwrap(), (1, 30, 4));
        let unpatched = p.unpatchify(&patched, shape).unwrap();
        let diff = (x - unpatched).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap();
        assert!(diff < 1e-6);
    }

    #[test]
    fn audio_patchify_roundtrip() {
        let dev = Device::Cpu;
        let p = AudioPatchifier::new(1, 16000, 160, 4, true);
        let shape = AudioLatentShape {
            batch: 1,
            channels: 8,
            frames: 5,
            mel_bins: 16,
        };
        let x = Tensor::zeros(&shape.to_dims(), DType::F32, &dev).unwrap();
        let patched = p.patchify(&x).unwrap();
        assert_eq!(patched.dims3().unwrap(), (1, 5, 128));
        let unpatched = p.unpatchify(&patched, shape).unwrap();
        assert_eq!(unpatched.dims4().unwrap(), (1, 8, 5, 16));
    }
}
