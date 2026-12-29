//! Memory-mapped safetensors checkpoint loader and metadata inspector.
//!
//! Port of `ltx_core/loader/` safetensors inspection & VarBuilder creation.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use candle_core::{DType, Device, Result};
use candle_nn::VarBuilder;
use memmap2::Mmap;
use safetensors::SafeTensors;

#[derive(Debug, Clone)]
pub struct SafetensorsHeaderInfo {
    pub metadata: HashMap<String, String>,
    pub tensor_count: usize,
    pub sample_tensors: Vec<(String, Vec<usize>, String)>,
}

/// Inspect a `.safetensors` file header via mmap without loading tensor data into RAM.
pub fn inspect_safetensors_header(path: impl AsRef<Path>) -> Result<SafetensorsHeaderInfo> {
    let file = File::open(path.as_ref())?;
    // SAFETY: read-only memory map of an immutable checkpoint file.
    let mmap = unsafe { Mmap::map(&file)? };
    let (_, raw_meta) = SafeTensors::read_metadata(&mmap)
        .map_err(|e| candle_core::Error::Msg(format!("safetensors metadata error: {e}")))?;

    let metadata = raw_meta.metadata().clone().unwrap_or_default();
    let tensors = raw_meta.tensors();
    let tensor_count = tensors.len();
    let mut sample_tensors = Vec::with_capacity(tensors.len().min(8));
    for (name, info) in tensors.into_iter().take(8) {
        sample_tensors.push((
            name,
            info.shape.clone(),
            format!("{:?}", info.dtype),
        ));
    }
    Ok(SafetensorsHeaderInfo {
        metadata,
        tensor_count,
        sample_tensors,
    })
}

/// Create a memory-mapped `VarBuilder` from one or more `.safetensors` files.
///
/// # Safety
/// The underlying files must not be mutated while the returned `VarBuilder` is alive.
pub unsafe fn var_builder_from_safetensors<'a>(
    paths: &[impl AsRef<Path>],
    dtype: DType,
    device: &'a Device,
) -> Result<VarBuilder<'a>> {
    VarBuilder::from_mmaped_safetensors(paths, dtype, device)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inspect_downloaded_ltx25_headers_if_present() {
        let paths = [
            "/home/antigravity/LTX-2/models/ltx-2.5/vae/ltx-2.5-audio-vae-bf16.safetensors",
            "/home/antigravity/LTX-2/models/ltx-2.5/vae/ltx-2.5-video-vae-bf16.safetensors",
            "/home/antigravity/LTX-2/models/ltx-2.5/latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
            "/home/antigravity/LTX-2/models/ltx-2.5/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
            "/home/antigravity/LTX-2/models/ltx-2.5/diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
        ];
        for p in paths {
            if Path::new(p).exists() {
                if let Ok(info) = inspect_safetensors_header(p) {
                    assert!(info.tensor_count > 0, "expected tensors in {p}");
                }
            }
        }
    }
}
