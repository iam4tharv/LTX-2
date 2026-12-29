use std::env;

use ltx_core_rs::loader::inspect_safetensors_header;

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        eprintln!("Usage: ltx_inspect <path/to/model.safetensors> ...");
        std::process::exit(1);
    }
    for path in args {
        match inspect_safetensors_header(&path) {
            Ok(info) => {
                println!(
                    "{path}: {} tensors, {} metadata keys",
                    info.tensor_count,
                    info.metadata.len()
                );
                for (name, shape, dtype) in &info.sample_tensors {
                    println!("  {name}: {shape:?} ({dtype})");
                }
            }
            Err(err) => {
                eprintln!("{path}: ERROR: {err}");
            }
        }
    }
}
