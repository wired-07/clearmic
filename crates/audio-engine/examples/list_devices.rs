use audio_engine::list_devices;

fn main() {
    match list_devices() {
        Ok(list) => {
            println!("Platform: {}", list.platform);
            println!(
                "BlackHole detected: {} ({:?})",
                list.blackhole_detected, list.blackhole_device
            );
            println!("VB-Cable Input detected: {:?}", list.vbcable_device);

            println!("\n=== INPUT DEVICES ({}) ===", list.inputs.len());
            for d in &list.inputs {
                println!(
                    "  [{}] {} | default={} | rate={:?} | 48k={} | virtual={} | id={}",
                    if d.is_default { "*" } else { " " },
                    d.name,
                    d.is_default,
                    d.default_sample_rate,
                    d.supports_48khz,
                    d.is_virtual,
                    d.id
                );
            }

            println!("\n=== OUTPUT DEVICES ({}) ===", list.outputs.len());
            for d in &list.outputs {
                println!(
                    "  [{}] {} | default={} | rate={:?} | 48k={} | virtual={} | id={}",
                    if d.is_default { "*" } else { " " },
                    d.name,
                    d.is_default,
                    d.default_sample_rate,
                    d.supports_48khz,
                    d.is_virtual,
                    d.id
                );
            }
        }
        Err(e) => {
            eprintln!("Failed to list devices: {e}");
            std::process::exit(1);
        }
    }
}
