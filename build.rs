use std::env;
use std::process::Command;

fn parse_rustc_minor(version_output: &str) -> Option<(u32, u32)> {
    let token = version_output.split_whitespace().nth(1)?;
    let mut parts = token.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts
        .next()?
        .split(|c: char| !c.is_ascii_digit())
        .next()?
        .parse()
        .ok()?;
    Some((major, minor))
}

fn main() {
    println!("cargo::rustc-check-cfg=cfg(has_avx512)");
    println!("cargo::rerun-if-env-changed=RUSTC");

    // AVX-512 target features (`avx512f`, `avx512dq`, `avx512vl`) were
    // stabilized in Rust 1.89. Gate them so the crate still compiles on the
    // declared Rust 1.87 MSRV using the AVX2+FMA fallback.
    let rustc = env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    if let Ok(output) = Command::new(rustc).arg("--version").output() {
        if let Ok(text) = std::str::from_utf8(&output.stdout) {
            if let Some(version) = parse_rustc_minor(text) {
                if version >= (1, 89) {
                    println!("cargo::rustc-cfg=has_avx512");
                }
            }
        }
    }
}
