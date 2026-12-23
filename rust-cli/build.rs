use std::process::Command;

fn main() {
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = Command::new("clang")
            .arg("--print-file-name=libclang_rt.osx.a")
            .output()
        {
            if out.status.success() {
                let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !path.is_empty() && path != "libclang_rt.osx.a" {
                    println!("cargo:rustc-link-arg={path}");
                }
            }
        }
    }
}
