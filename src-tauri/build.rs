fn main() {
    tauri_build::build();

    #[cfg(target_os = "macos")]
    {
        let swift_lib = std::process::Command::new("xcrun")
            .args(["--find", "swift"])
            .output()
            .map(|o| String::from_utf8(o.stdout).unwrap_or_default())
            .unwrap_or_default();

        let swift_lib = swift_lib.trim();
        if !swift_lib.is_empty() {
            let lib_path = std::path::Path::new(swift_lib)
                .parent()
                .unwrap()
                .parent()
                .unwrap()
                .join("lib/swift/macosx");

            println!("cargo:rustc-link-search=native={}", lib_path.display());
        }

        // ScreenCaptureKit's Swift code links `@rpath/libswift_Concurrency.dylib`.
        // Resolve it from the OS (present since macOS 12) — never from a path
        // that only exists on the build machine, like an Xcode toolchain:
        // without Xcode installed the app would fail to launch at all.
        println!("cargo:rustc-link-arg=-Wl,-rpath,/usr/lib/swift");

        // Link clang runtime to satisfy Objective-C @available checks from Metal backend
        if let Ok(output) = std::process::Command::new("clang")
            .arg("--print-runtime-dir")
            .output()
        {
            let dir = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if !dir.is_empty() {
                println!("cargo:rustc-link-search=native={}", dir);
                println!("cargo:rustc-link-lib=static=clang_rt.osx");
            }
        }
    }
}
