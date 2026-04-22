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

        println!("cargo:rustc-link-arg=-Wl,-rpath,@executable_path/../../Resources/scripts");
        println!("cargo:rustc-link-arg=-Wl,-rpath,/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/lib/swift-5.5/macosx");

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
