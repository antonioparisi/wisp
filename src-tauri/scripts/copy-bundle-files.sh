#!/bin/bash
set -e

BUNDLE="/Users/ant/Documents/projects/wisp/src-tauri/target/release/bundle/macos/Wisp.app"

# Copy Swift library to Frameworks
mkdir -p "$BUNDLE/Contents/Frameworks"
cp /Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/lib/swift-5.5/macosx/libswift_Concurrency.dylib "$BUNDLE/Contents/Frameworks/"

# Copy whisper model to Resources
#mkdir -p "$BUNDLE/Contents/Resources"
#cp /Users/ant/Documents/projects/wisp/src-tauri/ggml-large-v3-turbo.bin "$BUNDLE/Contents/Resources/"
#cp -R /Users/ant/Documents/projects/wisp/src-tauri/ggml-large-v3-turbo-encoder.mlmodelc "$BUNDLE/Contents/Resources/"

echo "Bundle files copied successfully"
ls -la "$BUNDLE/Contents/Frameworks/"
ls -la "$BUNDLE/Contents/MacOS/"
