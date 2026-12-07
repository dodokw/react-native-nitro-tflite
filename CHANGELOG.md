# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.1.2] — Unreleased

### Fixed

- Validate TypedArray type, view bounds, tensor byte count, and copy status in release builds. Each inference returns independent output buffers.
- Release native resources on failed loads and after the last live handle. Disposing one handle leaves other cached handles usable.
- Reject overlapping interpreter access and invalid reshape dimensions. Keep Android GPU creation, inference, resize, and teardown on one worker.
- Report Android download progress and a single completion event on both platforms. Reject unsuccessful responses, sanitize model URLs, and limit remote transfers to 512 MiB and five minutes.
- Ignore stale hook loads after unmount or a source change.

### Compatibility

- Target Nitro Modules `>=0.33.9 <0.38.0` and pin Nitro and Nitrogen to 0.37.2 for development. Use the npm lockfile and React Native 0.83.10 for development.
- Support React Native 0.88 type resolution and fail clearly for missing bundled assets.

---

## [0.1.1] — 2026-04-14

### Fixed

- **Metal Delegate pod not found**: Fixed incorrect CocoaPods dependency name
  `TensorFlowLiteCMetal` → `TensorFlowLiteC/Metal`. The Metal delegate is a
  subspec of `TensorFlowLiteC`, not a separate pod. ([#1])
- **Build error with Metal/CoreML delegate enabled**: `.cpp` files failed to
  compile when including TFLite delegate headers that use `#import <Metal/Metal.h>`
  (Objective-C). Added `GCC_INPUT_FILETYPE = sourcecode.cpp.objcpp` to the
  podspec when Metal or CoreML delegates are enabled, forcing Xcode to compile
  all source files as Objective-C++.
- **`nil` in C++ source**: Replaced Objective-C `nil` literal with C++ `nullptr`
  in `TFLGpuDelegateCreate()` call.

---

## [0.1.0] — 2026-04-13

### Added

- **Model caching** — `loadTensorflowModel` and the native factory now maintain a
  weak-reference in-memory cache keyed by `URL + delegate`. Calling the function
  twice with the same arguments returns the existing model instantly without
  re-reading or re-allocating tensors. ([#cache])
  - A new JS helper `clearTensorflowModelCache()` lets you eagerly free all
    cached entries.
  - Cache entries expire automatically when the model object is garbage-collected.

- **Download progress callback** — `loadTensorflowModel` now accepts an optional
  third argument `onProgress?: (progress: number) => void`. ([#progress])
  - `progress` is in the range `[0, 1]`.
  - `progress === -1` when the server does not send a `Content-Length` header.
  - iOS: implemented with `NSURLSession` streaming (replaces the blocking
    `dataWithContentsOfURL:` call — also fixes a main-thread stall bug).
  - Android: implemented with OkHttp chunked streaming.
  - Local `file://` and bundled assets report `1.0` (100 %) on completion.

- **Metal GPU delegate** (iOS) — Pass `'metal'` as the delegate to offload
  inference to the GPU via Apple's Metal API. ([#metal])
  - Enable the TFLite Metal pod by adding `$EnableMetalDelegate = true` in your
    `Podfile` before `use_frameworks!`, then run `pod install`.
  - Requires `TensorFlowLiteC/Metal` subspec (automatically added when the flag is set).

- **Dynamic input shape** — New `model.reshapeInput(inputIndex, shape)` method
  for models that support dynamic tensor shapes. ([#reshape])
  - Calls `TfLiteInterpreterResizeInputTensor` + `TfLiteInterpreterAllocateTensors`
    under the hood, and clears the output buffer cache so sizes are recomputed.
  - Exposed on both the Nitro `HybridObject` path and the `HostObject` path
    (used in cross-runtime / VisionCamera frame-processor contexts).

- `clearTensorflowModelCache()` top-level export.
- `ModelLoadProgress` type export.
- `ModelSource` type export.

### Changed

- **`useTensorflowModel`**: The `useEffect` dependency on `source` is now keyed
  by the underlying URI string (`sourceKey`) instead of the object reference.
  This prevents infinite reload loops when callers inline `{ url }` objects
  (e.g. `useTensorflowModel({ url: '...' })`).
- **`loadTensorflowModel`**: Source resolution logic extracted to a standalone
  `resolveSourceUri` helper.
- **`TfliteModelFactory.loadModel`** type signature: `delegate` is now typed as
  `TensorflowModelDelegate` (was `string`) — oops-prone string values are now
  caught at compile time.
- Removed `'float16'` from the `Tensor.dataType` union — it was present in the
  TypeScript types but not handled in C++, leading to a guaranteed runtime error.
- **Singleton**: `HybridTfliteModelFactory::getOrCreate()` now uses
  `std::call_once` for thread-safe initialisation.

### Fixed

- **Memory leak**: `TfLiteInterpreterOptionsCreate()` result was never deleted.
  `TfLiteInterpreterOptionsDelete(options)` is now called unconditionally after
  the interpreter is created (or when creation fails).
- **iOS blocking network call**: `[NSData dataWithContentsOfURL:]` blocked the
  calling thread for HTTP URLs. The installer now uses `NSURLSession`.
- **Podspec source URL**: was `github.com/user/react-native-nitro-tflite`
  (placeholder). Fixed to `github.com/dodokw/react-native-nitro-tflite`.

---

## [0.0.1] — 2026-04-13

### Added

- Initial release of `react-native-nitro-tflite`.
- HybridObject-based TFLite wrapper powered by Nitro Modules.
- `loadTensorflowModel()` and `useTensorflowModel()` API, identical to
  `react-native-fast-tflite` for easy migration.
- `run()` (async) and `runSync()` for inference.
- `inputs` / `outputs` tensor metadata.
- Delegate support: `default` (CPU), `core-ml`, `nnapi`, `android-gpu`.
- Works from any thread/worklet runtime via `jsi::HostObject` wrapping.
- iOS: `TensorFlowLiteC` 2.17.0.
- Android: `litert` 1.4.0 + `litert-gpu` 1.4.0 via Gradle.
