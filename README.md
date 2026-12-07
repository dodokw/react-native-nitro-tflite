# react-native-nitro-tflite

High-performance TensorFlow Lite library for React Native, powered by **Nitro Modules**.

Based on [react-native-fast-tflite](https://github.com/margelo/react-native-fast-tflite), this package keeps the v2-style TypedArray API and single delegate argument. The upstream v3 API uses ArrayBuffers and an array of delegates.

## Features

- Pass TypedArrays directly, including correctly sized subarrays.
- Reuse a loaded interpreter and resize dynamic input tensors.
- Track remote model downloads on Android and iOS.
- Run inference on CPU or select a platform delegate.

---

## Installation

```sh
npm install react-native-nitro-tflite react-native-nitro-modules@0.37.2
```

Use one copy of Nitro Modules in the app. Version 0.1.2 targets Nitro `>=0.33.9 <0.38.0`. Nitro 1.x requires different native registration APIs. Rebuild the native app after changing Nitro versions.

### iOS

```sh
cd ios && pod install
```

### Android

No additional steps needed — TFLite libraries are downloaded automatically via Gradle.

---

## Usage

### Basic — React hook

```tsx
import { useTensorflowModel } from 'react-native-nitro-tflite'

function App() {
  const model = useTensorflowModel(require('./model.tflite'))

  if (model.state === 'loaded') {
    const output = model.model.runSync([inputFloat32Array])
    console.log('Output:', output)
  }

  if (model.state === 'error') {
    console.error('Failed to load:', model.error)
  }

  return <View />
}
```

### Load imperatively

```ts
import { loadTensorflowModel } from 'react-native-nitro-tflite'

const model = await loadTensorflowModel(require('./model.tflite'))
const output = model.runSync([inputData])
```

Use the exact input type and byte length for each tensor. Each call returns its own output arrays. Both `runSync()` and the Promise-returning `run()` currently block the calling runtime during inference.

### Load from URL

```ts
const model = await loadTensorflowModel({ url: 'https://example.com/model.tflite' })
```

---

Load only trusted models. Use HTTPS for remote downloads. The loader accepts successful HTTP responses up to 512 MiB and applies a five-minute timeout. It buffers the download in memory, so the practical limit can be much lower. For bigger models, download separately, verify the file, and pass its local `file://` URL.

## Progress Callback

Track download progress for large models (useful for remote URLs):

```ts
import { loadTensorflowModel } from 'react-native-nitro-tflite'

const model = await loadTensorflowModel(
  { url: 'https://example.com/large_model.tflite' },
  'default',
  (progress) => {
    if (progress === -1) {
      console.log('Downloading… (size unknown)')
    } else {
      console.log(`Downloading: ${Math.round(progress * 100)}%`)
    }
  }
)
```

A successful download reports `1` once. This marks the end of the transfer. Await the load promise to verify that the model is usable. Unknown-length responses report `-1` before completion. Cache hits and local loads report only `1`.

---

## Model Caching

Each load returns a separate handle. While a handle is alive, a later load with the same URL and delegate can reuse its interpreter. Reshaping changes the shared interpreter. Concurrent or reentrant access to a busy interpreter throws an error. Run one operation at a time or skip the busy frame in a worklet.

```ts
import { clearTensorflowModelCache, loadTensorflowModel } from 'react-native-nitro-tflite'

const source = require('./model.tflite')
const m1 = await loadTensorflowModel(source)
const m2 = await loadTensorflowModel(source)
m1.dispose() // m2 remains usable
clearTensorflowModelCache() // forget the mapping for future loads
m2.dispose() // release the last handle when finished
```

Calling `dispose()` twice is safe. Previously saved methods from a disposed handle reject further use. Clearing the weak cache leaves active handles intact.

---

## Dynamic Input Shape

For models that support dynamic tensor shapes, call `reshapeInput` before inference:

```ts
const model = await loadTensorflowModel(require('./dynamic_model.tflite'))

// Switch to 640×640 input at runtime
model.reshapeInput(0, [1, 640, 640, 3])

const output = model.runSync([new Float32Array(1 * 640 * 640 * 3)])
```

> After `reshapeInput`, both input and output tensor sizes are re-allocated automatically.

---

## Delegates

| Delegate      | Platform | Description                              | Setup                                    |
| ------------- | -------- | ---------------------------------------- | ---------------------------------------- |
| `default`     | Both     | CPU inference (always available)         | —                                        |
| `core-ml`     | iOS      | Apple CoreML acceleration                | `$EnableCoreMLDelegate = true` in Podfile |
| `metal`       | iOS      | Metal GPU acceleration                   | `$EnableMetalDelegate = true` in Podfile  |
| `nnapi`       | Android  | Android Neural Networks API              | —                                        |
| `android-gpu` | Android  | Android GPU delegate                     | —                                        |

### Enabling CoreML (iOS)

```ruby
# ios/Podfile
$EnableCoreMLDelegate = true

use_frameworks! ...
```

### Enabling Metal (iOS)

```ruby
# ios/Podfile
$EnableMetalDelegate = true

use_frameworks! ...
```

Then re-run `pod install`.

---

## Metro Configuration

Add `tflite` as an asset extension in `metro.config.js`:

```js
const { getDefaultConfig } = require('@react-native/metro-config')

const config = getDefaultConfig(__dirname)
config.resolver.assetExts.push('tflite')

module.exports = config
```

---

## Architecture

This library uses [Nitro Modules](https://nitro.margelo.com) with manual C++ `HybridObject` implementation:

- **`HybridTfliteModelFactory`** — Singleton factory; loads models on a background thread, manages the cache, handles delegate selection
- **`HybridTfliteModel`** — Wraps `TfLiteInterpreter`; exposes `run` / `runSync` / `reshapeInput` / `inputs` / `outputs` / `delegate`
- **`TfliteModelHostObject`** — A `jsi::HostObject` wrapper that makes the model usable across worklet runtimes (VisionCamera frame processors)

```
JS:  loadTensorflowModel(source, delegate, onProgress?)
       ↓
     resolveSourceUri()  →  URI string
       ↓
     factory.loadModel(uri, delegate, onProgress)
       ↓  [cache hit → resolve immediately]
       ↓  [cache miss → background thread]
C++: HybridTfliteModelFactory::loadModelRaw()
       ↓
     fetchURL(uri, onProgress)   ← platform-specific (iOS: NSURLSession, Android: OkHttp)
       ↓
     TfLiteModelCreate() + TfLiteInterpreterCreate()
       ↓
     HybridTfliteModel  →  TfliteModelHostObject  →  JS Promise resolved
       ↓
     _modelCache[key] = weak_ptr<HybridTfliteModel>
```

---

## Development

Use Node.js 24 and npm. Run `npm ci`, `npm run typecheck`, and `npm run lint-ci`. The C++ bindings are registered manually. This package has no `.nitro.ts` files to regenerate.

On macOS, test input copying against the React Native JSC runtime and LiteRT headers with `npm run test:input -- /path/to/litert-1.4.0.aar`. These tests stub the tensor copy API. See [device checks](tests/README.md) for real inference.

## License

MIT
