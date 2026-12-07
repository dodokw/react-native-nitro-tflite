# react-native-nitro-tflite

Run TensorFlow Lite models on iOS and Android from React Native. Pass a JavaScript TypedArray directly to the model, including a view into a larger buffer. Each inference returns new output arrays that you can keep across calls.

## How does this compare with react-native-fast-tflite?

This is an independent project based on Margelo’s `react-native-fast-tflite`. Both projects use Nitro Modules today. If your preprocessing already produces a `Float32Array` or `Uint8Array`, this package keeps the inference API familiar from fast-tflite 2.0.0. If you already use fast-tflite 3.x, these are the differences that affect calling code.

| Operation | nitro-tflite 0.1.2 | fast-tflite 3.0.1 |
| --- | --- | --- |
| Run inference | Pass and receive `TypedArray[]`. Subarrays preserve their offset and length. | Pass and receive `ArrayBuffer[]`. Create a view with the output tensor’s type to read values. |
| Select a delegate | Omit the argument for CPU, or pass one name, e.g. `'metal'`. Read `model.delegate`. | Pass an array, e.g. `[]` for CPU or `['metal']`. Read `model.delegates`. |
| Schedule inference | `runSync()` and the Promise-returning `run()` both block the calling runtime during inference. | `runSync()` blocks. `run()` schedules native inference asynchronously. |
| Download a model | `loadTensorflowModel(source, delegate, onProgress)` reports transfer progress. | The public loader takes a source and a delegate array. |
| Change input shape | `model.reshapeInput(index, shape)` resizes a dynamic input. | The public model interface has no resize method. |
| Reuse an interpreter | Repeated loads can share an interpreter. Each handle has its own `dispose()`. | Models expose Nitro’s `dispose()`. The public API has no cache-control method. |

For the same model with a single float32 input and output, the call sites look like this. Here `input` owns its entire buffer. With fast-tflite 3.x, passing `.buffer` from a subarray also passes the bytes outside that view.

```ts
const input = new Float32Array([1, 2, 3, 4])

// react-native-fast-tflite 3.0.1
const [buffer] = fastModel.runSync([input.buffer])
const fastValues = new Float32Array(buffer)

// react-native-nitro-tflite 0.1.2
const [values] = nitroModel.runSync([input])
```

[Upstream v2 → v3 migration guide](https://github.com/margelo/react-native-fast-tflite/blob/v3.0.1/MIGRATION_V2_TO_V3.md) · [Upstream v3.0.1 model interface](https://github.com/margelo/react-native-fast-tflite/blob/v3.0.1/src/specs/Tflite.nitro.ts)

## Installation

```sh
npm install react-native-nitro-tflite react-native-nitro-modules@0.37.2
```

Version 0.1.2 declares a Nitro Modules peer range of `>=0.33.9 <0.38.0`. The device checks below used **0.37.2**. If your app already uses Nitro, check that its native modules resolve to one compatible copy with `npm ls react-native-nitro-modules`. Nitro 1.x uses a different registration API.

For bundled models, register the `.tflite` extension in your existing Metro config. A bare React Native app using the default config can use the following.

```js
// metro.config.js
const { getDefaultConfig } = require('@react-native/metro-config')
const config = getDefaultConfig(__dirname)
config.resolver.assetExts.push('tflite')
module.exports = config
```

On iOS, run `pod install` in the `ios` directory. On Android, Gradle resolves LiteRT and its GPU delegate. Rebuild the native app after installation or a Nitro version change.

## Run your first inference

Copy the [add-one.tflite example model](https://raw.githubusercontent.com/dodokw/react-native-nitro-tflite/v0.1.2/tests/add-one.tflite) next to this code. It takes four float32 values and adds one to each. For another model, check `model.inputs` and `model.outputs` for tensor order, shape and data type.

```ts
import { loadTensorflowModel } from 'react-native-nitro-tflite'

async function addOne() {
  const model = await loadTensorflowModel(require('./add-one.tflite'))
  try {
    const input = new Float32Array([0, 1, 2, 3, 4, 0])
    const [output] = model.runSync([input.subarray(1, 5)])
    return output // Float32Array [2, 3, 4, 5]
  } finally {
    model.dispose()
  }
}
```

For repeated inference, load the model once and keep the handle until the session ends. Each input view must match its tensor’s type and byte length.

### Use a model in a component

```tsx
import { Button, Text } from 'react-native'
import { useTensorflowModel } from 'react-native-nitro-tflite'

export function AddOneButton() {
  const state = useTensorflowModel(require('./add-one.tflite'))
  if (state.state === 'loading') return <Text>Loading model…</Text>
  if (state.state === 'error') return <Text>{state.error.message}</Text>

  const model = state.model
  function predict() {
    const [output] = model.runSync([new Float32Array([1, 2, 3, 4])])
    console.log(output.join(', ')) // 2, 3, 4, 5
  }

  return <Button title="Run model" onPress={predict} />
}
```

### Load from a URL and report progress

```ts
const model = await loadTensorflowModel(
  { url: 'https://example.com/models/add-one.tflite' },
  'default',
  (progress) => {
    console.log(progress === -1 ? 'Downloading…' : Math.round(progress * 100) + '%')
  }
)
```

Use HTTPS for remote models from sources you trust. The loader buffers the response in memory, limits downloads to 512 MiB and applies a five-minute timeout. For larger downloads or checksum verification, download the file separately and pass its local `file://` URL.

A successful transfer reports `1` once. Await the load promise before running inference, as interpreting the downloaded bytes can still fail. Responses without a known length report `-1` before completion. Local loads and cache hits report only `1`.

## How inference works

![A bundled asset, local file or URL is loaded into a native interpreter. TypedArray inputs go to the selected CPU or accelerator, and each call returns independent TypedArray outputs.](https://raw.githubusercontent.com/dodokw/react-native-nitro-tflite/v0.1.2/docs/architecture.svg)

### Cache, handles and dynamic shapes

The native cache is keyed by resolved model URI and delegate. While an interpreter is alive, another load can reuse it. Each load returns a separate handle. Calling `dispose()` twice is safe. Clearing the cache forgets the mapping for future loads and leaves existing handles usable.

```ts
import { loadTensorflowModel } from 'react-native-nitro-tflite'

const source = require('./add-one.tflite')
const first = await loadTensorflowModel(source)
const second = await loadTensorflowModel(source)
first.dispose()

try {
  // For a model with a resizable input, resize before supplying the new data.
  second.reshapeInput(0, [2, 4])
  const [eightValues] = second.runSync([new Float32Array(8)])
  console.log(eightValues.length) // 8
} finally {
  second.dispose()
}
```

A reshape changes the shared interpreter for all its handles. Concurrent or reentrant operations on a busy interpreter throw. If two callers need independent shapes, call the exported `clearTensorflowModelCache()` before loading the second handle, or serialize resizing and inference.

### Delegates

| Delegate | Platform | Setup |
| --- | --- | --- |
| `'default'` | Android and iOS | CPU. Used when the delegate argument is omitted. |
| `'android-gpu'` | Android | Included through Gradle. Requires a compatible device driver and model. |
| `'nnapi'` | Android | Uses the platform Neural Networks API. |
| `'metal'` | iOS | Set `$EnableMetalDelegate = true` in the Podfile, then run `pod install` and rebuild. |
| `'core-ml'` | iOS | Set `$EnableCoreMLDelegate = true` in the Podfile, then run `pod install` and rebuild. |

Select one delegate per load. On Android, the library keeps GPU delegate creation, inference, resize and teardown on a dedicated thread. Hardware acceleration depends on the operations in your model and the device’s delegate support.

## Tested in 0.1.2

The checks used the four-value ADD fixture above. They cover correctness and lifecycle behavior. Large-model throughput and live VisionCamera frame processing were outside this test run.

| Environment | Result |
| --- | --- |
| Galaxy Note20 Ultra, Android 13, RN 0.83.10 / Hermes, LiteRT 1.4.0 | 28/28 checks. OpenCL delegated the ADD operation, returned the expected output 100 times, and passed three disposal/reload cycles. |
| iPhone 13, iOS 27.2.1, RN 0.83.0 JSI / JavaScriptCore harness, TensorFlowLiteC 2.17.0 | 30/30 checks. CPU, Metal and Core ML returned the expected values. Core ML delegated the ADD operation. The harness exercised the native module outside a full React Native app. |
| Android API 36 emulator, 16 KiB memory pages | 28/28 checks with ANGLE. The same APK passed the CPU checks on SwiftShader indirect, where GPU inference reported an OpenGL error. |

[Reproduce the device checks](https://github.com/dodokw/react-native-nitro-tflite/blob/v0.1.2/tests/README.md) · [Changelog](https://github.com/dodokw/react-native-nitro-tflite/blob/v0.1.2/CHANGELOG.md)

## Development

Use Node.js 24. Run `npm ci`, `npm run typecheck`, and `npm run lint-ci` from the repository root. On macOS, `npm run test:input -- /path/to/litert-1.4.0.aar` runs the JSC input-copy regression checks. The C++ bindings are registered manually.

## License

MIT. Based on [react-native-fast-tflite](https://github.com/margelo/react-native-fast-tflite) by Marc Rousavy and contributors.
