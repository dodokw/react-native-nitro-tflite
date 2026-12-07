# Device checks

Copy `add-one.tflite` to a React Native app with the library installed. This 368-byte fixture was generated for these tests. It contains a single ADD operation, with one float32 input of shape `[1, 4]` and a constant scalar of value 1. Register `tflite` as a Metro asset extension and rebuild the app.

1. Load the asset using `loadTensorflowModel`. Check that progress is exactly `[1]`.
2. Call `runSync([new Float32Array([0,1,2,3,4,0]).subarray(1,5)])`. Expect `[2,3,4,5]` as the first output. A three-element view or an Int32Array must throw. Run with zeros and confirm the first result is unchanged.
3. Load the same asset again. Save the first handle's `runSync`, then dispose that handle. Its saved method must throw. The second handle must still work. Resize its input to `[2,4]` and check that eight zeros yield eight ones. Dispose it.
4. Repeat basic inference with the Android GPU delegate or the iOS Metal and Core ML delegates enabled. Inspect native delegation logs before attributing a result to hardware acceleration.
5. For remote tests, serve the fixture with trailing zero padding in multiple chunks. Verify intermediate progress followed by a single `1`, or `[-1,1]` without a content length. Check that a 404 carrying valid model bytes and a declared size of 536870913 bytes are rejected. Use a synthetic query token and verify errors and module logs omit it.
