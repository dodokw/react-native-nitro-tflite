// Exercise the production JSI conversion in release mode, without a model.
#include "TensorHelpers.h"
#include <jsc/JSCRuntime.h>
#include <tflite/c/common.h>
#include <array>
#include <cstring>
#include <iostream>

static std::array<float, 4> copied;
static int calls;
static bool allowCopy;

// Stub the LiteRT C API. Never dereference inputs for negative test cases.
TfLiteType TfLiteTensorType(const TfLiteTensor*) { return kTfLiteFloat32; }
size_t TfLiteTensorByteSize(const TfLiteTensor*) { return sizeof(copied); }
const char* TfLiteTensorName(const TfLiteTensor*) { return "input"; }
int32_t TfLiteTensorNumDims(const TfLiteTensor*) { return 1; }
int32_t TfLiteTensorDim(const TfLiteTensor*, int32_t) { return 4; }
void* TfLiteTensorData(const TfLiteTensor*) { return copied.data(); }
TfLiteStatus TfLiteTensorCopyFromBuffer(TfLiteTensor*, const void* data, size_t size) {
  ++calls;
  if (!allowCopy || size != sizeof(copied)) return kTfLiteError;
  std::memcpy(copied.data(), data, size);
  return kTfLiteOk;
}

TfLiteStatus TfLiteTensorCopyToBuffer(const TfLiteTensor*, void* data, size_t size) {
  if (size != sizeof(copied)) return kTfLiteError;
  std::memcpy(data, copied.data(), size);
  return kTfLiteOk;
}

int main() {
  auto rt = facebook::jsc::makeJSCRuntime();
  TfLiteTensor tensor{};
  enum Expected { Success, Reject, CopyFailure };
  int failures = 0;
  auto test = [&](const char* expression, Expected expected) {
    auto js = std::make_shared<facebook::jsi::StringBuffer>(expression);
    auto object = rt->evaluateJavaScript(js, "input.js").asObject(*rt);
    calls = 0;
    copied.fill(0);
    allowCopy = expected == Success;
    bool threw = false;
    try {
      auto input = mrousavy::getTypedArray(*rt, object);
      TensorHelpers::updateTensorFromJSBuffer(*rt, &tensor, input);
    } catch (const std::exception&) {
      threw = true;
    }
    bool ok = threw == (expected != Success) && calls == (expected == Reject ? 0 : 1) &&
              (!allowCopy || copied == std::array<float, 4>{1, 2, 3, 4});
    std::cout << (ok ? "PASS " : "FAIL ") << expression << '\n';
    if (!ok) ++failures;
  };
  test("new Float32Array([1,2,3,4])", Success);
  test("new Float32Array([0,1,2,3,4,5]).subarray(1,5)", Success);
  test("new Float32Array(4).subarray(1)", Reject);
  test("new Int32Array(4)", Reject);
  test("({buffer:new ArrayBuffer(16), byteOffset:0, byteLength:16, constructor:Float32Array})", Reject);
  test("Object.defineProperty(new Float32Array(4), 'byteOffset', {value:4})", Reject);
  test("Object.defineProperty(new Float32Array(4), 'byteLength', {value:NaN})", Reject);
  test("new DataView(new ArrayBuffer(16))", Reject);
  test("new Float32Array(4)", CopyFailure);
  return failures == 0 ? 0 : 1;
}
