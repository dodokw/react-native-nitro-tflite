//
//  HybridTfliteModel.cpp
//  react-native-nitro-tflite
//
//  TFLite Model HybridObject implementation.
//

#include "HybridTfliteModel.hpp"
#include "TensorHelpers.h"
#include "DelegateThread.hpp"
#include "jsi/Promise.h"
#include "jsi/TypedArray.h"
#include <cmath>
#include <limits>
#include <string>

#ifdef ANDROID
#include <tflite/c/c_api.h>
#else
#include <TensorFlowLiteC/TensorFlowLiteC.h>
#endif

using namespace facebook;
using namespace mrousavy;

namespace {
// JS getters may re-enter this model while reading inputs. Never block the JS
// thread on a worklet or on that same getter. The next call can retry safely.
class InterpreterGuard {
public:
  explicit InterpreterGuard(std::atomic_flag& busy) : _busy(busy) {
    if (_busy.test_and_set(std::memory_order_acquire)) {
      throw std::runtime_error("TFLite: This interpreter is already in use.");
    }
  }
  ~InterpreterGuard() { _busy.clear(std::memory_order_release); }
  InterpreterGuard(const InterpreterGuard&) = delete;
  InterpreterGuard& operator=(const InterpreterGuard&) = delete;

private:
  std::atomic_flag& _busy;
};
} // namespace

static std::string tfLiteStatusToString(TfLiteStatus status) {
  switch (status) {
    case kTfLiteOk:
      return "ok";
    case kTfLiteError:
      return "error";
    case kTfLiteDelegateError:
      return "delegate-error";
    case kTfLiteApplicationError:
      return "application-error";
    case kTfLiteDelegateDataNotFound:
      return "delegate-data-not-found";
    case kTfLiteDelegateDataWriteError:
      return "delegate-data-write-error";
    case kTfLiteDelegateDataReadError:
      return "delegate-data-read-error";
    case kTfLiteUnresolvedOps:
      return "unresolved-ops";
    case kTfLiteCancelled:
      return "cancelled";
    default:
      return "unknown";
  }
}

HybridTfliteModel::HybridTfliteModel(Resources resources, size_t byteSize, Delegate delegate)
    : HybridObject(TAG), _resources(std::move(resources)), _interpreter(_resources.interpreter.get()),
      _byteSize(byteSize), _delegate(delegate) {
  // Allocate memory for the model's input/output TFLTensors.
  TfLiteStatus status = TfLiteInterpreterAllocateTensors(_interpreter);
  if (status != kTfLiteOk) {
    throw std::runtime_error(
        "TFLite: Failed to allocate memory for input/output tensors! Status: " +
        tfLiteStatusToString(status));
  }
}

HybridTfliteModel::~HybridTfliteModel() {
#ifdef ANDROID
  if (_delegate == AndroidGPU) {
    nitrotflite::onDelegateThread(_delegate, [this] {
      _resources.interpreter.reset();
      _resources.delegate.reset();
    });
  }
#endif
}

size_t HybridTfliteModel::getExternalMemorySize() noexcept {
  return _byteSize;
}

std::string HybridTfliteModel::delegateToString() const {
  switch (_delegate) {
    case Delegate::Default:
      return "default";
    case Delegate::CoreML:
      return "core-ml";
    case Delegate::Metal:
      return "metal";
    case Delegate::NnApi:
      return "nnapi";
    case Delegate::AndroidGPU:
      return "android-gpu";
    default:
      return "default";
  }
}

void HybridTfliteModel::copyInputBuffers(jsi::Runtime& runtime, jsi::Object inputValues) {
  if (!inputValues.isArray(runtime)) {
    throw jsi::JSError(runtime,
                       "TFLite: Input Values must be an array, one item for each input tensor!");
  }

  jsi::Array array = inputValues.asArray(runtime);
  size_t count = array.size(runtime);
  if (count != TfLiteInterpreterGetInputTensorCount(_interpreter)) {
    throw jsi::JSError(runtime,
                       "TFLite: Input Values have different size than there are input tensors!");
  }

  for (size_t i = 0; i < count; i++) {
    TfLiteTensor* tensor = TfLiteInterpreterGetInputTensor(_interpreter, i);
    if (!tensor) throw jsi::JSError(runtime, "TFLite: Missing input tensor!");
    jsi::Object object = array.getValueAtIndex(runtime, i).asObject(runtime);

    TypedArrayBase inputBuffer = getTypedArray(runtime, object);
    TensorHelpers::updateTensorFromJSBuffer(runtime, tensor, inputBuffer);
  }
}

jsi::Value HybridTfliteModel::copyOutputBuffers(jsi::Runtime& runtime) {
  int outputTensorsCount = TfLiteInterpreterGetOutputTensorCount(_interpreter);

  // JSI values belong to one runtime. Results must also survive the next invocation.
  jsi::Array result(runtime, outputTensorsCount);
  for (int i = 0; i < outputTensorsCount; ++i) {
    const auto* tensor = TfLiteInterpreterGetOutputTensor(_interpreter, i);
    if (!tensor) throw jsi::JSError(runtime, "TFLite: Missing output tensor!");
    auto output = TensorHelpers::createJSBufferForTensor(runtime, tensor);
    TensorHelpers::updateJSBufferFromTensor(runtime, output, tensor);
    result.setValueAtIndex(runtime, i, output);
  }
  return result;
}

void HybridTfliteModel::runInference() {
  const auto status = nitrotflite::onDelegateThread(_delegate, [this] {
    return TfLiteInterpreterInvoke(_interpreter);
  });
  if (status != kTfLiteOk) {
    throw std::runtime_error("TFLite: Failed to run TFLite Model! Status: " +
                             tfLiteStatusToString(status));
  }
}

// Raw JSI methods

jsi::Value HybridTfliteModel::runSyncRaw(jsi::Runtime& runtime, const jsi::Value& thisValue,
                                          const jsi::Value* args, size_t count) {
  if (count < 1 || !args[0].isObject()) {
    throw jsi::JSError(runtime, "TFLite: runSync() requires an input array!");
  }
  InterpreterGuard guard(_busy);
  copyInputBuffers(runtime, args[0].asObject(runtime));
  // 2. Run inference
  runInference();
  // 3. Copy output data
  return copyOutputBuffers(runtime);
}

jsi::Value HybridTfliteModel::runAsyncRaw(jsi::Runtime& runtime, const jsi::Value& /*thisValue*/,
                                           const jsi::Value* args, size_t count) {
  // Validate argument count up-front.
  if (count < 1) {
    throw jsi::JSError(runtime, "TFLite: run() requires at least one argument (input array)!");
  }

  // NOTE: Promise::createPromise executes the callback **synchronously** (inline),
  // so capturing `runtime` and `args` by reference is safe — they are guaranteed
  // to be alive for the duration of the lambda.
  auto promise = mrousavy::Promise::createPromise(runtime,
      [this, &runtime, args, count](std::shared_ptr<mrousavy::Promise> promise) {
        try {
          auto result = runSyncRaw(runtime, jsi::Value::undefined(), args, count);
          promise->resolve(std::move(result));
        } catch (std::exception& error) {
          promise->reject(error.what());
        }
      });
  return promise;
}

jsi::Value HybridTfliteModel::getInputsRaw(jsi::Runtime& runtime, const jsi::Value& thisValue,
                                             const jsi::Value* args, size_t count) {
  InterpreterGuard guard(_busy);
  int size = TfLiteInterpreterGetInputTensorCount(_interpreter);
  jsi::Array tensors(runtime, size);
  for (size_t i = 0; i < size; i++) {
    TfLiteTensor* tensor = TfLiteInterpreterGetInputTensor(_interpreter, i);
    if (tensor == nullptr) {
      throw jsi::JSError(runtime,
                         "TFLite: Failed to get input tensor " + std::to_string(i) + "!");
    }
    jsi::Object object = TensorHelpers::tensorToJSObject(runtime, tensor);
    tensors.setValueAtIndex(runtime, i, object);
  }
  return tensors;
}

jsi::Value HybridTfliteModel::getOutputsRaw(jsi::Runtime& runtime, const jsi::Value& thisValue,
                                              const jsi::Value* args, size_t count) {
  InterpreterGuard guard(_busy);
  int size = TfLiteInterpreterGetOutputTensorCount(_interpreter);
  jsi::Array tensors(runtime, size);
  for (size_t i = 0; i < size; i++) {
    const TfLiteTensor* tensor = TfLiteInterpreterGetOutputTensor(_interpreter, i);
    if (tensor == nullptr) {
      throw jsi::JSError(runtime,
                         "TFLite: Failed to get output tensor " + std::to_string(i) + "!");
    }
    jsi::Object object = TensorHelpers::tensorToJSObject(runtime, tensor);
    tensors.setValueAtIndex(runtime, i, object);
  }
  return tensors;
}

jsi::Value HybridTfliteModel::getDelegateRaw(jsi::Runtime& runtime, const jsi::Value& thisValue,
                                              const jsi::Value* args, size_t count) {
  return jsi::String::createFromUtf8(runtime, delegateToString());
}

jsi::Value HybridTfliteModel::reshapeInputRaw(jsi::Runtime& runtime,
                                               const jsi::Value& /*thisValue*/,
                                               const jsi::Value* args,
                                               size_t count) {
  if (count < 2 || !args[0].isNumber() || !args[1].isObject()) {
    throw jsi::JSError(runtime,
        "TFLite: reshapeInput(inputIndex: number, shape: number[]) expects two arguments!");
  }

  const double index = args[0].asNumber();
  auto shapeArray = args[1].asObject(runtime).asArray(runtime);
  const size_t dims = shapeArray.size(runtime);
  if (dims == 0 || dims > std::numeric_limits<int>::max()) {
    throw jsi::JSError(runtime, "TFLite: Invalid shape rank!");
  }
  std::vector<int> newShape(dims);
  size_t elements = 1;
  for (size_t i = 0; i < dims; ++i) {
    const double value = shapeArray.getValueAtIndex(runtime, i).asNumber();
    if (!std::isfinite(value) || value < 1 || value != std::trunc(value) ||
        value > std::numeric_limits<int>::max() / elements) {
      throw jsi::JSError(runtime, "TFLite: Expected positive integer dimensions within range!");
    }
    newShape[i] = static_cast<int>(value);
    elements *= newShape[i];
  }

  InterpreterGuard guard(_busy);
  if (!std::isfinite(index) || index != std::trunc(index) || index < 0 ||
      index >= TfLiteInterpreterGetInputTensorCount(_interpreter)) {
    throw jsi::JSError(runtime, "TFLite: Invalid input index!");
  }
  const int inputIndex = static_cast<int>(index);
  nitrotflite::onDelegateThread(_delegate, [&] {
    if (TfLiteInterpreterResizeInputTensor(_interpreter, inputIndex, newShape.data(),
                                          static_cast<int>(dims)) != kTfLiteOk) {
      throw std::runtime_error("TFLite: Could not resize input " + std::to_string(inputIndex));
    }
    if (TfLiteInterpreterAllocateTensors(_interpreter) != kTfLiteOk) {
      throw std::runtime_error("TFLite: Could not allocate tensors after reshape.");
    }
  });

  return jsi::Value::undefined();
}

void HybridTfliteModel::loadHybridMethods() {
  // Register base methods (toString, name, equals, dispose)
  HybridObject::loadHybridMethods();

  // Register our raw JSI methods
  registerHybrids(this, [](Prototype& prototype) {
    prototype.registerRawHybridMethod("runSync",      1, &HybridTfliteModel::runSyncRaw);
    prototype.registerRawHybridMethod("run",          1, &HybridTfliteModel::runAsyncRaw);
    prototype.registerRawHybridMethod("inputs",       0, &HybridTfliteModel::getInputsRaw);
    prototype.registerRawHybridMethod("outputs",      0, &HybridTfliteModel::getOutputsRaw);
    prototype.registerRawHybridMethod("delegate",     0, &HybridTfliteModel::getDelegateRaw);
    prototype.registerRawHybridMethod("reshapeInput", 2, &HybridTfliteModel::reshapeInputRaw);
  });
}
