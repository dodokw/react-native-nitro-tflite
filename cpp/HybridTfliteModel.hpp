//
//  HybridTfliteModel.hpp
//  react-native-nitro-tflite
//
//  TFLite Model as a Nitro HybridObject.
//  Wraps a TfLiteInterpreter and exposes run/runSync/inputs/outputs/delegate.
//

#pragma once

#include <NitroModules/HybridObject.hpp>
#include "jsi/TypedArray.h"
#include <jsi/jsi.h>
#include <cstdlib>
#include <atomic>
#include <memory>
#include <string>
#include <vector>

#ifdef ANDROID
#include <tflite/c/c_api.h>
#else
#include <TensorFlowLiteC/TensorFlowLiteC.h>
#endif

using namespace facebook;
using namespace margelo::nitro;
using namespace mrousavy;

struct Buffer {
  void* data;
  size_t size;
};

class HybridTfliteModel : public HybridObject {
public:
  // TFL Delegate Type
  enum Delegate { Default, Metal, CoreML, NnApi, AndroidGPU };

  // Members are destroyed in reverse order, including on failed construction.
  struct Resources {
    std::unique_ptr<void, decltype(&std::free)> bytes{nullptr, &std::free};
    std::unique_ptr<TfLiteModel, decltype(&TfLiteModelDelete)> model{nullptr, TfLiteModelDelete};
    std::unique_ptr<TfLiteDelegate, void (*)(TfLiteDelegate*)> delegate{nullptr, nullptr};
    std::unique_ptr<TfLiteInterpreter, decltype(&TfLiteInterpreterDelete)> interpreter{
        nullptr, TfLiteInterpreterDelete};
  };

  HybridTfliteModel(Resources resources, size_t byteSize, Delegate delegate);

  ~HybridTfliteModel() override;

  // HybridObject overrides
  size_t getExternalMemorySize() noexcept override;

protected:
  void loadHybridMethods() override;

public:
  // Core methods exposed to JS
  jsi::Value runSyncRaw(jsi::Runtime& runtime, const jsi::Value& thisValue,
                        const jsi::Value* args, size_t count);
  jsi::Value runAsyncRaw(jsi::Runtime& runtime, const jsi::Value& thisValue,
                         const jsi::Value* args, size_t count);
  jsi::Value getInputsRaw(jsi::Runtime& runtime, const jsi::Value& thisValue,
                          const jsi::Value* args, size_t count);
  jsi::Value getOutputsRaw(jsi::Runtime& runtime, const jsi::Value& thisValue,
                           const jsi::Value* args, size_t count);
  jsi::Value getDelegateRaw(jsi::Runtime& runtime, const jsi::Value& thisValue,
                            const jsi::Value* args, size_t count);
  /**
   * Dynamically resize an input tensor.
   * args[0]: inputIndex (number), args[1]: newShape (number[])
   * Calls TfLiteInterpreterResizeInputTensor + TfLiteInterpreterAllocateTensors.
   */
  jsi::Value reshapeInputRaw(jsi::Runtime& runtime, const jsi::Value& thisValue,
                              const jsi::Value* args, size_t count);

private:
  void copyInputBuffers(jsi::Runtime& runtime, jsi::Object inputValues);
  void runInference();
  jsi::Value copyOutputBuffers(jsi::Runtime& runtime);
  std::string delegateToString() const;

  Resources _resources;
  TfLiteInterpreter* const _interpreter; // non-owning alias
  const size_t _byteSize;
  const Delegate _delegate;
  std::atomic_flag _busy = ATOMIC_FLAG_INIT;

  static constexpr auto TAG = "TfliteModel";
};
