//
//  HybridTfliteModelFactory.cpp
//  react-native-nitro-tflite
//
//  Factory HybridObject implementation for loading TFLite models.
//

#include "HybridTfliteModelFactory.hpp"
#include "HybridTfliteModel.hpp"
#include "TfliteModelHostObject.hpp"
#include "DelegateThread.hpp"
#include <NitroModules/JSIConverter.hpp>
#include <NitroModules/Promise.hpp>
#include <NitroModules/ThreadPool.hpp>
#include <mutex>
#include <stdexcept>

#ifdef ANDROID
#include <tflite/c/c_api.h>
#include <tflite/delegates/gpu/delegate.h>
#include <tflite/delegates/nnapi/nnapi_delegate_c_api.h>
#else
#include <TensorFlowLiteC/TensorFlowLiteC.h>

#if FAST_TFLITE_ENABLE_CORE_ML
#include <TensorFlowLiteCCoreML/TensorFlowLiteCCoreML.h>
#endif

#if FAST_TFLITE_ENABLE_METAL
#include <TensorFlowLiteCMetal/TensorFlowLiteCMetal.h>
#endif
#endif

using namespace facebook;

static std::shared_ptr<HybridTfliteModel> createModel(
    HybridTfliteModel::Resources resources, size_t byteSize, HybridTfliteModel::Delegate delegateType) {
  resources.model.reset(TfLiteModelCreate(resources.bytes.get(), byteSize));
  if (!resources.model) throw std::runtime_error("TFLite: Invalid model data.");

  std::unique_ptr<TfLiteInterpreterOptions, decltype(&TfLiteInterpreterOptionsDelete)> options(
      TfLiteInterpreterOptionsCreate(), TfLiteInterpreterOptionsDelete);
  if (!options) throw std::runtime_error("TFLite: Cannot create interpreter options.");
  using Delegate = HybridTfliteModel::Delegate;
  switch (delegateType) {
    case Delegate::Default:
      break;
    case Delegate::CoreML: {
#if FAST_TFLITE_ENABLE_CORE_ML
      TfLiteCoreMlDelegateOptions config{};
      config.coreml_version = 3;
      resources.delegate = {TfLiteCoreMlDelegateCreate(&config), TfLiteCoreMlDelegateDelete};
      break;
#else
      throw std::runtime_error("CoreML Delegate is not enabled! Set $EnableCoreMLDelegate to true in Podfile and rebuild.");
#endif
    }
    case Delegate::Metal:
#if FAST_TFLITE_ENABLE_METAL
      resources.delegate = {TFLGpuDelegateCreate(nullptr), TFLGpuDelegateDelete};
      break;
#else
      throw std::runtime_error("Metal Delegate is not enabled! Set $EnableMetalDelegate to true in Podfile and rebuild.");
#endif
#ifdef ANDROID
    case Delegate::NnApi: {
      auto config = TfLiteNnapiDelegateOptionsDefault();
      resources.delegate = {TfLiteNnapiDelegateCreate(&config), TfLiteNnapiDelegateDelete};
      break;
    }
    case Delegate::AndroidGPU: {
      auto config = TfLiteGpuDelegateOptionsV2Default();
      resources.delegate = {TfLiteGpuDelegateV2Create(&config), TfLiteGpuDelegateV2Delete};
      break;
    }
#else
    case Delegate::NnApi:
    case Delegate::AndroidGPU:
      throw std::runtime_error("TFLite: Requested delegate is only supported on Android!");
#endif
  }
  if (delegateType != Delegate::Default) {
    if (!resources.delegate) throw std::runtime_error("TFLite: Requested delegate is unavailable.");
    TfLiteInterpreterOptionsAddDelegate(options.get(), resources.delegate.get());
  }
  resources.interpreter.reset(TfLiteInterpreterCreate(resources.model.get(), options.get()));
  if (!resources.interpreter) throw std::runtime_error("TFLite: Failed to create interpreter.");
  return std::make_shared<HybridTfliteModel>(std::move(resources), byteSize, delegateType);
}

// ────────────────────────────────────────────────────────────────
// Statics
// ────────────────────────────────────────────────────────────────
std::shared_ptr<HybridTfliteModelFactory> HybridTfliteModelFactory::_instance = nullptr;
std::once_flag HybridTfliteModelFactory::_instanceFlag;

// ────────────────────────────────────────────────────────────────
// Construction
// ────────────────────────────────────────────────────────────────
HybridTfliteModelFactory::HybridTfliteModelFactory()
    : HybridObject(TAG) {}

void HybridTfliteModelFactory::setFetchURLFunc(FetchURLFunc fetchFunc) {
  std::lock_guard lock(_cacheMutex);
  _fetchURL = std::move(fetchFunc);
}

std::shared_ptr<HybridTfliteModelFactory> HybridTfliteModelFactory::getOrCreate() {
  std::call_once(_instanceFlag, [] {
    _instance = std::make_shared<HybridTfliteModelFactory>();
  });
  return _instance;
}

// ────────────────────────────────────────────────────────────────
// Cache management
// ────────────────────────────────────────────────────────────────
void HybridTfliteModelFactory::clearModelCache() {
  std::lock_guard<std::mutex> lock(_cacheMutex);
  _modelCache.clear();
}

// ────────────────────────────────────────────────────────────────
// Helpers
// ────────────────────────────────────────────────────────────────
HybridTfliteModel::Delegate HybridTfliteModelFactory::parseDelegateString(const std::string& delegate) {
  if (delegate == "core-ml")    return HybridTfliteModel::Delegate::CoreML;
  if (delegate == "metal")      return HybridTfliteModel::Delegate::Metal;
  if (delegate == "nnapi")      return HybridTfliteModel::Delegate::NnApi;
  if (delegate == "android-gpu") return HybridTfliteModel::Delegate::AndroidGPU;
  return HybridTfliteModel::Delegate::Default;
}

size_t HybridTfliteModelFactory::getExternalMemorySize() noexcept {
  return 0;
}

// ────────────────────────────────────────────────────────────────
// clearCache (raw JSI)
// ────────────────────────────────────────────────────────────────
jsi::Value HybridTfliteModelFactory::clearCacheRaw(jsi::Runtime& runtime,
                                                    const jsi::Value& /*thisValue*/,
                                                    const jsi::Value* /*args*/,
                                                    size_t /*count*/) {
  clearModelCache();
  return jsi::Value::undefined();
}

// ────────────────────────────────────────────────────────────────
// loadModel (raw JSI)
// signature: loadModel(path: string, delegate: string, onProgress?: (p: number) => void)
// ────────────────────────────────────────────────────────────────
jsi::Value HybridTfliteModelFactory::loadModelRaw(jsi::Runtime& runtime,
                                                   const jsi::Value& /*thisValue*/,
                                                   const jsi::Value* args,
                                                   size_t count) {
  if (count < 1 || !args[0].isString()) {
    throw jsi::JSError(runtime, "TFLite: loadModel requires a path string as first argument!");
  }

  auto modelPath = args[0].asString(runtime).utf8(runtime);

  // Parse delegate
  std::string delegateStr = "default";
  HybridTfliteModel::Delegate delegateType = HybridTfliteModel::Delegate::Default;
  if (count > 1 && args[1].isString()) {
    delegateStr = args[1].asString(runtime).utf8(runtime);
    delegateType = parseDelegateString(delegateStr);
  }

  // Cache key combines URL + delegate so the same model with different
  // delegates is treated as distinct entries.
  std::string cacheKey = modelPath + ":" + delegateStr;

  // Let Nitro marshal callbacks back to their owning runtime, even during reload.
  ProgressCallback progress;
  if (count > 2 && args[2].isObject() && args[2].asObject(runtime).isFunction(runtime)) {
    progress = JSIConverter<ProgressCallback>::fromJSI(runtime, args[2]);
  }
  using Load = margelo::nitro::Promise<std::shared_ptr<TfliteModelHostObject>>;
  auto pending = Load::create();
  auto result = JSIConverter<decltype(pending)>::toJSI(runtime, pending);

  FetchURLFunc fetch;
  std::shared_ptr<HybridTfliteModel> cached;
  {
    std::lock_guard lock(_cacheMutex);
    fetch = _fetchURL;
    auto it = _modelCache.find(cacheKey);
    if (it != _modelCache.end()) {
      cached = it->second.lock();
      if (!cached) _modelCache.erase(it);
    }
  }
  if (cached) {
    if (progress) progress(1.0);
    pending->resolve(std::make_shared<TfliteModelHostObject>(cached));
    return result;
  }
  if (!fetch) throw jsi::JSError(runtime, "TFLite: Platform fetch function not set!");

  ThreadPool::shared().run([this, fetch, modelPath, delegateType, cacheKey, progress, pending]() {
    try {
      ProgressCallback report;
      if (progress) {
        // At most one update per percentage point. Only the factory reports completion.
        report = [progress, last = -2](double value) mutable {
          const int percent = value < 0 ? -1 : static_cast<int>(value * 100);
          if (percent > last && percent < 100) {
            last = percent;
            progress(value);
          }
        };
      }
      auto buffer = fetch(modelPath, std::move(report));
      HybridTfliteModel::Resources resources;
      resources.bytes.reset(buffer.data);
      if (progress) progress(1.0);
      if (!buffer.data || buffer.size < 8) throw std::runtime_error("TFLite: Invalid model data.");
      auto model = nitrotflite::onDelegateThread(delegateType, [&] {
        return createModel(std::move(resources), buffer.size, delegateType);
      });
      {
        std::lock_guard lock(_cacheMutex);
        _modelCache[cacheKey] = model;
      }
      pending->resolve(std::make_shared<TfliteModelHostObject>(std::move(model)));
    } catch (...) {
      pending->reject(std::current_exception());
    }
  });
  return result;
}

// ────────────────────────────────────────────────────────────────
// loadHybridMethods
// ────────────────────────────────────────────────────────────────
void HybridTfliteModelFactory::loadHybridMethods() {
  HybridObject::loadHybridMethods();

  registerHybrids(this, [](Prototype& prototype) {
    prototype.registerRawHybridMethod("loadModel",  3, &HybridTfliteModelFactory::loadModelRaw);
    prototype.registerRawHybridMethod("clearCache", 0, &HybridTfliteModelFactory::clearCacheRaw);
  });
}
