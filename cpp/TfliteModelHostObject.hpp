#pragma once

#include "HybridTfliteModel.hpp"
#include <jsi/jsi.h>
#include <memory>
#include <mutex>
#include <string>

using namespace facebook;

// A cache hit returns an independent handle to the shared interpreter. Methods
// may outlive their JS receiver or be called in a different worklet runtime.
class TfliteModelHostObject : public jsi::HostObject {
  struct Handle {
    explicit Handle(std::shared_ptr<HybridTfliteModel> value) : model(std::move(value)) {}

    std::shared_ptr<HybridTfliteModel> acquire() {
      std::lock_guard lock(mutex);
      if (!model) throw std::runtime_error("TFLite: Model has been disposed.");
      return model;
    }

    void dispose() {
      std::lock_guard lock(mutex);
      model.reset();
    }

    std::mutex mutex;
    std::shared_ptr<HybridTfliteModel> model;
  };
  std::shared_ptr<Handle> _handle;

public:
  explicit TfliteModelHostObject(std::shared_ptr<HybridTfliteModel> model)
      : _handle(std::make_shared<Handle>(std::move(model))) {}

  jsi::Value get(jsi::Runtime& rt, const jsi::PropNameID& prop) override {
    const auto name = prop.utf8(rt);
    if (name == "inputs") return _handle->acquire()->getInputsRaw(rt, {}, nullptr, 0);
    if (name == "outputs") return _handle->acquire()->getOutputsRaw(rt, {}, nullptr, 0);
    if (name == "delegate") return _handle->acquire()->getDelegateRaw(rt, {}, nullptr, 0);

    // Only capture native state. Never hold on to runtime-owned jsi::Functions.
    auto method = [&](unsigned int arity, auto fn) {
      return jsi::Function::createFromHostFunction(
          rt, jsi::PropNameID(rt, prop), arity,
          [handle = _handle, fn](jsi::Runtime& runtime, const jsi::Value& self,
                                 const jsi::Value* args, size_t count) {
            auto model = handle->acquire();
            return ((*model).*fn)(runtime, self, args, count);
          });
    };
    if (name == "runSync") return method(1, &HybridTfliteModel::runSyncRaw);
    if (name == "run") return method(1, &HybridTfliteModel::runAsyncRaw);
    if (name == "reshapeInput") return method(2, &HybridTfliteModel::reshapeInputRaw);
    if (name == "dispose") {
      return jsi::Function::createFromHostFunction(
          rt, jsi::PropNameID(rt, prop), 0,
          [handle = _handle](jsi::Runtime&, const jsi::Value&, const jsi::Value*, size_t) {
            handle->dispose();
            return jsi::Value::undefined();
          });
    }
    return jsi::Value::undefined();
  }

  std::vector<jsi::PropNameID> getPropertyNames(jsi::Runtime& rt) override {
    std::vector<jsi::PropNameID> names;
    for (const char* name : {"runSync", "run", "inputs", "outputs", "delegate", "dispose", "reshapeInput"}) {
      names.push_back(jsi::PropNameID::forAscii(rt, name));
    }
    return names;
  }
};
