#pragma once

#include "HybridTfliteModel.hpp"

#ifdef ANDROID
#include <NitroModules/ThreadPool.hpp>
#include <future>
#include <utility>

namespace nitrotflite {
// The OpenGL delegate is tied to its creating thread. Keep a single worker for
// every GPU operation, independent of the function's signature. JS values and
// network I/O stay on their original threads.
inline margelo::nitro::ThreadPool& gpuWorker() {
  static margelo::nitro::ThreadPool worker("tflite-gpu", 1, 1);
  return worker;
}
} // namespace nitrotflite
#endif

namespace nitrotflite {
template <typename Fn>
auto onDelegateThread(HybridTfliteModel::Delegate delegate, Fn fn) {
#ifdef ANDROID
  if (delegate == HybridTfliteModel::AndroidGPU) {
    auto task = std::make_shared<std::packaged_task<decltype(fn())()>>(std::move(fn));
    auto result = task->get_future();
    gpuWorker().run([task] { (*task)(); });
    return result.get();
  }
#endif
  return fn();
}
} // namespace nitrotflite
