#include <fbjni/fbjni.h>
#include <NitroModules/HybridObjectRegistry.hpp>
#include "HybridTfliteModelFactory.hpp"
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <utility>

namespace {
using namespace facebook::jni;

// OkHttp's execute() and the response read loop both run synchronously on
// the calling worker. Keep concurrent downloads isolated without exposing a
// native pointer to Java, and clear it before the callback goes out of scope.
thread_local const ProgressCallback* currentProgress = nullptr;

struct ScopedProgress {
  explicit ScopedProgress(const ProgressCallback& callback)
      : previous(std::exchange(currentProgress, &callback)) {}
  ~ScopedProgress() { currentProgress = previous; }
  const ProgressCallback* previous;
};

struct UrlFetcher : JavaClass<UrlFetcher> {
  static constexpr auto kJavaDescriptor = "Lcom/margelo/nitro/nitrotflite/TfliteUrlFetcher;";

  static void reportProgress(alias_ref<JClass>, jdouble value) {
    if (currentProgress && *currentProgress) (*currentProgress)(value);
  }

  static void initialize() {
    // Cache the application class while JNI_OnLoad has the app class loader.
    javaClassStatic()->registerNatives({makeNativeMethod("reportProgress", reportProgress)});
  }

  static Buffer fetch(std::string url, ProgressCallback onProgress) {
    ThreadScope thread;
    ScopedProgress progress(onProgress);
    static const auto fetchModel =
        javaClassStatic()->getStaticMethod<jbyteArray(jstring, jboolean)>("fetchModel");
    local_ref<jbyteArray> bytes;
    try {
      bytes = fetchModel(javaClassStatic(), make_jstring(url).get(), onProgress ? JNI_TRUE : JNI_FALSE);
    } catch (const JniException& error) {
      // fetchModel sanitizes platform errors before they reach this boundary.
      const auto message = error.getThrowable()->getMessage();
      throw std::runtime_error(message ? message->toStdString() : "TFLite: Model fetch failed.");
    }
    if (!bytes || bytes->size() == 0) {
      throw std::runtime_error("TFLite: Empty model data.");
    }
    const size_t size = bytes->size();
    std::unique_ptr<void, decltype(&std::free)> data(std::malloc(size), &std::free);
    if (!data) throw std::bad_alloc();
    bytes->getRegion(0, static_cast<jsize>(size), static_cast<jbyte*>(data.get()));
    return Buffer{.data = data.release(), .size = size};
  }
};
} // namespace

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void*) {
  return facebook::jni::initialize(vm, [] {
    UrlFetcher::initialize();
    margelo::nitro::HybridObjectRegistry::registerHybridObjectConstructor(
        "TfliteModelFactory", []() -> std::shared_ptr<margelo::nitro::HybridObject> {
          auto factory = HybridTfliteModelFactory::getOrCreate();
          factory->setFetchURLFunc(UrlFetcher::fetch);
          return factory;
        });
  });
}
