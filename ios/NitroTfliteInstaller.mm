//
//  NitroTfliteInstaller.mm
//  react-native-nitro-tflite
//
//  Registers the TfliteModelFactory HybridObject in the Nitro HybridObjectRegistry.
//

#import <Foundation/Foundation.h>
#import <NitroModules/HybridObjectRegistry.hpp>
#import "HybridTfliteModelFactory.hpp"

#include <cstdlib>
#include <cstring>
#include <stdexcept>

static constexpr NSUInteger kMaxDownloadBytes = 512 * 1024 * 1024;
static constexpr int64_t kDownloadTimeoutSeconds = 300;

static Buffer copyModelData(NSData* contents) {
  if (contents.length == 0) {
    throw std::runtime_error("TFLite: Empty or unreadable model data.");
  }
  void* data = std::malloc(contents.length);
  if (!data) throw std::bad_alloc();
  std::memcpy(data, contents.bytes, contents.length);
  return Buffer{.data = data, .size = contents.length};
}

// NSURLSession delivers these callbacks in order on its serial delegate queue.
@interface _TfliteProgressDelegate : NSObject <NSURLSessionDataDelegate>
@property (nonatomic, assign) long long expectedLength;
@property (nonatomic, copy) void (^progressHandler)(double);
@property (nonatomic, strong) NSMutableData* buffer;
@property (nonatomic, copy) NSString* failure;
@property (nonatomic, strong) dispatch_semaphore_t finished;
@end

@implementation _TfliteProgressDelegate
- (instancetype)init {
  if ((self = [super init])) {
    _buffer = [NSMutableData data];
    _expectedLength = NSURLResponseUnknownLength;
    _finished = dispatch_semaphore_create(0);
  }
  return self;
}

- (void)URLSession:(NSURLSession*)session
          dataTask:(NSURLSessionDataTask*)dataTask
didReceiveResponse:(NSURLResponse*)response
 completionHandler:(void (^)(NSURLSessionResponseDisposition))completionHandler {
  _expectedLength = response.expectedContentLength;
  if (![response isKindOfClass:[NSHTTPURLResponse class]]) {
    _failure = @"TFLite: Invalid HTTP response.";
  } else {
    NSInteger status = ((NSHTTPURLResponse*)response).statusCode;
    if (status < 200 || status >= 300) {
      _failure = [NSString stringWithFormat:@"TFLite: HTTP %ld", (long)status];
    } else if (_expectedLength > (long long)kMaxDownloadBytes) {
      _failure = @"TFLite: Download exceeds 512 MiB.";
    }
  }
  completionHandler(_failure ? NSURLSessionResponseCancel : NSURLSessionResponseAllow);
}

- (void)URLSession:(NSURLSession*)session
          dataTask:(NSURLSessionDataTask*)dataTask
    didReceiveData:(NSData*)data {
  if (_failure) return;
  if (data.length > kMaxDownloadBytes - _buffer.length) {
    _failure = @"TFLite: Download exceeds 512 MiB.";
    [dataTask cancel];
    return;
  }
  [_buffer appendData:data];
  // The factory reports 1.0 once, after the entire response is available.
  @synchronized(self) {
    if (_progressHandler && _expectedLength > (long long)_buffer.length) {
      _progressHandler((double)_buffer.length / (double)_expectedLength);
    } else if (_progressHandler && _expectedLength < 0 && _buffer.length == data.length) {
      _progressHandler(-1.0);
    }
  }
}

- (void)URLSession:(NSURLSession*)session
              task:(NSURLSessionTask*)task
didCompleteWithError:(NSError*)error {
  if (error && !_failure) {
    // NSError descriptions can contain the signed URL.
    _failure = [NSString stringWithFormat:@"TFLite: Download failed (%ld).", (long)error.code];
  }
  dispatch_semaphore_signal(_finished);
}
@end

static Buffer fetchModel(std::string url, ProgressCallback onProgress) {
  @autoreleasepool {
    NSString* urlString = [NSString stringWithUTF8String:url.c_str()];
    NSURL* nsURL = urlString ? [NSURL URLWithString:urlString] : nil;
    if (nsURL.isFileURL) {
      return copyModelData([NSData dataWithContentsOfURL:nsURL]);
    }
    NSString* scheme = nsURL.scheme.lowercaseString;
    if (!nsURL.host.length || !([scheme isEqualToString:@"http"] || [scheme isEqualToString:@"https"])) {
      throw std::runtime_error("TFLite: Invalid model URL.");
    }

    _TfliteProgressDelegate* delegate = [[_TfliteProgressDelegate alloc] init];
    if (onProgress) {
      delegate.progressHandler = ^(double progress) { onProgress(progress); };
    }
    NSURLSessionConfiguration* config = [NSURLSessionConfiguration defaultSessionConfiguration];
    config.timeoutIntervalForResource = kDownloadTimeoutSeconds;
    NSURLSession* session = [NSURLSession sessionWithConfiguration:config delegate:delegate delegateQueue:nil];
    [[session dataTaskWithURL:nsURL] resume];
    // Allow time for NSURLSession to deliver its own timeout error.
    dispatch_time_t deadline = dispatch_time(DISPATCH_TIME_NOW, (kDownloadTimeoutSeconds + 5) * NSEC_PER_SEC);
    long timedOut = dispatch_semaphore_wait(delegate.finished, deadline);
    [session invalidateAndCancel];
    @synchronized(delegate) {
      delegate.progressHandler = nil;
    }
    if (timedOut) {
      throw std::runtime_error("TFLite: Model download timed out.");
    }
    if (delegate.failure) {
      throw std::runtime_error(delegate.failure.UTF8String);
    }
    return copyModelData(delegate.buffer);
  }
}

@interface NitroTfliteInstaller : NSObject
@end

@implementation NitroTfliteInstaller
+ (void)load {
  margelo::nitro::HybridObjectRegistry::registerHybridObjectConstructor(
      "TfliteModelFactory", []() -> std::shared_ptr<margelo::nitro::HybridObject> {
        auto factory = HybridTfliteModelFactory::getOrCreate();
        factory->setFetchURLFunc(fetchModel);
        return factory;
      });
}
@end
