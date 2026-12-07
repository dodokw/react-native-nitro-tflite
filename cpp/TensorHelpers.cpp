//
//  TensorHelpers.mm
//  VisionCamera
//
//  Created by Marc Rousavy on 29.06.23.
//  Copyright © 2023 mrousavy. All rights reserved.
//

#include "TensorHelpers.h"

#ifdef ANDROID
#include <tflite/c/c_api.h>
#else
#include <TensorFlowLiteC/TensorFlowLiteC.h>
#endif

using namespace mrousavy;

typedef float float32_t;
typedef double float64_t;

std::string dataTypeToString(TfLiteType dataType) {
  switch (dataType) {
    case kTfLiteFloat32:
      return "float32";
    case kTfLiteFloat64:
      return "float64";
    case kTfLiteInt4:
      return "int4";
    case kTfLiteInt8:
      return "int8";
    case kTfLiteInt16:
      return "int16";
    case kTfLiteInt32:
      return "int32";
    case kTfLiteInt64:
      return "int64";
    case kTfLiteUInt8:
      return "uint8";
    case kTfLiteUInt16:
      return "uint16";
    case kTfLiteUInt32:
      return "uint32";
    case kTfLiteUInt64:
      return "uint64";
    case kTfLiteNoType:
      return "none";
    case kTfLiteString:
      return "string";
    case kTfLiteBool:
      return "bool";
    case kTfLiteComplex64:
      return "complex64";
    case kTfLiteComplex128:
      return "complex128";
    case kTfLiteResource:
      return "resource";
    case kTfLiteVariant:
      return "variant";
    default:
      [[unlikely]];
      return "invalid";
  }
}

TfLiteType getTFLDataTypeForTypedArrayKind(TypedArrayKind kind) {
  switch (kind) {
    case TypedArrayKind::Int8Array:
      return kTfLiteInt8;
    case TypedArrayKind::Int16Array:
      return kTfLiteInt16;
    case TypedArrayKind::Int32Array:
      return kTfLiteInt32;
    case TypedArrayKind::Uint8Array:
      return kTfLiteUInt8;
    case TypedArrayKind::Uint8ClampedArray:
      return kTfLiteUInt8;
    case TypedArrayKind::Uint16Array:
      return kTfLiteUInt16;
    case TypedArrayKind::Uint32Array:
      return kTfLiteUInt32;
    case TypedArrayKind::Float32Array:
      return kTfLiteFloat32;
    case TypedArrayKind::Float64Array:
      return kTfLiteFloat64;
    case TypedArrayKind::BigInt64Array:
      return kTfLiteInt64;
    case TypedArrayKind::BigUint64Array:
      return kTfLiteUInt64;
  }
}

size_t TensorHelpers::getTFLTensorDataTypeSize(TfLiteType dataType) {
  switch (dataType) {
    case kTfLiteFloat32:
      return sizeof(float32_t);
    case kTfLiteInt32:
      return sizeof(int32_t);
    case kTfLiteUInt8:
      return sizeof(uint8_t);
    case kTfLiteInt64:
      return sizeof(int64_t);
    case kTfLiteInt16:
      return sizeof(int16_t);
    case kTfLiteInt8:
      return sizeof(int8_t);
    case kTfLiteFloat64:
      return sizeof(float64_t);
    case kTfLiteUInt64:
      return sizeof(uint64_t);
    case kTfLiteUInt32:
      return sizeof(uint32_t);
    case kTfLiteUInt16:
      return sizeof(uint16_t);
    default:
      [[unlikely]];
      throw std::runtime_error("TFLite: Unsupported output data type! " +
                               dataTypeToString(dataType));
  }
}

TypedArrayBase TensorHelpers::createJSBufferForTensor(jsi::Runtime& runtime,
                                                      const TfLiteTensor* tensor) {
  const auto dataType = TfLiteTensorType(tensor);
  const size_t bytes = TfLiteTensorByteSize(tensor);
  const size_t width = getTFLTensorDataTypeSize(dataType);
  if (bytes % width != 0) throw std::runtime_error("TFLite: Invalid output tensor size!");
  const size_t size = bytes / width;
  switch (dataType) {
    case kTfLiteFloat32:
      return TypedArray<TypedArrayKind::Float32Array>(runtime, size);
    case kTfLiteFloat64:
      return TypedArray<TypedArrayKind::Float64Array>(runtime, size);
    case kTfLiteInt8:
      return TypedArray<TypedArrayKind::Int8Array>(runtime, size);
    case kTfLiteInt16:
      return TypedArray<TypedArrayKind::Int16Array>(runtime, size);
    case kTfLiteInt32:
      return TypedArray<TypedArrayKind::Int32Array>(runtime, size);
    case kTfLiteUInt8:
      return TypedArray<TypedArrayKind::Uint8Array>(runtime, size);
    case kTfLiteUInt16:
      return TypedArray<TypedArrayKind::Uint16Array>(runtime, size);
    case kTfLiteUInt32:
      return TypedArray<TypedArrayKind::Uint32Array>(runtime, size);
    case kTfLiteInt64:
      return TypedArray<TypedArrayKind::BigInt64Array>(runtime, size);
    case kTfLiteUInt64:
      return TypedArray<TypedArrayKind::BigUint64Array>(runtime, size);
    default:
      [[unlikely]];
      throw std::runtime_error("TFLite: Unsupported tensor data type! " +
                               dataTypeToString(dataType));
  }
}

void TensorHelpers::updateJSBufferFromTensor(jsi::Runtime& runtime, TypedArrayBase& jsBuffer,
                                             const TfLiteTensor* tensor) {
  const auto length = TfLiteTensorByteSize(tensor);
  auto buffer = jsBuffer.getBuffer(runtime);
  const auto offset = jsBuffer.byteOffset(runtime);
  const auto viewLength = jsBuffer.byteLength(runtime);
  const auto capacity = buffer.size(runtime);
  if (length != viewLength || offset > capacity || length > capacity - offset) {
    throw std::runtime_error("TFLite: Invalid output buffer size!");
  }
  if (length == 0) return;
  auto* data = buffer.data(runtime);
  if (!data || !TfLiteTensorData(tensor) ||
      TfLiteTensorCopyToBuffer(tensor, data + offset, length) != kTfLiteOk) {
    throw std::runtime_error("TFLite: Failed to copy output tensor!");
  }
}

void TensorHelpers::updateTensorFromJSBuffer(jsi::Runtime& runtime, TfLiteTensor* tensor,
                                             TypedArrayBase& jsBuffer) {
  const auto receivedType = getTFLDataTypeForTypedArrayKind(jsBuffer.getKind(runtime));
  const auto expectedType = TfLiteTensorType(tensor);
  if (receivedType != expectedType) {
    throw std::runtime_error("TFLite: Invalid input type! Model expected " +
                             dataTypeToString(expectedType) + ", but received " +
                             dataTypeToString(receivedType) + "!");
  }

  // A subarray can cover only part of its backing ArrayBuffer. Read all JS
  // properties before checking the final buffer size and taking its pointer.
  auto buffer = jsBuffer.getBuffer(runtime);
  const size_t offset = jsBuffer.byteOffset(runtime);
  const size_t length = jsBuffer.byteLength(runtime);
  const size_t capacity = buffer.size(runtime);
  if (offset > capacity || length > capacity - offset) {
    throw std::runtime_error("TFLite: Input view exceeds its backing ArrayBuffer!");
  }
  const size_t expected = TfLiteTensorByteSize(tensor);
  if (length != expected) {
    throw std::runtime_error("TFLite: Input view has " + std::to_string(length) +
                             " bytes, expected " + std::to_string(expected) + "!");
  }
  if (length == 0) return;
  auto* data = buffer.data(runtime);
  if (data == nullptr ||
      TfLiteTensorCopyFromBuffer(tensor, data + offset, length) != kTfLiteOk) {
    throw std::runtime_error("TFLite: Failed to copy input tensor!");
  }
}

jsi::Object TensorHelpers::tensorToJSObject(jsi::Runtime& runtime, const TfLiteTensor* tensor) {
  jsi::Object result(runtime);
  const char* name = TfLiteTensorName(tensor);
  result.setProperty(runtime, "name", jsi::String::createFromUtf8(runtime, name ? name : ""));
  result.setProperty(
      runtime, "dataType",
      jsi::String::createFromUtf8(runtime, dataTypeToString(TfLiteTensorType(tensor))));

  int dimensions = TfLiteTensorNumDims(tensor);
  jsi::Array shapeArray(runtime, dimensions);
  for (size_t i = 0; i < dimensions; i++) {
    int size = TfLiteTensorDim(tensor, i);
    shapeArray.setValueAtIndex(runtime, i, jsi::Value(size));
  }
  result.setProperty(runtime, "shape", shapeArray);

  return result;
}
