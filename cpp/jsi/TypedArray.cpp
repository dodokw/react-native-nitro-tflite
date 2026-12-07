//
//  TypedArray.cpp
//  VisionCamera
//
//  Created by Marc Rousavy on 21.02.23.
//  Copyright © 2023 mrousavy. All rights reserved.
//

// Copied & Adapted from
// https://github.com/expo/expo/blob/main/packages/expo-gl/common/EXTypedArrayApi.cpp Credits to
// Expo

#include "TypedArray.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mrousavy {

template <TypedArrayKind T> using ContentType = typename typedArrayTypeMap<T>::type;

// Runtime-owned property IDs cannot be kept in a process-wide cache.
static const char* constructorName(TypedArrayKind kind);

TypedArrayKind getTypedArrayKindForName(const std::string& name);

TypedArrayBase::TypedArrayBase(jsi::Runtime& runtime, size_t size, TypedArrayKind kind)
    : TypedArrayBase(
          runtime, runtime.global()
                       .getProperty(runtime, constructorName(kind))
                       .asObject(runtime)
                       .asFunction(runtime)
                       .callAsConstructor(runtime, {static_cast<double>(size)})
                       .asObject(runtime)) {}

TypedArrayBase::TypedArrayBase(jsi::Runtime& runtime, const jsi::Object& obj)
    : jsi::Object(jsi::Value(runtime, obj).asObject(runtime)) {}

TypedArrayKind TypedArrayBase::getKind(jsi::Runtime& runtime) const {
  auto constructorName = this->getProperty(runtime, "constructor")
                             .asObject(runtime)
                             .getProperty(runtime, "name")
                             .asString(runtime)
                             .utf8(runtime);
  return getTypedArrayKindForName(constructorName);
}

size_t TypedArrayBase::size(jsi::Runtime& runtime) const {
  return getProperty(runtime, "length").asNumber();
}

size_t TypedArrayBase::length(jsi::Runtime& runtime) const {
  return getProperty(runtime, "length").asNumber();
}

// JS properties can be shadowed. Reject invalid values before conversion to size_t.
static size_t checkedByteCount(double value) {
  if (!std::isfinite(value) || value < 0 || value != std::trunc(value) ||
      value >= std::ldexp(1.0, std::numeric_limits<size_t>::digits)) {
    throw std::runtime_error("TFLite: Invalid TypedArray byte offset or length!");
  }
  return static_cast<size_t>(value);
}

size_t TypedArrayBase::byteLength(jsi::Runtime& runtime) const {
  return checkedByteCount(getProperty(runtime, "byteLength").asNumber());
}

size_t TypedArrayBase::byteOffset(jsi::Runtime& runtime) const {
  return checkedByteCount(getProperty(runtime, "byteOffset").asNumber());
}

bool TypedArrayBase::hasBuffer(jsi::Runtime& runtime) const {
  auto buffer = getProperty(runtime, "buffer");
  return buffer.isObject() && buffer.asObject(runtime).isArrayBuffer(runtime);
}

std::vector<uint8_t> TypedArrayBase::toVector(jsi::Runtime& runtime) {
  auto start = reinterpret_cast<uint8_t*>(getBuffer(runtime).data(runtime) + byteOffset(runtime));
  auto end = start + byteLength(runtime);
  return std::vector<uint8_t>(start, end);
}

jsi::ArrayBuffer TypedArrayBase::getBuffer(jsi::Runtime& runtime) const {
  auto buffer = getProperty(runtime, "buffer");
  if (buffer.isObject() && buffer.asObject(runtime).isArrayBuffer(runtime)) {
    return buffer.asObject(runtime).getArrayBuffer(runtime);
  } else {
    throw std::runtime_error("no ArrayBuffer attached");
  }
}

bool isTypedArray(jsi::Runtime& runtime, const jsi::Object& jsObj) {
  auto jsVal = runtime.global()
                   .getProperty(runtime, "ArrayBuffer")
                   .asObject(runtime)
                   .getProperty(runtime, "isView")
                   .asObject(runtime)
                   .asFunction(runtime)
                   .callWithThis(runtime, runtime.global(), {jsi::Value(runtime, jsObj)});
  if (jsVal.isBool()) {
    return jsVal.getBool();
  } else {
    throw std::runtime_error("value is not a boolean");
  }
}

TypedArrayBase getTypedArray(jsi::Runtime& runtime, const jsi::Object& jsObj) {
  if (!isTypedArray(runtime, jsObj)) {
    throw std::runtime_error("TFLite: Expected a TypedArray!");
  }
  return TypedArrayBase(runtime, jsObj);
}

std::vector<uint8_t> arrayBufferToVector(jsi::Runtime& runtime, jsi::Object& jsObj) {
  if (!jsObj.isArrayBuffer(runtime)) {
    throw std::runtime_error("Object is not an ArrayBuffer");
  }
  auto jsArrayBuffer = jsObj.getArrayBuffer(runtime);

  uint8_t* dataBlock = jsArrayBuffer.data(runtime);
  size_t blockSize =
      jsArrayBuffer.getProperty(runtime, "byteLength").asNumber();
  return std::vector<uint8_t>(dataBlock, dataBlock + blockSize);
}

void arrayBufferUpdate(jsi::Runtime& runtime, jsi::ArrayBuffer& buffer, std::vector<uint8_t> data,
                       size_t offset) {
  uint8_t* dataBlock = buffer.data(runtime);
  size_t blockSize = buffer.size(runtime);
  if (data.size() > blockSize) {
    throw jsi::JSError(runtime, "ArrayBuffer is to small to fit data");
  }
  std::copy(data.begin(), data.end(), dataBlock + offset);
}

template <TypedArrayKind T>
TypedArray<T>::TypedArray(jsi::Runtime& runtime, size_t size) : TypedArrayBase(runtime, size, T) {}

template <TypedArrayKind T>
TypedArray<T>::TypedArray(jsi::Runtime& runtime, std::vector<ContentType<T>> data)
    : TypedArrayBase(runtime, data.size(), T) {
  update(runtime, data);
}

template <TypedArrayKind T>
TypedArray<T>::TypedArray(jsi::Runtime& runtime, ContentType<T>* dataToCopy, size_t size)
    : TypedArrayBase(runtime, size, T) {
  updateUnsafe(runtime, dataToCopy, size);
}

template <TypedArrayKind T>
TypedArray<T>::TypedArray(TypedArrayBase&& base) : TypedArrayBase(std::move(base)) {}

template <TypedArrayKind T>
std::vector<ContentType<T>> TypedArray<T>::toVector(jsi::Runtime& runtime) {
  auto start =
      reinterpret_cast<ContentType<T>*>(getBuffer(runtime).data(runtime) + byteOffset(runtime));
  auto end = start + size(runtime);
  return std::vector<ContentType<T>>(start, end);
}

template <TypedArrayKind T>
void TypedArray<T>::update(jsi::Runtime& runtime, const std::vector<ContentType<T>>& data) {
  if (data.size() != size(runtime)) {
    throw jsi::JSError(runtime, "TypedArray can only be updated with a vector of the same size");
  }
  uint8_t* rawData = getBuffer(runtime).data(runtime) + byteOffset(runtime);
  std::copy(data.begin(), data.end(), reinterpret_cast<ContentType<T>*>(rawData));
}

template <TypedArrayKind T>
void TypedArray<T>::updateUnsafe(jsi::Runtime& runtime, ContentType<T>* data, size_t length) {
  if (length != byteLength(runtime)) {
    throw jsi::JSError(runtime, "TypedArray can only be updated with an array of the same size");
  }
  uint8_t* rawData = getBuffer(runtime).data(runtime) + byteOffset(runtime);
  memcpy(rawData, data, length);
}

template <TypedArrayKind T> uint8_t* TypedArray<T>::data(jsi::Runtime& runtime) {
  return getBuffer(runtime).data(runtime) + byteOffset(runtime);
}

static const char* constructorName(TypedArrayKind kind) {
  switch (kind) {
    case TypedArrayKind::Int8Array:
      return "Int8Array";
    case TypedArrayKind::Int16Array:
      return "Int16Array";
    case TypedArrayKind::Int32Array:
      return "Int32Array";
    case TypedArrayKind::Uint8Array:
      return "Uint8Array";
    case TypedArrayKind::Uint8ClampedArray:
      return "Uint8ClampedArray";
    case TypedArrayKind::Uint16Array:
      return "Uint16Array";
    case TypedArrayKind::Uint32Array:
      return "Uint32Array";
    case TypedArrayKind::Float32Array:
      return "Float32Array";
    case TypedArrayKind::Float64Array:
      return "Float64Array";
    case TypedArrayKind::BigInt64Array:
      return "BigInt64Array";
    case TypedArrayKind::BigUint64Array:
      return "BigUint64Array";
  }
}

static const std::unordered_map<std::string, TypedArrayKind> nameToKindMap = {
    {"Int8Array", TypedArrayKind::Int8Array},
    {"Int16Array", TypedArrayKind::Int16Array},
    {"Int32Array", TypedArrayKind::Int32Array},
    {"Uint8Array", TypedArrayKind::Uint8Array},
    {"Uint8ClampedArray", TypedArrayKind::Uint8ClampedArray},
    {"Uint16Array", TypedArrayKind::Uint16Array},
    {"Uint32Array", TypedArrayKind::Uint32Array},
    {"Float32Array", TypedArrayKind::Float32Array},
    {"Float64Array", TypedArrayKind::Float64Array},
    {"BigInt64Array", TypedArrayKind::BigInt64Array},
    {"BigUint64Array", TypedArrayKind::BigUint64Array},
};

TypedArrayKind getTypedArrayKindForName(const std::string& name) {
  const auto it = nameToKindMap.find(name);
  if (it == nameToKindMap.end()) throw std::runtime_error("TFLite: Unsupported TypedArray type!");
  return it->second;
}

template class TypedArray<TypedArrayKind::Int8Array>;
template class TypedArray<TypedArrayKind::Int16Array>;
template class TypedArray<TypedArrayKind::Int32Array>;
template class TypedArray<TypedArrayKind::Uint8Array>;
template class TypedArray<TypedArrayKind::Uint8ClampedArray>;
template class TypedArray<TypedArrayKind::Uint16Array>;
template class TypedArray<TypedArrayKind::Uint32Array>;
template class TypedArray<TypedArrayKind::Float32Array>;
template class TypedArray<TypedArrayKind::Float64Array>;
template class TypedArray<TypedArrayKind::BigInt64Array>;
template class TypedArray<TypedArrayKind::BigUint64Array>;

} // namespace mrousavy
