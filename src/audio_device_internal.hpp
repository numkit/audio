// src/audio_device_internal.hpp
//
// Internal helpers shared by audiodevinfo and audioDeviceReader.
#pragma once

#include <keel/audiodevice.h>
#include <keel/atomic.h>
#include <keel/core.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/time.h>
#include <keel/utf8.h>

#include <numkit/sys/plugin.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/value.hpp>

namespace numkit::audio::detail {

[[nodiscard]] inline keel::audiodevice::Backend parseDriverBackend(keel::StringRef name,
                                                                   keel::StringRef caller)
{
    keel::String low = keel::String::from(name);
    low.to_ascii_lower_in_place();
    if (low.empty() || low == "auto" || low == "default") return keel::audiodevice::Backend::Auto;
    if (low == "wasapi") return keel::audiodevice::Backend::Wasapi;
    if (low == "asio") return keel::audiodevice::Backend::Asio;
    if (low == "alsa") return keel::audiodevice::Backend::Alsa;
    if (low == "jack") return keel::audiodevice::Backend::Jack;
    if (low == "webaudio") return keel::audiodevice::Backend::WebAudio;
    if (low == "dummy") return keel::audiodevice::Backend::Dummy;
    throw Error(keel::format("{}: unsupported audio driver '{}'.", caller, name),
                0, 0, caller, "", "numkit:audio:InvalidDriver");
}

[[nodiscard]] inline keel::StringRef canonicalDriverName(keel::audiodevice::Backend b) noexcept
{
    switch (b) {
    case keel::audiodevice::Backend::Wasapi: return "WASAPI";
    case keel::audiodevice::Backend::Asio: return "ASIO";
    case keel::audiodevice::Backend::Alsa: return "ALSA";
    case keel::audiodevice::Backend::Jack: return "JACK";
    case keel::audiodevice::Backend::WebAudio: return "WebAudio";
    case keel::audiodevice::Backend::Dummy: return "Dummy";
    case keel::audiodevice::Backend::Auto:
    default: return "Auto";
    }
}

[[nodiscard]] inline bool asciiEqNoCase(keel::StringRef a, keel::StringRef b) noexcept
{
    return keel::ascii_equals_ignore_case(a, b);
}

template <typename Fn>
inline void forIndexRange(keel::usize lo, keel::usize hi, Fn &&fn)
{
    for (keel::usize i = lo; i < hi; ++i) {
        fn(i);
    }
}

// Polls `ring` in 2 ms cooperative slices, checking engine cancellation on every slice.
// Returns true once `targetFrames` are available; returns false on timeout (when `allowTimeout`).
inline bool waitRingFrames(keel::audiodevice::AudioRingBuffer &ring,
                           keel::u32 targetFrames,
                           keel::u64 deadlineNs,
                           bool allowTimeout,
                           const keel::Atomic<bool> &deviceLost,
                           PluginContext *engine)
{
    for (;;) {
        if (engine) {
            engine->checkCancelled();
        }
        if (deviceLost.load(keel::MemoryOrder::Acquire)) {
            return false;
        }
        if (ring.available_read() >= targetFrames) {
            return true;
        }
        const keel::u64 nowNs = keel::monotonic_ns();
        if (allowTimeout && nowNs >= deadlineNs) {
            return false;
        }
        const keel::u64 remNs = (deadlineNs > nowNs) ? (deadlineNs - nowNs) : 0ULL;
        const keel::u64 sliceNs = allowTimeout ? keel::min<keel::u64>(remNs, 2000000ULL) : 2000000ULL;
        if (engine) {
            engine->notifyIdleSlice();
        }
        keel::sleep_ns((sliceNs > 0ULL) ? sliceNs : 500000ULL);
    }
}

enum class OutputKind : keel::u8 {
    Double = 0u,
    Single,
    Int16,
    Int32,
    UInt8,
};

[[nodiscard]] inline OutputKind parseOutputDataType(keel::StringRef s)
{
    if (asciiEqNoCase(s, "double")) return OutputKind::Double;
    if (asciiEqNoCase(s, "single")) return OutputKind::Single;
    if (asciiEqNoCase(s, "int16")) return OutputKind::Int16;
    if (asciiEqNoCase(s, "int32")) return OutputKind::Int32;
    if (asciiEqNoCase(s, "uint8")) return OutputKind::UInt8;
    throw Error(keel::format("audioDeviceReader: unsupported OutputDataType '{}'.", s),
                0, 0, "audioDeviceReader", "", "numkit:audioDeviceReader:InvalidOutputDataType");
}

[[nodiscard]] inline keel::StringRef outputDataTypeName(OutputKind k) noexcept
{
    switch (k) {
    case OutputKind::Single: return "single";
    case OutputKind::Int16: return "int16";
    case OutputKind::Int32: return "int32";
    case OutputKind::UInt8: return "uint8";
    case OutputKind::Double:
    default: return "double";
    }
}

[[nodiscard]] inline bool validBitDepth(keel::StringRef s) noexcept
{
    return asciiEqNoCase(s, "32-bit float") ||
           asciiEqNoCase(s, "24-bit integer") ||
           asciiEqNoCase(s, "16-bit integer") ||
           asciiEqNoCase(s, "8-bit integer");
}

[[nodiscard]] BuiltinClass makeAudioDeviceReaderClass();

} // namespace numkit::audio::detail
