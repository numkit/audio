// toolboxes/audio/src/spectral/melspec_delta.cpp
//
// melSpectrogram + audioDelta thin Value wrappers over stem::audio.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/tuple.h>
#include <stem/audio.h>
#include <numkit/audio/spectral/melspec_delta.hpp>

#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::audio {

namespace {

void melSpectrogram_argcheck(const Value &x, keel::f64 fs, keel::i32 numBands)
{
    (void)x;
    if (!(fs > 0.0) || !keel::is_finite(fs))
        throw Error("melSpectrogram: fs must be a finite positive scalar",
                    0, 0, "melSpectrogram", "", "numkit:melSpectrogram:expectedPositive");
    if (numBands < 1)
        throw Error("melSpectrogram: NumBands must be a positive integer",
                    0, 0, "melSpectrogram", "", "numkit:melSpectrogram:expectedPositiveInteger");
}

void audioDelta_argcheck(const Value &x, keel::i32 windowLength)
{
    if (windowLength < 3 || (windowLength % 2) == 0)
        throw Error(keel::format("audioDelta: windowLength must be an odd integer "
                                 "greater than 1 (got {}).", windowLength),
                    0, 0, "audioDelta", "", "numkit:audioDelta:BadWin");

    if (x.type() == ValueType::COMPLEX)
        throw Error("audioDelta: input 1 (x) must be real.",
                    0, 0, "audioDelta", "", "numkit:audioDelta:expectedReal");
    if (x.type() != ValueType::DOUBLE && x.type() != ValueType::SINGLE
        && x.type() != ValueType::EMPTY)
        throw Error(keel::format("audioDelta: input 1 (x) must be double or single "
                                 "(got a {} array).", mtypeName(x.type())),
                    0, 0, "audioDelta", "", "numkit:audioDelta:invalidType");
}

} // namespace

keel::Tuple<Value, Value, Value>
melSpectrogram(const Value &x, keel::f64 fs, keel::i32 numBands,
               keel::Allocator *mr)
{
    melSpectrogram_argcheck(x, fs, numBands);
    const keel::usize N = x.numel();
    const keel::usize winLen  = keel::as<keel::usize>(keel::round(fs * 0.03));
    const keel::usize overlap = keel::as<keel::usize>(keel::round(fs * 0.02));
    const keel::usize hop = (winLen > overlap) ? (winLen - overlap) : 1u;
    const keel::usize numFrames = (N >= winLen && winLen > 0u) ? ((N - winLen) / hop + 1u) : 0u;
    const keel::usize M = keel::as<keel::usize>(numBands);

    Value S = Value::matrix(M, numFrames, ValueType::DOUBLE, mr);
    Value F = Value::matrix(1, M, ValueType::DOUBLE, mr);
    Value T = Value::matrix(numFrames, numFrames == 0 ? 0 : 1, ValueType::DOUBLE, mr);

    if (numFrames == 0 || winLen == 0 || M == 0) return {S, F, T};

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    (void)stem::audio::mel_spectrogram(
        x.viewDouble(scratch), fs, M,
        keel::MutMatRef<keel::f64>(
            keel::MutArrayRef<keel::f64>(S.doubleDataMut(), M * numFrames), M, numFrames),
        keel::MutArrayRef<keel::f64>(F.doubleDataMut(), M),
        keel::MutArrayRef<keel::f64>(T.doubleDataMut(), numFrames),
        scratch.allocator());
    return {S, F, T};
}

Value audioDeltaFull(const Value &x, keel::i32 windowLength,
                     const Value *initialCondition, Value *finalCondition,
                     keel::Allocator *mr)
{
    audioDelta_argcheck(x, windowLength);

    const keel::usize L = keel::as<keel::usize>(windowLength);
    const keel::usize stateLen = L - 1;
    const ValueType outType = (x.type() == ValueType::SINGLE) ? ValueType::SINGLE : ValueType::DOUBLE;
    const Dims &d = x.dims();
    const keel::usize R = d.dim(0);
    keel::usize C = 1;
    for (keel::i32 k = 1; k < d.ndim(); ++k) C *= d.dim(k);
    if (R == 0 || C == 0) return Value::forDims(d, outType, mr);

    const bool haveZi = initialCondition && !initialCondition->isEmpty();
    const bool singleState = haveZi && initialCondition->numel() == stateLen;
    if (haveZi) {
        if (!singleState
            && (initialCondition->dims().dim(0) != stateLen
                || initialCondition->numel() != stateLen * C))
            throw Error(keel::format("audioDelta: initialCondition must have {} rows and {} channels.",
                                     stateLen, C),
                        0, 0, "audioDelta", "",
                        "numkit:audioDelta:BadInitialConditions");
        if (initialCondition->type() == ValueType::COMPLEX)
            throw Error("audioDelta: initialCondition must be real.",
                        0, 0, "audioDelta", "",
                        "numkit:audioDelta:BadInitialConditions");
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xRef = x.viewDouble(scratch);
    const auto ziRef = haveZi ? initialCondition->viewDouble(scratch)
                              : keel::ArrayRef<keel::f64>{};
    keel::Array<keel::f64> zfBuf(finalCondition ? (stateLen * C) : 0u, 0.0, scratch.allocator());
    const auto zfMat = finalCondition
        ? keel::MutMatRef<keel::f64>(zfBuf.as_mut_ref(), stateLen, C)
        : keel::MutMatRef<keel::f64>{};

    if (outType == ValueType::DOUBLE) {
        Value out = Value::forDims(d, ValueType::DOUBLE, mr);
        (void)stem::audio::audio_delta_batch(
            keel::MatRef<keel::f64>(xRef, R, C), L, ziRef,
            keel::MutMatRef<keel::f64>(
                keel::MutArrayRef<keel::f64>(out.doubleDataMut(), R * C), R, C),
            zfMat, scratch.allocator());
        if (finalCondition) {
            *finalCondition = Value::fromBuffer(Dims{stateLen, C}, zfBuf.as_ref(), ValueType::DOUBLE, mr);
        }
        return out;
    }

    keel::Array<keel::f64> yBuf(R * C, 0.0, scratch.allocator());
    (void)stem::audio::audio_delta_batch(
        keel::MatRef<keel::f64>(xRef, R, C), L, ziRef,
        keel::MutMatRef<keel::f64>(yBuf.as_mut_ref(), R, C),
        zfMat, scratch.allocator());
    if (finalCondition) {
        *finalCondition = Value::fromBuffer(Dims{stateLen, C}, zfBuf.as_ref(), ValueType::SINGLE, mr);
    }
    return Value::fromBuffer(d, yBuf.as_ref(), ValueType::SINGLE, mr);
}

Value audioDelta(const Value &x, keel::i32 windowLength, keel::Allocator *mr)
{
    return audioDeltaFull(x, windowLength, nullptr, nullptr, mr);
}

} // namespace numkit::audio
