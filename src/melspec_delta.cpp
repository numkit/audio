// src/melspec_delta.cpp
//
// melSpectrogram and audioDelta — C++ Value API over stem::audio.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <stem/audio.h>

#include <numkit/audio.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>

namespace numkit::audio {

void melSpectrogram(keel::MutArrayRef<Value> outs, const Value &x, const Value &fsVal,
                    const Value &numBandsVal, keel::Allocator *mr)
{
    const keel::f64 fs = fsVal.toScalar();
    if (!(fs > 0.0) || !keel::is_finite(fs))
        throw Error("melSpectrogram: fs must be a finite positive scalar",
                    0, 0, "melSpectrogram", "", "numkit:melSpectrogram:expectedPositive");

    keel::i32 numBands = 32;
    if (!numBandsVal.isUnset()) {
        numBands = argcheck::expectedPositiveInteger(
            argcheck::expectedReal(numBandsVal, 3, "numBands", "melSpectrogram"),
            3, "numBands", "melSpectrogram");
    }

    const keel::usize n = x.numel();
    const keel::usize winLen = keel::as<keel::usize>(keel::round(fs * 0.03));
    const keel::usize overlap = keel::as<keel::usize>(keel::round(fs * 0.02));
    const keel::usize hop = (winLen > overlap) ? (winLen - overlap) : 1u;
    const keel::usize numFrames = (n >= winLen && winLen > 0u) ? ((n - winLen) / hop + 1u) : 0u;
    const keel::usize m = keel::as<keel::usize>(numBands);

    Value S = Value::matrix(m, numFrames, ValueType::DOUBLE, mr);
    Value F = Value::matrix(1u, m, ValueType::DOUBLE, mr);
    Value T = Value::matrix(numFrames, numFrames == 0u ? 0u : 1u, ValueType::DOUBLE, mr);

    if (numFrames > 0u && winLen > 0u && m > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        (void)stem::audio::mel_spectrogram(
            x.viewDouble(scratch), fs, m,
            keel::MutMatRef<keel::f64>(
                keel::MutArrayRef<keel::f64>(S.doubleDataMut(), m * numFrames), m, numFrames),
            keel::MutArrayRef<keel::f64>(F.doubleDataMut(), m),
            keel::MutArrayRef<keel::f64>(T.doubleDataMut(), numFrames),
            scratch.allocator());
    }

    if (outs.size() >= 1u) outs[0] = keel::move(S);
    if (outs.size() >= 2u) outs[1] = keel::move(F);
    if (outs.size() >= 3u) outs[2] = keel::move(T);
}

Value melSpectrogram(const Value &x, const Value &fs, const Value &numBands, keel::Allocator *mr)
{
    Value out;
    melSpectrogram(keel::MutArrayRef<Value>(&out, 1u), x, fs, numBands, mr);
    return out;
}

void audioDelta(keel::MutArrayRef<Value> outs, const Value &x, const Value &windowLength,
                const Value &initialCondition, keel::Allocator *mr)
{
    keel::i32 wl = 9;
    if (!windowLength.isUnset()) {
        wl = argcheck::expectedPositiveInteger(
            argcheck::expectedReal(windowLength, 2, "windowLength", "audioDelta"),
            2, "windowLength", "audioDelta");
    }
    if (wl < 3 || (wl % 2) == 0)
        throw Error(keel::format("audioDelta: windowLength must be an odd integer "
                                 "greater than 1 (got {}).", wl),
                    0, 0, "audioDelta", "", "numkit:audioDelta:BadWin");

    if (x.type() == ValueType::COMPLEX)
        throw Error("audioDelta: input 1 (x) must be real.",
                    0, 0, "audioDelta", "", "numkit:audioDelta:expectedReal");
    if (x.type() != ValueType::DOUBLE && x.type() != ValueType::SINGLE
        && x.type() != ValueType::EMPTY)
        throw Error(keel::format("audioDelta: input 1 (x) must be double or single "
                                 "(got a {} array).", mtypeName(x.type())),
                    0, 0, "audioDelta", "", "numkit:audioDelta:invalidType");

    const keel::usize l = keel::as<keel::usize>(wl);
    const keel::usize stateLen = l - 1u;
    const ValueType outType = (x.type() == ValueType::SINGLE) ? ValueType::SINGLE : ValueType::DOUBLE;
    const Dims &d = x.dims();
    const keel::usize rows = d.dim(0);
    keel::usize cols = 1u;
    for (keel::i32 k = 1; k < d.ndim(); ++k) cols *= d.dim(k);

    if (rows == 0u || cols == 0u) {
        if (outs.size() >= 1u) outs[0] = Value::forDims(d, outType, mr);
        if (outs.size() >= 2u) outs[1] = Value::matrix(stateLen, cols, outType, mr);
        return;
    }

    const Value *ic = (!initialCondition.isEmpty()) ? &initialCondition : nullptr;
    if (ic) {
        const bool singleState = (ic->numel() == stateLen);
        if (!singleState && (ic->dims().dim(0) != stateLen || ic->numel() != stateLen * cols))
            throw Error(keel::format("audioDelta: initialCondition must have {} rows and {} channels.",
                                     stateLen, cols),
                        0, 0, "audioDelta", "", "numkit:audioDelta:BadInitialConditions");
        if (ic->type() == ValueType::COMPLEX)
            throw Error("audioDelta: initialCondition must be real.",
                        0, 0, "audioDelta", "", "numkit:audioDelta:BadInitialConditions");
    }

    const bool wantFc = (outs.size() >= 2u);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xRef = x.viewDouble(scratch);
    const auto ziRef = ic ? ic->viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
    keel::Array<keel::f64> zfBuf(wantFc ? (stateLen * cols) : 0u, 0.0, scratch.allocator());
    const auto zfMat = wantFc
        ? keel::MutMatRef<keel::f64>(zfBuf.as_mut_ref(), stateLen, cols)
        : keel::MutMatRef<keel::f64>{};

    if (outType == ValueType::DOUBLE) {
        Value out = Value::forDims(d, ValueType::DOUBLE, mr);
        (void)stem::audio::audio_delta_batch(
            keel::MatRef<keel::f64>(xRef, rows, cols), l, ziRef,
            keel::MutMatRef<keel::f64>(
                keel::MutArrayRef<keel::f64>(out.doubleDataMut(), rows * cols), rows, cols),
            zfMat, scratch.allocator());
        if (outs.size() >= 1u) outs[0] = keel::move(out);
    } else {
        keel::Array<keel::f64> yBuf(rows * cols, 0.0, scratch.allocator());
        (void)stem::audio::audio_delta_batch(
            keel::MatRef<keel::f64>(xRef, rows, cols), l, ziRef,
            keel::MutMatRef<keel::f64>(yBuf.as_mut_ref(), rows, cols),
            zfMat, scratch.allocator());
        if (outs.size() >= 1u) outs[0] = Value::fromBuffer(d, yBuf.as_ref(), ValueType::SINGLE, mr);
    }

    if (wantFc) {
        outs[1] = Value::fromBuffer(Dims{stateLen, cols}, zfBuf.as_ref(), outType, mr);
    }
}

Value audioDelta(const Value &x, const Value &windowLength, const Value &initialCondition, keel::Allocator *mr)
{
    Value out;
    audioDelta(keel::MutArrayRef<Value>(&out, 1u), x, windowLength, initialCondition, mr);
    return out;
}

} // namespace numkit::audio
