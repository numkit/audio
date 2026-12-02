// toolboxes/audio/src/features/pitch_harmonics.cpp
// Pitch (NCF, CEP, PEF, LHS, SRH) and harmonicRatio, delegated to stem::audio.

#include <keel/arena.h>
#include <keel/math.h>
#include <keel/array.h>
#include <stem/audio.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <numkit/audio/features/pitch_harmonics.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>


namespace numkit::audio {

namespace {

void pitch_argcheck(const Value &x, keel::f64 fs, keel::f64 minF, keel::f64 maxF)
{
    (void)x;
    if (!(fs > 0.0) || !keel::is_finite(fs))
        throw Error("pitch: fs must be a finite positive scalar",
                    0, 0, "pitch", "", "numkit:pitch:expectedPositive");
    if (!(minF > 0.0 && maxF > minF && keel::is_finite(minF) && keel::is_finite(maxF)))
        throw Error("pitch: Range must satisfy 0 < Range(1) < Range(2)",
                    0, 0, "pitch", "", "numkit:pitch:BadRange");
}

void harmonicRatio_argcheck(const Value &x, keel::f64 fs)
{
    (void)x;
    if (!(fs > 0.0) || !keel::is_finite(fs))
        throw Error("harmonicRatio: fs must be a finite positive scalar",
                    0, 0, "harmonicRatio", "", "numkit:harmonicRatio:expectedPositive");
}

Value runPitch(const Value &x, keel::f64 fs, keel::f64 minF, keel::f64 maxF,
               stem::audio::PitchMethod method, keel::Allocator *mr)
{
    pitch_argcheck(x, fs, minF, maxF);
    const keel::usize N = x.numel();
    const keel::usize numFrames = stem::audio::audio_frame_count(N, fs, 0.052, 0.042);
    if (numFrames == 0)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> xBuf(scratch.allocator());
    keel::ArrayRef<keel::f64> xRef;
    if (x.type() == ValueType::DOUBLE) {
        xRef = keel::ArrayRef<keel::f64>(x.doubleData(), N);
    } else {
        xBuf.resize(N);
        for (keel::usize i = 0; i < N; ++i) xBuf[i] = x.elemAsDouble(i);
        xRef = xBuf;
    }

    Value out = Value::matrix(numFrames, 1, ValueType::DOUBLE, mr);
    stem::audio::PitchOptions opts;
    opts.min_freq = minF;
    opts.max_freq = maxF;
    opts.method = method;
    const auto err = stem::audio::pitch(
        xRef, fs, opts, keel::MutArrayRef<keel::f64>(out.doubleDataMut(), numFrames), mr);
    if (!err.is_ok())
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);
    return out;
}

} // anon

Value pitchCEP(const Value &x, keel::f64 fs, keel::f64 minF, keel::f64 maxF, keel::Allocator *mr)
{
    return runPitch(x, fs, minF, maxF, stem::audio::PitchMethod::Cep, mr);
}

Value pitchPEF(const Value &x, keel::f64 fs, keel::f64 minF, keel::f64 maxF, keel::Allocator *mr)
{
    return runPitch(x, fs, minF, maxF, stem::audio::PitchMethod::Pef, mr);
}

Value pitchLHS(const Value &x, keel::f64 fs, keel::f64 minF, keel::f64 maxF, keel::Allocator *mr)
{
    return runPitch(x, fs, minF, maxF, stem::audio::PitchMethod::Lhs, mr);
}

Value pitchSRH(const Value &x, keel::f64 fs, keel::f64 minF, keel::f64 maxF, keel::Allocator *mr)
{
    return runPitch(x, fs, minF, maxF, stem::audio::PitchMethod::Srh, mr);
}

Value pitch(const Value &x, keel::f64 fs, keel::f64 minF, keel::f64 maxF, keel::Allocator *mr)
{
    return runPitch(x, fs, minF, maxF, stem::audio::PitchMethod::Ncf, mr);
}

Value harmonicRatio(const Value &x, keel::f64 fs, keel::Allocator *mr)
{
    harmonicRatio_argcheck(x, fs);
    const keel::usize N = x.numel();
    const keel::usize numFrames = stem::audio::audio_frame_count(N, fs, 0.03, 0.02);
    if (numFrames == 0)
        return Value::matrix(0, 0, ValueType::DOUBLE, mr);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> xBuf(scratch.allocator());
    keel::ArrayRef<keel::f64> xRef;
    if (x.type() == ValueType::DOUBLE) {
        xRef = keel::ArrayRef<keel::f64>(x.doubleData(), N);
    } else {
        xBuf.resize(N);
        for (keel::usize i = 0; i < N; ++i) xBuf[i] = x.elemAsDouble(i);
        xRef = xBuf;
    }

    Value out = Value::matrix(numFrames, 1, ValueType::DOUBLE, mr);
    (void)stem::audio::harmonic_ratio(
        xRef, fs, keel::MutArrayRef<keel::f64>(out.doubleDataMut(), numFrames), mr);
    return out;
}

} // namespace numkit::audio
