// src/pitch_harmonics.cpp
//
// pitch and harmonicRatio — C++ Value API over stem::audio.

#include <keel/arena.h>
#include <keel/core.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/utf8.h>

#include <stem/audio.h>

#include <numkit/audio.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::audio {

Value pitch(const Value &x, const Value &fsVal, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    static constexpr argcheck::EnumChoice<stem::audio::PitchMethod> kMethodChoices[] = {
        {"NCF", stem::audio::PitchMethod::Ncf},
        {"CEP", stem::audio::PitchMethod::Cep},
        {"PEF", stem::audio::PitchMethod::Pef},
        {"LHS", stem::audio::PitchMethod::Lhs},
        {"SRH", stem::audio::PitchMethod::Srh},
    };

    auto method = stem::audio::PitchMethod::Ncf;
    keel::f64 minF = 50.0;
    keel::f64 maxF = 400.0;

    argcheck::ArgParser parser(opts, "pitch", 3u);
    parser.parse(
        argcheck::optEnum(method, "Method", kMethodChoices),
        argcheck::optPair(minF, maxF, "Range").positive().ordered().tag("BadRange")
    );

    argcheck::ArgVoice fsVoice;
    fsVoice.notFinite = "expectedPositive";
    fsVoice.notPositive = "expectedPositive";
    argcheck::require(fsVal, "pitch", "fs", 2, argcheck::kNumericLogical,
                      argcheck::Attr::Real | argcheck::Attr::Scalar |
                      argcheck::Attr::Finite | argcheck::Attr::Positive,
                      fsVoice);
    const keel::f64 fs = fsVal.toScalar();

    const keel::usize n = x.numel();
    const keel::usize numFrames = stem::audio::audio_frame_count(n, fs, 0.052, 0.042);
    if (numFrames == 0u) {
        return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xRef = x.viewDouble(scratch);

    Value out = Value::matrix(numFrames, 1u, ValueType::DOUBLE, mr);
    stem::audio::PitchOptions pitchOpts;
    pitchOpts.min_freq = minF;
    pitchOpts.max_freq = maxF;
    pitchOpts.method = method;
    const auto err = stem::audio::pitch(
        xRef, fs, pitchOpts, keel::MutArrayRef<keel::f64>(out.doubleDataMut(), numFrames), mr);
    return err.is_ok() ? keel::move(out) : Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
}

Value harmonicRatio(const Value &x, const Value &fsVal, keel::Allocator *mr)
{
    argcheck::ArgVoice fsVoice;
    fsVoice.notFinite = "expectedPositive";
    fsVoice.notPositive = "expectedPositive";
    argcheck::require(fsVal, "harmonicRatio", "fs", 2, argcheck::kNumericLogical,
                      argcheck::Attr::Real | argcheck::Attr::Scalar |
                      argcheck::Attr::Finite | argcheck::Attr::Positive,
                      fsVoice);
    const keel::f64 fs = fsVal.toScalar();

    const keel::usize n = x.numel();
    const keel::usize numFrames = stem::audio::audio_frame_count(n, fs, 0.03, 0.02);
    if (numFrames == 0u) {
        return Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xRef = x.viewDouble(scratch);
    Value out = Value::matrix(numFrames, 1u, ValueType::DOUBLE, mr);
    (void)stem::audio::harmonic_ratio(
        xRef, fs, keel::MutArrayRef<keel::f64>(out.doubleDataMut(), numFrames), mr);
    return out;
}

} // namespace numkit::audio
