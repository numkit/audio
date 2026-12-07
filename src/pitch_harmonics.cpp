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
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::audio {

Value pitch(const Value &x, const Value &fsVal, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    auto method = stem::audio::PitchMethod::Ncf;
    keel::f64 minF = 50.0;
    keel::f64 maxF = 400.0;

    for (keel::usize i = 0u; i + 1u < opts.size(); i += 2u) {
        if (opts[i].type() != ValueType::CHAR && opts[i].type() != ValueType::STRING)
            continue;
        keel::String name = opts[i].toString();
        name.to_ascii_lower_in_place();
        if (name == "method") {
            keel::String m = opts[i + 1u].toString();
            m.to_ascii_upper_in_place();
            if (m == "CEP") method = stem::audio::PitchMethod::Cep;
            else if (m == "PEF") method = stem::audio::PitchMethod::Pef;
            else if (m == "LHS") method = stem::audio::PitchMethod::Lhs;
            else if (m == "SRH") method = stem::audio::PitchMethod::Srh;
            else method = stem::audio::PitchMethod::Ncf;
        } else if (name == "range") {
            const Value &r = opts[i + 1u];
            if (!r.isNumeric() || r.isComplex() || r.numel() != 2u)
                throw Error("pitch: Range must be a 2-element real numeric vector [lo hi]",
                            0, 0, "pitch", "", "numkit:pitch:BadRange");
            minF = r.elemAsDouble(0u);
            maxF = r.elemAsDouble(1u);
            if (!keel::is_finite(minF) || !keel::is_finite(maxF))
                throw Error("pitch: Range elements must be finite",
                            0, 0, "pitch", "", "numkit:pitch:BadRange");
        }
    }

    const keel::f64 fs = fsVal.toScalar();
    if (!(fs > 0.0) || !keel::is_finite(fs))
        throw Error("pitch: fs must be a finite positive scalar",
                    0, 0, "pitch", "", "numkit:pitch:expectedPositive");
    if (!(minF > 0.0 && maxF > minF && keel::is_finite(minF) && keel::is_finite(maxF)))
        throw Error("pitch: Range must satisfy 0 < Range(1) < Range(2)",
                    0, 0, "pitch", "", "numkit:pitch:BadRange");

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
    const keel::f64 fs = fsVal.toScalar();
    if (!(fs > 0.0) || !keel::is_finite(fs))
        throw Error("harmonicRatio: fs must be a finite positive scalar",
                    0, 0, "harmonicRatio", "", "numkit:harmonicRatio:expectedPositive");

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
