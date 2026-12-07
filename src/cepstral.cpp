// src/cepstral.cpp
//
// cepstralCoefficients, mfcc, and gtcc — C++ Value API over stem::audio.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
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
#include <numkit/value/value_type.hpp>

namespace numkit::audio {

namespace {

using CepstralAudioFn = keel::Error (*)(keel::ArrayRef<keel::f64>,
                                        keel::f64,
                                        keel::usize,
                                        keel::MutMatRef<keel::f64>,
                                        keel::MutMatRef<keel::f64>,
                                        keel::MutMatRef<keel::f64>,
                                        keel::Allocator *);

void runCepstralPipe(keel::MutArrayRef<Value> outs,
                     const Value &x,
                     const Value &fsVal,
                     const Value &numCoeffsVal,
                     keel::Allocator *mr,
                     const char *fnName,
                     CepstralAudioFn pipeFn,
                     bool checkErbBands)
{
    const keel::f64 fs = fsVal.toScalar();
    if (!(fs > 0.0) || !keel::is_finite(fs))
        throw Error(keel::format("{}: fs must be a finite positive scalar", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:expectedPositive", fnName));

    keel::i32 nc = 13;
    if (!numCoeffsVal.isUnset()) {
        nc = argcheck::expectedPositiveInteger(
            argcheck::expectedReal(numCoeffsVal, 3, "numCoeffs", fnName),
            3, "numCoeffs", fnName);
    }
    if (nc <= 1)
        throw Error(keel::format("{}: NumCoeffs must be an integer greater than 1 (got {}).",
                                 fnName, nc),
                    0, 0, fnName, "", keel::format("numkit:{}:BadN", fnName));

    const keel::usize n = x.numel();
    const keel::usize numFrames = stem::audio::audio_frame_count(n, fs, 0.03, 0.02);
    const keel::usize numCoeffs = keel::as<keel::usize>(nc);

    bool zeroBands = false;
    if (checkErbBands) {
        const keel::f64 diffErb = keel::ceil(
            stem::audio::hz_to_erb(fs * 0.5) - stem::audio::hz_to_erb(50.0));
        zeroBands = !(diffErb > 0.0);
    }

    Value out = Value::matrix(numFrames, numFrames == 0u ? 0u : (numCoeffs + 1u), ValueType::DOUBLE, mr);
    if (numFrames == 0u || zeroBands) {
        if (outs.size() >= 1u) outs[0] = keel::move(out);
        if (outs.size() >= 2u) outs[1] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        if (outs.size() >= 3u) outs[2] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        return;
    }

    const keel::usize cols = numCoeffs + 1u;
    const keel::usize total = numFrames * cols;
    const bool wantDelta = (outs.size() >= 2u);
    const bool wantDeltaDelta = (outs.size() >= 3u);

    Value delta = wantDelta ? Value::matrix(numFrames, cols, ValueType::DOUBLE, mr) : Value();
    Value deltaDelta = wantDeltaDelta ? Value::matrix(numFrames, cols, ValueType::DOUBLE, mr) : Value();

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const keel::ArrayRef<keel::f64> xRef = x.viewDouble(scratch);

    (void)pipeFn(
        xRef, fs, numCoeffs,
        keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.doubleDataMut(), total), numFrames, cols),
        wantDelta ? keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(delta.doubleDataMut(), total), numFrames, cols)
                  : keel::MutMatRef<keel::f64>{},
        wantDeltaDelta ? keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(deltaDelta.doubleDataMut(), total), numFrames, cols)
                       : keel::MutMatRef<keel::f64>{},
        mr);

    if (outs.size() >= 1u) outs[0] = keel::move(out);
    if (wantDelta) outs[1] = keel::move(delta);
    if (wantDeltaDelta) outs[2] = keel::move(deltaDelta);
}

} // namespace

Value cepstralCoefficients(const Value &S, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::i32 nc = 13;
    auto rect = stem::audio::CepstralRectification::Log;

    for (keel::usize i = 0u; i < opts.size(); i += 2u) {
        if (!(opts[i].isChar() || opts[i].isString()) || i + 1u >= opts.size())
            throw Error(keel::format("cepstralCoefficients: expected a name-value pair at argument {}.", i + 2u),
                        0, 0, "cepstralCoefficients", "", "numkit:cepstralCoefficients:nargin");
        keel::String name = opts[i].toString();
        name.to_ascii_lower_in_place();
        if (name == "numcoeffs" || name == "num") {
            const keel::i32 argPos = keel::as<keel::i32>(i + 3u);
            nc = argcheck::expectedPositiveInteger(
                argcheck::expectedReal(opts[i + 1u], argPos, "NumCoeffs", "cepstralCoefficients"),
                argPos, "NumCoeffs", "cepstralCoefficients");
        } else if (name == "rectification" || name == "rect") {
            keel::String val = opts[i + 1u].toString();
            val.to_ascii_lower_in_place();
            if (val == "log") rect = stem::audio::CepstralRectification::Log;
            else if (val == "cubic-root") rect = stem::audio::CepstralRectification::CubicRoot;
            else if (val == "none") rect = stem::audio::CepstralRectification::None;
            else
                throw Error(keel::format("cepstralCoefficients: Rectification must be "
                                         "'log', 'cubic-root' or 'none' (got '{}').", val),
                            0, 0, "cepstralCoefficients", "",
                            "numkit:cepstralCoefficients:rectification");
        } else {
            throw Error(keel::format("cepstralCoefficients: unrecognized name-value "
                                     "argument '{}' (expected NumCoeffs or Rectification).", name),
                        0, 0, "cepstralCoefficients", "",
                        "numkit:cepstralCoefficients:TooManyInputs");
        }
    }

    if (S.type() == ValueType::COMPLEX)
        throw Error("cepstralCoefficients: input 1 (S) must be real.",
                    0, 0, "cepstralCoefficients", "",
                    "numkit:cepstralCoefficients:expectedReal");
    if (S.type() != ValueType::DOUBLE && S.type() != ValueType::SINGLE
        && S.type() != ValueType::EMPTY)
        throw Error(keel::format("cepstralCoefficients: input 1 (S) must be double or "
                                 "single (got a {} array).", mtypeName(S.type())),
                    0, 0, "cepstralCoefficients", "",
                    "numkit:cepstralCoefficients:invalidType");
    if (nc <= 1)
        throw Error(keel::format("cepstralCoefficients: NumCoeffs must be an integer "
                                 "greater than 1 (got {}).", nc),
                    0, 0, "cepstralCoefficients", "",
                    "numkit:cepstralCoefficients:BadN");
    if (rect != stem::audio::CepstralRectification::None) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto sv = S.viewDouble(scratch);
        for (keel::usize i = 0u; i < sv.size(); ++i) {
            if (!(sv[i] >= 0.0)) {
                throw Error(keel::format("cepstralCoefficients: input 1 (S) must be "
                                         "nonnegative for the '{}' rectification (got a negative value).",
                                         rect == stem::audio::CepstralRectification::CubicRoot ? "cubic-root" : "log"),
                            0, 0, "cepstralCoefficients", "",
                            "numkit:cepstralCoefficients:expectedNonnegative");
            }
        }
    }

    const bool wantSingle = (S.type() == ValueType::SINGLE);
    const Dims &d = S.dims();
    const keel::usize l = d.dim(0);
    const keel::usize kOut = keel::as<keel::usize>(nc);

    keel::Array<keel::usize> od;
    od.push_back(d.dim(1));
    od.push_back(kOut);
    for (keel::i32 k = 2; k < d.ndim(); ++k) od.push_back(d.dim(k));

    Value out = (od.size() == 2u)
        ? Value::matrix(od[0u], od[1u], wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr)
        : Value::matrixND(od.data(), keel::as<keel::i32>(od.size()),
                          wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    const keel::usize pageFrames = d.dim(1);
    if (l == 0u || pageFrames == 0u || S.numel() == 0u) {
        return out;
    }

    const keel::usize numPages = S.numel() / (l * pageFrames);
    const keel::usize pageIn = l * pageFrames;
    const keel::usize pageOut = pageFrames * kOut;

    if (wantSingle) {
        const keel::f32 *sd = S.singleData();
        keel::f32 *odPtr = out.singleDataMut();
        for (keel::usize pg = 0u; pg < numPages; ++pg) {
            (void)stem::audio::cepstral_coefficients(
                keel::MatRef<keel::f32>(keel::ArrayRef<keel::f32>(sd + pg * pageIn, pageIn), l, pageFrames),
                kOut, rect,
                keel::MutMatRef<keel::f32>(keel::MutArrayRef<keel::f32>(odPtr + pg * pageOut, pageOut), pageFrames, kOut),
                mr);
        }
    } else {
        const keel::f64 *sd = S.doubleData();
        keel::f64 *odPtr = out.doubleDataMut();
        for (keel::usize pg = 0u; pg < numPages; ++pg) {
            (void)stem::audio::cepstral_coefficients(
                keel::MatRef<keel::f64>(keel::ArrayRef<keel::f64>(sd + pg * pageIn, pageIn), l, pageFrames),
                kOut, rect,
                keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(odPtr + pg * pageOut, pageOut), pageFrames, kOut),
                mr);
        }
    }
    return out;
}

void mfcc(keel::MutArrayRef<Value> outs, const Value &x, const Value &fs,
          const Value &numCoeffs, keel::Allocator *mr)
{
    runCepstralPipe(outs, x, fs, numCoeffs, mr, "mfcc", &stem::audio::mfcc, false);
}

Value mfcc(const Value &x, const Value &fs, const Value &numCoeffs, keel::Allocator *mr)
{
    Value out;
    mfcc(keel::MutArrayRef<Value>(&out, 1u), x, fs, numCoeffs, mr);
    return out;
}

void gtcc(keel::MutArrayRef<Value> outs, const Value &x, const Value &fs,
          const Value &numCoeffs, keel::Allocator *mr)
{
    runCepstralPipe(outs, x, fs, numCoeffs, mr, "gtcc", &stem::audio::gtcc, true);
}

Value gtcc(const Value &x, const Value &fs, const Value &numCoeffs, keel::Allocator *mr)
{
    Value out;
    gtcc(keel::MutArrayRef<Value>(&out, 1u), x, fs, numCoeffs, mr);
    return out;
}

} // namespace numkit::audio
