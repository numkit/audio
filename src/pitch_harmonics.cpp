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
#include <numkit/value/value_type.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::audio {

void pitch(const Value &x, const Value &fsVal, keel::ArrayRef<Value> opts,
           keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    static constexpr argcheck::EnumChoice<stem::audio::PitchMethod> kMethodChoices[] = {
        {"NCF", stem::audio::PitchMethod::Ncf},
        {"CEP", stem::audio::PitchMethod::Cep},
        {"PEF", stem::audio::PitchMethod::Pef},
        {"LHS", stem::audio::PitchMethod::Lhs},
        {"SRH", stem::audio::PitchMethod::Srh},
    };

    argcheck::ArgVoice xVoice;
    xVoice.badClass = "invalidType";
    argcheck::require(x, "pitch", "x", 1, argcheck::kNumericLogical,
                      argcheck::Attr::Real | argcheck::Attr::Matrix2D, xVoice);

    argcheck::ArgVoice fsVoice;
    fsVoice.notFinite = "expectedPositive";
    fsVoice.notPositive = "expectedPositive";
    argcheck::require(fsVal, "pitch", "fs", 2, argcheck::kNumericLogical,
                      argcheck::Attr::Real | argcheck::Attr::Scalar |
                      argcheck::Attr::Finite | argcheck::Attr::Positive,
                      fsVoice);
    const keel::f64 fs = fsVal.toScalar();

    stem::audio::PitchOptions pitchOpts;
    keel::i32 winLenI = -1;
    keel::i32 ovlI = -1;
    keel::i32 medLenI = 1;

    argcheck::ArgParser parser(opts, "pitch", 3u);
    parser.parse(
        argcheck::optEnum(pitchOpts.method, "Method", kMethodChoices),
        argcheck::optPair(pitchOpts.min_freq, pitchOpts.max_freq, "Range").positive().ordered().tag("BadRange"),
        argcheck::optInt(winLenI, "WindowLength", 1.0),
        argcheck::optInt(ovlI, "OverlapLength", 0.0),
        argcheck::optInt(medLenI, "MedianFilterLength", 1.0)
    );

    if ((medLenI % 2) == 0)
        throw Error("pitch: MedianFilterLength must be a positive odd integer.",
                    0, 0, "pitch", "", "numkit:pitch:BadMedianFilterLength");
    pitchOpts.median_filter_length = keel::as<keel::usize>(medLenI);

    const keel::usize winLen = (winLenI > 0)
        ? keel::as<keel::usize>(winLenI)
        : keel::as<keel::usize>(keel::round(fs * 0.052));
    if (winLen == 0u)
        throw Error("pitch: WindowLength must be positive.",
                    0, 0, "pitch", "", "numkit:pitch:BadWindowLength");
    if (winLenI > 0) {
        pitchOpts.window_length = winLen;
    }

    if (ovlI >= 0) {
        if (keel::as<keel::usize>(ovlI) >= winLen)
            throw Error("pitch: OverlapLength must be strictly less than WindowLength.",
                        0, 0, "pitch", "", "numkit:pitch:BadOverlapLength");
        pitchOpts.overlap_length = keel::as<keel::usize>(ovlI);
    }
    const keel::usize ovlEff = (pitchOpts.overlap_length == keel::Limits<keel::usize>::kMax)
        ? (winLenI > 0 ? keel::min<keel::usize>(winLen - 1u, keel::as<keel::usize>(keel::round(keel::as<keel::f64>(winLen) * 0.5)))
                       : keel::min<keel::usize>(winLen - 1u, keel::as<keel::usize>(keel::round(fs * 0.042))))
        : pitchOpts.overlap_length;

    const Dims &xd = x.dims();
    const bool isRowVec = (xd.ndim() == 2 && xd.rows() == 1u && xd.cols() > 1u);
    const keel::usize numSamples = isRowVec ? xd.cols() : xd.rows();
    const keel::usize numChan = isRowVec ? 1u : xd.cols();
    const keel::usize hop = (winLen > ovlEff) ? (winLen - ovlEff) : 1u;
    const keel::usize numFrames = (numSamples >= winLen) ? ((numSamples - winLen) / hop + 1u) : 0u;
    const bool wantLoc = (outs.size() >= 2u);

    if (numFrames == 0u || numChan == 0u) {
        if (outs.size() >= 1u) outs[0] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        if (wantLoc) outs[1] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        return;
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    Value out = Value::matrix(numFrames, numChan, ValueType::DOUBLE, mr);
    Value locVal = wantLoc ? Value::matrix(numFrames, 1u, ValueType::DOUBLE, mr) : Value();
    const auto err = stem::audio::pitch_batch(
        keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), numSamples, numChan), fs, pitchOpts,
        keel::MutMatRef<keel::f64>(
            keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), numFrames * numChan),
            numFrames, numChan),
        wantLoc ? keel::MutArrayRef<keel::f64>(locVal.dataMut<keel::f64>(), numFrames)
                : keel::MutArrayRef<keel::f64>{},
        scratch.allocator());
    if (outs.size() >= 1u) {
        outs[0] = err.is_ok() ? keel::move(out) : Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    }
    if (wantLoc) {
        outs[1] = err.is_ok() ? keel::move(locVal) : Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    }
}

Value pitch(const Value &x, const Value &fsVal, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    pitch(x, fsVal, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

Value harmonicRatio(const Value &x, const Value &fsVal, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    argcheck::ArgVoice xVoice;
    xVoice.badClass = "invalidType";
    argcheck::require(x, "harmonicRatio", "x", 1, argcheck::kNumericLogical,
                      argcheck::Attr::Real | argcheck::Attr::Matrix2D, xVoice);

    argcheck::ArgVoice fsVoice;
    fsVoice.notFinite = "expectedPositive";
    fsVoice.notPositive = "expectedPositive";
    argcheck::require(fsVal, "harmonicRatio", "fs", 2, argcheck::kNumericLogical,
                      argcheck::Attr::Real | argcheck::Attr::Scalar |
                      argcheck::Attr::Finite | argcheck::Attr::Positive,
                      fsVoice);
    const keel::f64 fs = fsVal.toScalar();

    Value winVal;
    keel::i32 ovlI = -1;
    argcheck::ArgParser parser(opts, "harmonicRatio", 3u);
    parser.parse(
        argcheck::optValue(winVal, "Window"),
        argcheck::optInt(ovlI, "OverlapLength", 0.0)
    );

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::ArrayRef<keel::f64> winRef;
    keel::usize winLen = keel::as<keel::usize>(keel::round(fs * 0.03));
    if (!winVal.isEmpty()) {
        argcheck::ArgVoice wv;
        wv.badClass = "invalidType";
        argcheck::requireRealFloat(winVal, "harmonicRatio", "Window", 3,
                                   argcheck::Attr::NonemptyVector | argcheck::Attr::Finite, wv);
        winLen = winVal.numel();
        winRef = coerce::viewDouble(winVal, scratch);
    }
    if (winLen < 2u)
        throw Error("harmonicRatio: Window length must be at least 2.",
                    0, 0, "harmonicRatio", "", "numkit:harmonicRatio:BadWindow");

    keel::usize ovlParam = keel::Limits<keel::usize>::kMax;
    keel::usize ovlEff = winVal.isEmpty()
        ? keel::min<keel::usize>(winLen - 1u, keel::as<keel::usize>(keel::round(fs * 0.02)))
        : keel::min<keel::usize>(winLen - 1u, keel::as<keel::usize>(keel::round(keel::as<keel::f64>(winLen) * 0.5)));
    if (ovlI >= 0) {
        if (keel::as<keel::usize>(ovlI) >= winLen)
            throw Error("harmonicRatio: OverlapLength must be strictly less than Window length.",
                        0, 0, "harmonicRatio", "", "numkit:harmonicRatio:BadOverlapLength");
        ovlParam = keel::as<keel::usize>(ovlI);
        ovlEff = ovlParam;
    }

    const Dims &xd = x.dims();
    const bool isRowVec = (xd.ndim() == 2 && xd.rows() == 1u && xd.cols() > 1u);
    const keel::usize numSamples = isRowVec ? xd.cols() : xd.rows();
    const keel::usize numChan = isRowVec ? 1u : xd.cols();
    const keel::usize hop = (winLen > ovlEff) ? (winLen - ovlEff) : 1u;
    const keel::usize numFrames = (numSamples >= winLen) ? ((numSamples - winLen) / hop + 1u) : 0u;
    const ValueType outType = (x.type() == ValueType::SINGLE) ? ValueType::SINGLE : ValueType::DOUBLE;

    if (numFrames == 0u || numChan == 0u) {
        return Value::matrix(0u, 0u, outType, mr);
    }

    keel::Array<keel::f64> hrBuf(numFrames * numChan, 0.0, scratch.allocator());
    keel::discard(stem::audio::harmonic_ratio_batch(
        keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), numSamples, numChan), fs, winRef, ovlParam,
        keel::MutMatRef<keel::f64>(hrBuf.as_mut_ref(), numFrames, numChan), scratch.allocator()));
    return fromBuffer(Dims{numFrames, numChan}, hrBuf.as_ref(), outType, mr);
}

} // namespace numkit::audio
