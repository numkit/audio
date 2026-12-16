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
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::audio {

namespace {

using CepstralBatchFn = keel::Error (*)(keel::MatRef<keel::f64>,
                                        keel::f64,
                                        const stem::audio::CepstralPipeOptions &,
                                        keel::MutVolRef<keel::f64>,
                                        keel::MutVolRef<keel::f64>,
                                        keel::MutVolRef<keel::f64>,
                                        keel::MutArrayRef<keel::f64>,
                                        keel::Allocator *);

void runCepstralPipe(const Value &x,
                     const Value &fsVal,
                     keel::ArrayRef<Value> opts,
                     keel::MutArrayRef<Value> outs,
                     keel::Allocator *mr,
                     keel::StringRef fnName,
                     CepstralBatchFn pipeFn,
                     bool isGtcc)
{
    argcheck::ArgVoice xVoice;
    xVoice.badClass = "invalidType";
    argcheck::require(x, fnName, "x", 1, argcheck::kNumericLogical,
                      argcheck::Attr::Real | argcheck::Attr::Finite | argcheck::Attr::Matrix2D,
                      xVoice);
    const keel::f64 fs = argcheck::expectedReal(fsVal, 2, "fs", fnName);
    if (!(fs > 0.0) || !keel::is_finite(fs))
        throw Error(keel::format("{}: fs must be a finite positive scalar", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:expectedPositive", fnName));

    static constexpr argcheck::EnumChoice<stem::audio::LogEnergyMode> kLogEnergyChoices[] = {
        {"append", stem::audio::LogEnergyMode::Append},
        {"replace", stem::audio::LogEnergyMode::Replace},
        {"ignore", stem::audio::LogEnergyMode::Ignore},
    };
    static constexpr argcheck::EnumChoice<stem::audio::CepstralRectification> kRectChoices[] = {
        {"log", stem::audio::CepstralRectification::Log},
        {"cubic-root", stem::audio::CepstralRectification::CubicRoot},
        {"none", stem::audio::CepstralRectification::None},
    };
    static constexpr argcheck::EnumChoice<stem::audio::GtccFilterDomain> kDomainChoices[] = {
        {"frequency", stem::audio::GtccFilterDomain::Frequency},
        {"time", stem::audio::GtccFilterDomain::Time},
    };

    stem::audio::CepstralPipeOptions cepOpts;
    cepOpts.freq_lo = 50.0;
    cepOpts.freq_hi = fs * 0.5;
    Value winVal;
    keel::i32 nc = 13;
    keel::i32 overlapI = -1;
    keel::i32 fftLenI = -1;
    keel::i32 deltaWinI = 9;

    argcheck::ArgParser parser(opts, fnName, 3u);
    if (const Value *pos0 = parser.consumePositionalNonText()) {
        if (pos0->isEmpty())
            throw Error(keel::format("{}: NumCoeffs must be an integer >= 2.", fnName),
                        0, 0, fnName, "", keel::format("numkit:{}:BadN", fnName));
        const keel::f64 v = argcheck::expectedReal(*pos0, 3, "NumCoeffs", fnName);
        if (!keel::is_finite(v) || !keel::is_integer(v) || v < 2.0)
            throw Error(keel::format("{}: NumCoeffs must be an integer >= 2.", fnName),
                        0, 0, fnName, "", keel::format("numkit:{}:BadN", fnName));
        nc = keel::as<keel::i32>(v);
    }

    if (isGtcc) {
        parser.parse(
            argcheck::optValue(winVal, "Window"),
            argcheck::optInt(overlapI, "OverlapLength", 0.0),
            argcheck::optInt(fftLenI, "FFTLength", 2.0),
            argcheck::optInt(nc, "NumCoeffs", 2.0).tag("BadN"),
            argcheck::optEnum(cepOpts.log_energy, "LogEnergy", kLogEnergyChoices),
            argcheck::optEnum(cepOpts.rectification, "Rectification", kRectChoices).tag("rectification"),
            argcheck::optInt(deltaWinI, "DeltaWindowLength", 3.0),
            argcheck::optPair(cepOpts.freq_lo, cepOpts.freq_hi, "FrequencyRange").positive().ordered(),
            argcheck::optEnum(cepOpts.filter_domain, "FilterDomain", kDomainChoices)
        );
    } else {
        parser.parse(
            argcheck::optValue(winVal, "Window"),
            argcheck::optInt(overlapI, "OverlapLength", 0.0),
            argcheck::optInt(fftLenI, "FFTLength", 2.0),
            argcheck::optInt(nc, "NumCoeffs", 2.0).tag("BadN"),
            argcheck::optEnum(cepOpts.log_energy, "LogEnergy", kLogEnergyChoices),
            argcheck::optEnum(cepOpts.rectification, "Rectification", kRectChoices).tag("rectification"),
            argcheck::optInt(deltaWinI, "DeltaWindowLength", 3.0)
        );
    }

    if ((deltaWinI % 2) == 0)
        throw Error(keel::format("{}: DeltaWindowLength must be an odd integer >= 3.", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:BadDeltaWin", fnName));
    if (isGtcc && cepOpts.freq_hi > fs * 0.5 + 1e-9)
        throw Error(keel::format("{}: FrequencyRange upper bound exceeds fs/2.", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:BadFrequencyRange", fnName));

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::usize winLen = keel::as<keel::usize>(keel::round(fs * 0.03));
    if (!winVal.isEmpty()) {
        argcheck::ArgVoice wv;
        wv.badClass = "invalidType";
        argcheck::requireRealFloat(winVal, fnName, "Window", 3,
                                   argcheck::Attr::NonemptyVector | argcheck::Attr::Finite, wv);
        winLen = winVal.numel();
        cepOpts.window = coerce::viewDouble(winVal, scratch);
    }
    if (winLen == 0u)
        throw Error(keel::format("{}: Window length must be at least 1.", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:BadWindow", fnName));

    if (overlapI >= 0) {
        if (keel::as<keel::usize>(overlapI) >= winLen)
            throw Error(keel::format("{}: OverlapLength must be strictly less than window length.", fnName),
                        0, 0, fnName, "", keel::format("numkit:{}:BadOverlapLength", fnName));
        cepOpts.overlap = keel::as<keel::usize>(overlapI);
    }
    const keel::usize overlapEff = (cepOpts.overlap == keel::Limits<keel::usize>::kMax)
        ? (winVal.isEmpty() ? keel::min<keel::usize>(winLen - 1u, keel::as<keel::usize>(keel::round(fs * 0.02)))
                            : keel::min<keel::usize>(winLen - 1u, keel::as<keel::usize>(keel::round(keel::as<keel::f64>(winLen) * 0.5))))
        : cepOpts.overlap;

    const keel::usize fftLen = (fftLenI >= 0) ? keel::as<keel::usize>(fftLenI) : winLen;
    if (fftLen < winLen)
        throw Error(keel::format("{}: FFTLength must be greater than or equal to window length.", fnName),
                    0, 0, fnName, "", keel::format("numkit:{}:BadFFTLength", fnName));

    cepOpts.fft_len = fftLen;
    cepOpts.num_coeffs = keel::as<keel::usize>(nc);
    cepOpts.delta_window_length = keel::as<keel::usize>(deltaWinI);

    const Dims &xd = x.dims();
    const bool isRowVec = (xd.ndim() == 2 && xd.rows() == 1u && xd.cols() > 1u);
    const keel::usize numSamples = isRowVec ? xd.cols() : xd.rows();
    const keel::usize numChan = isRowVec ? 1u : xd.cols();
    const keel::usize hop = (winLen > overlapEff) ? (winLen - overlapEff) : 1u;
    const keel::usize numFrames = (numSamples >= winLen) ? ((numSamples - winLen) / hop + 1u) : 0u;
    const keel::usize cols = (cepOpts.log_energy == stem::audio::LogEnergyMode::Append)
        ? (cepOpts.num_coeffs + 1u)
        : cepOpts.num_coeffs;

    bool zeroBands = false;
    if (isGtcc) {
        const keel::f64 diffErb = keel::ceil(
            stem::audio::hz_to_erb(cepOpts.freq_hi) - stem::audio::hz_to_erb(cepOpts.freq_lo));
        zeroBands = !(diffErb > 0.0);
    }

    const ValueType outType = (x.type() == ValueType::SINGLE) ? ValueType::SINGLE : ValueType::DOUBLE;
    if (numFrames == 0u || numChan == 0u || zeroBands) {
        if (outs.size() >= 1u) outs[0] = Value::matrix(0u, 0u, outType, mr);
        if (outs.size() >= 2u) outs[1] = Value::matrix(0u, 0u, outType, mr);
        if (outs.size() >= 3u) outs[2] = Value::matrix(0u, 0u, outType, mr);
        if (outs.size() >= 4u) outs[3] = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        return;
    }

    const Dims outDims = (numChan == 1u) ? Dims{numFrames, cols} : Dims{numFrames, cols, numChan};
    const keel::usize total = numFrames * cols * numChan;
    const bool wantDelta = (outs.size() >= 2u);
    const bool wantDeltaDelta = (outs.size() >= 3u);
    const bool wantLoc = (outs.size() >= 4u);

    keel::Array<keel::f64> cBuf(total, 0.0, scratch.allocator());
    keel::Array<keel::f64> dBuf(wantDelta ? total : 0u, 0.0, scratch.allocator());
    keel::Array<keel::f64> ddBuf(wantDeltaDelta ? total : 0u, 0.0, scratch.allocator());
    Value locVal = wantLoc ? Value::matrix(numFrames, 1u, ValueType::DOUBLE, mr) : Value();

    keel::discard(pipeFn(
        keel::MatRef<keel::f64>(coerce::viewDouble(x, scratch), numSamples, numChan), fs, cepOpts,
        keel::MutVolRef<keel::f64>(cBuf.as_mut_ref(), numFrames, cols, numChan),
        wantDelta ? keel::MutVolRef<keel::f64>(dBuf.as_mut_ref(), numFrames, cols, numChan)
                  : keel::MutVolRef<keel::f64>{},
        wantDeltaDelta ? keel::MutVolRef<keel::f64>(ddBuf.as_mut_ref(), numFrames, cols, numChan)
                       : keel::MutVolRef<keel::f64>{},
        wantLoc ? keel::MutArrayRef<keel::f64>(locVal.dataMut<keel::f64>(), numFrames)
                : keel::MutArrayRef<keel::f64>{},
        scratch.allocator()));

    if (outs.size() >= 1u) outs[0] = fromBuffer(outDims, cBuf.as_ref(), outType, mr);
    if (wantDelta) outs[1] = fromBuffer(outDims, dBuf.as_ref(), outType, mr);
    if (wantDeltaDelta) outs[2] = fromBuffer(outDims, ddBuf.as_ref(), outType, mr);
    if (wantLoc) outs[3] = keel::move(locVal);
}

} // namespace

Value cepstralCoefficients(const Value &S, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    static constexpr argcheck::EnumChoice<stem::audio::CepstralRectification> kRectChoices[] = {
        {"log", stem::audio::CepstralRectification::Log},
        {"cubic-root", stem::audio::CepstralRectification::CubicRoot},
        {"none", stem::audio::CepstralRectification::None},
    };

    keel::i32 nc = 13;
    auto rect = stem::audio::CepstralRectification::Log;
    argcheck::ArgParser parser(opts, "cepstralCoefficients", 2u);
    parser.unknownTag("TooManyInputs").parse(
        argcheck::optInt(nc, "NumCoeffs", 2.0).tag("BadN"),
        argcheck::optEnum(rect, "Rectification", kRectChoices).tag("rectification")
    );

    argcheck::ArgVoice sv;
    sv.badClass = "invalidType";
    argcheck::requireRealFloat(
        S, "cepstralCoefficients", "S", 1,
        (rect != stem::audio::CepstralRectification::None) ? argcheck::Attr::Nonnegative : argcheck::Attr::None,
        sv);

    const bool wantSingle = (S.type() == ValueType::SINGLE);
    const Dims &d = S.dims();
    const keel::usize l = d.dim(0);
    const keel::usize kOut = keel::as<keel::usize>(nc);

    const Dims outDims = d.replaceLeading2(d.dim(1), kOut);
    Value out = Value::forDims(outDims, wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);

    const keel::usize pageFrames = d.dim(1);
    if (l == 0u || pageFrames == 0u || S.numel() == 0u) {
        return out;
    }

    const keel::usize numPages = d.trailingProduct(2);

    if (wantSingle) {
        keel::discard(stem::audio::cepstral_coefficients(
            keel::VolRef<keel::f32>(keel::ArrayRef<keel::f32>(S.data<keel::f32>(), S.numel()),
                                    l, pageFrames, numPages),
            kOut, rect,
            keel::MutVolRef<keel::f32>(keel::MutArrayRef<keel::f32>(out.dataMut<keel::f32>(), out.numel()),
                                       pageFrames, kOut, numPages),
            mr));
    } else {
        keel::discard(stem::audio::cepstral_coefficients(
            keel::VolRef<keel::f64>(keel::ArrayRef<keel::f64>(S.data<keel::f64>(), S.numel()),
                                    l, pageFrames, numPages),
            kOut, rect,
            keel::MutVolRef<keel::f64>(keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), out.numel()),
                                       pageFrames, kOut, numPages),
            mr));
    }
    return out;
}

void mfcc(const Value &x, const Value &fs, keel::ArrayRef<Value> opts,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    runCepstralPipe(x, fs, opts, outs, mr, "mfcc", &stem::audio::mfcc_batch, false);
}

Value mfcc(const Value &x, const Value &fs, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    mfcc(x, fs, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void gtcc(const Value &x, const Value &fs, keel::ArrayRef<Value> opts,
          keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    runCepstralPipe(x, fs, opts, outs, mr, "gtcc", &stem::audio::gtcc_batch, true);
}

Value gtcc(const Value &x, const Value &fs, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    gtcc(x, fs, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

} // namespace numkit::audio
