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
#include <numkit/value/value_factory.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::audio {

void melSpectrogram(const Value &x, const Value &fsVal, keel::ArrayRef<Value> opts,
                    keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    argcheck::ArgVoice xVoice;
    xVoice.badClass = "invalidType";
    argcheck::require(x, "melSpectrogram", "x", 1, argcheck::kNumericLogical,
                      argcheck::Attr::Real | argcheck::Attr::Finite | argcheck::Attr::Matrix2D,
                      xVoice);
    const keel::f64 fs = argcheck::expectedReal(fsVal, 2, "fs", "melSpectrogram");
    if (!(fs > 0.0) || !keel::is_finite(fs))
        throw Error("melSpectrogram: fs must be a finite positive scalar",
                    0, 0, "melSpectrogram", "", "numkit:melSpectrogram:expectedPositive");

    static constexpr argcheck::EnumChoice<stem::audio::MelStyle> kMelStyleChoices[] = {
        {"oshaughnessy", stem::audio::MelStyle::Oshaughnessy},
        {"slaney", stem::audio::MelStyle::Slaney},
    };
    static constexpr argcheck::EnumChoice<stem::audio::MelSpectrumType> kSpecTypeChoices[] = {
        {"power", stem::audio::MelSpectrumType::Power},
        {"magnitude", stem::audio::MelSpectrumType::Magnitude},
    };
    static constexpr argcheck::EnumChoice<stem::audio::FilterBankNorm> kFbNormChoices[] = {
        {"bandwidth", stem::audio::FilterBankNorm::Bandwidth},
        {"area", stem::audio::FilterBankNorm::Area},
        {"none", stem::audio::FilterBankNorm::None},
    };
    static constexpr argcheck::EnumChoice<stem::audio::FilterBankDomain> kFbDomainChoices[] = {
        {"linear", stem::audio::FilterBankDomain::Linear},
        {"warped", stem::audio::FilterBankDomain::Warped},
    };

    stem::audio::MelSpectrogramOptions melOpts;
    Value winVal;
    keel::i32 numBands = 32;
    keel::i32 overlapI = -1;
    keel::i32 fftLenI = -1;
    keel::f64 freqLo = 0.0;
    keel::f64 freqHi = fs * 0.5;

    argcheck::ArgParser parser(opts, "melSpectrogram", 3u);
    if (const Value *pos0 = parser.consumePositionalNonText()) {
        if (pos0->isEmpty())
            throw Error("melSpectrogram: NumBands must be a finite positive integer.",
                        0, 0, "melSpectrogram", "", "numkit:melSpectrogram:BadNumBands");
        const keel::f64 nb = argcheck::expectedReal(*pos0, 3, "NumBands", "melSpectrogram");
        if (!keel::is_finite(nb) || !keel::is_integer(nb) || nb < 1.0)
            throw Error("melSpectrogram: NumBands must be a positive integer.",
                        0, 0, "melSpectrogram", "", "numkit:melSpectrogram:BadNumBands");
        numBands = keel::as<keel::i32>(nb);
    }
    parser.parse(
        argcheck::optValue(winVal, "Window"),
        argcheck::optInt(overlapI, "OverlapLength", 0.0),
        argcheck::optInt(fftLenI, "FFTLength", 2.0),
        argcheck::optInt(numBands, "NumBands", 1.0),
        argcheck::optEnum(melOpts.mel_style, "MelStyle", kMelStyleChoices),
        argcheck::optEnum(melOpts.spectrum_type, "SpectrumType", kSpecTypeChoices),
        argcheck::optBool(melOpts.apply_log, "ApplyLog"),
        argcheck::optEnum(melOpts.fb_norm, "FilterBankNormalization", kFbNormChoices),
        argcheck::optEnum(melOpts.fb_domain, "FilterBankDesignDomain", kFbDomainChoices),
        argcheck::optPair(freqLo, freqHi, "FrequencyRange").nonNegative().ordered(),
        argcheck::optBool(melOpts.window_norm, "WindowNormalization")
    );

    if (freqHi > fs * 0.5 + 1e-9)
        throw Error("melSpectrogram: FrequencyRange upper bound exceeds fs/2.",
                    0, 0, "melSpectrogram", "", "numkit:melSpectrogram:BadFrequencyRange");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::usize winLen = keel::as<keel::usize>(keel::round(fs * 0.03));
    if (!winVal.isEmpty()) {
        argcheck::ArgVoice wv;
        wv.badClass = "invalidType";
        argcheck::requireRealFloat(winVal, "melSpectrogram", "Window", 3,
                                   argcheck::Attr::NonemptyVector | argcheck::Attr::Finite, wv);
        winLen = winVal.numel();
        melOpts.window = coerce::viewDouble(winVal, scratch);
    }
    if (winLen == 0u)
        throw Error("melSpectrogram: Window length must be at least 1.",
                    0, 0, "melSpectrogram", "", "numkit:melSpectrogram:BadWindow");

    if (overlapI >= 0) {
        if (keel::as<keel::usize>(overlapI) >= winLen)
            throw Error("melSpectrogram: OverlapLength must be strictly less than window length.",
                        0, 0, "melSpectrogram", "", "numkit:melSpectrogram:BadOverlapLength");
        melOpts.overlap = keel::as<keel::usize>(overlapI);
    }
    const keel::usize overlapEff = (melOpts.overlap == keel::Limits<keel::usize>::kMax)
        ? (winVal.isEmpty() ? keel::min<keel::usize>(winLen - 1u, keel::as<keel::usize>(keel::round(fs * 0.02)))
                            : keel::min<keel::usize>(winLen - 1u, keel::as<keel::usize>(keel::round(keel::as<keel::f64>(winLen) * 0.5))))
        : melOpts.overlap;

    const keel::usize fftLen = (fftLenI >= 0) ? keel::as<keel::usize>(fftLenI) : winLen;
    if (fftLen < winLen)
        throw Error("melSpectrogram: FFTLength must be greater than or equal to window length.",
                    0, 0, "melSpectrogram", "", "numkit:melSpectrogram:BadFFTLength");
    melOpts.fft_len = fftLen;
    melOpts.num_bands = keel::as<keel::usize>(numBands);
    melOpts.freq_lo = freqLo;
    melOpts.freq_hi = freqHi;

    const Dims &xd = x.dims();
    const bool isRowVec = (xd.ndim() == 2 && xd.rows() == 1u && xd.cols() > 1u);
    const keel::usize numSamples = isRowVec ? xd.cols() : xd.rows();
    const keel::usize numChan = isRowVec ? 1u : xd.cols();
    const keel::usize hop = (winLen > overlapEff) ? (winLen - overlapEff) : 1u;
    const keel::usize numFrames = (numSamples >= winLen) ? ((numSamples - winLen) / hop + 1u) : 0u;
    const keel::usize m = melOpts.num_bands;
    const ValueType outType = (x.type() == ValueType::SINGLE) ? ValueType::SINGLE : ValueType::DOUBLE;
    const Dims sDims = (numChan <= 1u) ? Dims{m, numFrames} : Dims{m, numFrames, numChan};

    keel::Array<keel::f64> sBuf(m * numFrames * numChan, 0.0, scratch.allocator());
    Value F = Value::matrix(1u, m, ValueType::DOUBLE, mr);
    Value T = Value::matrix(numFrames, numFrames == 0u ? 0u : 1u, ValueType::DOUBLE, mr);

    if (m > 0u) {
        const auto xRef = (numSamples * numChan > 0u) ? coerce::viewDouble(x, scratch) : keel::ArrayRef<keel::f64>{};
        keel::discard(stem::audio::mel_spectrogram_batch(
            keel::MatRef<keel::f64>(xRef, numSamples, numChan), fs, melOpts,
            keel::MutVolRef<keel::f64>(sBuf.as_mut_ref(), m, numFrames, numChan),
            keel::MutArrayRef<keel::f64>(F.dataMut<keel::f64>(), m),
            numFrames > 0u ? keel::MutArrayRef<keel::f64>(T.dataMut<keel::f64>(), numFrames)
                           : keel::MutArrayRef<keel::f64>{},
            scratch.allocator()));
    }

    Value S = fromBuffer(sDims, sBuf.as_ref(), outType, mr);
    if (outs.size() >= 1u) outs[0] = keel::move(S);
    if (outs.size() >= 2u) outs[1] = keel::move(F);
    if (outs.size() >= 3u) outs[2] = keel::move(T);
}

Value melSpectrogram(const Value &x, const Value &fs, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    melSpectrogram(x, fs, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void audioDelta(const Value &x, const Value &windowLength, const Value &initialCondition,
                keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    keel::i32 wl = 9;
    argcheck::SlotParser slots("audioDelta", 2u, windowLength, initialCondition);
    slots.optionalInt(wl, "windowLength", 3.0, "BadWin", /*allowEmpty=*/false);
    if ((wl % 2) == 0)
        throw Error(keel::format("audioDelta: windowLength must be an odd integer "
                                 "greater than 1 (got {}).", wl),
                    0, 0, "audioDelta", "", "numkit:audioDelta:BadWin");
    const Value *ic = slots.consumeIfPresent(/*treatEmptyAsOmitted=*/true);

    argcheck::ArgVoice xVoice;
    xVoice.badClass = "invalidType";
    argcheck::requireRealFloat(x, "audioDelta", "x", 1, argcheck::Attr::None, xVoice);

    const keel::usize l = keel::as<keel::usize>(wl);
    const keel::usize stateLen = l - 1u;
    const ValueType outType = (x.type() == ValueType::SINGLE) ? ValueType::SINGLE : ValueType::DOUBLE;
    const Dims &d = x.dims();
    const keel::usize rows = d.dim(0);
    const keel::usize cols = d.trailingProduct(1);

    if (rows == 0u || cols == 0u) {
        if (outs.size() >= 1u) outs[0] = Value::forDims(d, outType, mr);
        if (outs.size() >= 2u) outs[1] = Value::matrix(stateLen, cols, outType, mr);
        return;
    }

    if (ic) {
        const bool singleState = (ic->numel() == stateLen);
        if (!singleState && (ic->dims().dim(0) != stateLen || ic->numel() != stateLen * cols))
            throw Error(keel::format("audioDelta: initialCondition must have {} rows and {} channels.",
                                     stateLen, cols),
                        0, 0, "audioDelta", "", "numkit:audioDelta:BadInitialConditions");
        if (ic->isComplex())
            throw Error("audioDelta: initialCondition must be real.",
                        0, 0, "audioDelta", "", "numkit:audioDelta:BadInitialConditions");
    }

    const bool wantFc = (outs.size() >= 2u);
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xRef = coerce::viewDouble(x, scratch);
    const auto ziRef = ic ? coerce::viewDouble(*ic, scratch) : keel::ArrayRef<keel::f64>{};
    keel::Array<keel::f64> zfBuf(wantFc ? (stateLen * cols) : 0u, 0.0, scratch.allocator());
    const auto zfMat = wantFc
        ? keel::MutMatRef<keel::f64>(zfBuf.as_mut_ref(), stateLen, cols)
        : keel::MutMatRef<keel::f64>{};

    if (outType == ValueType::DOUBLE) {
        Value out = Value::forDims(d, ValueType::DOUBLE, mr);
        keel::discard(stem::audio::audio_delta_batch(
            keel::MatRef<keel::f64>(xRef, rows, cols), l, ziRef,
            keel::MutMatRef<keel::f64>(
                keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), rows * cols), rows, cols),
            zfMat, scratch.allocator()));
        if (outs.size() >= 1u) outs[0] = keel::move(out);
    } else {
        keel::Array<keel::f64> yBuf(rows * cols, 0.0, scratch.allocator());
        keel::discard(stem::audio::audio_delta_batch(
            keel::MatRef<keel::f64>(xRef, rows, cols), l, ziRef,
            keel::MutMatRef<keel::f64>(yBuf.as_mut_ref(), rows, cols),
            zfMat, scratch.allocator()));
        if (outs.size() >= 1u) outs[0] = fromBuffer(d, yBuf.as_ref(), ValueType::SINGLE, mr);
    }

    if (wantFc) {
        outs[1] = fromBuffer(Dims{stateLen, cols}, zfBuf.as_ref(), outType, mr);
    }
}

Value audioDelta(const Value &x, const Value &windowLength, const Value &initialCondition, keel::Allocator *mr)
{
    Value out;
    audioDelta(x, windowLength, initialCondition, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

} // namespace numkit::audio
