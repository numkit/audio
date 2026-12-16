// src/shape_descriptors.cpp
//
// Audio spectral shape descriptors — C++ Value API over stem::audio.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/utf8.h>
#include <keel/vmath.h>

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

struct StftOptions {
    Value Window;
    Value OverlapLength;
    Value FFTLength;
    Value Range;
    bool magnitude = false;
};

struct InputData {
    Value X;
    Value F;
    bool isTime = true;
    bool wantSingle = false;
    keel::usize numChan = 1u;
    keel::usize numFrames = 0u;
};

StftOptions parseStftOptions(keel::ArrayRef<Value> opts,
                             keel::usize baseArgIdx,
                             keel::StringRef fn,
                             bool defaultMagnitude,
                             keel::f64 *thresholdOut = nullptr)
{
    enum class SpectrumKind { Power, Magnitude };
    static constexpr argcheck::EnumChoice<SpectrumKind> kSpectrumChoices[] = {
        {"power", SpectrumKind::Power},
        {"magnitude", SpectrumKind::Magnitude},
    };
    SpectrumKind specKind = defaultMagnitude ? SpectrumKind::Magnitude : SpectrumKind::Power;
    StftOptions stft;
    argcheck::ArgParser parser(opts, fn, baseArgIdx + 1u);
    parser.unknownTag("TooManyInputs");
    if (thresholdOut) {
        parser.parse(
            argcheck::optValue(stft.Window, "Window"),
            argcheck::optValue(stft.OverlapLength, "OverlapLength"),
            argcheck::optValue(stft.FFTLength, "FFTLength"),
            argcheck::optValue(stft.Range, "Range"),
            argcheck::optEnum(specKind, "SpectrumType", kSpectrumChoices).tag("spectrumType"),
            argcheck::optReal(*thresholdOut, "Threshold")
        );
    } else {
        parser.parse(
            argcheck::optValue(stft.Window, "Window"),
            argcheck::optValue(stft.OverlapLength, "OverlapLength"),
            argcheck::optValue(stft.FFTLength, "FFTLength"),
            argcheck::optValue(stft.Range, "Range"),
            argcheck::optEnum(specKind, "SpectrumType", kSpectrumChoices).tag("spectrumType")
        );
    }
    stft.magnitude = (specKind == SpectrumKind::Magnitude);
    return stft;
}

InputData prepareInput(keel::Allocator *mr,
                       const Value &x,
                       const Value &f,
                       bool magnitude,
                       keel::StringRef fn,
                       const StftOptions &opts)
{
    argcheck::ArgVoice floatVoice;
    floatVoice.badClass = "invalidType";

    InputData d;
    d.wantSingle = (x.type() == ValueType::SINGLE);
    if (f.numel() != 1u) {
        argcheck::requireFloat(x, fn, "x", 1, argcheck::Attr::None, floatVoice);
        if (x.dims().rows() < 2u)
            throw Error(keel::format("{}: Expected the number of rows of \"x\" to be larger than 1.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:insufficientSignalLength", fn));
        if (f.numel() != x.dims().rows())
            throw Error(keel::format("{}: size(x,1) must equal numel(f) (got {} and {}).",
                                     fn, x.dims().rows(), f.numel()),
                        0, 0, fn, "", keel::format("numkit:{}:BadFrequencyVector", fn));
        d.X = x;
        d.F = f;
        d.isTime = false;
        d.numChan = keel::max<keel::usize>(1u, x.dims().pages());
        d.numFrames = x.dims().cols();
        return d;
    }

    argcheck::requireRealFloat(x, fn, "x", 1,
                               argcheck::Attr::Nonempty | argcheck::Attr::Matrix2D | argcheck::Attr::Finite,
                               floatVoice);
    if (x.dims().rows() < 2u)
        throw Error(keel::format("{}: Expected the length of the signals in \"x\" to be larger than 1.", fn),
                    0, 0, fn, "", keel::format("numkit:{}:insufficientSignalLength", fn));

    keel::ArenaTemp xScratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(x, xScratch);

    const keel::f64 fs = f.toScalar();
    const keel::usize xLen = x.dims().rows();
    const keel::usize numChan = x.dims().cols();
    const bool haveWin = !opts.Window.isEmpty();
    const bool haveOvl = !opts.OverlapLength.isEmpty();

    keel::f64 ovVal = 0.0;
    bool ovValidated = false;
    auto validateOverlap = [&]() -> keel::f64 {
        if (!ovValidated) {
            argcheck::requireRealFloat(opts.OverlapLength, fn, "OverlapLength", 3,
                                       argcheck::Attr::Scalar | argcheck::Attr::Integer | argcheck::Attr::Nonnegative,
                                       floatVoice);
            ovVal = opts.OverlapLength.toScalar();
            ovValidated = true;
        }
        return ovVal;
    };

    keel::Array<keel::f64> win;
    keel::usize winLen = 0u;
    if (!haveWin) {
        const keel::f64 wNatural = keel::round(fs * 0.03);
        if (wNatural > 120.0) {
            if (wNatural > keel::as<keel::f64>(xLen))
                throw Error(keel::format("{}: the default window length round(0.03·f) = {} exceeds the signal length {}.",
                                         fn, keel::as<keel::i64>(wNatural), xLen),
                            0, 0, fn, "", keel::format("numkit:{}:BadWindowLength", fn));
            winLen = keel::as<keel::usize>(wNatural);
            win.assign(winLen, 1.0);
        } else if (!haveOvl) {
            winLen = keel::min<keel::usize>(64u, xLen);
            win.assign(winLen, 1.0);
        } else {
            const keel::f64 ov0 = validateOverlap();
            winLen = keel::as<keel::usize>(keel::floor((keel::as<keel::f64>(xLen) + 7.0 * ov0) / 8.0));
            win.assign(winLen, 1.0);
        }
    } else {
        const Value &W = opts.Window;
        argcheck::requireRealFloat(W, fn, "Window", 3,
                                   argcheck::Attr::Nonempty | argcheck::Attr::Column | argcheck::Attr::Finite,
                                   floatVoice);
        const keel::usize wn = W.numel();
        if (wn <= 2u || wn > xLen)
            throw Error(keel::format("{}: numel(Window) must be greater than 2 and at most the signal length {} (got {}).",
                                     fn, xLen, wn),
                        0, 0, fn, "", keel::format("numkit:{}:notLessEqual", fn));
        keel::ArenaTemp wScratch = keel::get_scratch(mr);
        winLen = wn;
        win.assign(coerce::viewDouble(W, wScratch));
    }

    keel::usize overlap = 0u;
    if (!haveOvl) {
        const keel::f64 oNat = keel::round(fs * 0.02);
        overlap = (oNat > 80.0) ? keel::as<keel::usize>(oNat) : (winLen / 2u);
    } else {
        const keel::f64 v = validateOverlap();
        if (v >= keel::as<keel::f64>(winLen))
            throw Error(keel::format("{}: OverlapLength must be smaller than the window length {}.",
                                     fn, winLen),
                        0, 0, fn, "", keel::format("numkit:{}:BadOverlapLength", fn));
        overlap = keel::as<keel::usize>(v);
    }

    keel::usize nfft = winLen;
    if (!opts.FFTLength.isEmpty()) {
        const Value &Nv = opts.FFTLength;
        argcheck::ArgVoice nVoice;
        nVoice.notInteger = "mustBePositive";
        nVoice.notPositive = "mustBePositive";
        nVoice.notFinite = "mustBePositive";
        argcheck::require(Nv, fn, "FFTLength", 3, argcheck::kNumericLogical,
                          argcheck::Attr::Real | argcheck::Attr::Scalar |
                          argcheck::Attr::Positive | argcheck::Attr::Integer,
                          nVoice);
        const keel::f64 v = Nv.toScalar();
        if (v < 2.0)
            throw Error(keel::format("{}: FFTLength must be at least 2.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:mustBeGreaterThanOrEqual", fn));
        nfft = keel::as<keel::usize>(v);
    }
    if (nfft < winLen)
        throw Error(keel::format("{}: the FFT length must be greater than or equal to the window length, {}.",
                                 fn, winLen),
                    0, 0, fn, "", keel::format("numkit:{}:FFTLengthLessThanWindowLength", fn));

    keel::f64 rLo = 0.0;
    keel::f64 rHi = (fs > 1.0) ? keel::floor(fs / 2.0) : (fs / 2.0);
    if (!opts.Range.isEmpty()) {
        const Value &R = opts.Range;
        argcheck::requireRealFloat(R, fn, "Range", 3, argcheck::Attr::Row, floatVoice);
        if (R.numel() != 2u)
            throw Error(keel::format("{}: input Range must be a 1-by-2 row vector.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:expectedRow", fn));
        const auto rv = coerce::viewDouble(R, xScratch);
        rLo = rv[0];
        rHi = rv[1];
        if (!keel::is_finite(rLo) || !keel::is_finite(rHi))
            throw Error(keel::format("{}: input Range must be finite.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:expectedFinite", fn));
        if (!(rLo < rHi))
            throw Error(keel::format("{}: Expected Range to be strictly increasing.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:expectedIncreasing", fn));
        if (rLo < 0.0)
            throw Error(keel::format("{}: input Range must be nonnegative.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:expectedNonnegative", fn));
        if (rHi > fs / 2.0)
            throw Error(keel::format("{}: Range(2) must be at most fs/2 = {}.", fn, fs / 2.0),
                        0, 0, fn, "", keel::format("numkit:{}:notLessEqual", fn));
    }

    auto stftRes = stem::audio::descriptor_stft(
        keel::MatRef<keel::f64>(xv, xLen, numChan), fs, win.as_ref(),
        overlap, nfft, rLo, rHi, magnitude, xScratch.allocator());

    d.isTime = true;
    d.numChan = numChan;
    if (!stftRes.is_ok()) {
        d.numFrames = 0u;
        d.X = Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
        d.F = Value::matrix(0u, 1u, ValueType::DOUBLE, mr);
    } else {
        d.numFrames = stftRes->num_frames;
        d.X = fromBuffer(Dims{stftRes->num_bins, stftRes->num_frames * numChan},
                                stftRes->x.as_ref(), ValueType::DOUBLE, mr);
        d.F = fromBuffer(Dims{stftRes->num_bins, 1u},
                                stftRes->f.as_ref(), ValueType::DOUBLE, mr);
    }
    return d;
}

template <typename BatchFn>
Value runBatchDescriptor(keel::Allocator *mr, const InputData &d, BatchFn &&callBatch)
{
    const keel::usize mBins = d.X.dims().rows();
    const keel::usize nFrames = d.numFrames;
    const keel::usize nChan = d.numChan;
    Value out = Value::matrix(nFrames, nChan, d.wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    if (mBins == 0u || nFrames == 0u || nChan == 0u) return out;

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = coerce::viewDouble(d.X, scratch);
    if (d.wantSingle) {
        keel::discard(callBatch(xv, mBins, nFrames, nChan,
                        keel::MutMatRef<keel::f32>(
                            keel::MutArrayRef<keel::f32>(out.dataMut<keel::f32>(), nFrames * nChan),
                            nFrames, nChan)));
    } else {
        keel::discard(callBatch(xv, mBins, nFrames, nChan,
                        keel::MutMatRef<keel::f64>(
                            keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), nFrames * nChan),
                            nFrames, nChan)));
    }
    return out;
}

Value runFreqDescriptor(const Value &x, const Value &f, keel::ArrayRef<Value> opts,
                        keel::Allocator *mr, keel::StringRef fnName,
                        stem::audio::SpectralFreqMetric metric,
                        bool defaultMagnitude = false)
{
    const StftOptions stft = parseStftOptions(opts, 2u, fnName, defaultMagnitude);
    const InputData d = prepareInput(mr, x, f, stft.magnitude, fnName, stft);
    const keel::f64 *fd = d.F.data<keel::f64>();
    return runBatchDescriptor(mr, d, [metric, fd](const keel::ArrayRef<keel::f64> xv,
                                                  keel::usize mBins,
                                                  keel::usize nFrames,
                                                  keel::usize nChan,
                                                  auto outMat) {
        return stem::audio::spectral_freq_descriptor_batch(
            metric, xv, mBins, nFrames, nChan, {fd, mBins}, outMat);
    });
}

Value runMagDescriptor(const Value &x, const Value &f, keel::ArrayRef<Value> opts,
                       keel::Allocator *mr, keel::StringRef fnName,
                       stem::audio::SpectralMagMetric metric,
                       bool defaultMagnitude = false)
{
    const StftOptions stft = parseStftOptions(opts, 2u, fnName, defaultMagnitude);
    const InputData d = prepareInput(mr, x, f, stft.magnitude, fnName, stft);
    return runBatchDescriptor(mr, d, [metric](const keel::ArrayRef<keel::f64> xv,
                                              keel::usize mBins,
                                              keel::usize nFrames,
                                              keel::usize nChan,
                                              auto outMat) {
        return stem::audio::spectral_mag_descriptor_batch(
            metric, xv, mBins, nFrames, nChan, outMat);
    });
}

} // namespace

Value spectralCentroid(const Value &x, const Value &f, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runFreqDescriptor(x, f, opts, mr, "spectralCentroid", stem::audio::SpectralFreqMetric::Centroid);
}

Value spectralSpread(const Value &x, const Value &f, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runFreqDescriptor(x, f, opts, mr, "spectralSpread", stem::audio::SpectralFreqMetric::Spread);
}

Value spectralSlope(const Value &x, const Value &f, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runFreqDescriptor(x, f, opts, mr, "spectralSlope", stem::audio::SpectralFreqMetric::Slope, true);
}

Value spectralKurtosis(const Value &x, const Value &f, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runFreqDescriptor(x, f, opts, mr, "spectralKurtosis", stem::audio::SpectralFreqMetric::Kurtosis);
}

Value spectralSkewness(const Value &x, const Value &f, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runFreqDescriptor(x, f, opts, mr, "spectralSkewness", stem::audio::SpectralFreqMetric::Skewness);
}

Value spectralDecrease(const Value &x, const Value &f, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runMagDescriptor(x, f, opts, mr, "spectralDecrease", stem::audio::SpectralMagMetric::Decrease, true);
}

Value spectralCrest(const Value &x, const Value &f, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runMagDescriptor(x, f, opts, mr, "spectralCrest", stem::audio::SpectralMagMetric::Crest);
}

Value spectralEntropy(const Value &x, const Value &f, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runMagDescriptor(x, f, opts, mr, "spectralEntropy", stem::audio::SpectralMagMetric::Entropy);
}

Value spectralFlatness(const Value &x, const Value &f, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runMagDescriptor(x, f, opts, mr, "spectralFlatness", stem::audio::SpectralMagMetric::Flatness);
}

Value spectralRolloffPoint(const Value &x, const Value &f, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::f64 pct = 0.95;
    argcheck::ArgParser parser(opts, "spectralRolloffPoint", 3u);
    parser.optionalPositionalReal(pct, "Threshold");
    const StftOptions stft = parseStftOptions(opts.slice(parser.pos()), 2u + parser.pos(),
                                              "spectralRolloffPoint", false, &pct);
    if (!keel::is_finite(pct) || pct < 0.0 || pct > 1.0)
        throw Error("spectralRolloffPoint: Threshold must be a finite scalar in [0, 1].",
                    0, 0, "spectralRolloffPoint", "", "numkit:spectralRolloffPoint:badThreshold");
    InputData d = prepareInput(mr, x, f, stft.magnitude, "spectralRolloffPoint", stft);
    if (!d.isTime) {
        d.wantSingle = (f.type() == ValueType::SINGLE);
    }
    const keel::f64 *fd = d.F.data<keel::f64>();
    return runBatchDescriptor(mr, d, [fd, pct](const keel::ArrayRef<keel::f64> xv,
                                               keel::usize mBins,
                                               keel::usize nFrames,
                                               keel::usize nChan,
                                               auto outMat) {
        return stem::audio::spectral_rolloff_point_batch(
            xv, mBins, nFrames, nChan, {fd, mBins}, pct, outMat);
    });
}

void spectralFlux(const Value &x, const Value &f, keel::ArrayRef<Value> opts,
                  keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    enum class SpectrumKind { Power, Magnitude };
    static constexpr argcheck::EnumChoice<SpectrumKind> kSpectrumChoices[] = {
        {"power", SpectrumKind::Power},
        {"magnitude", SpectrumKind::Magnitude},
    };

    keel::f64 p = 2.0;
    auto spectrumKind = SpectrumKind::Power;
    StftOptions stft;

    argcheck::ArgParser parser(opts, "spectralFlux", 3u);
    parser.unknownTag("TooManyInputs");
    const Value *ic = parser.consumePositionalNonText();
    parser.parse(
        argcheck::optCustom("NormType", [&](const Value &v, keel::i32 pos, keel::StringRef fn) {
            const keel::f64 d = argcheck::expectedReal(v, pos, "NormType", fn);
            if (d != 1.0 && d != 2.0)
                throw Error(keel::format("spectralFlux: NormType must be 1 or 2 (got {}).", d),
                            0, 0, fn, "", "numkit:spectralFlux:normType");
            p = d;
        }).tag("normType"),
        argcheck::optEnum(spectrumKind, "SpectrumType", kSpectrumChoices).tag("spectrumType"),
        argcheck::optValue(stft.Window, "Window"),
        argcheck::optValue(stft.OverlapLength, "OverlapLength"),
        argcheck::optValue(stft.FFTLength, "FFTLength"),
        argcheck::optValue(stft.Range, "Range")
    );
    const bool magnitude = (spectrumKind == SpectrumKind::Magnitude);
    argcheck::ArgVoice fVoice;
    fVoice.notReal = "mustBeReal";
    fVoice.negative = "mustBeNonnegative";
    fVoice.notFinite = "mustBeFinite";
    argcheck::require(f, "spectralFlux", "f", 2, argcheck::kNumericLogicalChar,
                      argcheck::Attr::Real | argcheck::Attr::Nonnegative | argcheck::Attr::Finite,
                      fVoice);

    const bool timeForm = (f.numel() == 1u);
    const bool wantFc = (outs.size() >= 2u);
    if (timeForm) {
        if (ic && !ic->isEmpty())
            throw Error("spectralFlux: the previousSpectrum input is only supported for frequency-domain input.",
                        0, 0, "spectralFlux", "", "numkit:spectralFlux:InvalidFluxSyntax");
        if (wantFc)
            throw Error("spectralFlux: too many output arguments (the final spectrum state is only returned for frequency-domain input).",
                        0, 0, "spectralFlux", "", "numkit:spectralFlux:nargoutchk");
    }

    const InputData d = prepareInput(mr, x, f, magnitude, "spectralFlux", stft);
    const keel::usize mBins = d.X.dims().rows();
    const keel::usize nFrames = d.numFrames;
    const keel::usize nChan = d.numChan;
    const ValueType outType = (x.type() == ValueType::SINGLE) ? ValueType::SINGLE : ValueType::DOUBLE;

    if (mBins == 0u) {
        if (!outs.empty()) outs[0] = Value::matrix(nFrames, nChan, outType, mr);
        if (wantFc) outs[1] = Value::matrix(mBins, nChan, outType, mr);
        return;
    }
    if (nFrames == 0u)
        throw Error("spectralFlux: X must contain at least one frame (got a 0-frame spectrum).",
                    0, 0, "spectralFlux", "", "numkit:spectralFlux:emptyFrames");

    const bool haveIc = ic && !ic->isEmpty();
    if (haveIc && !timeForm && (ic->numel() != mBins * nChan || ic->dims().rows() != mBins))
        throw Error(keel::format("spectralFlux: initialCondition must have one {}-by-1 column per channel (got {} channels).",
                                 mBins, nChan),
                    0, 0, "spectralFlux", "", "numkit:spectralFlux:BadInitialConditions");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto icRef = (!timeForm && haveIc) ? coerce::viewDouble(*ic, scratch) : keel::ArrayRef<keel::f64>{};
    keel::Array<keel::f64> fluxBuf(nFrames * nChan, 0.0, scratch.allocator());
    keel::Array<keel::f64> fcBuf(wantFc ? (mBins * nChan) : 0u, 0.0, scratch.allocator());
    const auto fcMat = wantFc ? keel::MutMatRef<keel::f64>(fcBuf.as_mut_ref(), mBins, nChan)
                              : keel::MutMatRef<keel::f64>{};

    if (d.X.isComplex()) {
        keel::discard(stem::audio::spectral_flux_batch(
            coerce::viewComplex(d.X, scratch),
            mBins, nFrames, nChan, p, icRef,
            keel::MutMatRef<keel::f64>(fluxBuf.as_mut_ref(), nFrames, nChan), fcMat));
    } else {
        keel::discard(stem::audio::spectral_flux_batch(
            coerce::viewDouble(d.X, scratch), mBins, nFrames, nChan, p, icRef,
            keel::MutMatRef<keel::f64>(fluxBuf.as_mut_ref(), nFrames, nChan), fcMat));
    }

    if (!outs.empty()) {
        outs[0] = fromBuffer(Dims{nFrames, nChan}, fluxBuf.as_ref(), outType, mr);
    }
    if (wantFc) {
        outs[1] = fromBuffer(Dims{mBins, nChan}, fcBuf.as_ref(), outType, mr);
    }
}

Value spectralFlux(const Value &x, const Value &f, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    spectralFlux(x, f, opts, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

} // namespace numkit::audio
