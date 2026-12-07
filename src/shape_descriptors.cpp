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

namespace numkit::audio {

namespace {

struct StftOptions {
    Value Window;
    Value OverlapLength;
    Value FFTLength;
    Value Range;
};

struct InputData {
    Value X;
    Value F;
    bool isTime = true;
    bool wantSingle = false;
    keel::usize numChan = 1u;
    keel::usize numFrames = 0u;
};

void requireFloatClass(const Value &v, const char *fn, const char *argName, keel::i32 argNum)
{
    if (v.type() == ValueType::SINGLE || v.type() == ValueType::DOUBLE
        || v.type() == ValueType::COMPLEX || v.type() == ValueType::EMPTY)
        return;
    throw Error(keel::format("{}: input {} ({}) must be single or double, not {}.",
                             fn, argNum, argName, mtypeName(v.type())),
                0, 0, fn, "", keel::format("numkit:{}:invalidType", fn));
}

StftOptions parseStftOptions(keel::ArrayRef<Value> opts,
                             keel::usize baseArgIdx,
                             const char *fn,
                             keel::f64 *thresholdOut = nullptr)
{
    StftOptions stft;
    argcheck::ArgParser parser(opts, fn, baseArgIdx + 1u);
    parser.unknownTag("TooManyInputs");
    if (thresholdOut) {
        parser.parse(
            argcheck::optValue(stft.Window, "Window"),
            argcheck::optValue(stft.OverlapLength, "OverlapLength"),
            argcheck::optValue(stft.FFTLength, "FFTLength"),
            argcheck::optValue(stft.Range, "Range"),
            argcheck::optReal(*thresholdOut, "Threshold")
        );
    } else {
        parser.parse(
            argcheck::optValue(stft.Window, "Window"),
            argcheck::optValue(stft.OverlapLength, "OverlapLength"),
            argcheck::optValue(stft.FFTLength, "FFTLength"),
            argcheck::optValue(stft.Range, "Range")
        );
    }
    return stft;
}

InputData prepareInput(keel::Allocator *mr,
                       const Value &x,
                       const Value &f,
                       bool magnitude,
                       const char *fn,
                       const StftOptions &opts)
{
    InputData d;
    d.wantSingle = (x.type() == ValueType::SINGLE);
    if (f.numel() != 1u) {
        requireFloatClass(x, fn, "x", 1);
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

    requireFloatClass(x, fn, "x", 1);
    if (x.type() == ValueType::COMPLEX)
        throw Error(keel::format("{}: input 1 (x) must be real.", fn),
                    0, 0, fn, "", keel::format("numkit:{}:expectedReal", fn));
    if (x.isEmpty())
        throw Error(keel::format("{}: input 1 (x) must be nonempty.", fn),
                    0, 0, fn, "", keel::format("numkit:{}:expectedNonempty", fn));
    if (x.dims().pages() > 1u)
        throw Error(keel::format("{}: Expected x to be two-dimensional.", fn),
                    0, 0, fn, "", keel::format("numkit:{}:expected2D", fn));
    if (x.dims().rows() < 2u)
        throw Error(keel::format("{}: Expected the length of the signals in \"x\" to be larger than 1.", fn),
                    0, 0, fn, "", keel::format("numkit:{}:insufficientSignalLength", fn));

    keel::ArenaTemp xScratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(xScratch);
    if (!keel::vmath::all_finite(xv))
        throw Error(keel::format("{}: input 1 (x) must be finite.", fn),
                    0, 0, fn, "", keel::format("numkit:{}:expectedFinite", fn));

    const keel::f64 fs = f.elemAsDouble(0u);
    const keel::usize xLen = x.dims().rows();
    const keel::usize numChan = x.dims().cols();
    const bool haveWin = !opts.Window.isEmpty();
    const bool haveOvl = !opts.OverlapLength.isEmpty();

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
            const keel::f64 ov0 = opts.OverlapLength.elemAsDouble(0u);
            winLen = keel::as<keel::usize>(keel::floor((keel::as<keel::f64>(xLen) + 7.0 * ov0) / 8.0));
            win.assign(winLen, 1.0);
        }
    } else {
        const Value &W = opts.Window;
        requireFloatClass(W, fn, "Window", 3);
        if (W.type() == ValueType::COMPLEX)
            throw Error(keel::format("{}: input Window must be real.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:expectedReal", fn));
        if (W.numel() == 0u)
            throw Error(keel::format("{}: input Window must be nonempty.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:expectedNonempty", fn));
        if (W.dims().cols() != 1u && W.numel() > 1u)
            throw Error(keel::format("{}: input Window must be a column vector.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:expectedColumn", fn));
        const keel::usize wn = W.numel();
        keel::ArenaTemp wScratch = keel::get_scratch(mr);
        const auto wv = W.viewDouble(wScratch);
        if (!keel::vmath::all_finite(wv))
            throw Error(keel::format("{}: input Window must be finite.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:expectedFinite", fn));
        if (wn <= 2u || wn > xLen)
            throw Error(keel::format("{}: numel(Window) must be greater than 2 and at most the signal length {} (got {}).",
                                     fn, xLen, wn),
                        0, 0, fn, "", keel::format("numkit:{}:notLessEqual", fn));
        winLen = wn;
        win.assign(wv);
    }

    keel::usize overlap = 0u;
    if (!haveOvl) {
        const keel::f64 oNat = keel::round(fs * 0.02);
        overlap = (oNat > 80.0) ? keel::as<keel::usize>(oNat) : (winLen / 2u);
    } else {
        const Value &O = opts.OverlapLength;
        requireFloatClass(O, fn, "OverlapLength", 3);
        if (O.type() == ValueType::COMPLEX)
            throw Error(keel::format("{}: input OverlapLength must be real.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:expectedReal", fn));
        if (O.numel() != 1u)
            throw Error(keel::format("{}: input OverlapLength must be a scalar.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:expectedScalar", fn));
        const keel::f64 v = O.elemAsDouble(0u);
        if (!(v == keel::floor(v)))
            throw Error(keel::format("{}: input OverlapLength must be an integer.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:expectedInteger", fn));
        if (v < 0.0)
            throw Error(keel::format("{}: input OverlapLength must be nonnegative.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:expectedNonnegative", fn));
        if (v >= keel::as<keel::f64>(winLen))
            throw Error(keel::format("{}: OverlapLength must be smaller than the window length {}.",
                                     fn, winLen),
                        0, 0, fn, "", keel::format("numkit:{}:BadOverlapLength", fn));
        overlap = keel::as<keel::usize>(v);
    }

    keel::usize nfft = winLen;
    if (!opts.FFTLength.isEmpty()) {
        const Value &Nv = opts.FFTLength;
        if (Nv.type() == ValueType::COMPLEX)
            throw Error(keel::format("{}: input FFTLength must be real.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:expectedReal", fn));
        if (Nv.numel() != 1u)
            throw Error(keel::format("{}: input FFTLength must be a scalar.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:expectedScalar", fn));
        const keel::f64 v = Nv.elemAsDouble(0u);
        if (!(v == keel::floor(v)) || v <= 0.0)
            throw Error(keel::format("{}: input FFTLength must be a positive integer.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:mustBePositive", fn));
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
        requireFloatClass(R, fn, "Range", 3);
        if (R.type() == ValueType::COMPLEX)
            throw Error(keel::format("{}: input Range must be real.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:expectedReal", fn));
        if (R.numel() != 2u || R.dims().rows() != 1u)
            throw Error(keel::format("{}: input Range must be a 1-by-2 row vector.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:expectedRow", fn));
        rLo = R.elemAsDouble(0u);
        rHi = R.elemAsDouble(1u);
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
        d.X = Value::fromBuffer(Dims{stftRes->num_bins, stftRes->num_frames * numChan},
                                stftRes->x.as_ref(), ValueType::DOUBLE, mr);
        d.F = Value::fromBuffer(Dims{stftRes->num_bins, 1u},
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
    const auto xv = d.X.viewDouble(scratch);
    if (d.wantSingle) {
        (void)callBatch(xv, mBins, nFrames, nChan,
                        keel::MutMatRef<keel::f32>(
                            keel::MutArrayRef<keel::f32>(out.singleDataMut(), nFrames * nChan),
                            nFrames, nChan));
    } else {
        (void)callBatch(xv, mBins, nFrames, nChan,
                        keel::MutMatRef<keel::f64>(
                            keel::MutArrayRef<keel::f64>(out.doubleDataMut(), nFrames * nChan),
                            nFrames, nChan));
    }
    return out;
}

Value runFreqDescriptor(const Value &x, const Value &f, keel::ArrayRef<Value> opts,
                        keel::Allocator *mr, const char *fnName,
                        stem::audio::SpectralFreqMetric metric)
{
    const StftOptions stft = parseStftOptions(opts, 2u, fnName);
    const InputData d = prepareInput(mr, x, f, false, fnName, stft);
    const keel::f64 *fd = d.F.doubleData();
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
                       keel::Allocator *mr, const char *fnName,
                       stem::audio::SpectralMagMetric metric)
{
    const StftOptions stft = parseStftOptions(opts, 2u, fnName);
    const InputData d = prepareInput(mr, x, f, false, fnName, stft);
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
    return runFreqDescriptor(x, f, opts, mr, "spectralSlope", stem::audio::SpectralFreqMetric::Slope);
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
    return runMagDescriptor(x, f, opts, mr, "spectralDecrease", stem::audio::SpectralMagMetric::Decrease);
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
                                              "spectralRolloffPoint", &pct);
    const InputData d = prepareInput(mr, x, f, false, "spectralRolloffPoint", stft);
    const keel::f64 *fd = d.F.doubleData();
    return runBatchDescriptor(mr, d, [fd, pct](const keel::ArrayRef<keel::f64> xv,
                                               keel::usize mBins,
                                               keel::usize nFrames,
                                               keel::usize nChan,
                                               auto outMat) {
        return stem::audio::spectral_rolloff_point_batch(
            xv, mBins, nFrames, nChan, {fd, mBins}, pct, outMat);
    });
}

void spectralFlux(keel::MutArrayRef<Value> outs, const Value &x, const Value &f,
                  keel::ArrayRef<Value> opts, keel::Allocator *mr)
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
    if (f.type() == ValueType::COMPLEX)
        throw Error("spectralFlux: input 2 (f) must be real.",
                    0, 0, "spectralFlux", "", "numkit:spectralFlux:mustBeReal");

    {
        keel::ArenaTemp fScratch = keel::get_scratch(mr);
        const auto fv = f.viewDouble(fScratch);
        if (!keel::vmath::all_nonnegative(fv))
            throw Error("spectralFlux: input 2 (f) must be nonnegative.",
                        0, 0, "spectralFlux", "", "numkit:spectralFlux:mustBeNonnegative");
        if (!keel::vmath::all_finite(fv))
            throw Error("spectralFlux: input 2 (f) must be finite.",
                        0, 0, "spectralFlux", "", "numkit:spectralFlux:mustBeFinite");
    }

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
    const auto icRef = (!timeForm && haveIc) ? ic->viewDouble(scratch) : keel::ArrayRef<keel::f64>{};
    keel::Array<keel::f64> fluxBuf(nFrames * nChan, 0.0, scratch.allocator());
    keel::Array<keel::f64> fcBuf(wantFc ? (mBins * nChan) : 0u, 0.0, scratch.allocator());
    const auto fcMat = wantFc ? keel::MutMatRef<keel::f64>(fcBuf.as_mut_ref(), mBins, nChan)
                              : keel::MutMatRef<keel::f64>{};

    if (d.X.type() == ValueType::COMPLEX) {
        (void)stem::audio::spectral_flux_batch(
            keel::ArrayRef<keel::c64>(d.X.complexData(), mBins * nFrames * nChan),
            mBins, nFrames, nChan, p, icRef,
            keel::MutMatRef<keel::f64>(fluxBuf.as_mut_ref(), nFrames, nChan), fcMat);
    } else {
        (void)stem::audio::spectral_flux_batch(
            d.X.viewDouble(scratch), mBins, nFrames, nChan, p, icRef,
            keel::MutMatRef<keel::f64>(fluxBuf.as_mut_ref(), nFrames, nChan), fcMat);
    }

    if (!outs.empty()) {
        outs[0] = Value::fromBuffer(Dims{nFrames, nChan}, fluxBuf.as_ref(), outType, mr);
    }
    if (wantFc) {
        outs[1] = Value::fromBuffer(Dims{mBins, nChan}, fcBuf.as_ref(), outType, mr);
    }
}

Value spectralFlux(const Value &x, const Value &f, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    Value out;
    spectralFlux(keel::MutArrayRef<Value>(&out, 1u), x, f, opts, mr);
    return out;
}

} // namespace numkit::audio
