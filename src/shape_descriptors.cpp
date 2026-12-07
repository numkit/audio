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

#include <stem/audio.h>

#include <numkit/audio.hpp>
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
    for (keel::usize i = 0u; i < opts.size();) {
        if (!opts[i].isChar() && !opts[i].isString())
            throw Error(keel::format("{}: unexpected argument at position {}.", fn, baseArgIdx + i + 1u),
                        0, 0, fn, "", keel::format("numkit:{}:nargin", fn));
        keel::String name = opts[i].toString();
        name.to_ascii_lower_in_place();
        if (i + 1u >= opts.size())
            throw Error(keel::format("{}: '{}' needs a value.", fn, name),
                        0, 0, fn, "", keel::format("numkit:{}:nargin", fn));
        if (name == "window") {
            stft.Window = opts[i + 1u];
            i += 2u;
        } else if (name == "overlaplength") {
            stft.OverlapLength = opts[i + 1u];
            i += 2u;
        } else if (name == "fftlength") {
            stft.FFTLength = opts[i + 1u];
            i += 2u;
        } else if (name == "range") {
            stft.Range = opts[i + 1u];
            i += 2u;
        } else if (thresholdOut && name == "threshold") {
            *thresholdOut = opts[i + 1u].toScalar();
            i += 2u;
        } else {
            throw Error(keel::format("{}: unrecognized name-value argument '{}'.", fn, name),
                        0, 0, fn, "", keel::format("numkit:{}:TooManyInputs", fn));
        }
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
    for (keel::usize i = 0u; i < xv.size(); ++i) {
        if (!keel::is_finite(xv[i]))
            throw Error(keel::format("{}: input 1 (x) must be finite.", fn),
                        0, 0, fn, "", keel::format("numkit:{}:expectedFinite", fn));
    }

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
        for (keel::usize i = 0u; i < wn; ++i) {
            if (!keel::is_finite(wv[i]))
                throw Error(keel::format("{}: input Window must be finite.", fn),
                            0, 0, fn, "", keel::format("numkit:{}:expectedFinite", fn));
        }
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

template <typename Cb>
Value evalPerFrameChannel(keel::Allocator *mr, const InputData &d, Cb cb)
{
    const keel::usize mBins = d.X.dims().rows();
    const keel::usize nFrames = d.numFrames;
    const keel::usize nChan = d.numChan;
    Value out = Value::matrix(nFrames, nChan, d.wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    if (mBins == 0u) return out;

    keel::f64 *od = d.wantSingle ? nullptr : out.doubleDataMut();
    keel::f32 *of = d.wantSingle ? out.singleDataMut() : nullptr;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = d.X.viewDouble(scratch);
    for (keel::usize c = 0u; c < nChan; ++c) {
        for (keel::usize fIdx = 0u; fIdx < nFrames; ++fIdx) {
            const keel::usize base = (c * nFrames + fIdx) * mBins;
            const keel::f64 v = cb(xv.data() + base, mBins);
            if (of) of[fIdx + c * nFrames] = keel::as<keel::f32>(v);
            else od[fIdx + c * nFrames] = v;
        }
    }
    return out;
}

using FreqMetricFn = keel::Result<keel::f64> (*)(keel::ArrayRef<keel::f64>, keel::ArrayRef<keel::f64>) noexcept;
using MagMetricFn = keel::Result<keel::f64> (*)(keel::ArrayRef<keel::f64>) noexcept;

Value runFreqDescriptor(const Value &x, const Value &f, keel::ArrayRef<Value> opts,
                        keel::Allocator *mr, const char *fnName, FreqMetricFn metricFn)
{
    const StftOptions stft = parseStftOptions(opts, 2u, fnName);
    const InputData d = prepareInput(mr, x, f, false, fnName, stft);
    const keel::f64 *fd = d.F.doubleData();
    return evalPerFrameChannel(mr, d, [fd, metricFn](const keel::f64 *col, keel::usize mBins) {
        const auto r = metricFn({col, mBins}, {fd, mBins});
        return r.is_ok() ? *r : keel::Limits<keel::f64>::quiet_nan();
    });
}

Value runMagDescriptor(const Value &x, const Value &f, keel::ArrayRef<Value> opts,
                       keel::Allocator *mr, const char *fnName, MagMetricFn metricFn)
{
    const StftOptions stft = parseStftOptions(opts, 2u, fnName);
    const InputData d = prepareInput(mr, x, f, false, fnName, stft);
    return evalPerFrameChannel(mr, d, [metricFn](const keel::f64 *col, keel::usize mBins) {
        const auto r = metricFn({col, mBins});
        return r.is_ok() ? *r : keel::Limits<keel::f64>::quiet_nan();
    });
}

} // namespace

Value spectralCentroid(const Value &x, const Value &f, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runFreqDescriptor(x, f, opts, mr, "spectralCentroid", &stem::audio::spectral_centroid);
}

Value spectralSpread(const Value &x, const Value &f, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runFreqDescriptor(x, f, opts, mr, "spectralSpread", &stem::audio::spectral_spread);
}

Value spectralSlope(const Value &x, const Value &f, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runFreqDescriptor(x, f, opts, mr, "spectralSlope", &stem::audio::spectral_slope);
}

Value spectralKurtosis(const Value &x, const Value &f, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runFreqDescriptor(x, f, opts, mr, "spectralKurtosis", &stem::audio::spectral_kurtosis);
}

Value spectralSkewness(const Value &x, const Value &f, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runFreqDescriptor(x, f, opts, mr, "spectralSkewness", &stem::audio::spectral_skewness);
}

Value spectralDecrease(const Value &x, const Value &f, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runMagDescriptor(x, f, opts, mr, "spectralDecrease", &stem::audio::spectral_decrease);
}

Value spectralCrest(const Value &x, const Value &f, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runMagDescriptor(x, f, opts, mr, "spectralCrest", &stem::audio::spectral_crest);
}

Value spectralEntropy(const Value &x, const Value &f, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runMagDescriptor(x, f, opts, mr, "spectralEntropy", &stem::audio::spectral_entropy);
}

Value spectralFlatness(const Value &x, const Value &f, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return runMagDescriptor(x, f, opts, mr, "spectralFlatness", &stem::audio::spectral_flatness);
}

Value spectralRolloffPoint(const Value &x, const Value &f, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::f64 pct = 0.95;
    keel::usize nvStart = 0u;
    if (!opts.empty() && !opts[0].isChar() && !opts[0].isString()) {
        pct = opts[0].toScalar();
        nvStart = 1u;
    }
    const StftOptions stft = parseStftOptions(opts.slice(nvStart), 2u + nvStart, "spectralRolloffPoint", &pct);
    const InputData d = prepareInput(mr, x, f, false, "spectralRolloffPoint", stft);
    const keel::f64 *fd = d.F.doubleData();
    return evalPerFrameChannel(mr, d, [fd, pct](const keel::f64 *col, keel::usize mBins) {
        const auto r = stem::audio::spectral_rolloff_point({col, mBins}, {fd, mBins}, pct);
        return r.is_ok() ? *r : keel::Limits<keel::f64>::quiet_nan();
    });
}

void spectralFlux(keel::MutArrayRef<Value> outs, const Value &x, const Value &f,
                  keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    const Value *ic = nullptr;
    keel::f64 p = 2.0;
    bool magnitude = false;
    StftOptions stft;

    for (keel::usize i = 0u; i < opts.size();) {
        if (opts[i].isChar() || opts[i].isString()) {
            keel::String name = opts[i].toString();
            name.to_ascii_lower_in_place();
            if (name == "normtype" || name == "norm") {
                if (i + 1u >= opts.size())
                    throw Error("spectralFlux: NormType needs a value.",
                                0, 0, "spectralFlux", "", "numkit:spectralFlux:nargin");
                const Value &v = opts[i + 1u];
                if (v.type() == ValueType::COMPLEX)
                    throw Error("spectralFlux: NormType must be real.",
                                0, 0, "spectralFlux", "", "numkit:spectralFlux:mustBeReal");
                if ((!v.isNumeric() && !v.isLogical()) || v.numel() != 1u)
                    throw Error("spectralFlux: NormType must be a real numeric scalar.",
                                0, 0, "spectralFlux", "", "numkit:spectralFlux:normType");
                p = v.elemAsDouble(0u);
                i += 2u;
            } else if (name == "spectrumtype" || name == "spect") {
                if (i + 1u >= opts.size())
                    throw Error("spectralFlux: SpectrumType needs a value.",
                                0, 0, "spectralFlux", "", "numkit:spectralFlux:nargin");
                keel::String val = opts[i + 1u].toString();
                val.to_ascii_lower_in_place();
                const bool isPow = keel::StringRef("power").starts_with(val.as_ref());
                const bool isMag = keel::StringRef("magnitude").starts_with(val.as_ref());
                if (isPow == isMag)
                    throw Error(keel::format("spectralFlux: SpectrumType must be 'power' or 'magnitude' (got '{}').", val),
                                0, 0, "spectralFlux", "", "numkit:spectralFlux:spectrumType");
                magnitude = isMag;
                i += 2u;
            } else if (name == "window") {
                if (i + 1u >= opts.size())
                    throw Error("spectralFlux: Window needs a value.",
                                0, 0, "spectralFlux", "", "numkit:spectralFlux:nargin");
                stft.Window = opts[i + 1u];
                i += 2u;
            } else if (name == "overlaplength") {
                if (i + 1u >= opts.size())
                    throw Error("spectralFlux: OverlapLength needs a value.",
                                0, 0, "spectralFlux", "", "numkit:spectralFlux:nargin");
                stft.OverlapLength = opts[i + 1u];
                i += 2u;
            } else if (name == "fftlength") {
                if (i + 1u >= opts.size())
                    throw Error("spectralFlux: FFTLength needs a value.",
                                0, 0, "spectralFlux", "", "numkit:spectralFlux:nargin");
                stft.FFTLength = opts[i + 1u];
                i += 2u;
            } else if (name == "range") {
                if (i + 1u >= opts.size())
                    throw Error("spectralFlux: Range needs a value.",
                                0, 0, "spectralFlux", "", "numkit:spectralFlux:nargin");
                stft.Range = opts[i + 1u];
                i += 2u;
            } else {
                throw Error(keel::format("spectralFlux: unrecognized name-value argument '{}'.", name),
                            0, 0, "spectralFlux", "", "numkit:spectralFlux:TooManyInputs");
            }
        } else {
            if (ic)
                throw Error(keel::format("spectralFlux: unexpected argument at position {}.", 2u + i + 1u),
                            0, 0, "spectralFlux", "", "numkit:spectralFlux:nargin");
            ic = &opts[i];
            ++i;
        }
    }

    if (p != 1.0 && p != 2.0)
        throw Error(keel::format("spectralFlux: NormType must be 1 or 2 (got {}).", p),
                    0, 0, "spectralFlux", "", "numkit:spectralFlux:normType");
    if (f.type() == ValueType::COMPLEX)
        throw Error("spectralFlux: input 2 (f) must be real.",
                    0, 0, "spectralFlux", "", "numkit:spectralFlux:mustBeReal");

    {
        keel::ArenaTemp fScratch = keel::get_scratch(mr);
        const auto fv = f.viewDouble(fScratch);
        for (keel::usize i = 0u; i < fv.size(); ++i) {
            if (!(fv[i] >= 0.0))
                throw Error("spectralFlux: input 2 (f) must be nonnegative.",
                            0, 0, "spectralFlux", "", "numkit:spectralFlux:mustBeNonnegative");
            if (!keel::is_finite(fv[i]))
                throw Error("spectralFlux: input 2 (f) must be finite.",
                            0, 0, "spectralFlux", "", "numkit:spectralFlux:mustBeFinite");
        }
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
