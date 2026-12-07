// toolboxes/audio/src/spectral/shape_descriptors.cpp
//
// Audio Toolbox spectral shape descriptors. Audio Cycle B.
//
//   spectralCentroid       Σ(f·X) / Σ(X) — first moment
//   spectralSpread         sqrt(Σ((f-c)²·X) / Σ(X)) — std around centroid
//   spectralRolloffPoint   freq below which P% of energy contained (P=0.95)
//   spectralDecrease       (1/Σk≥2 X(k)) · Σk≥2 (X(k)-X(1))/(k-1)
//   spectralSlope          regression slope of log10(X+eps) vs f
//   spectralFlux           (Σ |X_t - X_{t-1}|^p)^(1/p)  (p default 2)
//
// Each function accepts either:
//   (x, fs)  — x is real column vector signal, fs is scalar sample rate.
//              Internal STFT: window=rectwin(round(0.03*fs)), overlap
//              =round(0.02*fs), FFTLength=winLen. Returns per-frame col.
//   (X, F)   — X is power-spectrum matrix (M-by-N, one column per frame),
//              F is M-element frequency vector. Returns 1-by-N row of
//              per-column metric values.
//
// PMR HARD RULE: every fn takes std::pmr::memory_resource *mr.

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/arena.h>
#include <keel/array.h>
#include <keel/format.h>
#include <keel/math.h>
#include <stem/audio.h>
#include <numkit/audio/spectral/shape_descriptors.hpp>

// Compute-only TU: Value substrate + Error, no engine. The spectral*
// builtins (CallContext wrappers) live in spectral/shape_descriptors_reg.cpp.
#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/error.hpp>



namespace numkit::audio {

namespace {

struct Stft {
    Value X;              // M × (F·C), channel-major (channel c's frames
                          // occupy columns [c·F, c·F+F)); M = selected bins
    Value F;              // M × 1, frequency axis in Hz
    keel::usize numChan = 1;
    keel::usize numFrames = 0;
};

// Shared argument validation for the spectral-descriptor options, in the
// reference's check order (window first, then overlap, FFT length,
// range) — the blame follows the first failing argument.
static void requireFloatClass(const Value &v, const char *fn,
                              const char *argName, keel::i32 argNum)
{
    if (v.type() == ValueType::SINGLE || v.type() == ValueType::DOUBLE
        || v.type() == ValueType::COMPLEX || v.type() == ValueType::EMPTY)
        return;
    throw Error(keel::format("{}: input {} ({}) must be single or double, not {}.",
                             fn, argNum, argName, mtypeName(v.type())),
                0, 0, fn, "", keel::format("numkit:{}:invalidType", fn));
}

// Build the STFT (short-time Fourier transform) power/magnitude matrix
// for every channel of x. Exact port of the reference pipeline
// (signal.internal.spectraldescriptors preprocess/stft, R2025b):
//
//   window  — no user window: round(0.03·fs) > 120 → rectwin of that
//             length (must fit the signal); otherwise, with no overlap
//             option rectwin(min(64, xLen)); with an OverlapLength
//             option rectwin(fix((xLen + 7·ovl)/8)) (the "8 segments"
//             geometry — probed: every OverlapLength-only call at
//             fs=1600/N=160 and fs=4000/N=1000 frames into 8 hops).
//             A user window must be a real finite single/double COLUMN
//             of length 3..xLen.
//   overlap — no option: round(0.02·fs) > 80 → that, else half the
//             window; an option must be a single/double scalar integer
//             ≥ 0 and < windowLength.
//   nfft    — option or window length; ≥ 2 and ≥ windowLength.
//   range   — option or [0 floor(fs/2)]; row, increasing, in [0, fs/2].
//   bins    — ceil(R(1)·nfft/fs+1) .. floor(R(2)·nfft/fs+1), power
//             |Y|²/(0.5·sum(win)²) or magnitude |Y|/(0.5·sum(win)), DC
//             halved when selected, Nyquist halved when selected and
//             nfft even.
//
// Default window thresholds re-probed from the reference source: the
// earlier ≥128 / pinned-64/32 reading matched the probed fs grid but
// the real thresholds are >120 / >80 with min(64, xLen) and half-window
// fallbacks.
static Stft computeStft(keel::Allocator *mr, const Value &x,
                        keel::f64 fs, bool magnitude, const char *fn,
                        const StftOptions &opts)
{
    const keel::usize xLen   = x.dims().rows();
    const keel::usize numChan = x.dims().cols();
    const bool haveWin = !opts.Window.isEmpty();
    const bool haveOvl = !opts.OverlapLength.isEmpty();

    // ── window ──
    keel::Array<keel::f64> win;
    keel::usize winLen;
    if (!haveWin) {
        const keel::f64 wNatural = keel::round(fs * 0.03);
        if (wNatural > 120.0) {
            if (wNatural > keel::as<keel::f64>(xLen))
                throw Error(keel::format("{}: the default window length round(0.03·f) = {} exceeds the signal length {}.",
                                         fn, keel::as<keel::i64>(wNatural), xLen),
                            0, 0, fn, "",
                            keel::format("numkit:{}:BadWindowLength", fn));
            winLen = keel::as<keel::usize>(wNatural);
            win.assign(winLen, 1.0);
        } else if (!haveOvl) {
            winLen = keel::min<keel::usize>(64, xLen);
            win.assign(winLen, 1.0);
        } else {
            // "8 segments" geometry: window sized so that 8 hops of
            // (window − ovl) tile the signal exactly.
            const keel::f64 ov0 = opts.OverlapLength.elemAsDouble(0);
            winLen = keel::as<keel::usize>(
                keel::floor((keel::as<keel::f64>(xLen) + 7.0 * ov0) / 8.0));
            win.assign(winLen, 1.0);
        }
    } else {
        const Value &W = opts.Window;
        requireFloatClass(W, fn, "Window", 3);
        if (W.type() == ValueType::COMPLEX)
            throw Error(keel::format("{}: input Window must be real.", fn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:expectedReal", fn));
        if (W.numel() == 0)
            throw Error(keel::format("{}: input Window must be nonempty.", fn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:expectedNonempty", fn));
        if (W.dims().cols() != 1 && W.numel() > 1)
            throw Error(keel::format("{}: input Window must be a column vector.", fn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:expectedColumn", fn));
        const keel::usize wn = W.numel();
        keel::ArenaTemp wScratch = keel::get_scratch(mr);
        const auto wv = W.viewDouble(wScratch);
        for (keel::usize i = 0; i < wn; ++i)
            if (!keel::is_finite(wv[i]))
                throw Error(keel::format("{}: input Window must be finite.", fn),
                            0, 0, fn, "",
                            keel::format("numkit:{}:expectedFinite", fn));
        if (wn <= 2 || wn > xLen)
            throw Error(keel::format("{}: numel(Window) must be greater than 2 and at most the signal length {} (got {}).",
                                     fn, xLen, wn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:notLessEqual", fn));
        winLen = wn;
        win.assign(wv);
    }

    // ── overlap ──
    keel::usize overlap;
    if (!haveOvl) {
        const keel::f64 oNat = keel::round(fs * 0.02);
        overlap = (oNat > 80.0) ? keel::as<keel::usize>(oNat)
                                : winLen / 2;      // fix(0.5·windowLength)
    } else {
        const Value &O = opts.OverlapLength;
        requireFloatClass(O, fn, "OverlapLength", 3);
        if (O.type() == ValueType::COMPLEX)
            throw Error(keel::format("{}: input OverlapLength must be real.", fn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:expectedReal", fn));
        if (O.numel() != 1)
            throw Error(keel::format("{}: input OverlapLength must be a scalar.", fn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:expectedScalar", fn));
        const keel::f64 v = O.elemAsDouble(0);
        if (!(v == keel::floor(v)))
            throw Error(keel::format("{}: input OverlapLength must be an integer.", fn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:expectedInteger", fn));
        if (v < 0.0)
            throw Error(keel::format("{}: input OverlapLength must be nonnegative.", fn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:expectedNonnegative", fn));
        if (v >= keel::as<keel::f64>(winLen))
            throw Error(keel::format("{}: OverlapLength must be smaller than the window length {}.",
                                     fn, winLen),
                        0, 0, fn, "",
                        keel::format("numkit:{}:BadOverlapLength", fn));
        overlap = keel::as<keel::usize>(v);
    }

    // ── FFT length ──
    keel::usize nfft = winLen;
    if (!opts.FFTLength.isEmpty()) {
        const Value &Nv = opts.FFTLength;
        if (Nv.type() == ValueType::COMPLEX)
            throw Error(keel::format("{}: input FFTLength must be real.", fn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:expectedReal", fn));
        if (Nv.numel() != 1)
            throw Error(keel::format("{}: input FFTLength must be a scalar.", fn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:expectedScalar", fn));
        const keel::f64 v = Nv.elemAsDouble(0);
        if (!(v == keel::floor(v)) || v <= 0.0)
            throw Error(keel::format("{}: input FFTLength must be a positive integer.", fn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:mustBePositive", fn));
        if (v < 2.0)
            throw Error(keel::format("{}: FFTLength must be at least 2.", fn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:mustBeGreaterThanOrEqual", fn));
        nfft = keel::as<keel::usize>(v);
    }
    if (nfft < winLen)
        throw Error(keel::format("{}: the FFT length must be greater than or equal to the window length, {}.",
                                 fn, winLen),
                    0, 0, fn, "",
                    keel::format("numkit:{}:FFTLengthLessThanWindowLength", fn));

    // ── range ──
    keel::f64 rLo = 0.0, rHi;
    if (fs > 1.0) rHi = keel::floor(fs / 2.0); else rHi = fs / 2.0;
    if (!opts.Range.isEmpty()) {
        const Value &R = opts.Range;
        requireFloatClass(R, fn, "Range", 3);
        if (R.type() == ValueType::COMPLEX)
            throw Error(keel::format("{}: input Range must be real.", fn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:expectedReal", fn));
        if (R.numel() != 2 || R.dims().rows() != 1)
            throw Error(keel::format("{}: input Range must be a 1-by-2 row vector.", fn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:expectedRow", fn));
        rLo = R.elemAsDouble(0);
        rHi = R.elemAsDouble(1);
        if (!keel::is_finite(rLo) || !keel::is_finite(rHi))
            throw Error(keel::format("{}: input Range must be finite.", fn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:expectedFinite", fn));
        if (!(rLo < rHi))
            throw Error(keel::format("{}: Expected Range to be strictly increasing.", fn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:expectedIncreasing", fn));
        if (rLo < 0.0)
            throw Error(keel::format("{}: input Range must be nonnegative.", fn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:expectedNonnegative", fn));
        if (rHi > fs / 2.0)
            throw Error(keel::format("{}: Range(2) must be at most fs/2 = {}.",
                                     fn, fs / 2.0),
                        0, 0, fn, "",
                        keel::format("numkit:{}:notLessEqual", fn));
    }

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = x.viewDouble(scratch);
    auto stft_res = stem::audio::descriptor_stft(
        keel::MatRef<keel::f64>(xv, xLen, numChan), fs, win.as_ref(),
        overlap, nfft, rLo, rHi, magnitude, scratch.allocator());

    Stft s;
    s.numChan = numChan;
    if (!stft_res.is_ok()) {
        s.numFrames = 0;
        s.X = Value::matrix(0, 0, ValueType::DOUBLE, mr);
        s.F = Value::matrix(0, 1, ValueType::DOUBLE, mr);
        return s;
    }
    s.numFrames = stft_res->num_frames;
    s.X = Value::fromBuffer(Dims{stft_res->num_bins, stft_res->num_frames * numChan},
                            stft_res->x.as_ref(), ValueType::DOUBLE, mr);
    s.F = Value::fromBuffer(Dims{stft_res->num_bins, 1},
                            stft_res->f.as_ref(), ValueType::DOUBLE, mr);
    return s;
}

// Detect (x, fs) vs (X, F) and validate the shared input contract.
// MATLAB rule: if f is scalar, x is time-domain (single/double real 2-D
// nonempty finite matrix, one channel per COLUMN, ≥ 2 samples) and the
// STFT runs internally; if f is a vector, x is frequency-domain (≤ 3-D,
// ≥ 2 rows, one spectrum per column per page) and passes through.
struct InputData {
    Value X;               // time: M × (F·C) channel-major; freq: as given
    Value F;               // M × 1 frequency vector
    bool  isTime = true;   // true when input was (x, fs)
    bool  wantSingle = false;
    keel::usize numChan = 1;
    keel::usize numFrames = 0;
};

InputData prepareInput(keel::Allocator *mr,
                       const Value &x, const Value &f,
                       bool magnitude, const char *fn,
                       const StftOptions &opts)
{
    InputData d;
    d.wantSingle = (x.type() == ValueType::SINGLE);
    if (f.numel() == 1) {
        // Time-domain: shared preprocess contract. f is a validated
        // nonnegative real finite scalar by the time we get here.
        requireFloatClass(x, fn, "x", 1);
        if (x.type() == ValueType::COMPLEX)
            throw Error(keel::format("{}: input 1 (x) must be real.", fn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:expectedReal", fn));
        if (x.isEmpty())
            throw Error(keel::format("{}: input 1 (x) must be nonempty.", fn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:expectedNonempty", fn));
        if (x.dims().pages() > 1)
            throw Error(keel::format("{}: Expected x to be two-dimensional.", fn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:expected2D", fn));
        if (x.dims().rows() < 2)
            throw Error(keel::format("{}: Expected the length of the signals in \"x\" to be larger than 1.", fn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:insufficientSignalLength", fn));
        keel::ArenaTemp xScratch = keel::get_scratch(mr);
        const auto xv = x.viewDouble(xScratch);
        for (keel::usize i = 0; i < xv.size(); ++i)
            if (!keel::is_finite(xv[i]))
                throw Error(keel::format("{}: input 1 (x) must be finite.", fn),
                            0, 0, fn, "",
                            keel::format("numkit:{}:expectedFinite", fn));
        const keel::f64 fs = f.elemAsDouble(0);
        Stft s = computeStft(mr, x, fs, magnitude, fn, opts);
        d.X = keel::move(s.X);
        d.F = keel::move(s.F);
        d.isTime = true;
        d.numChan = s.numChan;
        d.numFrames = s.numFrames;
    } else {
        // Frequency-domain: ≤ 3-D, ≥ 2 rows, F matches the rows.
        requireFloatClass(x, fn, "x", 1);
        if (x.dims().rows() < 2)
            throw Error(keel::format("{}: Expected the number of rows of \"x\" to be larger than 1.", fn),
                        0, 0, fn, "",
                        keel::format("numkit:{}:insufficientSignalLength", fn));
        if (f.numel() != x.dims().rows())
            throw Error(keel::format("{}: size(x,1) must equal numel(f) (got {} and {}).",
                                     fn, x.dims().rows(), f.numel()),
                        0, 0, fn, "",
                        keel::format("numkit:{}:BadFrequencyVector", fn));
        d.X = x;
        d.F = f;
        d.isTime = false;
        d.numChan = keel::max<keel::usize>(1, x.dims().pages());
        d.numFrames = x.dims().cols();
    }
    return d;
}

// Iterate (frame, channel) columns; emit the metric matrix F×C. Both
// layouts share the arithmetic: column (m, c) starts at (c·F + m)·M —
// the time form's STFT matrix is channel-major by construction, and a
// frequency-domain L×M×C array is column-major already.
template <typename Cb>
Value perFrameChannel(keel::Allocator *mr, const Value &X,
                      const InputData &d, Cb cb)
{
    const keel::usize M = X.dims().rows();
    const keel::usize F = d.numFrames;
    const keel::usize C = d.numChan;
    Value out = Value::matrix(F, C,
                              d.wantSingle ? ValueType::SINGLE
                                           : ValueType::DOUBLE,
                              mr);
    if (M == 0) return out;
    keel::f64 *od = d.wantSingle ? nullptr : out.doubleDataMut();
    keel::f32 *of = d.wantSingle ? out.singleDataMut() : nullptr;
    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto xv = X.viewDouble(scratch);
    for (keel::usize c = 0; c < C; ++c) {
        for (keel::usize m = 0; m < F; ++m) {
            const keel::usize base = (c * F + m) * M;
            const keel::f64 v = cb(xv.data() + base, M);
            if (of) of[m + c * F] = keel::as<keel::f32>(v);
            else od[m + c * F] = v;
        }
    }
    return out;
}

} // anon

Value spectralFlux(const Value &x, const Value &f, keel::f64 p,
                   keel::Allocator *mr)
{
    return spectralFluxFull(x, f, p, nullptr, nullptr, false, {}, mr);
}

// ── Centroid ──────────────────────────────────────────────────────────
Value spectralCentroid(const Value &x, const Value &f,
                       const StftOptions &stft, keel::Allocator *mr)
{
    auto d = prepareInput(mr, x, f, false, "spectralCentroid", stft);
    const keel::f64 *Fd = d.F.doubleData();
    return perFrameChannel(mr, d.X, d, [Fd](const keel::f64 *col, keel::usize M) {
        const auto r = stem::audio::spectral_centroid({col, M}, {Fd, M});
        return r.is_ok() ? *r : keel::Limits<keel::f64>::quiet_nan();
    });
}
Value spectralCentroid(const Value &x, const Value &f, keel::Allocator *mr)
{
    return spectralCentroid(x, f, StftOptions{}, mr);
}

// ── Spread ────────────────────────────────────────────────────────────
Value spectralSpread(const Value &x, const Value &f,
                     const StftOptions &stft, keel::Allocator *mr)
{
    auto d = prepareInput(mr, x, f, false, "spectralSpread", stft);
    const keel::f64 *Fd = d.F.doubleData();
    return perFrameChannel(mr, d.X, d, [Fd](const keel::f64 *col, keel::usize M) {
        const auto r = stem::audio::spectral_spread({col, M}, {Fd, M});
        return r.is_ok() ? *r : keel::Limits<keel::f64>::quiet_nan();
    });
}
Value spectralSpread(const Value &x, const Value &f, keel::Allocator *mr)
{
    return spectralSpread(x, f, StftOptions{}, mr);
}

// ── Rolloff point ─────────────────────────────────────────────────────
Value spectralRolloffPoint(const Value &x, const Value &f, keel::f64 percentile,
                           const StftOptions &stft,
                           keel::Allocator *mr)
{
    auto d = prepareInput(mr, x, f, false, "spectralRolloffPoint", stft);
    const keel::f64 *Fd = d.F.doubleData();
    return perFrameChannel(mr, d.X, d, [Fd, percentile](const keel::f64 *col, keel::usize M) {
        const auto r = stem::audio::spectral_rolloff_point({col, M}, {Fd, M}, percentile);
        return r.is_ok() ? *r : keel::Limits<keel::f64>::quiet_nan();
    });
}
Value spectralRolloffPoint(const Value &x, const Value &f, keel::f64 percentile,
                           keel::Allocator *mr)
{
    return spectralRolloffPoint(x, f, percentile, StftOptions{}, mr);
}

// ── Decrease ──────────────────────────────────────────────────────────
Value spectralDecrease(const Value &x, const Value &f,
                       const StftOptions &stft, keel::Allocator *mr)
{
    auto d = prepareInput(mr, x, f, false, "spectralDecrease", stft);
    return perFrameChannel(mr, d.X, d, [](const keel::f64 *col, keel::usize M) {
        const auto r = stem::audio::spectral_decrease({col, M});
        return r.is_ok() ? *r : keel::Limits<keel::f64>::quiet_nan();
    });
}
Value spectralDecrease(const Value &x, const Value &f, keel::Allocator *mr)
{
    return spectralDecrease(x, f, StftOptions{}, mr);
}

// ── Slope ─────────────────────────────────────────────────────────────
Value spectralSlope(const Value &x, const Value &f,
                    const StftOptions &stft, keel::Allocator *mr)
{
    auto d = prepareInput(mr, x, f, false, "spectralSlope", stft);
    const keel::f64 *Fd = d.F.doubleData();
    return perFrameChannel(mr, d.X, d, [Fd](const keel::f64 *col, keel::usize M) {
        const auto r = stem::audio::spectral_slope({col, M}, {Fd, M});
        return r.is_ok() ? *r : keel::Limits<keel::f64>::quiet_nan();
    });
}
Value spectralSlope(const Value &x, const Value &f, keel::Allocator *mr)
{
    return spectralSlope(x, f, StftOptions{}, mr);
}

// ── Cycle I: Crest / Entropy / Flatness / Kurtosis / Skewness ─────────

Value spectralCrest(const Value &x, const Value &f,
                    const StftOptions &stft, keel::Allocator *mr)
{
    auto d = prepareInput(mr, x, f, false, "spectralCrest", stft);
    return perFrameChannel(mr, d.X, d, [](const keel::f64 *col, keel::usize M) {
        const auto r = stem::audio::spectral_crest({col, M});
        return r.is_ok() ? *r : keel::Limits<keel::f64>::quiet_nan();
    });
}
Value spectralCrest(const Value &x, const Value &f, keel::Allocator *mr)
{
    return spectralCrest(x, f, StftOptions{}, mr);
}

Value spectralEntropy(const Value &x, const Value &f,
                      const StftOptions &stft, keel::Allocator *mr)
{
    auto d = prepareInput(mr, x, f, false, "spectralEntropy", stft);
    return perFrameChannel(mr, d.X, d, [](const keel::f64 *col, keel::usize M) {
        const auto r = stem::audio::spectral_entropy({col, M});
        return r.is_ok() ? *r : keel::Limits<keel::f64>::quiet_nan();
    });
}
Value spectralEntropy(const Value &x, const Value &f, keel::Allocator *mr)
{
    return spectralEntropy(x, f, StftOptions{}, mr);
}

Value spectralFlatness(const Value &x, const Value &f,
                       const StftOptions &stft, keel::Allocator *mr)
{
    auto d = prepareInput(mr, x, f, false, "spectralFlatness", stft);
    return perFrameChannel(mr, d.X, d, [](const keel::f64 *col, keel::usize M) {
        const auto r = stem::audio::spectral_flatness({col, M});
        return r.is_ok() ? *r : keel::Limits<keel::f64>::quiet_nan();
    });
}
Value spectralFlatness(const Value &x, const Value &f, keel::Allocator *mr)
{
    return spectralFlatness(x, f, StftOptions{}, mr);
}

Value spectralKurtosis(const Value &x, const Value &f,
                       const StftOptions &stft, keel::Allocator *mr)
{
    auto d = prepareInput(mr, x, f, false, "spectralKurtosis", stft);
    const keel::f64 *Fd = d.F.doubleData();
    return perFrameChannel(mr, d.X, d, [Fd](const keel::f64 *col, keel::usize M) {
        const auto r = stem::audio::spectral_kurtosis({col, M}, {Fd, M});
        return r.is_ok() ? *r : keel::Limits<keel::f64>::quiet_nan();
    });
}
Value spectralKurtosis(const Value &x, const Value &f, keel::Allocator *mr)
{
    return spectralKurtosis(x, f, StftOptions{}, mr);
}

Value spectralSkewness(const Value &x, const Value &f,
                       const StftOptions &stft, keel::Allocator *mr)
{
    auto d = prepareInput(mr, x, f, false, "spectralSkewness", stft);
    const keel::f64 *Fd = d.F.doubleData();
    return perFrameChannel(mr, d.X, d, [Fd](const keel::f64 *col, keel::usize M) {
        const auto r = stem::audio::spectral_skewness({col, M}, {Fd, M});
        return r.is_ok() ? *r : keel::Limits<keel::f64>::quiet_nan();
    });
}
Value spectralSkewness(const Value &x, const Value &f, keel::Allocator *mr)
{
    return spectralSkewness(x, f, StftOptions{}, mr);
}

// ── Flux ──────────────────────────────────────────────────────────────
// Spectral flux (Peeters 2004) — per-frame metric of spectrum change.
// flux(t) = (Σ|X_t(k) - X_{t-1}(k)|^p)^(1/p) for k = 1..M.
// With no initialCondition the first frame's flux is 0 (probed R2025b);
// with an M×1 ic column, flux(1) is measured against it; the optional
// second output returns the final spectrum column.
// Probed class contract: (x, fs) time form takes double/single real x;
// the (X, F) form also accepts complex X (|·| inside) while a complex F
// rejects; logical / integer / char reject on both forms; the result
// keeps X's class.
namespace {

void spectralFlux_argcheck(const Value &x, const Value &f, keel::f64 p,
                           const Value *initialCondition, Value *finalCondition)
{
    (void)x;
    if (p != 1.0 && p != 2.0)
        throw Error(keel::format("spectralFlux: NormType must be 1 or 2 (got {}).", p),
                    0, 0, "spectralFlux", "",
                    "numkit:spectralFlux:normType");
    const bool timeForm = f.numel() == 1;
    // f gates first for BOTH forms (the reference's arguments block):
    // nonempty, real, nonnegative, finite.
    if (f.type() == ValueType::COMPLEX)
        throw Error("spectralFlux: input 2 (f) must be real.",
                    0, 0, "spectralFlux", "",
                    "numkit:spectralFlux:mustBeReal");
    for (keel::usize i = 0; i < f.numel(); ++i) {
        const keel::f64 fv = f.elemAsDouble(i);
        if (!(fv >= 0.0))
            throw Error("spectralFlux: input 2 (f) must be nonnegative.",
                        0, 0, "spectralFlux", "",
                        "numkit:spectralFlux:mustBeNonnegative");
        if (!keel::is_finite(fv))
            throw Error("spectralFlux: input 2 (f) must be finite.",
                        0, 0, "spectralFlux", "",
                        "numkit:spectralFlux:mustBeFinite");
    }

    if (timeForm) {
        // Time-domain form: previousSpectrum and a second output are
        // syntax errors (the reference's InvalidFluxSyntax / nargoutchk);
        // the first spectrum of each channel seeds the state, so
        // flux(1) = 0.
        if (initialCondition && !initialCondition->isEmpty())
            throw Error("spectralFlux: the previousSpectrum input is "
                        "only supported for frequency-domain input.",
                        0, 0, "spectralFlux", "",
                        "numkit:spectralFlux:InvalidFluxSyntax");
        if (finalCondition)
            throw Error("spectralFlux: too many output arguments (the "
                        "final spectrum state is only returned for "
                        "frequency-domain input).",
                        0, 0, "spectralFlux", "",
                        "numkit:spectralFlux:nargoutchk");
    }
}

} // anon

Value spectralFluxFull(const Value &x, const Value &f, keel::f64 p,
                       const Value *initialCondition, Value *finalCondition,
                       bool magnitudeSpectrum, const StftOptions &stft,
                       keel::Allocator *mr)
{
    spectralFlux_argcheck(x, f, p, initialCondition, finalCondition);
    const bool timeForm = f.numel() == 1;

    auto d = prepareInput(mr, x, f, magnitudeSpectrum, "spectralFlux", stft);
    const keel::usize M = d.X.dims().rows();
    const keel::usize F = d.numFrames;
    const keel::usize C = d.numChan;

    // Result class follows the INPUT's class (the time form's STFT
    // buffer is double internally; the reference still returns single).
    const bool wantSingle = x.type() == ValueType::SINGLE;
    const ValueType outType = wantSingle ? ValueType::SINGLE : ValueType::DOUBLE;
    if (M == 0) return Value::matrix(F, C, outType, mr);
    if (F == 0)
        throw Error("spectralFlux: X must contain at least one frame "
                    "(got a 0-frame spectrum).",
                    0, 0, "spectralFlux", "",
                    "numkit:spectralFlux:emptyFrames");

    const bool haveIc = initialCondition && !initialCondition->isEmpty();
    if (haveIc && !timeForm
        && (initialCondition->numel() != M * C
            || initialCondition->dims().rows() != M))
        throw Error(keel::format("spectralFlux: initialCondition must have one {}-by-1 column per channel (got {} channels).",
                                 M, C),
                    0, 0, "spectralFlux", "",
                    "numkit:spectralFlux:BadInitialConditions");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    const auto icRef = (!timeForm && haveIc) ? initialCondition->viewDouble(scratch)
                                             : keel::ArrayRef<keel::f64>{};
    keel::Array<keel::f64> fluxBuf(F * C, 0.0, scratch.allocator());
    keel::Array<keel::f64> fcBuf(finalCondition ? (M * C) : 0u, 0.0, scratch.allocator());
    const auto fcMat = finalCondition
        ? keel::MutMatRef<keel::f64>(fcBuf.as_mut_ref(), M, C)
        : keel::MutMatRef<keel::f64>{};

    if (d.X.type() == ValueType::COMPLEX) {
        (void)stem::audio::spectral_flux_batch(
            keel::ArrayRef<keel::c64>(d.X.complexData(), M * F * C), M, F, C, p, icRef,
            keel::MutMatRef<keel::f64>(fluxBuf.as_mut_ref(), F, C), fcMat);
    } else {
        (void)stem::audio::spectral_flux_batch(
            d.X.viewDouble(scratch), M, F, C, p, icRef,
            keel::MutMatRef<keel::f64>(fluxBuf.as_mut_ref(), F, C), fcMat);
    }

    if (finalCondition) {
        *finalCondition = Value::fromBuffer(Dims{M, C}, fcBuf.as_ref(), outType, mr);
    }
    return Value::fromBuffer(Dims{F, C}, fluxBuf.as_ref(), outType, mr);
}

} // namespace numkit::audio
