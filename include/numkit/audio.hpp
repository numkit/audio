/// @file audio.hpp
/// @defgroup group_audio Audio Toolbox
/// @brief Frequency scales, spectral shape descriptors, cepstral features, pitch estimation, and audio/MIDI file I/O.
#pragma once

#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>

#include <numkit/value/value.hpp>
#include <numkit/value/value_out.hpp>

#ifndef NUMKIT_AUDIO_API
#  if defined(_WIN32) || defined(__CYGWIN__)
#    if defined(NUMKIT_PLUGIN_BUILD)
#      define NUMKIT_AUDIO_API __declspec(dllexport)
#    elif defined(NUMKIT_AUDIO_STATIC)
#      define NUMKIT_AUDIO_API
#    else
#      define NUMKIT_AUDIO_API __declspec(dllimport)
#    endif
#  else
#    if defined(__GNUC__) && __GNUC__ >= 4
#      define NUMKIT_AUDIO_API __attribute__((visibility("default")))
#    else
#      define NUMKIT_AUDIO_API
#    endif
#  endif
#endif

namespace numkit {
class PluginContext;
namespace sys { class FsContext; }
using sys::FsContext;
} // namespace numkit

namespace numkit::audio {

/// @addtogroup group_audio
/// @{

/// @brief Register all `audio.*` builtins into a host or standalone plugin context.
///
/// @param ctx  Target plugin context receiving the `audio` namespace entries.
NUMKIT_AUDIO_API void install(PluginContext &ctx);

// ── Frequency scales & loudness ───────────────────────────────────────────────

/// @brief Convert linear frequency in Hertz to the mel scale (O'Shaughnessy 1987).
///
/// Computes \f$ m = 2595 \log_{10}\left(1 + \frac{f}{700}\right) \f$ elementwise across
/// all elements of \p hz, preserving array dimensions.
///
/// @param hz    Input frequency array in Hertz (real numeric array, any shape).
/// @param opts  Optional Name-Value pairs (`"MelStyle"`: `"oshaughnessy"` default or `"slaney"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Same-shape array of mel-scale frequencies preserving `SINGLE`/`DOUBLE` class.
/// @see mel2hz, hz2bark, hz2erb, melSpectrogram
[[nodiscard]] NUMKIT_AUDIO_API Value hz2mel(const Value &hz, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Convert mel-scale frequencies back to linear Hertz (O'Shaughnessy 1987).
///
/// Computes \f$ f = 700 \left(10^{m / 2595} - 1\right) \f$ elementwise, preserving the
/// shape of \p mel. Exact inverse of @ref hz2mel.
///
/// @param mel   Input mel-scale frequency array (real numeric array, any shape).
/// @param opts  Optional Name-Value pairs (`"MelStyle"`: `"oshaughnessy"` default or `"slaney"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Same-shape array of frequencies in Hertz preserving `SINGLE`/`DOUBLE` class.
/// @see hz2mel, bark2hz, erb2hz
[[nodiscard]] NUMKIT_AUDIO_API Value mel2hz(const Value &mel, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Convert frequency in Hertz to the Bark critical-band scale (Traunmüller 1990).
///
/// Computes \f$ z_0 = \frac{26.81 f}{1960 + f} - 0.53 \f$ elementwise with Traunmüller's
/// low- and high-frequency band-edge corrections (\f$ z = z_0 + 0.15(2 - z_0) \f$ for
/// \f$ z_0 < 2 \f$, and \f$ z = z_0 + 0.22(z_0 - 20.1) \f$ for \f$ z_0 > 20.1 \f$).
///
/// @param hz  Input frequency array in Hertz (real numeric array, any shape).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Same-shape `DOUBLE` array of Bark-scale values.
/// @see bark2hz, hz2mel, hz2erb
[[nodiscard]] NUMKIT_AUDIO_API Value hz2bark(const Value &hz, keel::Allocator *mr = nullptr);

/// @brief Convert Bark critical-band values back to linear Hertz (Traunmüller 1990).
///
/// Inverts @ref hz2bark elementwise, including the low-band (\f$ z < 2 \f$) and
/// high-band (\f$ z > 20.1 \f$) piecewise corrections, preserving array dimensions.
///
/// @param bark  Input Bark-scale frequency array (real numeric array, any shape).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Same-shape `DOUBLE` array of frequencies in Hertz.
/// @see hz2bark, mel2hz, erb2hz
[[nodiscard]] NUMKIT_AUDIO_API Value bark2hz(const Value &bark, keel::Allocator *mr = nullptr);

/// @brief Convert frequency in Hertz to the Equivalent Rectangular Bandwidth (ERB-rate) scale.
///
/// Evaluates the Glasberg & Moore (1990) cam scale \f$ E = 21.4 \log_{10}(1 + 0.00437 f) \f$
/// elementwise while preserving input shape.
///
/// @param hz  Input frequency array in Hertz (real numeric array, any shape).
/// @param mr  Memory resource for output allocation (`nullptr` for process default).
/// @return    Same-shape `DOUBLE` array of ERB-rate values.
/// @see erb2hz, hz2mel, hz2bark, gtcc
[[nodiscard]] NUMKIT_AUDIO_API Value hz2erb(const Value &hz, keel::Allocator *mr = nullptr);

/// @brief Convert ERB-rate values back to linear Hertz (Glasberg & Moore 1990).
///
/// Computes \f$ f = \frac{10^{E / 21.4} - 1}{0.00437} \f$ elementwise, inverting @ref hz2erb
/// while preserving array dimensions.
///
/// @param erb  Input ERB-rate array (real numeric array, any shape).
/// @param mr   Memory resource for output allocation (`nullptr` for process default).
/// @return     Same-shape `DOUBLE` array of frequencies in Hertz.
/// @see hz2erb, mel2hz, bark2hz
[[nodiscard]] NUMKIT_AUDIO_API Value erb2hz(const Value &erb, keel::Allocator *mr = nullptr);

/// @brief Convert loudness level in phon to loudness in sone.
///
/// By default (when \p standard is unset or not `"ISO 532-2"`), applies the ISO 532-1
/// piecewise power law anchored at 40 phon = 1 sone. Passing `"ISO 532-2"` selects ISO 532-2
/// Table 5 PCHIP interpolation with linear tail extrapolation above 120 phon.
///
/// @code
/// Value s1 = numkit::audio::phon2sone(Value::scalar(60.0));
/// Value s2 = numkit::audio::phon2sone(Value::scalar(40.0), Value::fromString("ISO 532-2"));
/// @endcode
///
/// @param phon      Loudness-level array in phon (real numeric array, any shape).
/// @param standard  Optional standard selector string/char (`"ISO 532-1"` default or `"ISO 532-2"`).
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Same-shape `DOUBLE` array of loudness values in sone.
/// @see sone2phon
[[nodiscard]] NUMKIT_AUDIO_API Value phon2sone(const Value &phon, const Value &standard = Value(), keel::Allocator *mr = nullptr);

/// @brief Convert loudness in sone back to loudness level in phon.
///
/// Exact inverse of @ref phon2sone using ISO 532-1 (default) or ISO 532-2 Table 5
/// monotone interpolation with bisection when \p standard is `"ISO 532-2"`.
///
/// @param sone      Loudness array in sone (real numeric array, any shape).
/// @param standard  Optional standard selector string/char (`"ISO 532-1"` default or `"ISO 532-2"`).
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Same-shape `DOUBLE` array of loudness-level values in phon.
/// @see phon2sone
[[nodiscard]] NUMKIT_AUDIO_API Value sone2phon(const Value &sone, const Value &standard = Value(), keel::Allocator *mr = nullptr);

// ── Spectral shape descriptors ────────────────────────────────────────────────

/// @brief Compute spectral centroid (power-weighted center frequency) per frame and channel.
///
/// Evaluates \f$ C = \frac{\sum_k f_k X_k}{\sum_k X_k} \f$ in Hertz over two input forms:
/// - **Time-domain `(x, fs)`:** \p f is a scalar sample rate in Hz and \p x is a finite real
///   2-D `Samples × Channels` (`Samples >= 2`) `SINGLE` or `DOUBLE` signal; computes an internal
///   rectangular-window STFT (`round(0.03 * fs)` window, `round(0.02 * fs)` overlap,
///   `FFTLength = winLen`, `Range = [0, floor(fs/2)]`).
/// - **Frequency-domain `(X, F)`:** \p f is an `M`-element frequency vector in Hz and \p x is an
///   `M × NumFrames × NumChannels` spectrum.
///
/// Supported Name-Value pairs in \p opts (time-domain form): `"Window"`, `"OverlapLength"`,
/// `"FFTLength"`, `"Range"` (`[loHz, hiHz]`).
///
/// @code
/// Value fs = Value::scalar(8000.0);
/// Value c  = numkit::audio::spectralCentroid(sig, fs, {Value::fromString("FFTLength"), Value::scalar(512.0)});
/// @endcode
///
/// @param x     Real time-domain signal (`Samples × Channels`) or spectrum (`M × NumFrames × Channels`).
/// @param f     Scalar sample rate in Hz or `M`-element frequency vector in Hz.
/// @param opts  Optional Name-Value pairs configuring the internal STFT (`"Window"`, `"OverlapLength"`, `"FFTLength"`, `"Range"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `NumFrames × NumChannels` matrix in Hz preserving `SINGLE`/`DOUBLE` precision.
/// @throws numkit::Error  On invalid signal dtype/shape (`invalidType`, `expectedReal`, `expectedFinite`),
///                        bad STFT options, or mismatched frequency vector length (`BadFrequencyVector`).
/// @see spectralSpread, spectralRolloffPoint, spectralKurtosis, spectralSkewness
[[nodiscard]] NUMKIT_AUDIO_API Value spectralCentroid(const Value &x, const Value &f, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Compute spectral spread (power-weighted standard deviation around @ref spectralCentroid).
///
/// Evaluates \f$ \sigma_f = \sqrt{\frac{\sum_k (f_k - C)^2 X_k}{\sum_k X_k}} \f$ per frame and
/// channel for either time-domain `(x, fs)` or frequency-domain `(X, F)` inputs, preserving
/// `SINGLE`/`DOUBLE` output class.
///
/// @param x     Real time-domain signal (`Samples × Channels`) or spectrum (`M × NumFrames × Channels`).
/// @param f     Scalar sample rate in Hz or `M`-element frequency vector in Hz.
/// @param opts  Optional STFT Name-Value pairs (`"Window"`, `"OverlapLength"`, `"FFTLength"`, `"Range"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `NumFrames × NumChannels` spectral spread matrix in Hz.
/// @throws numkit::Error  On invalid input dimensions/types (`invalidType`, `expectedFinite`) or bad STFT parameters.
/// @see spectralCentroid, spectralSkewness, spectralKurtosis
[[nodiscard]] NUMKIT_AUDIO_API Value spectralSpread(const Value &x, const Value &f, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Compute spectral rolloff frequency containing a target fraction of spectral energy.
///
/// Returns the lowest bin frequency \f$ f_k \f$ at which the cumulative spectrum exceeds
/// \f$ \tau \sum_j X_j \f$ (default \f$ \tau = 0.95 \f$). \p opts accepts an optional leading
/// scalar threshold \p threshold followed by Name-Value pairs (`"Threshold"`, `"Window"`,
/// `"OverlapLength"`, `"FFTLength"`, `"Range"`).
///
/// @param x     Real time-domain signal (`Samples × Channels`) or spectrum (`M × NumFrames × Channels`).
/// @param f     Scalar sample rate in Hz or `M`-element frequency vector in Hz.
/// @param opts  Optional positional threshold scalar and/or Name-Value options (`"Threshold"`, `"Window"`, `"OverlapLength"`, `"FFTLength"`, `"Range"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `NumFrames × NumChannels` rolloff frequency matrix in Hz (preserving `SINGLE`/`DOUBLE`).
/// @throws numkit::Error  On invalid signal/spectrum types (`invalidType`, `expectedFinite`) or invalid STFT/option arguments.
/// @see spectralCentroid, spectralDecrease, spectralSlope
[[nodiscard]] NUMKIT_AUDIO_API Value spectralRolloffPoint(const Value &x, const Value &f, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Compute spectral decrease (average spectral slope relative to the first bin).
///
/// Evaluates \f$ D = \frac{\sum_{k=2}^{M} (X_k - X_1) / (k - 1)}{\sum_{k=2}^{M} X_k} \f$
/// per frame and channel over time-domain `(x, fs)` or frequency-domain `(X, F)` inputs.
///
/// @param x     Real time-domain signal (`Samples × Channels`) or spectrum (`M × NumFrames × Channels`).
/// @param f     Scalar sample rate in Hz or `M`-element frequency vector in Hz.
/// @param opts  Optional STFT Name-Value pairs (`"Window"`, `"OverlapLength"`, `"FFTLength"`, `"Range"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `NumFrames × NumChannels` dimensionless spectral decrease matrix (preserving `SINGLE`/`DOUBLE`).
/// @throws numkit::Error  On invalid input types/shapes or invalid STFT parameters.
/// @see spectralSlope, spectralRolloffPoint
[[nodiscard]] NUMKIT_AUDIO_API Value spectralDecrease(const Value &x, const Value &f, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Compute linear regression slope of spectral magnitude/power across frequency bins.
///
/// Fits an ordinary least-squares line to \f$ (f_k, X_k / \sum_j X_j) \f$ per frame and channel
/// over either time-domain `(x, fs)` or frequency-domain `(X, F)` inputs.
///
/// @param x     Real time-domain signal (`Samples × Channels`) or spectrum (`M × NumFrames × Channels`).
/// @param f     Scalar sample rate in Hz or `M`-element frequency vector in Hz.
/// @param opts  Optional STFT Name-Value pairs (`"Window"`, `"OverlapLength"`, `"FFTLength"`, `"Range"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `NumFrames × NumChannels` spectral slope matrix in \f$ \mathrm{Hz}^{-1} \f$.
/// @throws numkit::Error  On invalid input types/shapes (`BadFrequencyVector`, `insufficientSignalLength`) or bad STFT options.
/// @see spectralDecrease, spectralCentroid
[[nodiscard]] NUMKIT_AUDIO_API Value spectralSlope(const Value &x, const Value &f, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Compute frame-to-frame spectral flux (1-output form).
///
/// Evaluates the \f$ \ell_p \f$ norm (\f$ p \in \{1, 2\} \f$, default \f$ 2 \f$) of successive
/// normalized spectral differences. In frequency-domain `(X, F)` form, \p opts may start with an
/// optional `M × NumChannels` `previousSpectrum` column matrix and accept `"NormType"` (`1` or `2`),
/// `"SpectrumType"` (`"power"` default or `"magnitude"`), plus STFT Name-Value pairs (`"Window"`,
/// `"OverlapLength"`, `"FFTLength"`, `"Range"`) for time-domain inputs.
///
/// @code
/// auto [flux, lastSpec] = numkit::audio::spectralFlux<2>(X, F, {Value::fromString("NormType"), Value::scalar(1.0)});
/// @endcode
///
/// @param x     Real time-domain signal (`Samples × Channels`) or spectrum (`M × NumFrames × Channels`).
/// @param f     Finite nonnegative scalar sample rate in Hz or `M`-element frequency vector in Hz.
/// @param opts  Optional positional `previousSpectrum` (frequency-domain only) and/or Name-Value pairs (`"NormType"`, `"SpectrumType"`, STFT options).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `NumFrames × NumChannels` spectral flux matrix preserving `SINGLE`/`DOUBLE`.
/// @throws numkit::Error  On invalid `NormType`/`SpectrumType` (`normType`, `spectrumType`), passing `previousSpectrum`
///                        with time-domain input (`InvalidFluxSyntax`), or mismatched `previousSpectrum` dimensions (`BadInitialConditions`).
/// @see spectralCentroid, spectralCrest, spectralEntropy
[[nodiscard]] NUMKIT_AUDIO_API Value spectralFlux(const Value &x, const Value &f, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @overload
///
/// @param x     Real time-domain signal or spectrum matrix.
/// @param f     Finite nonnegative scalar sample rate or frequency vector.
/// @param opts  Optional `previousSpectrum` and/or Name-Value options.
/// @param outs  Output buffer receiving `flux` (`outs[0]`) and optionally the final normalized spectrum `fc` (`outs[1]`, `M × NumChannels`, frequency-domain input only).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @throws numkit::Error  Throws `numkit:spectralFlux:nargoutchk` when 2 outputs are requested for time-domain `(x, fs)` input.
NUMKIT_AUDIO_API void spectralFlux(const Value &x, const Value &f, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
///
/// @tparam N    Number of outputs (`2` returns `keel::Tuple<Value, Value>` holding `(flux, finalSpectrum)`).
/// @param x     Frequency-domain spectrum matrix (`M × NumFrames × Channels`).
/// @param f     Finite nonnegative `M`-element frequency vector in Hz.
/// @param opts  Optional positional `previousSpectrum` and/or Name-Value options.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Tuple `(flux, finalSpectrum)` where `finalSpectrum` has shape `M × NumChannels`.
/// @throws numkit::Error  Throws `numkit:spectralFlux:nargoutchk` if called with scalar time-domain \p f.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> spectralFlux(const Value &x, const Value &f, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{
    Value buf[N];
    spectralFlux(x, f, opts, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Compute spectral crest factor (peak-to-average spectral ratio) per frame and channel.
///
/// Evaluates \f$ \frac{\max_k X_k}{\frac{1}{M} \sum_{k=1}^M X_k} \f$ across bins for
/// time-domain `(x, fs)` or frequency-domain `(X, F)` inputs, preserving `SINGLE`/`DOUBLE`.
///
/// @param x     Real time-domain signal (`Samples × Channels`) or spectrum (`M × NumFrames × Channels`).
/// @param f     Scalar sample rate in Hz or `M`-element frequency vector in Hz.
/// @param opts  Optional STFT Name-Value pairs (`"Window"`, `"OverlapLength"`, `"FFTLength"`, `"Range"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `NumFrames × NumChannels` spectral crest matrix.
/// @throws numkit::Error  On invalid input types/shapes or bad STFT parameters.
/// @see spectralFlatness, spectralEntropy
[[nodiscard]] NUMKIT_AUDIO_API Value spectralCrest(const Value &x, const Value &f, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Compute normalized spectral Shannon entropy per frame and channel.
///
/// Evaluates \f$ H = -\frac{\sum_k p_k \log p_k}{\log M} \in [0, 1] \f$ where
/// \f$ p_k = X_k / \sum_j X_j \f$ for time-domain `(x, fs)` or frequency-domain `(X, F)` inputs.
///
/// @param x     Real time-domain signal (`Samples × Channels`) or spectrum (`M × NumFrames × Channels`).
/// @param f     Scalar sample rate in Hz or `M`-element frequency vector in Hz.
/// @param opts  Optional STFT Name-Value pairs (`"Window"`, `"OverlapLength"`, `"FFTLength"`, `"Range"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `NumFrames × NumChannels` normalized spectral entropy matrix in `[0, 1]`.
/// @throws numkit::Error  On invalid input types/shapes or bad STFT parameters.
/// @see spectralFlatness, spectralCrest
[[nodiscard]] NUMKIT_AUDIO_API Value spectralEntropy(const Value &x, const Value &f, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Compute spectral flatness (Wiener entropy: geometric mean over arithmetic mean).
///
/// Evaluates \f$ \frac{\exp(\frac{1}{M} \sum_k \ln X_k)}{\frac{1}{M} \sum_k X_k} \f$
/// per frame and channel over time-domain `(x, fs)` or frequency-domain `(X, F)` inputs.
///
/// @param x     Real time-domain signal (`Samples × Channels`) or spectrum (`M × NumFrames × Channels`).
/// @param f     Scalar sample rate in Hz or `M`-element frequency vector in Hz.
/// @param opts  Optional STFT Name-Value pairs (`"Window"`, `"OverlapLength"`, `"FFTLength"`, `"Range"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `NumFrames × NumChannels` spectral flatness matrix preserving `SINGLE`/`DOUBLE`.
/// @throws numkit::Error  On invalid input types/shapes or bad STFT parameters.
/// @see spectralEntropy, spectralCrest
[[nodiscard]] NUMKIT_AUDIO_API Value spectralFlatness(const Value &x, const Value &f, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Compute spectral kurtosis (fourth standardized central frequency moment).
///
/// Evaluates \f$ \frac{\sum_k (f_k - C)^4 X_k}{\sigma_f^4 \sum_k X_k} \f$ per frame and channel
/// over time-domain `(x, fs)` or frequency-domain `(X, F)` inputs.
///
/// @param x     Real time-domain signal (`Samples × Channels`) or spectrum (`M × NumFrames × Channels`).
/// @param f     Scalar sample rate in Hz or `M`-element frequency vector in Hz.
/// @param opts  Optional STFT Name-Value pairs (`"Window"`, `"OverlapLength"`, `"FFTLength"`, `"Range"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `NumFrames × NumChannels` spectral kurtosis matrix preserving `SINGLE`/`DOUBLE`.
/// @throws numkit::Error  On invalid input types/shapes or bad STFT parameters.
/// @see spectralSkewness, spectralSpread, spectralCentroid
[[nodiscard]] NUMKIT_AUDIO_API Value spectralKurtosis(const Value &x, const Value &f, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Compute spectral skewness (third standardized central frequency moment).
///
/// Evaluates \f$ \frac{\sum_k (f_k - C)^3 X_k}{\sigma_f^3 \sum_k X_k} \f$ per frame and channel
/// over time-domain `(x, fs)` or frequency-domain `(X, F)` inputs.
///
/// @param x     Real time-domain signal (`Samples × Channels`) or spectrum (`M × NumFrames × Channels`).
/// @param f     Scalar sample rate in Hz or `M`-element frequency vector in Hz.
/// @param opts  Optional STFT Name-Value pairs (`"Window"`, `"OverlapLength"`, `"FFTLength"`, `"Range"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `NumFrames × NumChannels` spectral skewness matrix preserving `SINGLE`/`DOUBLE`.
/// @throws numkit::Error  On invalid input types/shapes or bad STFT parameters.
/// @see spectralKurtosis, spectralSpread, spectralCentroid
[[nodiscard]] NUMKIT_AUDIO_API Value spectralSkewness(const Value &x, const Value &f, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

// ── Mel spectrogram & delta ───────────────────────────────────────────────────

/// @brief Compute mel-band spectrogram (`S`) with configurable mel scale and filterbank options.
///
/// Applies a periodic Hamming window by default (`round(0.03 * fs)` samples, `round(0.02 * fs)` overlap,
/// `FFTLength = winLen`) and integrates spectrum bins over `[0, fs/2]` across triangular mel filters.
///
/// @code
/// auto [S, F, T] = numkit::audio::melSpectrogram<3>(sig, Value::scalar(16000.0), {Value::scalar(40.0)});
/// @endcode
///
/// @param x     Real audio signal (`Samples × Channels` or row vector).
/// @param fs    Finite positive sample rate in Hz (scalar).
/// @param opts  Optional leading positional `numBands` and/or Name-Value pairs (`"Window"`, `"OverlapLength"`, `"FFTLength"`, `"NumBands"`, `"MelStyle"`, `"SpectrumType"`, `"ApplyLog"`, `"FilterBankNormalization"`, `"FilterBankDesignDomain"`, `"FrequencyRange"`, `"WindowNormalization"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `numBands × NumFrames` (or `× NumChannels`) mel-band spectrogram `S` preserving `SINGLE`/`DOUBLE`.
/// @throws numkit::Error  On non-positive/non-finite \p fs (`expectedPositive`) or invalid options.
/// @see mfcc, hz2mel, audioDelta
[[nodiscard]] NUMKIT_AUDIO_API Value melSpectrogram(const Value &x, const Value &fs, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @overload
///
/// @param x     Real audio signal (`Samples × Channels` or row vector).
/// @param fs    Finite positive sample rate in Hz.
/// @param opts  Optional positional `numBands` and/or Name-Value pairs.
/// @param outs  Output slice filled up to its length (`S`, `F`, `T`): `S` (`numBands × NumFrames × Channels`),
///              `F` (`1 × numBands` band centers in Hz), `T` (`NumFrames × 1` frame centers in s).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_AUDIO_API void melSpectrogram(const Value &x, const Value &fs, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
///
/// @tparam N    Number of outputs (`2` returns `(S, F)`; `3` returns `(S, F, T)`).
/// @param x     Real audio signal (`Samples × Channels` or row vector).
/// @param fs    Finite positive sample rate in Hz.
/// @param opts  Optional positional `numBands` and/or Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `keel::Tuple` containing `(S, F)` or `(S, F, T)`.
template <keel::usize N> requires (N == 2u || N == 3u)
[[nodiscard]] inline ValueOut<N> melSpectrogram(const Value &x, const Value &fs, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{
    Value buf[N];
    melSpectrogram(x, fs, opts, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Compute locally smoothed first time derivative along columns via delta-regression filter.
///
/// Evaluates \f$ \Delta x[n] = \frac{\sum_{k=1}^{M} k (x[n+k] - x[n-k])}{2 \sum_{k=1}^{M} k^2} \f$
/// where \f$ M = (L - 1) / 2 \f$ and \f$ L = \text{windowLength} \f$ (odd integer \f$ \ge 3 \f$, default `9`).
/// Preserves `SINGLE`/`DOUBLE` output class.
///
/// @param x                 Real feature matrix (`TimeSteps × Channels`, `SINGLE` or `DOUBLE`).
/// @param windowLength      Optional odd integer window length >= 3 (unset defaults to `9`).
/// @param initialCondition  Optional `(windowLength - 1) × Channels` (or `(windowLength - 1) × 1`) filter state for streaming (`[]` or unset = zero-padded).
/// @param mr                Memory resource for output allocation (`nullptr` for process default).
/// @return                  Same-shape delta matrix preserving `SINGLE`/`DOUBLE`.
/// @throws numkit::Error    On even or `< 3` \p windowLength (`BadWin`), non-float/complex \p x (`invalidType`, `expectedReal`),
///                          or invalid \p initialCondition shape (`BadInitialConditions`).
/// @see mfcc, gtcc, melSpectrogram
[[nodiscard]] NUMKIT_AUDIO_API Value audioDelta(const Value &x, const Value &windowLength = Value(), const Value &initialCondition = Value(), keel::Allocator *mr = nullptr);

/// @overload
///
/// @param x                 Real feature matrix (`TimeSteps × Channels`).
/// @param windowLength      Optional odd integer window length >= 3 (unset defaults to `9`).
/// @param initialCondition  Optional filter state matrix.
/// @param outs              Output slice receiving `delta` (`outs[0]`) and optionally `finalCondition` (`outs[1]`, `(windowLength - 1) × Channels`).
/// @param mr                Memory resource for output allocation (`nullptr` for process default).
NUMKIT_AUDIO_API void audioDelta(const Value &x, const Value &windowLength, const Value &initialCondition, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
///
/// @tparam N                Number of outputs (`2` returns `(delta, finalCondition)`).
/// @param x                 Real feature matrix (`TimeSteps × Channels`).
/// @param windowLength      Optional odd integer window length >= 3 (unset defaults to `9`).
/// @param initialCondition  Optional filter state matrix.
/// @param mr                Memory resource for output allocation (`nullptr` for process default).
/// @return                  Tuple `(delta, finalCondition)` where `finalCondition` has shape `(windowLength - 1) × Channels`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> audioDelta(const Value &x, const Value &windowLength = Value(), const Value &initialCondition = Value(), keel::Allocator *mr = nullptr)
{
    Value buf[N];
    audioDelta(x, windowLength, initialCondition, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

// ── Cepstral features ─────────────────────────────────────────────────────────

/// @brief Compute cepstral coefficients from a filterbank energy matrix via rectification and DCT-II.
///
/// Transforms `Bands × NumFrames` (or higher-dimensional paged `Bands × NumFrames × ...`) inputs
/// into `NumFrames × NumCoeffs` (preserving trailing page dimensions and `SINGLE`/`DOUBLE` dtype).
/// Supported Name-Value pairs in \p opts: `"NumCoeffs"` (integer > 1, default `13`) and
/// `"Rectification"` (`"log"` default, `"cubic-root"`, or `"none"`).
///
/// @param S     Real `SINGLE`/`DOUBLE` filterbank energy matrix (`Bands × NumFrames × ...`).
/// @param opts  Optional Name-Value pairs (`"NumCoeffs"`, `"Rectification"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `NumFrames × NumCoeffs × ...` cepstral coefficient array.
/// @throws numkit::Error  On non-float/complex \p S (`invalidType`, `expectedReal`), negative \p S with
///                        `"log"`/`"cubic-root"` (`expectedNonnegative`), invalid `"NumCoeffs"` (`BadN`),
///                        or unrecognized option (`rectification`, `TooManyInputs`).
/// @see mfcc, gtcc, melSpectrogram
[[nodiscard]] NUMKIT_AUDIO_API Value cepstralCoefficients(const Value &S, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Compute Mel-Frequency Cepstral Coefficients (MFCC) from an audio signal.
///
/// Pipeline: periodic Hamming STFT (`0.03 * fs` window, `0.02 * fs` overlap) -> magnitude
/// spectrum -> Slaney bandwidth-normalized mel filterbank -> `cepstralCoefficients` ->
/// optional unwindowed log frame energy (`"LogEnergy"`).
///
/// @code
/// auto [coeffs, delta, deltaDelta] = numkit::audio::mfcc<3>(sig, Value::scalar(16000.0));
/// @endcode
///
/// @param x     Real audio signal (`Samples × Channels` or row vector).
/// @param fs    Finite positive sample rate in Hz (scalar).
/// @param opts  Optional leading positional `numCoeffs` and/or Name-Value pairs (`"Window"`, `"OverlapLength"`, `"FFTLength"`, `"NumCoeffs"`, `"LogEnergy"`, `"Rectification"`, `"DeltaWindowLength"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `NumFrames × NumCols` (or `× NumChannels`) MFCC array preserving `SINGLE`/`DOUBLE`.
/// @throws numkit::Error  On non-positive/non-finite \p fs (`expectedPositive`) or invalid options.
/// @see gtcc, cepstralCoefficients, melSpectrogram, audioDelta
[[nodiscard]] NUMKIT_AUDIO_API Value mfcc(const Value &x, const Value &fs, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @overload
///
/// @param x     Real audio signal (`Samples × Channels` or row vector).
/// @param fs    Finite positive sample rate in Hz (scalar).
/// @param opts  Optional positional `numCoeffs` and/or Name-Value pairs.
/// @param outs  Output slice receiving `coeffs`, optional `delta`, `deltaDelta`, and frame end locations `loc` (`NumFrames × 1`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_AUDIO_API void mfcc(const Value &x, const Value &fs, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
///
/// @tparam N    Number of outputs (`2`, `3`, or `4`: `(coeffs, delta[, deltaDelta[, loc]])`).
/// @param x     Real audio signal (`Samples × Channels` or row vector).
/// @param fs    Finite positive sample rate in Hz (scalar).
/// @param opts  Optional positional `numCoeffs` and/or Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `keel::Tuple` containing 2, 3, or 4 output arrays.
template <keel::usize N> requires (N == 2u || N == 3u || N == 4u)
[[nodiscard]] inline ValueOut<N> mfcc(const Value &x, const Value &fs, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{
    Value buf[N];
    mfcc(x, fs, opts, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Compute Gammatone Cepstral Coefficients (GTCC) from an audio signal.
///
/// Uses an ERB-spaced 4-stage cascaded Patterson-Holdsworth gammatone filterbank (Slaney 1993)
/// over `"FrequencyRange"` (default `[50 Hz, fs/2]`) in frequency or time domain (`"FilterDomain"`).
///
/// @param x     Real audio signal (`Samples × Channels` or row vector).
/// @param fs    Finite positive sample rate in Hz (scalar).
/// @param opts  Optional leading positional `numCoeffs` and/or Name-Value pairs (`"Window"`, `"OverlapLength"`, `"FFTLength"`, `"NumCoeffs"`, `"LogEnergy"`, `"Rectification"`, `"DeltaWindowLength"`, `"FrequencyRange"`, `"FilterDomain"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `NumFrames × NumCols` (or `× NumChannels`) GTCC array preserving `SINGLE`/`DOUBLE`.
/// @throws numkit::Error  On non-positive/non-finite \p fs (`expectedPositive`) or invalid options.
/// @see mfcc, cepstralCoefficients, hz2erb, audioDelta
[[nodiscard]] NUMKIT_AUDIO_API Value gtcc(const Value &x, const Value &fs, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @overload
///
/// @param x     Real audio signal (`Samples × Channels` or row vector).
/// @param fs    Finite positive sample rate in Hz (scalar).
/// @param opts  Optional positional `numCoeffs` and/or Name-Value pairs.
/// @param outs  Output slice receiving `coeffs`, optional `delta`, `deltaDelta`, and frame end locations `loc` (`NumFrames × 1`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_AUDIO_API void gtcc(const Value &x, const Value &fs, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
///
/// @tparam N    Number of outputs (`2`, `3`, or `4`: `(coeffs, delta[, deltaDelta[, loc]])`).
/// @param x     Real audio signal (`Samples × Channels` or row vector).
/// @param fs    Finite positive sample rate in Hz (scalar).
/// @param opts  Optional positional `numCoeffs` and/or Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `keel::Tuple` containing 2, 3, or 4 output arrays.
template <keel::usize N> requires (N == 2u || N == 3u || N == 4u)
[[nodiscard]] inline ValueOut<N> gtcc(const Value &x, const Value &fs, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{
    Value buf[N];
    gtcc(x, fs, opts, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

// ── Pitch & harmonics ─────────────────────────────────────────────────────────

/// @brief Estimate fundamental frequency (`f0`) per frame and channel of an audio signal.
///
/// Segments \p x into frames (`round(0.052 * fs)` window, `round(0.042 * fs)` overlap by default)
/// and searches for pitch within `[50, 400]` Hz by default. Supported Name-Value pairs in \p opts:
/// `"Method"` (`"NCF"`, `"CEP"`, `"PEF"`, `"LHS"`, `"SRH"`), `"Range"`, `"WindowLength"`,
/// `"OverlapLength"`, and `"MedianFilterLength"`.
///
/// @code
/// Value f0 = numkit::audio::pitch(sig, Value::scalar(8000.0),
///                                 {Value::fromString("Method"), Value::fromString("CEP"),
///                                  Value::fromString("Range"), Value{60.0, 500.0}});
/// @endcode
///
/// @param x     Real audio signal (`Samples × Channels` or row vector).
/// @param fs    Finite positive sample rate in Hz (scalar).
/// @param opts  Optional Name-Value pairs (`"Method"`, `"Range"`, `"WindowLength"`, `"OverlapLength"`, `"MedianFilterLength"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `NumFrames × NumChannels` `DOUBLE` matrix of estimated fundamental frequencies in Hz.
/// @throws numkit::Error  On invalid \p fs (`expectedPositive`) or malformed options (`BadRange`, etc.).
/// @see harmonicRatio, cepstralCoefficients
[[nodiscard]] NUMKIT_AUDIO_API Value pitch(const Value &x, const Value &fs, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @overload
///
/// @param x     Real audio signal (`Samples × Channels` or row vector).
/// @param fs    Finite positive sample rate in Hz (scalar).
/// @param opts  Optional Name-Value pairs.
/// @param outs  Output slice receiving `f0` (`NumFrames × NumChannels`) and optionally `loc` (`NumFrames × 1`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
NUMKIT_AUDIO_API void pitch(const Value &x, const Value &fs, keel::ArrayRef<Value> opts, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
///
/// @tparam N    Number of outputs (`2` returns `(f0, loc)`).
/// @param x     Real audio signal (`Samples × Channels` or row vector).
/// @param fs    Finite positive sample rate in Hz (scalar).
/// @param opts  Optional Name-Value pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `keel::Tuple` containing `(f0, loc)`.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> pitch(const Value &x, const Value &fs, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr)
{
    Value buf[N];
    pitch(x, fs, opts, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Compute per-frame harmonic-to-total-energy ratio of an audio signal.
///
/// Segments \p x into `0.03 * fs` frames (`0.02 * fs` overlap by default) and computes the
/// normalized autocorrelation peak in `[0, 1]` per frame and channel.
///
/// @param x     Real audio signal (`Samples × Channels` or row vector).
/// @param fs    Finite positive sample rate in Hz (scalar).
/// @param opts  Optional Name-Value pairs (`"Window"`, `"OverlapLength"`).
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      `NumFrames × NumChannels` harmonic ratio matrix preserving `SINGLE`/`DOUBLE`.
/// @throws numkit::Error  On non-positive or non-finite \p fs (`expectedPositive`) or invalid options.
/// @see pitch, spectralFlatness
[[nodiscard]] NUMKIT_AUDIO_API Value harmonicRatio(const Value &x, const Value &fs, keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

// ── Audio & MIDI file I/O ─────────────────────────────────────────────────────

/// @brief Read waveform samples (and optional sample rate) from an audio file.
///
/// Supports WAV, FLAC, MP3, AIFF, and AU containers. Paths are resolved via \p fs (or
/// `FsContext::defaultNative()` when `fs == nullptr`). Sample ranges use 1-based inclusive
/// frame indices `[startFrame, endFrame]` (`Inf` accepted for `endFrame`); \p dataType
/// selects normalized `[-1, 1]` `"double"` (default) or native container sample type `"native"`.
///
/// @code
/// auto [y, sr] = numkit::audio::audioread<2>(Value::fromString("tone.wav"));
/// @endcode
///
/// @param filename       Char/string path to the input audio file.
/// @param samplesOrType  Optional `[start, end]` sample range, `[]`, or `"double"`/`"native"` type string.
/// @param dataType       Optional `"double"` or `"native"` selector when \p samplesOrType gives a frame range.
/// @param fs             Filesystem session context (`nullptr` resolves through `FsContext::defaultNative()`).
/// @param mr             Memory resource for output allocation (`nullptr` for process default).
/// @return               `Frames × Channels` audio sample matrix (`DOUBLE` or native container type).
/// @throws numkit::Error  On invalid path/range (`type`, `samples`), missing file (`fileNotFound`),
///                        unsupported container (`unsupportedFormat`), or decode failure (`decode`).
/// @see audiowrite, audioinfo
[[nodiscard]] NUMKIT_AUDIO_API Value audioread(const Value &filename, const Value &samplesOrType = Value(), const Value &dataType = Value(), const FsContext *fs = nullptr, keel::Allocator *mr = nullptr);

/// @overload
///
/// @param filename       Char/string path to the input audio file.
/// @param samplesOrType  Optional frame range or data-type string.
/// @param dataType       Optional `"double"`/`"native"` selector.
/// @param fs             Filesystem session context (`nullptr` for `FsContext::defaultNative()`).
/// @param outs           Output slice receiving `y` (`outs[0]`, `Frames × Channels`) and optionally scalar sample rate `Fs` (`outs[1]`, Hz).
/// @param mr             Memory resource for output allocation (`nullptr` for process default).
NUMKIT_AUDIO_API void audioread(const Value &filename, const Value &samplesOrType, const Value &dataType, const FsContext *fs, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
///
/// @tparam N             Number of outputs (`2` returns `(y, fs)` as `keel::Tuple<Value, Value>`).
/// @param filename       Char/string path to the input audio file.
/// @param samplesOrType  Optional frame range or data-type string.
/// @param dataType       Optional `"double"`/`"native"` selector.
/// @param fs             Filesystem session context (`nullptr` for `FsContext::defaultNative()`).
/// @param mr             Memory resource for output allocation (`nullptr` for process default).
/// @return               Tuple `(y, fs)` with decoded sample matrix and scalar sample rate in Hz.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> audioread(const Value &filename, const Value &samplesOrType = Value(), const Value &dataType = Value(), const FsContext *fs = nullptr, keel::Allocator *mr = nullptr)
{
    Value buf[N];
    audioread(filename, samplesOrType, dataType, fs, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Encode and write an audio matrix (`Frames × Channels`) to an audio file.
///
/// Target format is inferred from the filename extension (`"wav"`/`"wave"` default, `"aiff"`/`"aif"`/`"aifc"`,
/// `"au"`/`"snd"`). Supported Name-Value pairs in \p opts: `"BitsPerSample"` (`8`, `16` default, `24`, `32`, `64`),
/// `"Title"`, `"Artist"`, and `"Comment"`.
///
/// @param filename    Destination file path (resolved via \p fs or `FsContext::defaultNative()`).
/// @param y           Non-empty numeric `Frames × Channels` waveform matrix.
/// @param sampleRate  Finite positive scalar sample rate in Hz.
/// @param opts        Optional Name-Value pairs (`"BitsPerSample"`, `"Title"`, `"Artist"`, `"Comment"`).
/// @param fs          Filesystem session context (`nullptr` for `FsContext::defaultNative()`).
/// @param mr          Memory resource for scratch allocations (`nullptr` for process default).
/// @throws numkit::Error  On invalid inputs (`type`, `data`, `sampleRate`, `bitsPerSample`, `empty`),
///                        unsupported format (`unsupportedFormat`), or encoding/write failure (`encode`, `fs`).
/// @see audioread, audioinfo
NUMKIT_AUDIO_API void audiowrite(const Value &filename, const Value &y, const Value &sampleRate, keel::ArrayRef<Value> opts = {}, const FsContext *fs = nullptr, keel::Allocator *mr = nullptr);

/// @brief Inspect audio file header and metadata without decoding sample payloads.
///
/// @param filename  Char/string path to a supported audio file (WAV, FLAC, MP3, AIFF, AU).
/// @param fs        Filesystem session context (`nullptr` for `FsContext::defaultNative()`).
/// @param mr        Memory resource for output struct allocation (`nullptr` for process default).
/// @return          Scalar struct containing fields `Filename`, `CompressionMethod`, `NumChannels`,
///                  `SampleRate`, `TotalSamples`, `Duration`, `BitsPerSample`, `BitRate`,
///                  `Title`, `Artist`, and `Comment`.
/// @throws numkit::Error  On invalid path (`type`), missing file (`fileNotFound`), unsupported container
///                        (`unsupportedFormat`), or corrupt header (`header`).
/// @see audioread, audiowrite
[[nodiscard]] NUMKIT_AUDIO_API Value audioinfo(const Value &filename, const FsContext *fs = nullptr, keel::Allocator *mr = nullptr);

/// @brief Read note events (and optional container metadata) from a Standard MIDI File.
///
/// @param filename  Char/string path to a Standard MIDI File (SMF format 0/1/2).
/// @param fs        Filesystem session context (`nullptr` for `FsContext::defaultNative()`).
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          `NumNotes × 6` `DOUBLE` matrix with columns `[Track, Channel, Note, Velocity, StartSec, EndSec]`
///                  (1-based `Track` and `Channel`, times in seconds).
/// @throws numkit::Error  On missing file (`fileNotFound`) or invalid/unsupported MIDI stream (`midi`).
/// @see midiwrite, midiinfo
[[nodiscard]] NUMKIT_AUDIO_API Value midiread(const Value &filename, const FsContext *fs = nullptr, keel::Allocator *mr = nullptr);

/// @overload
///
/// @param filename  Char/string path to the Standard MIDI File.
/// @param fs        Filesystem session context (`nullptr` for `FsContext::defaultNative()`).
/// @param outs      Output slice receiving the `NumNotes × 6` note matrix (`outs[0]`) and optionally the metadata struct (`outs[1]`, see @ref midiinfo).
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
NUMKIT_AUDIO_API void midiread(const Value &filename, const FsContext *fs, keel::MutArrayRef<Value> outs, keel::Allocator *mr = nullptr);

/// @overload
///
/// @tparam N        Number of outputs (`2` returns `(notes, info)` as `keel::Tuple<Value, Value>`).
/// @param filename  Char/string path to the Standard MIDI File.
/// @param fs        Filesystem session context (`nullptr` for `FsContext::defaultNative()`).
/// @param mr        Memory resource for output allocation (`nullptr` for process default).
/// @return          Tuple `(notes, info)` with the `NumNotes × 6` note matrix and MIDI metadata struct.
template <keel::usize N> requires (N == 2u)
[[nodiscard]] inline ValueOut<N> midiread(const Value &filename, const FsContext *fs = nullptr, keel::Allocator *mr = nullptr)
{
    Value buf[N];
    midiread(filename, fs, keel::MutArrayRef<Value>(buf, N), mr);
    return moveValueOut<N>(buf);
}

/// @brief Encode a note-event matrix into a Standard MIDI File (SMF).
///
/// @param filename  Destination MIDI file path (resolved via \p fs or `FsContext::defaultNative()`).
/// @param notes     Non-empty `NumNotes × 5..6` matrix `[Track, Channel, Note, Velocity, StartSec (, EndSec)]`
///                  (1-based `Track` and `Channel`; missing `EndSec` defaults to `StartSec + 0.5` s).
/// @param tpqn      Optional ticks-per-quarter-note integer in `[1, 65535]` (unset/`[]` defaults to `480`).
/// @param tempo     Optional finite positive tempo in BPM (unset/`[]` defaults to `120.0`).
/// @param fs        Filesystem session context (`nullptr` for `FsContext::defaultNative()`).
/// @param mr        Unused/reserved memory resource pointer (`nullptr` for default).
/// @throws numkit::Error  On bad \p notes dimensions (`dims`), invalid \p tpqn/`tempo` (`tpqn`, `tempo`), or encode/FS error.
/// @see midiread, midiinfo
NUMKIT_AUDIO_API void midiwrite(const Value &filename, const Value &notes, const Value &tpqn = Value(), const Value &tempo = Value(), const FsContext *fs = nullptr, keel::Allocator *mr = nullptr);

/// @brief Inspect metadata of a Standard MIDI File without decoding individual notes.
///
/// @param filename  Char/string path to the Standard MIDI File.
/// @param fs        Filesystem session context (`nullptr` for `FsContext::defaultNative()`).
/// @param mr        Memory resource for output struct allocation (`nullptr` for process default).
/// @return          Scalar struct containing fields `Format`, `NumTracks`, `TicksPerQuarterNote`,
///                  `InitialTempoBpm`, `Duration`, `TotalNotes`, and `TrackName`.
/// @throws numkit::Error  On missing file (`fileNotFound`) or invalid/unsupported MIDI stream (`midi`).
/// @see midiread, midiwrite
[[nodiscard]] NUMKIT_AUDIO_API Value midiinfo(const Value &filename, const FsContext *fs = nullptr, keel::Allocator *mr = nullptr);

/// @brief Create a MIDI control state descriptor with quantized initial values.
///
/// Accepts optional positional `controlNumbers` and `initialValues`, followed by Name-Value
/// pairs `"OutputMode"` (`"normalized"` default or `"rawmidi"`) and optional `"MIDIDevice"`.
///
/// @param opts  Optional positional `controlNumbers`, `initialValues`, and Name-Value pairs (`"OutputMode"`, `"MIDIDevice"`).
/// @param mr    Memory resource for output struct allocation (`nullptr` for process default).
/// @return      MIDI control descriptor struct consumable by @ref midiread.
/// @see midiread, midiwrite, midiinfo
[[nodiscard]] NUMKIT_AUDIO_API Value midicontrols(keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Query available audio input and output devices for live streaming.
///
/// Supports `audiodevinfo()`, `audiodevinfo(IO)`, `audiodevinfo(IO, ID)`,
/// `audiodevinfo(IO, name)`, `audiodevinfo(IO, ID, Fs, nBits, nChans)`, and
/// optional trailing `"Driver", name` Name-Value pair (`"Auto"`, `"WASAPI"`,
/// `"ASIO"`, `"ALSA"`, `"JACK"`, `"WebAudio"`, `"Dummy"`).
///
/// @param opts  Optional positional arguments (`IO`, `ID`/`name`, `Fs`, `nBits`, `nChans`)
///              and trailing `"Driver", name` Name-Value pair.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Device info struct (`input`/`output` arrays), count scalar, device name,
///              numeric device ID, or logical support flag depending on overload form.
[[nodiscard]] NUMKIT_AUDIO_API Value audiodevinfo(keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @brief Construct a real-time audio capture handle object backed by `keel::audiodevice`.
///
/// Accepts optional leading positional `SampleRate` and `SamplesPerFrame`, followed by
/// Name-Value pairs including `"SampleRate"`, `"SamplesPerFrame"`, `"NumChannels"`,
/// `"Device"`, `"Driver"`, `"BitDepth"`, `"OutputDataType"`, `"ChannelMappingSource"`,
/// `"ChannelMapping"`, and `"Loopback"`.
///
/// @param opts  Optional leading `SampleRate`, `SamplesPerFrame`, and Name-Value property pairs.
/// @param mr    Memory resource for output allocation (`nullptr` for process default).
/// @return      Handle object (`audioDeviceReader`) supporting `reader()`, `[x, ov] = reader()`,
///              `step`, `read`, `setup`, `release`, `reset`, `isLocked`, `getAudioDevices`, `info`, `delete`, and `isvalid`.
[[nodiscard]] NUMKIT_AUDIO_API Value audioDeviceReader(keel::ArrayRef<Value> opts = {}, keel::Allocator *mr = nullptr);

/// @}
} // namespace numkit::audio
