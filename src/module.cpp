// src/module.cpp
//
// Registration table and dynamic plugin entry point for numkit_audio.

#include "audio_device_internal.hpp"

#include <keel/ref.h>

#include <numkit/audio.hpp>
#include <numkit/sys/bind.hpp>
#include <numkit/sys/plugin.hpp>

namespace numkit::audio {

namespace {

using sys::entry;
using sys::entryMulti;
using sys::entryMultiFs;
using sys::entryMultiOpts;

constexpr BuiltinEntry kAudioBuiltins[] = {
    entry<"hz2mel",  &hz2mel>(),
    entry<"mel2hz",  &mel2hz>(),
    entry<"hz2bark", &hz2bark>(),
    entry<"bark2hz", &bark2hz>(),
    entry<"hz2erb",  &hz2erb>(),
    entry<"erb2hz",  &erb2hz>(),
    entry<"phon2sone", &phon2sone, 1u>(),
    entry<"sone2phon", &sone2phon, 1u>(),

    entry<"spectralCentroid",     &spectralCentroid>(),
    entry<"spectralSpread",       &spectralSpread>(),
    entry<"spectralRolloffPoint", &spectralRolloffPoint>(),
    entry<"spectralDecrease",     &spectralDecrease>(),
    entry<"spectralSlope",        &spectralSlope>(),
    entryMultiOpts<"spectralFlux", 2u, 2u, &spectralFlux>(),
    entry<"spectralCrest",        &spectralCrest>(),
    entry<"spectralEntropy",      &spectralEntropy>(),
    entry<"spectralFlatness",     &spectralFlatness>(),
    entry<"spectralKurtosis",     &spectralKurtosis>(),
    entry<"spectralSkewness",     &spectralSkewness>(),

    entryMultiOpts<"melSpectrogram", 2u, 3u, &melSpectrogram>(),
    entryMulti<"audioDelta",     1u, 3u, 2u, &audioDelta>(),

    entry<"cepstralCoefficients", &cepstralCoefficients>(),
    entryMultiOpts<"mfcc", 2u, 4u, &mfcc>(),
    entryMultiOpts<"gtcc", 2u, 4u, &gtcc>(),

    entryMultiOpts<"pitch", 2u, 2u, &pitch>(),
    entry<"harmonicRatio", &harmonicRatio>(),

    entryMultiFs<"audioread", 1u, 3u, 2u, &audioread>(),
    entry<"audiowrite", &audiowrite>(),
    entry<"audioinfo",  &audioinfo>(),
    entry<"audiodevinfo", &audiodevinfo>(),
    entry<"audioDeviceReader", &audioDeviceReader>(),
    entryMultiFs<"midiread", 1u, 1u, 2u, &midiread>(),
    entry<"midiwrite", &midiwrite, 2u>(),
    entry<"midiinfo",  &midiinfo>(),
    entry<"midicontrols", &midicontrols>(),
};

} // namespace

void install(PluginContext &ctx)
{
    ctx.registerClass(detail::makeAudioDeviceReaderClass());
    ctx.registerFunctions("audio", keel::ArrayRef<BuiltinEntry>(kAudioBuiltins));
}

} // namespace numkit::audio

#if !defined(NUMKIT_STATIC_PLUGIN)
extern "C" NUMKIT_PLUGIN_EXPORT keel::u32 numkit_plugin_abi_version() noexcept
{
    return NUMKIT_PLUGIN_ABI_VERSION;
}

extern "C" NUMKIT_PLUGIN_EXPORT bool numkit_plugin_init(numkit::PluginContext &ctx)
{
    if (ctx.abiVersion() != NUMKIT_PLUGIN_ABI_VERSION) {
        return false;
    }
    numkit::audio::install(ctx);
    return true;
}
#endif
