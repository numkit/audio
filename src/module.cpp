// src/module.cpp
//
// Registration table and dynamic plugin entry point for numkit_audio.

#include <keel/ref.h>

#include <numkit/audio.hpp>
#include <numkit/sys/bind.hpp>
#include <numkit/sys/plugin.hpp>

namespace numkit::audio {

namespace {

using sys::bind;
using sys::bindMulti;
using sys::bindMultiFs;
using sys::bindMultiOpts;

constexpr BuiltinEntry kAudioBuiltins[] = {
    {"hz2mel", &bind<&hz2mel, "hz2mel">},
    {"mel2hz", &bind<&mel2hz, "mel2hz">},
    {"hz2bark", &bind<&hz2bark, "hz2bark">},
    {"bark2hz", &bind<&bark2hz, "bark2hz">},
    {"hz2erb", &bind<&hz2erb, "hz2erb">},
    {"erb2hz", &bind<&erb2hz, "erb2hz">},
    {"phon2sone", &bind<&phon2sone, "phon2sone", 1u>},
    {"sone2phon", &bind<&sone2phon, "sone2phon", 1u>},

    {"spectralCentroid", &bind<&spectralCentroid, "spectralCentroid">},
    {"spectralSpread", &bind<&spectralSpread, "spectralSpread">},
    {"spectralRolloffPoint", &bind<&spectralRolloffPoint, "spectralRolloffPoint">},
    {"spectralDecrease", &bind<&spectralDecrease, "spectralDecrease">},
    {"spectralSlope", &bind<&spectralSlope, "spectralSlope">},
    {"spectralFlux", &bindMultiOpts<"spectralFlux", 2u, 2u, &spectralFlux>},
    {"spectralCrest", &bind<&spectralCrest, "spectralCrest">},
    {"spectralEntropy", &bind<&spectralEntropy, "spectralEntropy">},
    {"spectralFlatness", &bind<&spectralFlatness, "spectralFlatness">},
    {"spectralKurtosis", &bind<&spectralKurtosis, "spectralKurtosis">},
    {"spectralSkewness", &bind<&spectralSkewness, "spectralSkewness">},

    {"melSpectrogram", &bindMulti<"melSpectrogram", 2u, 3u, 3u, &melSpectrogram>},
    {"audioDelta", &bindMulti<"audioDelta", 1u, 3u, 2u, &audioDelta>},

    {"cepstralCoefficients", &bind<&cepstralCoefficients, "cepstralCoefficients">},
    {"mfcc", &bindMulti<"mfcc", 2u, 3u, 3u, &mfcc>},
    {"gtcc", &bindMulti<"gtcc", 2u, 3u, 3u, &gtcc>},

    {"pitch", &bind<&pitch, "pitch">},
    {"harmonicRatio", &bind<&harmonicRatio, "harmonicRatio">},

    {"audioread", &bindMultiFs<"audioread", 1u, 3u, 2u, &audioread>},
    {"audiowrite", &bind<&audiowrite, "audiowrite">},
    {"audioinfo", &bind<&audioinfo, "audioinfo">},
    {"midiread", &bindMultiFs<"midiread", 1u, 1u, 2u, &midiread>},
    {"midiwrite", &bind<&midiwrite, "midiwrite", 2u>},
    {"midiinfo", &bind<&midiinfo, "midiinfo">},
};

} // namespace

void install(PluginContext &ctx)
{
    ctx.registerFunctions("audio", keel::ArrayRef<BuiltinEntry>(kAudioBuiltins));
}

} // namespace numkit::audio

extern "C" NUMKIT_PLUGIN_EXPORT bool numkit_plugin_init(numkit::PluginContext &ctx)
{
    if (ctx.abiVersion() != NUMKIT_PLUGIN_ABI_VERSION) {
        return false;
    }
    numkit::audio::install(ctx);
    return true;
}
