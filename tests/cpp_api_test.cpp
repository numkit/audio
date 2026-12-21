// modules/audio/tests/cpp_api_test.cpp
//
// Engine-free C++20 Value library tests for <numkit/audio.hpp>.

#include <numkit/audio.hpp>
#include <numkit/sys/fs_context.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/object.hpp>
#include <numkit/value/subscripts.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/struct_ops.hpp>

#include "test_vfs.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

namespace audio = numkit::audio;
using numkit::Value;

namespace {

Value makeSine(keel::f64 freqHz, keel::f64 fs, keel::f64 durationSec)
{
    const keel::usize n = static_cast<keel::usize>(std::llround(fs * durationSec));
    std::vector<keel::f64> samples(n);
    constexpr keel::f64 kTwoPi = 6.28318530717958647692;
    for (keel::usize i = 0u; i < n; ++i) {
        samples[i] = std::sin(kTwoPi * freqHz * static_cast<keel::f64>(i) / fs);
    }
    return numkit::fromCol(keel::ArrayRef<keel::f64>(samples.data(), samples.size()));
}

} // namespace

TEST(AudioCppApiTest, FreqScalesAndLoudness)
{
    EXPECT_NEAR(audio::hz2mel(Value::scalar(1000.0)).toScalar(), 999.985537, 1e-4);
    EXPECT_NEAR(audio::mel2hz(audio::hz2mel(Value::scalar(440.0))).toScalar(), 440.0, 1e-9);
    EXPECT_NEAR(audio::bark2hz(audio::hz2bark(Value::scalar(440.0))).toScalar(), 440.0, 1e-6);
    EXPECT_NEAR(audio::erb2hz(audio::hz2erb(Value::scalar(440.0))).toScalar(), 440.0, 1e-9);

    EXPECT_DOUBLE_EQ(audio::phon2sone(Value::scalar(40.0)).toScalar(), 1.0);
    EXPECT_DOUBLE_EQ(audio::sone2phon(Value::scalar(2.0)).toScalar(), 50.0);

    const Value isoVal = audio::phon2sone(Value::scalar(40.0), Value::fromString("ISO 532-2"));
    EXPECT_NEAR(audio::sone2phon(isoVal, Value::fromString("ISO 532-2")).toScalar(), 40.0, 1e-6);
}

TEST(AudioCppApiTest, SpectralDescriptorsAndFluxMultiOutput)
{
    const Value fs = Value::scalar(8000.0);
    const Value sig = makeSine(1000.0, 8000.0, 0.25);

    const Value sc = audio::spectralCentroid(sig, fs);
    EXPECT_GT(sc.dims().rows(), 1u);
    EXPECT_NEAR(numkit::elemAsDouble(sc, 0u), 1000.0, 40.0);

    const Value ro = audio::spectralRolloffPoint(sig, fs, {Value::scalar(0.95)});
    EXPECT_EQ(ro.dims().rows(), sc.dims().rows());

    const Value flux1 = audio::spectralFlux(sig, fs);
    EXPECT_EQ(flux1.dims().rows(), sc.dims().rows());
    EXPECT_THROW(keel::discard(audio::spectralFlux<2>(sig, fs)), numkit::Error);

    // Frequency-domain 2-output spectralFlux
    Value F = Value::matrix(3u, 1u);
    F.dataMut<keel::f64>()[0] = 100.0;
    F.dataMut<keel::f64>()[1] = 200.0;
    F.dataMut<keel::f64>()[2] = 300.0;
    Value X = Value::matrix(3u, 2u);
    X.dataMut<keel::f64>()[0] = 1.0; X.dataMut<keel::f64>()[1] = 2.0; X.dataMut<keel::f64>()[2] = 3.0;
    X.dataMut<keel::f64>()[3] = 2.0; X.dataMut<keel::f64>()[4] = 3.0; X.dataMut<keel::f64>()[5] = 4.0;
    auto [flux2, fc] = audio::spectralFlux<2>(X, F);
    EXPECT_EQ(flux2.dims().cols(), 1u);
    EXPECT_EQ(fc.dims().rows(), 3u);
    EXPECT_NEAR(numkit::elemAsDouble(fc, 0u), 2.0, 1e-12);
}

TEST(AudioCppApiTest, MelSpectrogramDeltaAndCepstral)
{
    const Value fs = Value::scalar(8000.0);
    const Value sig = makeSine(440.0, 8000.0, 0.2);

    const Value sOnly = audio::melSpectrogram(sig, fs);
    auto [S, F, T] = audio::melSpectrogram<3>(sig, fs, {Value::scalar(24.0)});
    EXPECT_EQ(sOnly.dims().rows(), 32u);
    EXPECT_EQ(S.dims().rows(), 24u);
    EXPECT_EQ(F.numel(), 24u);
    EXPECT_EQ(T.dims().rows(), S.dims().cols());

    auto [d, zf] = audio::audioDelta<2>(S);
    EXPECT_EQ(d.dims().rows(), S.dims().rows());
    EXPECT_EQ(zf.dims().rows(), 8u);

    auto [c2, d2] = audio::mfcc<2>(sig, fs);
    auto [c3, d3, dd3] = audio::gtcc<3>(sig, fs, {Value::scalar(10.0)});
    EXPECT_EQ(c2.dims().cols(), 14u);
    EXPECT_EQ(d2.dims().cols(), 14u);
    EXPECT_EQ(c3.dims().cols(), 11u);
    EXPECT_EQ(d3.dims().cols(), 11u);
    EXPECT_EQ(dd3.dims().cols(), 11u);
    EXPECT_THROW(keel::discard(audio::mfcc(sig, fs, {Value::Empty})), numkit::Error);

    const Value cc = audio::cepstralCoefficients(
        S, {Value::fromString("NumCoeffs"), Value::scalar(8.0),
            Value::fromString("Rectification"), Value::fromString("none")});
    EXPECT_EQ(cc.dims().cols(), 8u);
}

TEST(AudioCppApiTest, PitchAndHarmonicRatio)
{
    const Value fs = Value::scalar(8000.0);
    const Value sig = makeSine(220.0, 8000.0, 0.25);

    const Value f0 = audio::pitch(sig, fs, {Value::fromString("Method"), Value::fromString("CEP")});
    EXPECT_GT(f0.numel(), 0u);
    EXPECT_NEAR(numkit::elemAsDouble(f0, f0.numel() / 2u), 220.0, 15.0);

    const Value hr = audio::harmonicRatio(sig, fs);
    EXPECT_GT(hr.numel(), 0u);
}

TEST(AudioCppApiTest, EngineFreeFsAudioAndMidiRoundtrip)
{
    numkit::FsContext fsCtx;
    fsCtx.registerVirtualFS(keel::make_unique<audio_test::MemoryAudioFS>());

    const Value fs = Value::scalar(8000.0);
    const Value sig = makeSine(440.0, 8000.0, 0.1);
    const Value wavPath = Value::fromString("memfs:/tone.wav");

    audio::audiowrite(wavPath, sig, fs, {}, &fsCtx);
    const Value info = audio::audioinfo(wavPath, &fsCtx);
    EXPECT_DOUBLE_EQ(numkit::structs::field(info, "SampleRate").toScalar(), 8000.0);
    EXPECT_DOUBLE_EQ(numkit::structs::field(info, "NumChannels").toScalar(), 1.0);

    auto [yBack, srBack] = audio::audioread<2>(wavPath, Value(), Value(), &fsCtx);
    EXPECT_DOUBLE_EQ(srBack.toScalar(), 8000.0);
    EXPECT_EQ(yBack.numel(), sig.numel());

    Value notes = Value::matrix(1u, 6u);
    notes.dataMut<keel::f64>()[0] = 1.0;
    notes.dataMut<keel::f64>()[1] = 1.0;
    notes.dataMut<keel::f64>()[2] = 69.0;
    notes.dataMut<keel::f64>()[3] = 100.0;
    notes.dataMut<keel::f64>()[4] = 0.0;
    notes.dataMut<keel::f64>()[5] = 0.5;
    const Value midPath = Value::fromString("memfs:/melody.mid");
    audio::midiwrite(midPath, notes, Value(), Value(), &fsCtx);

    const Value mInfo = audio::midiinfo(midPath, &fsCtx);
    EXPECT_DOUBLE_EQ(numkit::structs::field(mInfo, "TotalNotes").toScalar(), 1.0);

    auto [mNotes, mInfo2] = audio::midiread<2>(midPath, &fsCtx);
    EXPECT_EQ(mNotes.dims().rows(), 1u);
    EXPECT_DOUBLE_EQ(mNotes.data<keel::f64>()[2], 69.0);
    EXPECT_DOUBLE_EQ(numkit::structs::field(mInfo2, "TotalNotes").toScalar(), 1.0);
}

TEST(AudioCppApiTest, AudioDevInfoAndReaderDirectCppApi)
{
    const Value drvKey = Value::fromString("Driver");
    const Value drvVal = Value::fromString("Dummy");
    const Value infoArgs[2] = {drvKey, drvVal};
    const Value info = audio::audiodevinfo(keel::ArrayRef<Value>(infoArgs, 2u));
    EXPECT_TRUE(numkit::structs::hasField(info, "input"));
    EXPECT_TRUE(numkit::structs::hasField(info, "output"));
    EXPECT_GE(numkit::structs::field(info, "input").numel(), 1u);

    const Value readerArgs[4] = {Value::scalar(48000.0), Value::scalar(256.0), drvKey, drvVal};
    const Value reader = audio::audioDeviceReader(keel::ArrayRef<Value>(readerArgs, 4u));
    EXPECT_TRUE(reader.isObject());
    EXPECT_EQ(numkit::objects::classNameRef(reader), "audioDeviceReader");
}
