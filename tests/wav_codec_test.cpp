// modules/audio/tests/wav_codec_test.cpp
#include <keel/core.h>
#include <keel/io.h>
#include <keel/math.h>
#include <gtest/gtest.h>
#include <numkit/audio/io/audio_io.hpp>

using namespace numkit;
using namespace numkit::audio;

TEST(WavCodecTest, Pcm16MonoAndStereoRoundTrip) {
    const keel::usize N = 1000;
    const double Fs = 44100.0;

    Value y = Value::matrix(N, 2, ValueType::DOUBLE);
    double *p = y.doubleDataMut();
    for (keel::usize i = 0; i < N; ++i) {
        p[0 * N + i] = 0.8 * keel::sin(2.0 * 3.1415926535 * 440.0 * i / Fs);
        p[1 * N + i] = 0.5 * keel::sin(2.0 * 3.1415926535 * 880.0 * i / Fs);
    }

    auto bytes = audiowriteToBytes(y, Fs, "wav", 16, "Sine Test", "NK", "Unit Test");
    EXPECT_GT(bytes.size(), 44u);

    keel::MemoryReader reader(bytes.as_ref());

    AudioInfo info = audioinfo(reader);
    EXPECT_EQ(info.format, "wav");
    EXPECT_EQ(info.numChannels, 2u);
    EXPECT_DOUBLE_EQ(info.sampleRate, 44100.0);
    EXPECT_EQ(info.bitsPerSample, 16u);
    EXPECT_EQ(info.totalSamples, N);
    EXPECT_EQ(info.title, "Sine Test");
    EXPECT_EQ(info.artist, "NK");

    AudioData decoded = audioread(reader);
    EXPECT_EQ(decoded.numChannels, 2u);
    EXPECT_DOUBLE_EQ(decoded.sampleRate, 44100.0);
    EXPECT_EQ(decoded.totalSamples, N);

    const double *dec = decoded.y.doubleData();
    for (keel::usize i = 0; i < N; ++i) {
        EXPECT_NEAR(dec[0 * N + i], p[0 * N + i], 0.001);
        EXPECT_NEAR(dec[1 * N + i], p[1 * N + i], 0.001);
    }
}

TEST(WavCodecTest, Pcm8And24And32BitRoundTrip) {
    const keel::usize N = 250;
    const double Fs = 48000.0;
    Value y = Value::matrix(N, 1, ValueType::DOUBLE);
    double *p = y.doubleDataMut();
    for (keel::usize i = 0; i < N; ++i) {
        p[i] = static_cast<double>(i) / N * 1.8 - 0.9;
    }

    // 8-bit
    {
        auto b8 = audiowriteToBytes(y, Fs, "wav", 8);
        keel::MemoryReader r8(b8.as_ref());
        AudioData d8 = audioread(r8);
        EXPECT_EQ(d8.bitsPerSample, 8u);
        const double *p8 = d8.y.doubleData();
        for (keel::usize i = 0; i < N; ++i) EXPECT_NEAR(p8[i], p[i], 0.02);
    }

    // 24-bit
    {
        auto b24 = audiowriteToBytes(y, Fs, "wav", 24);
        keel::MemoryReader r24(b24.as_ref());
        AudioData d24 = audioread(r24);
        EXPECT_EQ(d24.bitsPerSample, 24u);
        const double *p24 = d24.y.doubleData();
        for (keel::usize i = 0; i < N; ++i) EXPECT_NEAR(p24[i], p[i], 0.0001);
    }

    // 32-bit float
    {
        Value yf = Value::matrix(N, 1, ValueType::SINGLE);
        float *pf = yf.singleDataMut();
        for (keel::usize i = 0; i < N; ++i) pf[i] = static_cast<float>(p[i]);

        auto bf = audiowriteToBytes(yf, Fs, "wav", 32);
        keel::MemoryReader rf(bf.as_ref());
        AudioData df = audioread(rf, 1, -1, /*nativeType=*/true);
        EXPECT_EQ(df.y.type(), ValueType::SINGLE);
        const float *pfDec = df.y.singleData();
        for (keel::usize i = 0; i < N; ++i) EXPECT_NEAR(pfDec[i], pf[i], 1e-6f);
    }
}

TEST(WavCodecTest, RangeReading) {
    const keel::usize N = 1000;
    Value y = Value::matrix(N, 1, ValueType::DOUBLE);
    double *p = y.doubleDataMut();
    for (keel::usize i = 0; i < N; ++i) p[i] = static_cast<double>(i) / 1000.0;

    auto bytes = audiowriteToBytes(y, 44100.0, "wav", 16);
    keel::MemoryReader reader(bytes.as_ref());

    // Read range [101, 200] (100 samples)
    AudioData sub = audioread(reader, 101, 200);
    EXPECT_EQ(sub.y.dims().rows(), 100u);
    EXPECT_EQ(sub.y.dims().cols(), 1u);

    const double *subPtr = sub.y.doubleData();
    for (keel::usize i = 0; i < 100; ++i) {
        EXPECT_NEAR(subPtr[i], p[100 + i], 0.001);
    }
}
