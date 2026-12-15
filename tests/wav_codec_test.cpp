// modules/audio/tests/wav_codec_test.cpp
#include <keel/core.h>
#include <keel/math.h>
#include <gtest/gtest.h>
#include <numkit/bundle/standard_engine.hpp>

#include "test_vfs.hpp"

using namespace numkit;

class WavCodecTest : public ::testing::Test {
protected:
    void SetUp() override {
        auto fs = keel::make_unique<audio_test::MemoryAudioFS>();
        fs_ = fs.get();
        engine_.registerVirtualFS(keel::move(fs));
    }

    StandardEngine engine_;
    audio_test::MemoryAudioFS *fs_{nullptr};
};

TEST_F(WavCodecTest, Pcm16MonoAndStereoRoundTrip) {
    const keel::usize N = 1000;
    const double Fs = 44100.0;

    Value y = Value::matrix(N, 2, ValueType::DOUBLE);
    double *p = y.dataMut<keel::f64>();
    for (keel::usize i = 0; i < N; ++i) {
        p[0 * N + i] = 0.8 * keel::sin(2.0 * 3.1415926535 * 440.0 * i / Fs);
        p[1 * N + i] = 0.5 * keel::sin(2.0 * 3.1415926535 * 880.0 * i / Fs);
    }
    engine_.setVariable("y", y);
    engine_.eval("audiowrite('memfs:stereo.wav', y, 44100, 'BitsPerSample', 16, "
                 "'Title', 'Sine Test', 'Artist', 'NK', 'Comment', 'Unit Test');");

    const auto *bytes = fs_->getFile("stereo.wav");
    ASSERT_NE(bytes, nullptr);
    EXPECT_GT(bytes->size(), 44u);

    engine_.eval("info = audioinfo('memfs:stereo.wav');");
    EXPECT_EQ(engine_.eval("info.CompressionMethod").numel() > 0, true);
    EXPECT_DOUBLE_EQ(engine_.eval("info.NumChannels").toScalar(), 2.0);
    EXPECT_DOUBLE_EQ(engine_.eval("info.SampleRate").toScalar(), 44100.0);
    EXPECT_DOUBLE_EQ(engine_.eval("info.BitsPerSample").toScalar(), 16.0);
    EXPECT_DOUBLE_EQ(engine_.eval("info.TotalSamples").toScalar(), static_cast<double>(N));
    EXPECT_EQ(engine_.eval("info.Title").toString(), "Sine Test");
    EXPECT_EQ(engine_.eval("info.Artist").toString(), "NK");

    engine_.eval("[decoded, fs_out] = audioread('memfs:stereo.wav');");
    EXPECT_DOUBLE_EQ(engine_.eval("fs_out").toScalar(), 44100.0);
    Value decoded = engine_.eval("decoded");
    EXPECT_EQ(decoded.dims().rows(), N);
    EXPECT_EQ(decoded.dims().cols(), 2u);

    const double *dec = decoded.data<keel::f64>();
    for (keel::usize i = 0; i < N; ++i) {
        EXPECT_NEAR(dec[0 * N + i], p[0 * N + i], 0.001);
        EXPECT_NEAR(dec[1 * N + i], p[1 * N + i], 0.001);
    }
}

TEST_F(WavCodecTest, Pcm8And24And32BitRoundTrip) {
    const keel::usize N = 250;
    Value y = Value::matrix(N, 1, ValueType::DOUBLE);
    double *p = y.dataMut<keel::f64>();
    for (keel::usize i = 0; i < N; ++i) {
        p[i] = static_cast<double>(i) / N * 1.8 - 0.9;
    }
    engine_.setVariable("y", y);

    // 8-bit
    {
        engine_.eval("audiowrite('memfs:w8.wav', y, 48000, 'BitsPerSample', 8);");
        EXPECT_DOUBLE_EQ(engine_.eval("audioinfo('memfs:w8.wav').BitsPerSample").toScalar(), 8.0);
        Value d8 = engine_.eval("audioread('memfs:w8.wav')");
        const double *p8 = d8.data<keel::f64>();
        for (keel::usize i = 0; i < N; ++i) EXPECT_NEAR(p8[i], p[i], 0.02);
    }

    // 24-bit
    {
        engine_.eval("audiowrite('memfs:w24.wav', y, 48000, 'BitsPerSample', 24);");
        EXPECT_DOUBLE_EQ(engine_.eval("audioinfo('memfs:w24.wav').BitsPerSample").toScalar(), 24.0);
        Value d24 = engine_.eval("audioread('memfs:w24.wav')");
        const double *p24 = d24.data<keel::f64>();
        for (keel::usize i = 0; i < N; ++i) EXPECT_NEAR(p24[i], p[i], 0.0001);
    }

    // 32-bit float
    {
        Value yf = Value::matrix(N, 1, ValueType::SINGLE);
        float *pf = yf.dataMut<keel::f32>();
        for (keel::usize i = 0; i < N; ++i) pf[i] = static_cast<float>(p[i]);
        engine_.setVariable("yf", yf);
        engine_.eval("audiowrite('memfs:wf.wav', yf, 48000, 'BitsPerSample', 32);");
        Value df = engine_.eval("audioread('memfs:wf.wav', 'native')");
        EXPECT_EQ(df.type(), ValueType::SINGLE);
        const float *pfDec = df.data<keel::f32>();
        for (keel::usize i = 0; i < N; ++i) EXPECT_NEAR(pfDec[i], pf[i], 1e-6f);
    }
}

TEST_F(WavCodecTest, RangeReading) {
    const keel::usize N = 1000;
    Value y = Value::matrix(N, 1, ValueType::DOUBLE);
    double *p = y.dataMut<keel::f64>();
    for (keel::usize i = 0; i < N; ++i) p[i] = static_cast<double>(i) / 1000.0;
    engine_.setVariable("y", y);

    engine_.eval("audiowrite('memfs:range.wav', y, 44100, 'BitsPerSample', 16);");
    Value sub = engine_.eval("audioread('memfs:range.wav', [101, 200])");
    EXPECT_EQ(sub.dims().rows(), 100u);
    EXPECT_EQ(sub.dims().cols(), 1u);

    const double *subPtr = sub.data<keel::f64>();
    for (keel::usize i = 0; i < 100; ++i) {
        EXPECT_NEAR(subPtr[i], p[100 + i], 0.001);
    }
}
