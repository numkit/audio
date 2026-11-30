// modules/audio/tests/audio_robustness_test.cpp
#include <keel/core.h>
#include <keel/io.h>
#include <gtest/gtest.h>
#include <numkit/audio/io/audio_io.hpp>
#include <numkit/value/error.hpp>
#include <vector>

using namespace numkit;
using namespace numkit::audio;

TEST(AudioRobustnessTest, EmptyAndTinyBuffersThrowCleanly) {
    const keel::u8 tiny[] = "RIF";
    keel::MemoryReader emptyReader;
    keel::MemoryReader tinyReader(keel::ByteRef(tiny, 3));

    EXPECT_THROW(audioread(emptyReader), Error);
    EXPECT_THROW(audioread(tinyReader), Error);
    EXPECT_THROW(audioinfo(emptyReader), Error);
    EXPECT_THROW(audioinfo(tinyReader), Error);

    EXPECT_THROW(midiread(emptyReader), Error);
    EXPECT_THROW(midiread(tinyReader), Error);
    EXPECT_THROW(midiinfo(emptyReader), Error);
    EXPECT_THROW(midiinfo(tinyReader), Error);
}

TEST(AudioRobustnessTest, TruncatedWavDataThrows) {
    Value y = Value::matrix(100, 1, ValueType::DOUBLE);
    auto bytes = audiowriteToBytes(y, 44100.0, "wav", 16);
    EXPECT_GT(bytes.size(), 44u);

    std::vector<keel::u8> truncated(bytes.begin(), bytes.end() - 50);
    keel::MemoryReader reader(keel::ByteRef(truncated.data(), truncated.size()));
    EXPECT_THROW(audioread(reader), Error);
}

TEST(AudioRobustnessTest, ExtremeSampleRatesAndMultiChannel) {
    const keel::usize N = 100;
    const keel::usize C = 6;
    const double Fs = 192000.0;

    Value y = Value::matrix(N, C, ValueType::DOUBLE);
    double *p = y.doubleDataMut();
    for (keel::usize c = 0; c < C; ++c) {
        for (keel::usize t = 0; t < N; ++t) {
            p[c * N + t] = 0.1 * (c + 1);
        }
    }

    auto bytes = audiowriteToBytes(y, Fs, "wav", 24);
    keel::MemoryReader reader(bytes.as_ref());
    AudioData d = audioread(reader);
    EXPECT_EQ(d.numChannels, 6u);
    EXPECT_DOUBLE_EQ(d.sampleRate, 192000.0);
    EXPECT_EQ(d.totalSamples, N);

    const double *dec = d.y.doubleData();
    for (keel::usize c = 0; c < C; ++c) {
        for (keel::usize t = 0; t < N; ++t) {
            EXPECT_NEAR(dec[c * N + t], 0.1 * (c + 1), 0.0001);
        }
    }
}
