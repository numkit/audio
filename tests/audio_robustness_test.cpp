// modules/audio/tests/audio_robustness_test.cpp
#include <keel/core.h>
#include <gtest/gtest.h>
#include <numkit/bundle/standard_engine.hpp>
#include <numkit/value/error.hpp>

#include "test_vfs.hpp"

using namespace numkit;

TEST(AudioRobustnessTest, EmptyAndTinyBuffersThrowCleanly) {
    StandardEngine engine;
    auto fs = keel::make_unique<audio_test::MemoryAudioFS>();
    fs->setFile("empty.dat", nullptr, 0);
    fs->setFile("tiny.dat", "RIF", 3);
    engine.registerVirtualFS(keel::move(fs));

    EXPECT_THROW(engine.eval("audioread('memfs:empty.dat');"), Error);
    EXPECT_THROW(engine.eval("audioread('memfs:tiny.dat');"), Error);
    EXPECT_THROW(engine.eval("audioinfo('memfs:empty.dat');"), Error);
    EXPECT_THROW(engine.eval("audioinfo('memfs:tiny.dat');"), Error);

    EXPECT_THROW(engine.eval("midiread('memfs:empty.dat');"), Error);
    EXPECT_THROW(engine.eval("midiread('memfs:tiny.dat');"), Error);
    EXPECT_THROW(engine.eval("midiinfo('memfs:empty.dat');"), Error);
    EXPECT_THROW(engine.eval("midiinfo('memfs:tiny.dat');"), Error);
}

TEST(AudioRobustnessTest, TruncatedWavDataThrows) {
    StandardEngine engine;
    auto fs = keel::make_unique<audio_test::MemoryAudioFS>();
    auto *fsPtr = fs.get();
    engine.registerVirtualFS(keel::move(fs));

    engine.eval("y = zeros(100, 1); audiowrite('memfs:full.wav', y, 44100, 'BitsPerSample', 16);");
    const auto *full = fsPtr->getFile("full.wav");
    ASSERT_NE(full, nullptr);
    EXPECT_GT(full->size(), 50u);

    fsPtr->setFile("trunc.wav", full->data(), full->size() - 50);
    EXPECT_THROW(engine.eval("audioread('memfs:trunc.wav');"), Error);
}

TEST(AudioRobustnessTest, ExtremeSampleRatesAndMultiChannel) {
    const keel::usize N = 100;
    const keel::usize C = 6;

    StandardEngine engine;
    auto fs = keel::make_unique<audio_test::MemoryAudioFS>();
    engine.registerVirtualFS(keel::move(fs));

    Value y = Value::matrix(N, C, ValueType::DOUBLE);
    double *p = y.dataMut<keel::f64>();
    for (keel::usize c = 0; c < C; ++c) {
        for (keel::usize t = 0; t < N; ++t) {
            p[c * N + t] = 0.1 * (c + 1);
        }
    }
    engine.setVariable("y", y);
    engine.eval("audiowrite('memfs:mc.wav', y, 192000, 'BitsPerSample', 24);");
    engine.eval("[dec, fs_out] = audioread('memfs:mc.wav');");
    EXPECT_DOUBLE_EQ(engine.eval("fs_out").toScalar(), 192000.0);

    Value decVal = engine.eval("dec");
    EXPECT_EQ(decVal.dims().rows(), N);
    EXPECT_EQ(decVal.dims().cols(), C);
    const double *dec = decVal.data<keel::f64>();
    for (keel::usize c = 0; c < C; ++c) {
        for (keel::usize t = 0; t < N; ++t) {
            EXPECT_NEAR(dec[c * N + t], 0.1 * (c + 1), 0.0001);
        }
    }
}
