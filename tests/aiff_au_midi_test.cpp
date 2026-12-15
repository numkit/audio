// modules/audio/tests/aiff_au_midi_test.cpp
#include <keel/core.h>
#include <keel/math.h>
#include <gtest/gtest.h>
#include <numkit/bundle/standard_engine.hpp>

#include "test_vfs.hpp"

using namespace numkit;

class AiffAuMidiCodecTest : public ::testing::Test {
protected:
    void SetUp() override {
        auto fs = keel::make_unique<audio_test::MemoryAudioFS>();
        fs_ = fs.get();
        engine_.registerVirtualFS(keel::move(fs));
    }

    StandardEngine engine_;
    audio_test::MemoryAudioFS *fs_{nullptr};
};

TEST_F(AiffAuMidiCodecTest, AiffPcm16And24RoundTrip) {
    const keel::usize N = 400;
    const double Fs = 48000.0;

    Value y = Value::matrix(N, 2, ValueType::DOUBLE);
    double *p = y.dataMut<keel::f64>();
    for (keel::usize i = 0; i < N; ++i) {
        p[0 * N + i] = 0.7 * keel::sin(2.0 * 3.1415926535 * 300.0 * i / Fs);
        p[1 * N + i] = 0.4 * keel::sin(2.0 * 3.1415926535 * 600.0 * i / Fs);
    }
    engine_.setVariable("y", y);
    engine_.eval("audiowrite('memfs:test.aiff', y, 48000, 'BitsPerSample', 16, "
                 "'Title', 'Apple Sound', 'Artist', 'Cupertino', 'Comment', 'Stereo AIFF');");

    engine_.eval("info = audioinfo('memfs:test.aiff');");
    EXPECT_DOUBLE_EQ(engine_.eval("info.NumChannels").toScalar(), 2.0);
    EXPECT_NEAR(engine_.eval("info.SampleRate").toScalar(), 48000.0, 0.1);
    EXPECT_DOUBLE_EQ(engine_.eval("info.BitsPerSample").toScalar(), 16.0);
    EXPECT_DOUBLE_EQ(engine_.eval("info.TotalSamples").toScalar(), static_cast<double>(N));
    EXPECT_EQ(engine_.eval("info.Title").toString(), "Apple Sound");
    EXPECT_EQ(engine_.eval("info.Artist").toString(), "Cupertino");

    engine_.eval("[dec, fs_out] = audioread('memfs:test.aiff');");
    EXPECT_NEAR(engine_.eval("fs_out").toScalar(), 48000.0, 0.1);
    Value decoded = engine_.eval("dec");
    EXPECT_EQ(decoded.dims().rows(), N);
    EXPECT_EQ(decoded.dims().cols(), 2u);

    const double *dec = decoded.data<keel::f64>();
    for (keel::usize i = 0; i < N; ++i) {
        EXPECT_NEAR(dec[0 * N + i], p[0 * N + i], 0.001);
        EXPECT_NEAR(dec[1 * N + i], p[1 * N + i], 0.001);
    }
}

TEST_F(AiffAuMidiCodecTest, AuLinearPcmRoundTrip) {
    const keel::usize N = 300;
    const double Fs = 16000.0;

    Value y = Value::matrix(N, 1, ValueType::DOUBLE);
    double *p = y.dataMut<keel::f64>();
    for (keel::usize i = 0; i < N; ++i) {
        p[i] = 0.6 * keel::sin(2.0 * 3.1415926535 * 1000.0 * i / Fs);
    }
    engine_.setVariable("y", y);
    engine_.eval("audiowrite('memfs:test.au', y, 16000, 'BitsPerSample', 16, 'Comment', 'Sun Microsystems Audio');");

    engine_.eval("info = audioinfo('memfs:test.au');");
    EXPECT_DOUBLE_EQ(engine_.eval("info.NumChannels").toScalar(), 1.0);
    EXPECT_DOUBLE_EQ(engine_.eval("info.SampleRate").toScalar(), 16000.0);
    EXPECT_DOUBLE_EQ(engine_.eval("info.BitsPerSample").toScalar(), 16.0);
    EXPECT_DOUBLE_EQ(engine_.eval("info.TotalSamples").toScalar(), static_cast<double>(N));

    engine_.eval("[dec, fs_out] = audioread('memfs:test.au');");
    EXPECT_DOUBLE_EQ(engine_.eval("fs_out").toScalar(), 16000.0);
    Value decoded = engine_.eval("dec");
    const double *dec = decoded.data<keel::f64>();
    for (keel::usize i = 0; i < N; ++i) {
        EXPECT_NEAR(dec[i], p[i], 0.001);
    }
}

TEST_F(AiffAuMidiCodecTest, MidiNoteMatrixRoundTrip) {
    Value notes = Value::matrix(3, 6, ValueType::DOUBLE);
    double *p = notes.dataMut<keel::f64>();
    const keel::usize N = 3;

    p[0 * N + 0] = 1; p[0 * N + 1] = 1; p[0 * N + 2] = 1;
    p[1 * N + 0] = 1; p[1 * N + 1] = 1; p[1 * N + 2] = 1;
    p[2 * N + 0] = 60; p[2 * N + 1] = 64; p[2 * N + 2] = 67;
    p[3 * N + 0] = 80; p[3 * N + 1] = 90; p[3 * N + 2] = 100;
    p[4 * N + 0] = 0.0; p[4 * N + 1] = 0.5; p[4 * N + 2] = 1.0;
    p[5 * N + 0] = 0.5; p[5 * N + 1] = 1.0; p[5 * N + 2] = 1.5;

    engine_.setVariable("notes", notes);
    engine_.eval("midiwrite('memfs:test.mid', notes, 480, 120.0);");

    engine_.eval("minfo = midiinfo('memfs:test.mid');");
    EXPECT_DOUBLE_EQ(engine_.eval("minfo.NumTracks").toScalar(), 1.0);
    EXPECT_DOUBLE_EQ(engine_.eval("minfo.TicksPerQuarterNote").toScalar(), 480.0);
    EXPECT_DOUBLE_EQ(engine_.eval("minfo.InitialTempoBpm").toScalar(), 120.0);
    EXPECT_DOUBLE_EQ(engine_.eval("minfo.TotalNotes").toScalar(), 3.0);

    Value readNotes = engine_.eval("midiread('memfs:test.mid')");
    EXPECT_EQ(readNotes.dims().rows(), 3u);
    EXPECT_EQ(readNotes.dims().cols(), 6u);

    const double *rn = readNotes.data<keel::f64>();
    for (keel::usize i = 0; i < 3; ++i) {
        EXPECT_EQ(rn[2 * N + i], p[2 * N + i]);
        EXPECT_EQ(rn[3 * N + i], p[3 * N + i]);
        EXPECT_NEAR(rn[4 * N + i], p[4 * N + i], 0.01);
        EXPECT_NEAR(rn[5 * N + i], p[5 * N + i], 0.01);
    }
}
