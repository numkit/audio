// modules/audio/tests/aiff_au_midi_test.cpp
#include <keel/core.h>
#include <keel/io.h>
#include <keel/math.h>
#include <gtest/gtest.h>
#include <numkit/audio/io/audio_io.hpp>

using namespace numkit;
using namespace numkit::audio;

TEST(AiffCodecTest, Pcm16And24RoundTrip) {
    const keel::usize N = 400;
    const double Fs = 48000.0;

    Value y = Value::matrix(N, 2, ValueType::DOUBLE);
    double *p = y.doubleDataMut();
    for (keel::usize i = 0; i < N; ++i) {
        p[0 * N + i] = 0.7 * keel::sin(2.0 * 3.1415926535 * 300.0 * i / Fs);
        p[1 * N + i] = 0.4 * keel::sin(2.0 * 3.1415926535 * 600.0 * i / Fs);
    }

    auto bytes = audiowriteToBytes(y, Fs, "aiff", 16, "Apple Sound", "Cupertino", "Stereo AIFF");
    keel::MemoryReader reader(bytes.as_ref());

    AudioInfo info = audioinfo(reader);
    EXPECT_EQ(info.format, "aiff");
    EXPECT_EQ(info.numChannels, 2u);
    EXPECT_NEAR(info.sampleRate, 48000.0, 0.1);
    EXPECT_EQ(info.bitsPerSample, 16u);
    EXPECT_EQ(info.totalSamples, N);
    EXPECT_EQ(info.title, "Apple Sound");
    EXPECT_EQ(info.artist, "Cupertino");

    AudioData decoded = audioread(reader);
    EXPECT_EQ(decoded.numChannels, 2u);
    EXPECT_NEAR(decoded.sampleRate, 48000.0, 0.1);
    EXPECT_EQ(decoded.totalSamples, N);

    const double *dec = decoded.y.doubleData();
    for (keel::usize i = 0; i < N; ++i) {
        EXPECT_NEAR(dec[0 * N + i], p[0 * N + i], 0.001);
        EXPECT_NEAR(dec[1 * N + i], p[1 * N + i], 0.001);
    }
}

TEST(AuCodecTest, LinearPcmRoundTrip) {
    const keel::usize N = 300;
    const double Fs = 16000.0;

    Value y = Value::matrix(N, 1, ValueType::DOUBLE);
    double *p = y.doubleDataMut();
    for (keel::usize i = 0; i < N; ++i) {
        p[i] = 0.6 * keel::sin(2.0 * 3.1415926535 * 1000.0 * i / Fs);
    }

    auto bytes = audiowriteToBytes(y, Fs, "au", 16, "", "", "Sun Microsystems Audio");
    keel::MemoryReader reader(bytes.as_ref());

    AudioInfo info = audioinfo(reader);
    EXPECT_EQ(info.format, "au");
    EXPECT_EQ(info.numChannels, 1u);
    EXPECT_DOUBLE_EQ(info.sampleRate, 16000.0);
    EXPECT_EQ(info.bitsPerSample, 16u);
    EXPECT_EQ(info.totalSamples, N);

    AudioData decoded = audioread(reader);
    EXPECT_EQ(decoded.numChannels, 1u);
    EXPECT_DOUBLE_EQ(decoded.sampleRate, 16000.0);

    const double *dec = decoded.y.doubleData();
    for (keel::usize i = 0; i < N; ++i) {
        EXPECT_NEAR(dec[i], p[i], 0.001);
    }
}

TEST(MidiCodecTest, NoteMatrixRoundTrip) {
    Value notes = Value::matrix(3, 6, ValueType::DOUBLE);
    double *p = notes.doubleDataMut();
    const keel::usize N = 3;

    p[0 * N + 0] = 1; p[0 * N + 1] = 1; p[0 * N + 2] = 1;
    p[1 * N + 0] = 1; p[1 * N + 1] = 1; p[1 * N + 2] = 1;
    p[2 * N + 0] = 60; p[2 * N + 1] = 64; p[2 * N + 2] = 67;
    p[3 * N + 0] = 80; p[3 * N + 1] = 90; p[3 * N + 2] = 100;
    p[4 * N + 0] = 0.0; p[4 * N + 1] = 0.5; p[4 * N + 2] = 1.0;
    p[5 * N + 0] = 0.5; p[5 * N + 1] = 1.0; p[5 * N + 2] = 1.5;

    auto midiBytes = midiwriteToBytes(notes, 480, 120.0);
    keel::MemoryReader reader(midiBytes.as_ref());

    MidiInfo info = midiinfo(reader);
    EXPECT_EQ(info.numTracks, 1u);
    EXPECT_EQ(info.ticksPerQuarterNote, 480u);
    EXPECT_DOUBLE_EQ(info.initialTempoBpm, 120.0);
    EXPECT_EQ(info.totalNotes, 3u);

    Value readNotes = midiread(reader);
    EXPECT_EQ(readNotes.dims().rows(), 3u);
    EXPECT_EQ(readNotes.dims().cols(), 6u);

    const double *rn = readNotes.doubleData();
    for (keel::usize i = 0; i < 3; ++i) {
        EXPECT_EQ(rn[2 * N + i], p[2 * N + i]);
        EXPECT_EQ(rn[3 * N + i], p[3 * N + i]);
        EXPECT_NEAR(rn[4 * N + i], p[4 * N + i], 0.01);
        EXPECT_NEAR(rn[5 * N + i], p[5 * N + i], 0.01);
    }
}
