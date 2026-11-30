// modules/audio/tests/mp3_codec_test.cpp
#include <keel/core.h>
#include <keel/io.h>
#include <gtest/gtest.h>
#include <numkit/audio/io/audio_io.hpp>
#include <vector>

using namespace numkit;
using namespace numkit::audio;

TEST(Mp3CodecTest, SyntheticFrameHeaderAndDecode) {
    // 128 kbps, 44100 Hz, Joint Stereo, MPEG-1 Layer 3
    // Frame size = 144 * 128000 / 44100 = 417 bytes
    std::vector<keel::u8> frame(418, 0);
    frame[0] = 0xFF;
    frame[1] = 0xFB; // MPEG-1, Layer 3, no CRC
    frame[2] = 0x90; // 128 kbps (idx 9), 44100 Hz (idx 0), no padding
    frame[3] = 0x40; // Joint stereo

    keel::MemoryReader reader(keel::ByteRef(frame.data(), frame.size()));

    AudioInfo info = audioinfo(reader);
    EXPECT_EQ(info.format, "mp3");
    EXPECT_EQ(info.numChannels, 2u);
    EXPECT_DOUBLE_EQ(info.sampleRate, 44100.0);
    EXPECT_EQ(info.bitRate, 128u);

    AudioData data = audioread(reader);
    EXPECT_EQ(data.numChannels, 2u);
    EXPECT_DOUBLE_EQ(data.sampleRate, 44100.0);
    EXPECT_GT(data.totalSamples, 0u);
    EXPECT_EQ(data.y.dims().rows(), data.totalSamples);
    EXPECT_EQ(data.y.dims().cols(), 2u);
}
