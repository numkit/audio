// modules/audio/tests/mp3_codec_test.cpp
#include <keel/core.h>
#include <gtest/gtest.h>
#include <numkit/bundle/standard_engine.hpp>
#include <vector>

#include "test_vfs.hpp"

using namespace numkit;

TEST(Mp3CodecTest, SyntheticFrameHeaderAndDecode) {
    // 128 kbps, 44100 Hz, Joint Stereo, MPEG-1 Layer 3
    std::vector<keel::u8> frame(418, 0);
    frame[0] = 0xFF;
    frame[1] = 0xFB;
    frame[2] = 0x90;
    frame[3] = 0x40;

    StandardEngine engine;
    auto fs = keel::make_unique<audio_test::MemoryAudioFS>();
    fs->setFile("synthetic.mp3", frame.data(), frame.size());
    engine.registerVirtualFS(keel::move(fs));

    engine.eval("info = audioinfo('memfs:synthetic.mp3');");
    EXPECT_DOUBLE_EQ(engine.eval("info.NumChannels").toScalar(), 2.0);
    EXPECT_DOUBLE_EQ(engine.eval("info.SampleRate").toScalar(), 44100.0);
    EXPECT_DOUBLE_EQ(engine.eval("info.BitRate").toScalar(), 128.0);

    engine.eval("[data, fs_out] = audioread('memfs:synthetic.mp3');");
    EXPECT_DOUBLE_EQ(engine.eval("fs_out").toScalar(), 44100.0);
    Value data = engine.eval("data");
    EXPECT_GT(data.dims().rows(), 0u);
    EXPECT_EQ(data.dims().cols(), 2u);
}
