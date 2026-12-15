// modules/audio/tests/flac_codec_test.cpp
#include <keel/core.h>
#include <gtest/gtest.h>
#include <numkit/bundle/standard_engine.hpp>
#include <cmath>
#include <vector>

#include "test_vfs.hpp"

using namespace numkit;

namespace {

class BitWriter {
public:
    void writeBits(keel::u32 val, unsigned n) {
        for (int i = static_cast<int>(n) - 1; i >= 0; --i) {
            bitBuf_ = (bitBuf_ << 1) | ((val >> i) & 1);
            if (++bitsCount_ == 8) {
                data_.push_back(static_cast<keel::u8>(bitBuf_));
                bitBuf_ = 0;
                bitsCount_ = 0;
            }
        }
    }

    void writeUtf8(keel::u32 val) {
        if (val < 0x80) writeBits(val, 8);
        else {
            writeBits(0xC0 | (val >> 6), 8);
            writeBits(0x80 | (val & 0x3F), 8);
        }
    }

    void alignToByte() {
        if (bitsCount_ > 0) {
            writeBits(0, 8 - bitsCount_);
        }
    }

    const std::vector<keel::u8> &data() const { return data_; }

private:
    std::vector<keel::u8> data_;
    keel::u32 bitBuf_ = 0;
    unsigned bitsCount_ = 0;
};

keel::u8 flacCrc8(const keel::u8 *buf, keel::usize len)
{
    keel::u8 crc = 0;
    for (keel::usize i = 0; i < len; ++i) {
        crc ^= buf[i];
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 0x80u) ? static_cast<keel::u8>((crc << 1u) ^ 0x07u)
                                : static_cast<keel::u8>(crc << 1u);
        }
    }
    return crc;
}

keel::u16 flacCrc16(const keel::u8 *buf, keel::usize len)
{
    keel::u16 crc = 0;
    for (keel::usize i = 0; i < len; ++i) {
        crc ^= static_cast<keel::u16>(static_cast<keel::u16>(buf[i]) << 8u);
        for (int b = 0; b < 8; ++b) {
            crc = (crc & 0x8000u) ? static_cast<keel::u16>((crc << 1u) ^ 0x8005u)
                                  : static_cast<keel::u16>(crc << 1u);
        }
    }
    return crc;
}

std::vector<keel::u8> makeSyntheticFlac(keel::u32 blockSize, keel::u32 sampleRate,
                                        const std::vector<keel::i16> &left,
                                        const std::vector<keel::i16> &right)
{
    BitWriter bw;
    bw.writeBits('f', 8); bw.writeBits('L', 8); bw.writeBits('a', 8); bw.writeBits('C', 8);

    bw.writeBits(0x80, 8);
    bw.writeBits(0, 8); bw.writeBits(0, 8); bw.writeBits(34, 8);

    bw.writeBits(blockSize, 16);
    bw.writeBits(blockSize, 16);
    bw.writeBits(0, 24);
    bw.writeBits(0, 24);
    bw.writeBits(sampleRate, 20);
    bw.writeBits(1, 3);
    bw.writeBits(15, 5);
    bw.writeBits(0, 4);
    bw.writeBits(blockSize, 32);
    for (int i = 0; i < 16; ++i) bw.writeBits(0, 8);

    const keel::usize frameStart = bw.data().size();
    bw.writeBits(0x3FFE, 14);
    bw.writeBits(0, 1);
    bw.writeBits(0, 1);
    bw.writeBits(7, 4);
    bw.writeBits(9, 4);
    bw.writeBits(1, 4);
    bw.writeBits(4, 3);
    bw.writeBits(0, 1);
    bw.writeUtf8(0);
    bw.writeBits(blockSize - 1, 16);
    const keel::u8 hdrCrc = flacCrc8(bw.data().data() + frameStart,
                                     bw.data().size() - frameStart);
    bw.writeBits(hdrCrc, 8);

    bw.writeBits(0, 1);
    bw.writeBits(1, 6);
    bw.writeBits(0, 1);
    for (keel::usize i = 0; i < blockSize; ++i) {
        bw.writeBits(static_cast<keel::u16>(left[i]), 16);
    }

    bw.writeBits(0, 1);
    bw.writeBits(1, 6);
    bw.writeBits(0, 1);
    for (keel::usize i = 0; i < blockSize; ++i) {
        bw.writeBits(static_cast<keel::u16>(right[i]), 16);
    }

    bw.alignToByte();
    const keel::u16 frameCrc = flacCrc16(bw.data().data() + frameStart,
                                         bw.data().size() - frameStart);
    bw.writeBits(frameCrc, 16);

    return bw.data();
}

} // namespace

TEST(FlacCodecTest, SyntheticStreamDecode) {
    const keel::u32 N = 128;
    std::vector<keel::i16> left(N), right(N);
    for (keel::u32 i = 0; i < N; ++i) {
        left[i] = static_cast<keel::i16>(i * 200 - 10000);
        right[i] = static_cast<keel::i16>(10000 - i * 150);
    }

    auto flacBytes = makeSyntheticFlac(N, 44100, left, right);
    EXPECT_GT(flacBytes.size(), 42u);

    StandardEngine engine;
    auto fs = keel::make_unique<audio_test::MemoryAudioFS>();
    fs->setFile("synthetic.flac", flacBytes.data(), flacBytes.size());
    engine.registerVirtualFS(keel::move(fs));

    engine.eval("info = audioinfo('memfs:synthetic.flac');");
    EXPECT_DOUBLE_EQ(engine.eval("info.NumChannels").toScalar(), 2.0);
    EXPECT_DOUBLE_EQ(engine.eval("info.SampleRate").toScalar(), 44100.0);
    EXPECT_DOUBLE_EQ(engine.eval("info.BitsPerSample").toScalar(), 16.0);
    EXPECT_DOUBLE_EQ(engine.eval("info.TotalSamples").toScalar(), static_cast<double>(N));

    engine.eval("[data, fs_out] = audioread('memfs:synthetic.flac');");
    EXPECT_DOUBLE_EQ(engine.eval("fs_out").toScalar(), 44100.0);
    Value data = engine.eval("data");
    EXPECT_EQ(data.dims().rows(), N);
    EXPECT_EQ(data.dims().cols(), 2u);

    const double *y = data.data<keel::f64>();
    for (keel::u32 i = 0; i < N; ++i) {
        EXPECT_NEAR(y[0 * N + i], static_cast<double>(left[i]) / 32768.0, 0.0001);
        EXPECT_NEAR(y[1 * N + i], static_cast<double>(right[i]) / 32768.0, 0.0001);
    }
}
