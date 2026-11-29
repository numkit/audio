// toolboxes/audio/tests/audio_e2e_io_test.cpp
#include <gtest/gtest.h>
#include <numkit/audio/io/audio_io.hpp>
#include <numkit/core/standard_library.hpp>
#include <numkit/core/standard_engine.hpp>
#include <numkit/sys/vfs.hpp>
#include <keel/fs.h>
#include <vector>

using namespace numkit;

class AudioE2EIoTest : public ::testing::Test {
protected:
    void SetUp() override {
        engine_ = makeStandardEngine();
    }

    void TearDown() override {
        for (const auto &f : createdFiles_) {
            (void)keel::fs_remove(f);
        }
    }

    void trackFile(const std::string &path) {
        createdFiles_.push_back(path);
    }

    keel::UniquePtr<Engine> engine_;
    std::vector<std::string> createdFiles_;
};

TEST_F(AudioE2EIoTest, WavFullWorkflow) {
    trackFile("e2e_audio.wav");

    // Generate signal and write WAV
    engine_->eval("Fs = 44100; t = (0:999)' / Fs; y = [0.8*sin(2*pi*440*t), 0.4*sin(2*pi*880*t)];");
    engine_->eval("audiowrite('e2e_audio.wav', y, Fs, 'Title', 'Sine440', 'Artist', 'E2E Test');");

    // Info
    engine_->eval("info = audioinfo('e2e_audio.wav');");
    EXPECT_DOUBLE_EQ(engine_->eval("info.SampleRate").elemAsDouble(0), 44100.0);
    EXPECT_DOUBLE_EQ(engine_->eval("info.NumChannels").elemAsDouble(0), 2.0);
    EXPECT_DOUBLE_EQ(engine_->eval("info.TotalSamples").elemAsDouble(0), 1000.0);

    // Read full
    engine_->eval("[y_read, Fs_read] = audioread('e2e_audio.wav');");
    EXPECT_DOUBLE_EQ(engine_->eval("Fs_read").elemAsDouble(0), 44100.0);
    EXPECT_DOUBLE_EQ(engine_->eval("size(y_read, 1)").elemAsDouble(0), 1000.0);
    EXPECT_DOUBLE_EQ(engine_->eval("size(y_read, 2)").elemAsDouble(0), 2.0);

    // Read range
    engine_->eval("[y_sub, Fs_sub] = audioread('e2e_audio.wav', [100, 199]);");
    EXPECT_DOUBLE_EQ(engine_->eval("size(y_sub, 1)").elemAsDouble(0), 100.0);
}

TEST_F(AudioE2EIoTest, AiffWorkflow) {
    trackFile("e2e_audio.aiff");

    engine_->eval("Fs = 48000; y = 0.5 * sin(2*pi*500*(0:499)' / Fs);");
    engine_->eval("audiowrite('e2e_audio.aiff', y, Fs, 'BitsPerSample', 24);");

    engine_->eval("info = audioinfo('e2e_audio.aiff');");
    EXPECT_NEAR(engine_->eval("info.SampleRate").elemAsDouble(0), 48000.0, 0.1);
    EXPECT_DOUBLE_EQ(engine_->eval("info.BitsPerSample").elemAsDouble(0), 24.0);

    engine_->eval("[y_read, Fs_read] = audioread('e2e_audio.aiff');");
    EXPECT_NEAR(engine_->eval("Fs_read").elemAsDouble(0), 48000.0, 0.1);
    EXPECT_DOUBLE_EQ(engine_->eval("size(y_read, 1)").elemAsDouble(0), 500.0);
}

TEST_F(AudioE2EIoTest, AuWorkflow) {
    trackFile("e2e_audio.au");

    engine_->eval("Fs = 16000; y = 0.6 * sin(2*pi*300*(0:299)' / Fs);");
    engine_->eval("audiowrite('e2e_audio.au', y, Fs, 'BitsPerSample', 16);");

    engine_->eval("info = audioinfo('e2e_audio.au');");
    EXPECT_DOUBLE_EQ(engine_->eval("info.SampleRate").elemAsDouble(0), 16000.0);

    engine_->eval("[y_read, Fs_read] = audioread('e2e_audio.au');");
    EXPECT_DOUBLE_EQ(engine_->eval("Fs_read").elemAsDouble(0), 16000.0);
    EXPECT_DOUBLE_EQ(engine_->eval("size(y_read, 1)").elemAsDouble(0), 300.0);
}

TEST_F(AudioE2EIoTest, MidiWorkflow) {
    trackFile("e2e_music.mid");

    // [Track, Channel, Note, Velocity, StartTime, EndTime]
    engine_->eval("notes = [1, 1, 60, 90, 0.0, 0.5; 1, 1, 64, 95, 0.5, 1.0; 1, 1, 67, 100, 1.0, 1.5];");
    engine_->eval("midiwrite('e2e_music.mid', notes, 480, 120);");

    engine_->eval("minfo = midiinfo('e2e_music.mid');");
    EXPECT_DOUBLE_EQ(engine_->eval("minfo.TotalNotes").elemAsDouble(0), 3.0);
    EXPECT_DOUBLE_EQ(engine_->eval("minfo.InitialTempoBpm").elemAsDouble(0), 120.0);

    engine_->eval("[notes_read, info_read] = midiread('e2e_music.mid');");
    EXPECT_DOUBLE_EQ(engine_->eval("size(notes_read, 1)").elemAsDouble(0), 3.0);
    EXPECT_DOUBLE_EQ(engine_->eval("size(notes_read, 2)").elemAsDouble(0), 6.0);
}

TEST_F(AudioE2EIoTest, RejectsEmptyAndInvalidParameters) {
    EXPECT_THROW(engine_->eval("audiowrite('bad_oob.wav', zeros(4, 1), []);"), numkit::Error);
    EXPECT_THROW(engine_->eval("audiowrite('bad_oob.wav', zeros(4, 1), 44100, 'BitsPerSample', []);"), numkit::Error);
    EXPECT_THROW(engine_->eval("audiowrite('bad_oob.wav', zeros(4, 1), 44100, 'BitsPerSample', -8);"), numkit::Error);
    EXPECT_THROW(engine_->eval("audiowrite('bad_oob.wav', zeros(4, 1), 44100, 'BitsPerSample', Inf);"), numkit::Error);
    EXPECT_THROW(engine_->eval("midiwrite('bad_oob.mid', [1 1 60 90 0 0.5], -1);"), numkit::Error);
    EXPECT_THROW(engine_->eval("midiwrite('bad_oob.mid', [1 1 60 90 0 0.5], 480, NaN);"), numkit::Error);
    EXPECT_THROW(engine_->eval("spectralFlux([4 1; 3 2; 2 3; 1 4], [100; 200; 300; 400], 'NormType', []);"), numkit::Error);
    EXPECT_THROW(engine_->eval("pitch(zeros(1600, 1), 8000, 'Range', 'ab');"), numkit::Error);
    EXPECT_THROW(engine_->eval("pitch(zeros(1600, 1), 8000, 'Range', [NaN 400]);"), numkit::Error);
}

namespace {

class CountingRangeReader final : public keel::ByteReader {
public:
    CountingRangeReader(const keel::Array<keel::u8> &data, keel::u64 &bytesReadOut) noexcept
        : data_(data), bytesRead_(bytesReadOut) {}

    [[nodiscard]] keel::u64 size() const noexcept override {
        return keel::as<keel::u64>(data_.size());
    }

    [[nodiscard]] keel::Result<keel::usize> read_at(keel::u64 offset,
                                                    keel::MutArrayRef<keel::u8> buf) const noexcept override {
        if (buf.empty() || offset >= size()) return keel::usize{0};
        const keel::usize off = keel::as<keel::usize>(offset);
        const keel::usize avail = data_.size() - off;
        const keel::usize n = (buf.size() < avail) ? buf.size() : avail;
        keel::mem_copy(buf.data(), data_.data() + off, n);
        bytesRead_ += keel::as<keel::u64>(n);
        return n;
    }

private:
    const keel::Array<keel::u8> &data_;
    keel::u64 &bytesRead_;
};

class StreamingTestFS final : public numkit::VirtualFS {
public:
    explicit StreamingTestFS(keel::Array<keel::u8> fileBytes) : bytes_(keel::move(fileBytes)) {}

    keel::String readFile(keel::StringRef) override {
        ++fullReadCalls;
        return keel::String(keel::StringRef(reinterpret_cast<const char *>(bytes_.data()), bytes_.size()));
    }
    void writeFile(keel::StringRef, keel::StringRef) override {}
    bool exists(keel::StringRef p) override { return p == "big.wav" || p == "/big.wav"; }
    keel::String name() const override { return keel::String::from("streamfs"); }

    keel::UniquePtr<keel::ByteReader> openRead(keel::StringRef) override {
        return keel::make_unique<CountingRangeReader>(bytes_, totalBytesRead);
    }

    keel::u64 totalBytesRead = 0;
    keel::u64 fullReadCalls = 0;

private:
    keel::Array<keel::u8> bytes_;
};

} // namespace

TEST_F(AudioE2EIoTest, VfsStreamingReadsOnlyRequestedSlice) {
    // 50,000 stereo 16-bit frames = 200,000 bytes payload + header
    const keel::usize N = 50000;
    Value y = Value::matrix(N, 2, ValueType::DOUBLE);
    keel::f64 *p = y.doubleDataMut();
    for (keel::usize i = 0; i < N; ++i) {
        p[0 * N + i] = static_cast<keel::f64>(i % 1000) / 1000.0 - 0.5;
        p[1 * N + i] = 0.25;
    }
    auto wavBytes = numkit::audio::audiowriteToBytes(y, 48000.0, "wav", 16, "BigTitle", "BigArtist");
    ASSERT_GT(wavBytes.size(), 200000u);

    auto fs = keel::make_unique<StreamingTestFS>(keel::move(wavBytes));
    StreamingTestFS *fsPtr = fs.get();
    engine_->registerVirtualFS(keel::move(fs));

    // 1. audioinfo must read only headers + trailing LIST INFO (< 1 KB), never the 200 KB payload.
    engine_->eval("info = audioinfo('streamfs:big.wav');");
    EXPECT_EQ(fsPtr->fullReadCalls, 0u);
    EXPECT_LT(fsPtr->totalBytesRead, 1024u);
    EXPECT_DOUBLE_EQ(engine_->eval("info.TotalSamples").elemAsDouble(0), static_cast<double>(N));
    EXPECT_EQ(engine_->eval("info.Title").toString(), "BigTitle");

    // 2. audioread of 100 frames [20001, 20100] = 400 bytes of samples + ~44 bytes header (< 2 KB).
    fsPtr->totalBytesRead = 0;
    engine_->eval("[seg, fs_out] = audioread('streamfs:big.wav', [20001, 20100]);");
    EXPECT_EQ(fsPtr->fullReadCalls, 0u);
    EXPECT_LT(fsPtr->totalBytesRead, 2048u);
    EXPECT_DOUBLE_EQ(engine_->eval("fs_out").elemAsDouble(0), 48000.0);
    Value seg = engine_->eval("seg");
    ASSERT_EQ(seg.dims().rows(), 100u);
    ASSERT_EQ(seg.dims().cols(), 2u);
    for (keel::usize i = 0; i < 100; ++i) {
        EXPECT_NEAR(seg.doubleData()[0 * 100 + i], p[0 * N + 20000 + i], 1e-4);
        EXPECT_NEAR(seg.doubleData()[1 * 100 + i], 0.25, 1e-4);
    }
}
