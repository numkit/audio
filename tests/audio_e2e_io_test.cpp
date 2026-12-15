// modules/audio/tests/audio_e2e_io_test.cpp
#include <gtest/gtest.h>
#include <numkit/bundle/standard_library.hpp>
#include <numkit/bundle/standard_engine.hpp>
#include <numkit/sys/vfs.hpp>
#include <keel/fs.h>
#include <keel/array.h>
#include <cstring>
#include <vector>
#include <numkit/value/subscripts.hpp>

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

    engine_->eval("Fs = 44100; t = (0:999)' / Fs; y = [0.8*sin(2*pi*440*t), 0.4*sin(2*pi*880*t)];");
    engine_->eval("audiowrite('e2e_audio.wav', y, Fs, 'Title', 'Sine440', 'Artist', 'E2E Test');");

    engine_->eval("info = audioinfo('e2e_audio.wav');");
    EXPECT_DOUBLE_EQ(elemAsDouble(engine_->eval("info.SampleRate"), 0), 44100.0);
    EXPECT_DOUBLE_EQ(elemAsDouble(engine_->eval("info.NumChannels"), 0), 2.0);
    EXPECT_DOUBLE_EQ(elemAsDouble(engine_->eval("info.TotalSamples"), 0), 1000.0);

    engine_->eval("[y_read, Fs_read] = audioread('e2e_audio.wav');");
    EXPECT_DOUBLE_EQ(elemAsDouble(engine_->eval("Fs_read"), 0), 44100.0);
    EXPECT_DOUBLE_EQ(elemAsDouble(engine_->eval("size(y_read, 1)"), 0), 1000.0);
    EXPECT_DOUBLE_EQ(elemAsDouble(engine_->eval("size(y_read, 2)"), 0), 2.0);

    engine_->eval("[y_sub, Fs_sub] = audioread('e2e_audio.wav', [100, 199]);");
    EXPECT_DOUBLE_EQ(elemAsDouble(engine_->eval("size(y_sub, 1)"), 0), 100.0);
}

TEST_F(AudioE2EIoTest, AiffWorkflow) {
    trackFile("e2e_audio.aiff");

    engine_->eval("Fs = 48000; y = 0.5 * sin(2*pi*500*(0:499)' / Fs);");
    engine_->eval("audiowrite('e2e_audio.aiff', y, Fs, 'BitsPerSample', 24);");

    engine_->eval("info = audioinfo('e2e_audio.aiff');");
    EXPECT_NEAR(elemAsDouble(engine_->eval("info.SampleRate"), 0), 48000.0, 0.1);
    EXPECT_DOUBLE_EQ(elemAsDouble(engine_->eval("info.BitsPerSample"), 0), 24.0);

    engine_->eval("[y_read, Fs_read] = audioread('e2e_audio.aiff');");
    EXPECT_NEAR(elemAsDouble(engine_->eval("Fs_read"), 0), 48000.0, 0.1);
    EXPECT_DOUBLE_EQ(elemAsDouble(engine_->eval("size(y_read, 1)"), 0), 500.0);
}

TEST_F(AudioE2EIoTest, AuWorkflow) {
    trackFile("e2e_audio.au");

    engine_->eval("Fs = 16000; y = 0.6 * sin(2*pi*300*(0:299)' / Fs);");
    engine_->eval("audiowrite('e2e_audio.au', y, Fs, 'BitsPerSample', 16);");

    engine_->eval("info = audioinfo('e2e_audio.au');");
    EXPECT_DOUBLE_EQ(elemAsDouble(engine_->eval("info.SampleRate"), 0), 16000.0);

    engine_->eval("[y_read, Fs_read] = audioread('e2e_audio.au');");
    EXPECT_DOUBLE_EQ(elemAsDouble(engine_->eval("Fs_read"), 0), 16000.0);
    EXPECT_DOUBLE_EQ(elemAsDouble(engine_->eval("size(y_read, 1)"), 0), 300.0);
}

TEST_F(AudioE2EIoTest, MidiWorkflow) {
    trackFile("e2e_music.mid");

    engine_->eval("notes = [1, 1, 60, 90, 0.0, 0.5; 1, 1, 64, 95, 0.5, 1.0; 1, 1, 67, 100, 1.0, 1.5];");
    engine_->eval("midiwrite('e2e_music.mid', notes, 480, 120);");

    engine_->eval("minfo = midiinfo('e2e_music.mid');");
    EXPECT_DOUBLE_EQ(elemAsDouble(engine_->eval("minfo.TotalNotes"), 0), 3.0);
    EXPECT_DOUBLE_EQ(elemAsDouble(engine_->eval("minfo.InitialTempoBpm"), 0), 120.0);

    engine_->eval("[notes_read, info_read] = midiread('e2e_music.mid');");
    EXPECT_DOUBLE_EQ(elemAsDouble(engine_->eval("size(notes_read, 1)"), 0), 3.0);
    EXPECT_DOUBLE_EQ(elemAsDouble(engine_->eval("size(notes_read, 2)"), 0), 6.0);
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

    auto expectAudioreadErr = [&](const char *expr, const char *expectedId) {
        try {
            engine_->eval(expr);
            FAIL() << "Expected Error for: " << expr;
        } catch (const numkit::Error &e) {
            EXPECT_STREQ(e.identifier().c_str(), expectedId) << expr;
        }
    };
    expectAudioreadErr("audioread('bad_oob.wav', 'foobar');", "numkit:audioread:dataType");
    expectAudioreadErr("audioread('bad_oob.wav', 'native', [1 2]);", "numkit:audioread:samples");
    expectAudioreadErr("audioread('bad_oob.wav', [10]);", "numkit:audioread:samples");
    expectAudioreadErr("audioread('bad_oob.wav', [20 10]);", "numkit:audioread:samples");
    expectAudioreadErr("audioread('bad_oob.wav', 'double', 'native');", "numkit:audioread:samples");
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
    StreamingTestFS() = default;

    keel::String readFile(keel::StringRef) override {
        ++fullReadCalls;
        return keel::String(keel::StringRef(reinterpret_cast<const char *>(bytes_.data()), bytes_.size()));
    }
    void writeFile(keel::StringRef, keel::StringRef) override {}
    void writeFileBytes(keel::StringRef, keel::StringRef bytes) override {
        bytes_.resize(bytes.size());
        if (!bytes.empty()) {
            std::memcpy(bytes_.data(), bytes.data(), bytes.size());
        }
    }
    bool exists(keel::StringRef p) override { return p == "big.wav" || p == "/big.wav"; }
    keel::String name() const override { return keel::String::from("streamfs"); }

    keel::UniquePtr<keel::ByteReader> openRead(keel::StringRef) override {
        return keel::make_unique<CountingRangeReader>(bytes_, totalBytesRead);
    }

    keel::usize fileSize() const noexcept { return bytes_.size(); }

    keel::u64 totalBytesRead = 0;
    keel::u64 fullReadCalls = 0;

private:
    keel::Array<keel::u8> bytes_;
};

} // namespace

TEST_F(AudioE2EIoTest, VfsStreamingReadsOnlyRequestedSlice) {
    const keel::usize N = 50000;
    Value y = Value::matrix(N, 2, ValueType::DOUBLE);
    keel::f64 *p = y.dataMut<keel::f64>();
    for (keel::usize i = 0; i < N; ++i) {
        p[0 * N + i] = static_cast<keel::f64>(i % 1000) / 1000.0 - 0.5;
        p[1 * N + i] = 0.25;
    }

    auto fs = keel::make_unique<StreamingTestFS>();
    StreamingTestFS *fsPtr = fs.get();
    engine_->registerVirtualFS(keel::move(fs));

    engine_->setVariable("y_big", y);
    engine_->eval("audiowrite('streamfs:big.wav', y_big, 48000, 'BitsPerSample', 16, "
                  "'Title', 'BigTitle', 'Artist', 'BigArtist');");
    ASSERT_GT(fsPtr->fileSize(), 200000u);

    engine_->eval("info = audioinfo('streamfs:big.wav');");
    EXPECT_EQ(fsPtr->fullReadCalls, 0u);
    EXPECT_LT(fsPtr->totalBytesRead, 1024u);
    EXPECT_DOUBLE_EQ(elemAsDouble(engine_->eval("info.TotalSamples"), 0), static_cast<double>(N));
    EXPECT_EQ(engine_->eval("info.Title").toString(), "BigTitle");

    fsPtr->totalBytesRead = 0;
    engine_->eval("[seg, fs_out] = audioread('streamfs:big.wav', [20001, 20100]);");
    EXPECT_EQ(fsPtr->fullReadCalls, 0u);
    EXPECT_LT(fsPtr->totalBytesRead, 2048u);
    EXPECT_DOUBLE_EQ(elemAsDouble(engine_->eval("fs_out"), 0), 48000.0);
    Value seg = engine_->eval("seg");
    ASSERT_EQ(seg.dims().rows(), 100u);
    ASSERT_EQ(seg.dims().cols(), 2u);
    for (keel::usize i = 0; i < 100; ++i) {
        EXPECT_NEAR(seg.data<keel::f64>()[0 * 100 + i], p[0 * N + 20000 + i], 1e-4);
        EXPECT_NEAR(seg.data<keel::f64>()[1 * 100 + i], 0.25, 1e-4);
    }
}
