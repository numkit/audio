// modules/audio/tests/test_vfs.hpp
#pragma once

#include <keel/array.h>
#include <keel/hash_map.h>
#include <keel/io.h>
#include <keel/memory.h>
#include <keel/string.h>
#include <numkit/sys/vfs.hpp>

#include <cstring>
#include <string>

namespace audio_test {

class MemByteReader final : public keel::ByteReader {
public:
    explicit MemByteReader(const keel::Array<keel::u8> &data) noexcept : data_(data) {}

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
        return n;
    }

private:
    const keel::Array<keel::u8> &data_;
};

class MemoryAudioFS final : public numkit::VirtualFS {
public:
    keel::String readFile(keel::StringRef p) override {
        if (const auto *b = files_.get(normKey(p))) {
            return keel::String(keel::StringRef(reinterpret_cast<const char *>(b->data()), b->size()));
        }
        return {};
    }

    void writeFile(keel::StringRef p, keel::StringRef content) override {
        writeFileBytes(p, content);
    }

    void writeFileBytes(keel::StringRef p, keel::StringRef bytes) override {
        keel::Array<keel::u8> buf(bytes.size());
        if (!bytes.empty()) {
            std::memcpy(buf.data(), bytes.data(), bytes.size());
        }
        files_.put(keel::String::from(normKey(p)), keel::move(buf));
    }

    void setFile(keel::StringRef p, const void *data, keel::usize size) {
        keel::Array<keel::u8> buf(size);
        if (size > 0 && data) {
            std::memcpy(buf.data(), data, size);
        }
        files_.put(keel::String::from(normKey(p)), keel::move(buf));
    }

    const keel::Array<keel::u8> *getFile(keel::StringRef p) const {
        return files_.get(normKey(p));
    }

    bool exists(keel::StringRef p) override {
        return files_.contains(normKey(p));
    }

    keel::String name() const override { return keel::String::from("memfs"); }

    keel::UniquePtr<keel::ByteReader> openRead(keel::StringRef p) override {
        if (const auto *b = files_.get(normKey(p))) {
            return keel::make_unique<MemByteReader>(*b);
        }
        static const keel::Array<keel::u8> kEmpty;
        return keel::make_unique<MemByteReader>(kEmpty);
    }

private:
    static keel::StringRef normKey(keel::StringRef p) noexcept {
        if (!p.empty() && p.front() == '/') return p.substr(1);
        return p;
    }

    keel::HashMap<keel::String, keel::Array<keel::u8>> files_;
};

} // namespace audio_test
