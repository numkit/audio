// modules/audio/src/io/audio_io.cpp
//
// Zero-copy adapter bridging NumKit's Audio & MIDI I/O APIs to keel::audiofile over keel::ByteReader.

#include <keel/array.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/fs.h>
#include <keel/io.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/audio/io/audio_io.hpp>

#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

#include "keel/audiofile.h"
#include "keel/midi.h"

namespace numkit::audio {

namespace {

keel::String extensionFromPath(keel::StringRef path) {
    const auto dot = path.rfind('.');
    if (dot == keel::kInvalidIndex) return keel::String{};
    keel::String ext = keel::String::from(path.substr(dot + 1));
    ext.to_ascii_lower_in_place();
    return ext;
}

keel::FileReader openFileDirect(keel::StringRef path, const char *fn, const char *errId) {
    auto res = keel::FileReader::open(path);
    if (!res) {
        throw Error(keel::format("{}: could not open file: {}", fn, path),
                    0, 0, fn, "", errId);
    }
    return keel::move(res.value());
}

void audiowrite_argcheck(keel::StringRef fmt, keel::StringRef format) {
    if (fmt != "wav" && fmt != "wave" &&
        fmt != "aiff" && fmt != "aif" && fmt != "aifc" &&
        fmt != "au" && fmt != "snd") {
        throw Error(keel::format("audiowrite: unsupported format for audio encoding: '{}'", format),
                    0, 0, "audiowrite", "", "numkit:audiowrite:unsupportedFormat");
    }
}

void audiowriteMatrix_argcheck(keel::usize numFrames, keel::usize numChannels) {
    if (numFrames == 0 || numChannels == 0) {
        throw Error("audiowrite: audio matrix cannot be empty",
                    0, 0, "audiowrite", "", "numkit:audiowrite:empty");
    }
}

keel::audiofile::AudioDecodeOptions makeDecodeOpts(keel::i64 startSample, keel::i64 endSample,
                                                   bool nativeType, bool readMetadata) {
    keel::audiofile::AudioDecodeOptions opts;
    const keel::i64 s0 = (startSample < 1) ? 0 : (startSample - 1);
    opts.start_frame = keel::as<keel::u64>(s0);
    if (endSample < 0) {
        opts.end_frame = keel::Limits<keel::u64>::kMax;
    } else {
        const keel::u64 s1 = keel::as<keel::u64>(endSample);
        opts.end_frame = (s1 < opts.start_frame) ? opts.start_frame : s1;
    }
    opts.native_sample_type = nativeType;
    opts.read_metadata = readMetadata;
    opts.layout = keel::audiofile::ChannelLayout::Planar;
    return opts;
}

AudioInfo keelInfoToAudioInfo(const keel::audiofile::AudioInfo &ki) {
    AudioInfo info;
    info.format = keel::String::from(keel::audiofile::audio_format_name(ki.format));
    info.compressionMethod = keel::String::from(ki.compression_method.as_ref());
    info.numChannels = ki.channels;
    info.sampleRate = ki.sample_rate;
    info.totalSamples = ki.total_frames;
    info.duration = ki.duration_sec;
    info.bitsPerSample = ki.bits_per_sample;
    info.bitRate = ki.bit_rate_kbps;
    info.title = keel::String::from(ki.metadata.title.as_ref());
    info.artist = keel::String::from(ki.metadata.artist.as_ref());
    info.comment = keel::String::from(ki.metadata.comment.as_ref());
    return info;
}

struct PreparedAudioInput {
    keel::Array<keel::f64> promoted;
    keel::audiofile::AudioView view;
};

PreparedAudioInput prepareEncodeInput(const Value &y, keel::f64 sampleRate, bool preserveSingle) {
    const auto &d = y.dims();
    const keel::usize numFrames = d.rows();
    const keel::usize numChannels = (d.ndim() >= 2) ? d.cols() : 1;
    audiowriteMatrix_argcheck(numFrames, numChannels);

    if (sampleRate <= 0.0) sampleRate = 44100.0;

    PreparedAudioInput out;
    if (preserveSingle && y.type() == ValueType::SINGLE) {
        out.view = keel::audiofile::AudioView::from_f32(
            keel::ArrayRef<keel::f32>(y.singleData(), numFrames * numChannels),
            numFrames, keel::as<keel::u32>(numChannels), sampleRate,
            keel::audiofile::ChannelLayout::Planar);
        return out;
    }
    if (y.type() == ValueType::DOUBLE) {
        out.view = keel::audiofile::AudioView::from_f64(
            keel::ArrayRef<keel::f64>(y.doubleData(), numFrames * numChannels),
            numFrames, keel::as<keel::u32>(numChannels), sampleRate,
            keel::audiofile::ChannelLayout::Planar);
        return out;
    }

    out.promoted.resize(numFrames * numChannels);
    for (keel::usize i = 0; i < numFrames * numChannels; ++i) {
        out.promoted[i] = y.elemAsDouble(i);
    }
    out.view = keel::audiofile::AudioView::from_f64(
        keel::ArrayRef<keel::f64>(out.promoted.data(), out.promoted.size()),
        numFrames, keel::as<keel::u32>(numChannels), sampleRate,
        keel::audiofile::ChannelLayout::Planar);
    return out;
}

} // anonymous namespace

// ============================================================================
// Streaming ByteReader Audio APIs
// ============================================================================

AudioData audioread(const keel::ByteReader &reader,
                    keel::i64 startSample, keel::i64 endSample,
                    bool nativeType,
                    bool readMetadata,
                    keel::Allocator *mr) {
    const keel::audiofile::AudioFormat fmt = keel::audiofile::sniff_audio_format(reader);
    if (fmt == keel::audiofile::AudioFormat::Unknown || fmt == keel::audiofile::AudioFormat::Midi) {
        throw Error("audioread: unrecognized or unsupported audio file format",
                    0, 0, "audioread", "", "numkit:audioread:unsupportedFormat");
    }

    const auto opts = makeDecodeOpts(startSample, endSample, nativeType, readMetadata);

    Value yOut;
    bool promoteI8ToI16 = false;
    bool promoteI24ToI32 = false;
    keel::Array<keel::u8> scratchBytes;

    auto allocOut = [&](keel::u64 frames, keel::u32 channels,
                        keel::audiofile::SampleFormat sampleType) -> keel::Result<keel::MutByteRef> {
        const keel::usize nf = keel::as<keel::usize>(frames);
        const keel::usize nc = keel::as<keel::usize>(channels);
        switch (sampleType) {
            case keel::audiofile::SampleFormat::F64:
                yOut = Value::matrix(nf, nc, ValueType::DOUBLE, mr);
                return keel::MutByteRef(
                    reinterpret_cast<keel::u8 *>(yOut.doubleDataMut()),
                    nf * nc * sizeof(keel::f64));
            case keel::audiofile::SampleFormat::F32:
                yOut = Value::matrix(nf, nc, ValueType::SINGLE, mr);
                return keel::MutByteRef(
                    reinterpret_cast<keel::u8 *>(yOut.singleDataMut()),
                    nf * nc * sizeof(keel::f32));
            case keel::audiofile::SampleFormat::U8:
                yOut = Value::matrix(nf, nc, ValueType::UINT8, mr);
                return keel::MutByteRef(yOut.uint8DataMut(), nf * nc);
            case keel::audiofile::SampleFormat::I16:
                yOut = Value::matrix(nf, nc, ValueType::INT16, mr);
                return keel::MutByteRef(
                    reinterpret_cast<keel::u8 *>(yOut.int16DataMut()),
                    nf * nc * sizeof(keel::i16));
            case keel::audiofile::SampleFormat::I32:
                yOut = Value::matrix(nf, nc, ValueType::INT32, mr);
                return keel::MutByteRef(
                    reinterpret_cast<keel::u8 *>(yOut.int32DataMut()),
                    nf * nc * sizeof(keel::i32));
            case keel::audiofile::SampleFormat::I24:
                promoteI24ToI32 = true;
                scratchBytes.resize(nf * nc * 3u);
                return scratchBytes.as_mut_ref();
            case keel::audiofile::SampleFormat::I8:
                promoteI8ToI16 = true;
                scratchBytes.resize(nf * nc);
                return scratchBytes.as_mut_ref();
        }
        return keel::ErrorCode::InvalidArgument;
    };

    auto res = keel::audiofile::decode_audio_into(reader, opts, keel::audiofile::AudioOutputAllocFn(allocOut));
    if (!res) {
        throw Error(keel::format("audioread: failed to decode {} audio stream",
                                 keel::audiofile::audio_format_name(fmt)),
                    0, 0, "audioread", "", "numkit:audioread:decode");
    }

    const keel::audiofile::AudioDecodeInfo &di = res.value();
    const keel::usize frames = keel::as<keel::usize>(di.frames);
    const keel::usize channels = keel::as<keel::usize>(di.channels);

    if (frames == 0) {
        yOut = Value::matrix(0, channels, ValueType::DOUBLE, mr);
    } else if (promoteI8ToI16) {
        yOut = Value::matrix(frames, channels, ValueType::INT16, mr);
        keel::i16 *dst = yOut.int16DataMut();
        for (keel::usize i = 0; i < frames * channels; ++i) {
            const auto s8 = keel::as<keel::i8>(scratchBytes[i]);
            dst[i] = keel::as<keel::i16>(keel::as<keel::i32>(s8) << 8);
        }
    } else if (promoteI24ToI32) {
        yOut = Value::matrix(frames, channels, ValueType::INT32, mr);
        keel::i32 *dst = yOut.int32DataMut();
        for (keel::usize i = 0; i < frames * channels; ++i) {
            const keel::u32 b0 = scratchBytes[i * 3u + 0u];
            const keel::u32 b1 = scratchBytes[i * 3u + 1u];
            const keel::u32 b2 = scratchBytes[i * 3u + 2u];
            dst[i] = keel::as<keel::i32>((b0 << 8u) | (b1 << 16u) | (b2 << 24u));
        }
    }

    AudioData out;
    out.y = keel::move(yOut);
    out.sampleRate = di.sample_rate;
    out.bitsPerSample = di.bits_per_sample;
    out.numChannels = keel::as<keel::u16>(di.channels);
    out.totalSamples = di.total_source_frames;
    out.title = keel::String::from(di.metadata.title.as_ref());
    out.artist = keel::String::from(di.metadata.artist.as_ref());
    out.comment = keel::String::from(di.metadata.comment.as_ref());
    return out;
}

AudioInfo audioinfo(const keel::ByteReader &reader) {
    const keel::audiofile::AudioFormat fmt = keel::audiofile::sniff_audio_format(reader);
    if (fmt == keel::audiofile::AudioFormat::Unknown || fmt == keel::audiofile::AudioFormat::Midi) {
        throw Error("audioinfo: unrecognized or unsupported audio file format",
                    0, 0, "audioinfo", "", "numkit:audioinfo:unsupportedFormat");
    }

    auto res = keel::audiofile::read_audio_header(reader);
    if (!res) {
        throw Error(keel::format("audioinfo: failed to read {} header",
                                 keel::audiofile::audio_format_name(fmt)),
                    0, 0, "audioinfo", "", "numkit:audioinfo:header");
    }
    return keelInfoToAudioInfo(res.value().info);
}

keel::Array<keel::u8> audiowriteToBytes(const Value &y, keel::f64 sampleRate,
                                        keel::StringRef format,
                                        keel::u16 bitsPerSample,
                                        keel::StringRef title,
                                        keel::StringRef artist,
                                        keel::StringRef comment) {
    keel::String fmt = keel::String::from(format);
    fmt.to_ascii_lower_in_place();
    audiowrite_argcheck(fmt.as_ref(), format);

    if (bitsPerSample != 8 && bitsPerSample != 16 && bitsPerSample != 24 &&
        bitsPerSample != 32 && bitsPerSample != 64) {
        bitsPerSample = 16;
    }

    const bool isWav = (fmt == "wav" || fmt == "wave");
    const bool isAiff = (fmt == "aiff" || fmt == "aif" || fmt == "aifc");

    auto input = prepareEncodeInput(y, sampleRate, /*preserveSingle=*/(bitsPerSample == 32));
    keel::audiofile::AudioEncodeOptions opts;
    opts.bits_per_sample = bitsPerSample;
    opts.float_samples = (y.type() == ValueType::SINGLE && bitsPerSample == 32) || (bitsPerSample == 64);
    opts.title = title;
    opts.artist = artist;
    opts.comment = comment;

    const keel::audiofile::AudioFormat targetFmt =
        isWav ? keel::audiofile::AudioFormat::Wav
              : (isAiff ? keel::audiofile::AudioFormat::Aiff : keel::audiofile::AudioFormat::Au);

    auto res = keel::audiofile::encode_audio(input.view, targetFmt, opts);
    if (!res) {
        throw Error(keel::format("audiowrite: failed to encode {} stream",
                                 keel::audiofile::audio_format_name(targetFmt)),
                    0, 0, "audiowrite", "", "numkit:audiowrite:encode");
    }
    return keel::move(res.value());
}

// ============================================================================
// File-Path Audio Convenience APIs
// ============================================================================

AudioData audioread(keel::StringRef path,
                    keel::i64 startSample, keel::i64 endSample,
                    bool nativeType,
                    bool readMetadata,
                    keel::Allocator *mr) {
    auto reader = openFileDirect(path, "audioread", "numkit:audioread:fileNotFound");
    return audioread(reader, startSample, endSample, nativeType, readMetadata, mr);
}

AudioInfo audioinfo(keel::StringRef path) {
    auto reader = openFileDirect(path, "audioinfo", "numkit:audioinfo:fileNotFound");
    return audioinfo(reader);
}

void audiowrite(keel::StringRef path, const Value &y, keel::f64 sampleRate,
                keel::u16 bitsPerSample,
                keel::StringRef title,
                keel::StringRef artist,
                keel::StringRef comment) {
    keel::String ext = extensionFromPath(path);
    if (ext.empty()) ext.assign("wav");
    auto bytes = audiowriteToBytes(y, sampleRate, ext.as_ref(), bitsPerSample, title, artist, comment);
    auto err = keel::fs_write_file(path, bytes.as_ref());
    if (err.is_err()) {
        throw Error(keel::format("audiowrite: could not create output file: {}", path),
                    0, 0, "audiowrite", "", "numkit:audiowrite:fileCreateFailed");
    }
}

// ============================================================================
// Streaming ByteReader MIDI APIs
// ============================================================================

MidiInfo midiinfo(const keel::ByteReader &reader) {
    auto res = keel::audiofile::read_midi_info(reader);
    if (!res) {
        throw Error("midiinfo: invalid or unsupported MIDI file",
                    0, 0, "midiinfo", "", "numkit:midiinfo:midi");
    }
    const auto &ki = res.value();
    MidiInfo info;
    info.format = ki.format;
    info.numTracks = ki.num_tracks;
    info.ticksPerQuarterNote = ki.ticks_per_quarter_note;
    info.initialTempoBpm = ki.initial_tempo_bpm;
    info.duration = ki.duration_sec;
    info.totalNotes = ki.total_notes;
    info.trackName = keel::String::from(ki.track_name.as_ref());
    return info;
}

Value midiread(const keel::ByteReader &reader, keel::Allocator *mr) {
    auto res = keel::audiofile::decode_midi(reader);
    if (!res) {
        throw Error("midiread: invalid or unsupported MIDI file",
                    0, 0, "midiread", "", "numkit:midiread:midi");
    }

    const auto &notes = res.value();
    const keel::usize n = notes.size();
    Value mat = Value::matrix(n, 6, ValueType::DOUBLE, mr);
    if (n == 0) return mat;

    keel::f64 *d = mat.doubleDataMut();
    for (keel::usize i = 0; i < n; ++i) {
        d[0 * n + i] = keel::as<keel::f64>(notes[i].track + 1);
        d[1 * n + i] = keel::as<keel::f64>(notes[i].channel + 1);
        d[2 * n + i] = keel::as<keel::f64>(notes[i].note_number);
        d[3 * n + i] = keel::as<keel::f64>(notes[i].velocity);
        d[4 * n + i] = notes[i].start_time_sec;
        d[5 * n + i] = notes[i].end_time_sec;
    }
    return mat;
}

keel::Array<keel::u8> midiwriteToBytes(const Value &notesMatrix,
                                       keel::u16 ticksPerQuarterNote,
                                       keel::f64 tempoBpm) {
    const auto &d = notesMatrix.dims();
    const keel::usize numNotes = d.rows();
    if (numNotes == 0 || d.cols() < 5) {
        throw Error("midiwrite: note matrix must be N x 6 [Track, Channel, Note, Velocity, Start, End]",
                    0, 0, "midiwrite", "", "numkit:midiwrite:dims");
    }

    keel::Array<keel::audiofile::MidiNote> notes(numNotes);
    for (keel::usize i = 0; i < numNotes; ++i) {
        keel::i32 trk = 0;
        if (d.cols() >= 1) {
            trk = keel::max(0, keel::as<keel::i32>(notesMatrix.elemAsDouble(0 * numNotes + i)) - 1);
        }
        keel::i32 ch = 0;
        if (d.cols() >= 2) {
            ch = keel::clamp(keel::as<keel::i32>(notesMatrix.elemAsDouble(1 * numNotes + i)) - 1, 0, 15);
        }
        keel::i32 noteNum = 60;
        if (d.cols() >= 3) {
            noteNum = keel::clamp(keel::as<keel::i32>(notesMatrix.elemAsDouble(2 * numNotes + i)), 0, 127);
        }
        keel::i32 vel = 64;
        if (d.cols() >= 4) {
            vel = keel::clamp(keel::as<keel::i32>(notesMatrix.elemAsDouble(3 * numNotes + i)), 0, 127);
        }
        const keel::f64 startSec = (d.cols() >= 5) ? keel::max(0.0, notesMatrix.elemAsDouble(4 * numNotes + i)) : 0.0;
        const keel::f64 endSec = (d.cols() >= 6)
            ? keel::max(startSec, notesMatrix.elemAsDouble(5 * numNotes + i))
            : (startSec + 0.5);

        keel::audiofile::MidiNote kn;
        kn.track = keel::as<keel::u16>(trk);
        kn.channel = keel::as<keel::u8>(ch);
        kn.note_number = keel::as<keel::u8>(noteNum);
        kn.velocity = keel::as<keel::u8>(vel);
        kn.start_time_sec = startSec;
        kn.end_time_sec = endSec;
        kn.duration_sec = endSec - startSec;
        notes[i] = kn;
    }

    keel::audiofile::MidiEncodeOptions opts;
    opts.ticks_per_quarter_note = ticksPerQuarterNote;
    opts.tempo_bpm = tempoBpm;

    auto res = keel::audiofile::encode_midi(notes.as_ref(), opts);
    if (!res) {
        throw Error("midiwrite: failed to encode MIDI notes",
                    0, 0, "midiwrite", "", "numkit:midiwrite:encode");
    }
    return keel::move(res.value());
}

} // namespace numkit::audio
