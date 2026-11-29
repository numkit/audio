/// @file audio_io.hpp
/// @ingroup group_audio
// modules/audio/include/numkit/audio/io/audio_io.hpp
//
// Unified Audio & MIDI I/O facade for NumKit backed by keel::ByteReader and keel::audiofile.

#pragma once

#include <keel/array.h>
#include <keel/core.h>
#include <keel/io.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <numkit/value/value.hpp>

namespace numkit::audio {

/// @addtogroup group_audio
/// @{

/// @brief Decoded audio waveform data and basic metadata.
struct AudioData {
    Value y;                       ///< Audio data matrix `N x C` (samples along rows, channels along columns).
    keel::f64 sampleRate = 0.0;    ///< Sampling frequency `Fs` in Hz.
    keel::u16 bitsPerSample = 16;  ///< Quantization bit depth per sample.
    keel::u16 numChannels = 1;     ///< Number of audio channels.
    keel::u64 totalSamples = 0;    ///< Total number of sample frames per channel.
    keel::String title;            ///< Embedded track title metadata.
    keel::String artist;           ///< Embedded artist metadata.
    keel::String comment;          ///< Embedded comment or description metadata.
};

/// @brief Audio file metadata container (`info = audioinfo(filename)`).
struct AudioInfo {
    keel::String format;            ///< Container format (e.g. `"wav"`, `"flac"`, `"mp3"`, `"aiff"`, `"au"`).
    keel::String compressionMethod; ///< Audio compression codec name.
    keel::u32 numChannels = 0;      ///< Number of audio channels.
    keel::f64 sampleRate = 0.0;     ///< Sampling rate in Hz.
    keel::u64 totalSamples = 0;     ///< Total sample frames in file.
    keel::f64 duration = 0.0;       ///< Total duration in seconds.
    keel::u16 bitsPerSample = 0;    ///< Bits per sample.
    keel::u32 bitRate = 0;          ///< Bitrate in kbps.
    keel::String title;             ///< Track title.
    keel::String artist;            ///< Track artist.
    keel::String comment;           ///< Comment or description.
};

/// @brief Standard MIDI File metadata container (`info = midiinfo(filename)`).
struct MidiInfo {
    keel::u16 format = 0;               ///< SMF format (0, 1, or 2).
    keel::u16 numTracks = 0;            ///< Number of tracks.
    keel::u16 ticksPerQuarterNote = 480;///< Resolution in ticks per quarter note (0 for SMPTE).
    keel::f64 initialTempoBpm = 120.0;  ///< Initial tempo in BPM.
    keel::f64 duration = 0.0;           ///< Total duration in seconds.
    keel::u64 totalNotes = 0;           ///< Total note-on events.
    keel::String trackName;             ///< First track name metadata.
};

// ── Streaming ByteReader Audio APIs (VFS / Native / Memory Unified) ──────────

/// @brief Decodes audio from a random-access ByteReader directly into a Value matrix (zero-copy).
/// @param reader Random-access byte source (FileReader, MemoryReader, or VFS stream).
/// @param startSample 1-based inclusive start frame index.
/// @param endSample 1-based inclusive end frame index (-1 for end of stream).
/// @param nativeType True to return native integer/single sample types; false for normalized double.
/// @param readMetadata False to skip optional metadata chunks (faster for chunked audioread).
/// @param mr Allocator for the output matrix.
AudioData audioread(const keel::ByteReader &reader,
                    keel::i64 startSample = 1, keel::i64 endSample = -1,
                    bool nativeType = false,
                    bool readMetadata = true,
                    keel::Allocator *mr = nullptr);

/// @brief Reads audio header and metadata from a ByteReader without decoding sample payloads.
AudioInfo audioinfo(const keel::ByteReader &reader);

/// @brief Encodes audio matrix `y` (`N x C`) into an audio file byte buffer (`"wav"`, `"aiff"`, `"au"`).
keel::Array<keel::u8> audiowriteToBytes(const Value &y, keel::f64 sampleRate,
                                        keel::StringRef format = "wav",
                                        keel::u16 bitsPerSample = 16,
                                        keel::StringRef title = "",
                                        keel::StringRef artist = "",
                                        keel::StringRef comment = "");

// ── File-Path Audio Convenience APIs (backed by keel::FileReader) ────────────

AudioData audioread(keel::StringRef path,
                    keel::i64 startSample = 1, keel::i64 endSample = -1,
                    bool nativeType = false,
                    bool readMetadata = true,
                    keel::Allocator *mr = nullptr);

AudioInfo audioinfo(keel::StringRef path);

void audiowrite(keel::StringRef path, const Value &y, keel::f64 sampleRate,
                keel::u16 bitsPerSample = 16,
                keel::StringRef title = "",
                keel::StringRef artist = "",
                keel::StringRef comment = "");

// ── Streaming ByteReader MIDI APIs ───────────────────────────────────────────

/// @brief Decodes MIDI note matrix `[Track, Channel, Note, Velocity, StartSec, EndSec]` (`N x 6`).
Value midiread(const keel::ByteReader &reader, keel::Allocator *mr = nullptr);

/// @brief Reads MIDI metadata from a ByteReader.
MidiInfo midiinfo(const keel::ByteReader &reader);

/// @brief Encodes note matrix (`N x 6`) into a Standard MIDI File (SMF Format 0) byte buffer.
keel::Array<keel::u8> midiwriteToBytes(const Value &notesMatrix,
                                       keel::u16 ticksPerQuarterNote = 480,
                                       keel::f64 tempoBpm = 120.0);

/// @}
} // namespace numkit::audio
