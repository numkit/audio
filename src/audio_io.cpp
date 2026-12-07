// src/audio_io.cpp
//
// Audio & MIDI file I/O — C++ Value API over FsContext and keel::audiofile.

#include <keel/arena.h>
#include <keel/array.h>
#include <keel/audiofile.h>
#include <keel/core.h>
#include <keel/format.h>
#include <keel/io.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/midi.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/utf8.h>

#include <numkit/audio.hpp>
#include <numkit/sys/fs_context.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>

namespace numkit::audio {

namespace {

const FsContext &resolveFs(const FsContext *fs)
{
    return fs ? *fs : FsContext::defaultNative();
}

keel::String lowerExtension(keel::StringRef path)
{
    const keel::usize dot = path.rfind('.');
    if (dot == keel::kInvalidIndex) return {};
    keel::String ext = keel::String::from(path.substr(dot + 1u));
    ext.to_ascii_lower_in_place();
    return ext;
}

Value midiInfoStruct(const keel::audiofile::MidiInfo &ki, keel::Allocator *mr)
{
    Value s = Value::structure(mr);
    s.field("Format") = Value::scalar(keel::as<keel::f64>(ki.format), mr);
    s.field("NumTracks") = Value::scalar(keel::as<keel::f64>(ki.num_tracks), mr);
    s.field("TicksPerQuarterNote") = Value::scalar(keel::as<keel::f64>(ki.ticks_per_quarter_note), mr);
    s.field("InitialTempoBpm") = Value::scalar(ki.initial_tempo_bpm, mr);
    s.field("Duration") = Value::scalar(ki.duration_sec, mr);
    s.field("TotalNotes") = Value::scalar(keel::as<keel::f64>(ki.total_notes), mr);
    s.field("TrackName") = Value::fromString(ki.track_name.as_ref(), mr);
    return s;
}

} // namespace

void audioread(keel::MutArrayRef<Value> outs, const Value &filename, const Value &samplesOrType,
               const Value &dataType, const FsContext *fs, keel::Allocator *mr)
{
    if (!filename.isChar() && !filename.isString())
        throw Error("audioread: filename must be a string",
                    0, 0, "audioread", "", "numkit:audioread:type");

    const keel::String path = filename.toString();
    keel::i64 startSample = 1;
    keel::i64 endSample = -1;
    bool nativeType = false;

    const Value *const extras[2] = {&samplesOrType, &dataType};
    for (const Value *arg : extras) {
        if (arg->isUnset()) continue;
        if (arg->isChar() || arg->isString()) {
            keel::String opt = arg->toString();
            opt.to_ascii_lower_in_place();
            if (opt == "native") nativeType = true;
            else if (opt == "double") nativeType = false;
        } else if (arg->isNumeric()) {
            if (arg->isComplex())
                throw Error("audioread: samples range must be real numeric",
                            0, 0, "audioread", "", "numkit:audioread:samples");
            const keel::usize n = arg->numel();
            if (n >= 1u) {
                const keel::f64 s0 = arg->elemAsDouble(0u);
                if (!keel::is_finite(s0) || !keel::is_integer(s0)
                    || s0 < 1.0 || s0 > 9007199254740992.0) {
                    throw Error("audioread: start sample must be a finite positive integer",
                                0, 0, "audioread", "", "numkit:audioread:samples");
                }
                startSample = keel::as<keel::i64>(s0);
            }
            if (n >= 2u) {
                const keel::f64 s1 = arg->elemAsDouble(1u);
                if (keel::is_inf(s1) && s1 > 0.0) {
                    endSample = -1;
                } else {
                    if (!keel::is_finite(s1) || !keel::is_integer(s1)
                        || s1 < 1.0 || s1 > 9007199254740992.0) {
                        throw Error("audioread: end sample must be a positive integer or Inf",
                                    0, 0, "audioread", "", "numkit:audioread:samples");
                    }
                    endSample = keel::as<keel::i64>(s1);
                }
            }
        }
    }

    auto rp = resolveFs(fs).resolvePath(path.as_ref());
    if (!rp.fs || !rp.fs->exists(rp.path))
        throw Error(keel::format("audioread: failed to read '{}' — file not found", path),
                    0, 0, "audioread", "", "numkit:audioread:fileNotFound");

    auto reader = rp.fs->openRead(rp.path);
    const keel::audiofile::AudioFormat fmt = keel::audiofile::sniff_audio_format(*reader);
    if (fmt == keel::audiofile::AudioFormat::Unknown || fmt == keel::audiofile::AudioFormat::Midi)
        throw Error("audioread: unrecognized or unsupported audio file format",
                    0, 0, "audioread", "", "numkit:audioread:unsupportedFormat");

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
    opts.read_metadata = false;
    opts.layout = keel::audiofile::ChannelLayout::Planar;

    Value yOut;
    bool promoteI8ToI16 = false;
    bool promoteI24ToI32 = false;
    keel::Array<keel::u8> scratchBytes(mr);

    auto allocOut = [&](keel::u64 frames, keel::u32 channels,
                        keel::audiofile::SampleFormat sampleType) -> keel::Result<keel::MutByteRef> {
        const keel::usize nf = keel::as<keel::usize>(frames);
        const keel::usize nc = keel::as<keel::usize>(channels);
        switch (sampleType) {
            case keel::audiofile::SampleFormat::F64:
                yOut = Value::matrix(nf, nc, ValueType::DOUBLE, mr);
                return keel::MutByteRef(reinterpret_cast<keel::u8 *>(yOut.doubleDataMut()),
                                        nf * nc * sizeof(keel::f64));
            case keel::audiofile::SampleFormat::F32:
                yOut = Value::matrix(nf, nc, ValueType::SINGLE, mr);
                return keel::MutByteRef(reinterpret_cast<keel::u8 *>(yOut.singleDataMut()),
                                        nf * nc * sizeof(keel::f32));
            case keel::audiofile::SampleFormat::U8:
                yOut = Value::matrix(nf, nc, ValueType::UINT8, mr);
                return keel::MutByteRef(yOut.uint8DataMut(), nf * nc);
            case keel::audiofile::SampleFormat::I16:
                yOut = Value::matrix(nf, nc, ValueType::INT16, mr);
                return keel::MutByteRef(reinterpret_cast<keel::u8 *>(yOut.int16DataMut()),
                                        nf * nc * sizeof(keel::i16));
            case keel::audiofile::SampleFormat::I32:
                yOut = Value::matrix(nf, nc, ValueType::INT32, mr);
                return keel::MutByteRef(reinterpret_cast<keel::u8 *>(yOut.int32DataMut()),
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

    auto res = keel::audiofile::decode_audio_into(*reader, opts, keel::audiofile::AudioOutputAllocFn(allocOut));
    if (!res)
        throw Error(keel::format("audioread: failed to decode {} audio stream",
                                 keel::audiofile::audio_format_name(fmt)),
                    0, 0, "audioread", "", "numkit:audioread:decode");

    const keel::audiofile::AudioDecodeInfo &di = res.value();
    const keel::usize frames = keel::as<keel::usize>(di.frames);
    const keel::usize channels = keel::as<keel::usize>(di.channels);

    if (frames == 0u) {
        yOut = Value::matrix(0u, channels, ValueType::DOUBLE, mr);
    } else if (promoteI8ToI16) {
        yOut = Value::matrix(frames, channels, ValueType::INT16, mr);
        keel::i16 *dst = yOut.int16DataMut();
        for (keel::usize i = 0u; i < frames * channels; ++i) {
            const auto s8 = keel::as<keel::i8>(scratchBytes[i]);
            dst[i] = keel::as<keel::i16>(keel::as<keel::i32>(s8) << 8);
        }
    } else if (promoteI24ToI32) {
        yOut = Value::matrix(frames, channels, ValueType::INT32, mr);
        keel::i32 *dst = yOut.int32DataMut();
        for (keel::usize i = 0u; i < frames * channels; ++i) {
            const keel::u32 b0 = scratchBytes[i * 3u + 0u];
            const keel::u32 b1 = scratchBytes[i * 3u + 1u];
            const keel::u32 b2 = scratchBytes[i * 3u + 2u];
            dst[i] = keel::as<keel::i32>((b0 << 8u) | (b1 << 16u) | (b2 << 24u));
        }
    }

    if (outs.size() >= 1u) outs[0] = keel::move(yOut);
    if (outs.size() >= 2u) outs[1] = Value::scalar(di.sample_rate, mr);
}

Value audioread(const Value &filename, const Value &samplesOrType, const Value &dataType,
                const FsContext *fs, keel::Allocator *mr)
{
    Value out;
    audioread(keel::MutArrayRef<Value>(&out, 1u), filename, samplesOrType, dataType, fs, mr);
    return out;
}

void audiowrite(const Value &filename, const Value &y, const Value &sampleRateVal,
                keel::ArrayRef<Value> opts, const FsContext *fs, keel::Allocator *mr)
{
    if (!filename.isChar() && !filename.isString())
        throw Error("audiowrite: filename must be a string",
                    0, 0, "audiowrite", "", "numkit:audiowrite:type");
    if (!y.isNumeric())
        throw Error("audiowrite: audio data must be a numeric matrix",
                    0, 0, "audiowrite", "", "numkit:audiowrite:data");
    if (!sampleRateVal.isNumeric() || sampleRateVal.isComplex() || sampleRateVal.numel() != 1u)
        throw Error("audiowrite: sample rate Fs must be a positive real numeric scalar",
                    0, 0, "audiowrite", "", "numkit:audiowrite:sampleRate");

    const keel::f64 sampleRate = sampleRateVal.elemAsDouble(0u);
    if (!keel::is_finite(sampleRate) || !(sampleRate > 0.0))
        throw Error("audiowrite: sample rate Fs must be finite and positive",
                    0, 0, "audiowrite", "", "numkit:audiowrite:sampleRate");

    const keel::String path = filename.toString();
    keel::String fmt = lowerExtension(path.as_ref());
    if (fmt.empty()) fmt.assign("wav");
    if (fmt != "wav" && fmt != "wave" && fmt != "aiff" && fmt != "aif"
        && fmt != "aifc" && fmt != "au" && fmt != "snd") {
        throw Error(keel::format("audiowrite: unsupported format for audio encoding: '{}'", fmt),
                    0, 0, "audiowrite", "", "numkit:audiowrite:unsupportedFormat");
    }

    keel::u16 bitsPerSample = 16u;
    keel::String title;
    keel::String artist;
    keel::String comment;
    for (keel::usize i = 0u; i + 1u < opts.size(); i += 2u) {
        if (!opts[i].isChar() && !opts[i].isString()) continue;
        keel::String key = opts[i].toString();
        key.to_ascii_lower_in_place();
        if (key == "bitspersample") {
            const Value &bpsVal = opts[i + 1u];
            if (!bpsVal.isNumeric() || bpsVal.isComplex() || bpsVal.numel() != 1u)
                throw Error("audiowrite: BitsPerSample must be a positive real numeric scalar",
                            0, 0, "audiowrite", "", "numkit:audiowrite:bitsPerSample");
            const keel::f64 bps = bpsVal.elemAsDouble(0u);
            if (!keel::is_finite(bps) || !keel::is_integer(bps) || bps < 1.0 || bps > 65535.0)
                throw Error("audiowrite: BitsPerSample must be an integer in [1, 65535]",
                            0, 0, "audiowrite", "", "numkit:audiowrite:bitsPerSample");
            bitsPerSample = keel::as<keel::u16>(bps);
        } else if (key == "title") {
            title = opts[i + 1u].toString();
        } else if (key == "artist") {
            artist = opts[i + 1u].toString();
        } else if (key == "comment") {
            comment = opts[i + 1u].toString();
        }
    }

    if (bitsPerSample != 8u && bitsPerSample != 16u && bitsPerSample != 24u
        && bitsPerSample != 32u && bitsPerSample != 64u) {
        bitsPerSample = 16u;
    }

    const auto &d = y.dims();
    const keel::usize numFrames = d.rows();
    const keel::usize numChannels = (d.ndim() >= 2) ? d.cols() : 1u;
    if (numFrames == 0u || numChannels == 0u)
        throw Error("audiowrite: audio matrix cannot be empty",
                    0, 0, "audiowrite", "", "numkit:audiowrite:empty");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::audiofile::AudioView view;
    if (bitsPerSample == 32u && y.type() == ValueType::SINGLE) {
        view = keel::audiofile::AudioView::from_f32(
            keel::ArrayRef<keel::f32>(y.singleData(), numFrames * numChannels),
            numFrames, keel::as<keel::u32>(numChannels), sampleRate,
            keel::audiofile::ChannelLayout::Planar);
    } else {
        view = keel::audiofile::AudioView::from_f64(
            y.viewDouble(scratch),
            numFrames, keel::as<keel::u32>(numChannels), sampleRate,
            keel::audiofile::ChannelLayout::Planar);
    }

    const bool isWav = (fmt == "wav" || fmt == "wave");
    const bool isAiff = (fmt == "aiff" || fmt == "aif" || fmt == "aifc");
    const keel::audiofile::AudioFormat targetFmt =
        isWav ? keel::audiofile::AudioFormat::Wav
              : (isAiff ? keel::audiofile::AudioFormat::Aiff : keel::audiofile::AudioFormat::Au);

    keel::audiofile::AudioEncodeOptions encOpts;
    encOpts.bits_per_sample = bitsPerSample;
    encOpts.float_samples = (y.type() == ValueType::SINGLE && bitsPerSample == 32u) || (bitsPerSample == 64u);
    encOpts.title = title.as_ref();
    encOpts.artist = artist.as_ref();
    encOpts.comment = comment.as_ref();

    auto enc = keel::audiofile::encode_audio(view, targetFmt, encOpts);
    if (!enc)
        throw Error(keel::format("audiowrite: failed to encode {} stream",
                                 keel::audiofile::audio_format_name(targetFmt)),
                    0, 0, "audiowrite", "", "numkit:audiowrite:encode");

    auto rp = resolveFs(fs).resolvePath(path.as_ref());
    if (!rp.fs)
        throw Error(keel::format("audiowrite: no filesystem for '{}'", path),
                    0, 0, "audiowrite", "", "numkit:audiowrite:fs");

    rp.fs->writeFileBytes(
        rp.path, keel::StringRef(reinterpret_cast<const char *>(enc.value().data()), enc.value().size()));
}

Value audioinfo(const Value &filename, const FsContext *fs, keel::Allocator *mr)
{
    if (!filename.isChar() && !filename.isString())
        throw Error("audioinfo: filename must be a string",
                    0, 0, "audioinfo", "", "numkit:audioinfo:type");

    const keel::String path = filename.toString();
    auto rp = resolveFs(fs).resolvePath(path.as_ref());
    if (!rp.fs || !rp.fs->exists(rp.path))
        throw Error(keel::format("audioinfo: failed to read '{}' — file not found", path),
                    0, 0, "audioinfo", "", "numkit:audioinfo:fileNotFound");

    auto reader = rp.fs->openRead(rp.path);
    const keel::audiofile::AudioFormat fmt = keel::audiofile::sniff_audio_format(*reader);
    if (fmt == keel::audiofile::AudioFormat::Unknown || fmt == keel::audiofile::AudioFormat::Midi)
        throw Error("audioinfo: unrecognized or unsupported audio file format",
                    0, 0, "audioinfo", "", "numkit:audioinfo:unsupportedFormat");

    auto res = keel::audiofile::read_audio_header(*reader);
    if (!res)
        throw Error(keel::format("audioinfo: failed to read {} header",
                                 keel::audiofile::audio_format_name(fmt)),
                    0, 0, "audioinfo", "", "numkit:audioinfo:header");

    const keel::audiofile::AudioInfo &ki = res.value().info;
    Value s = Value::structure(mr);
    s.field("Filename") = Value::fromString(path.as_ref(), mr);
    s.field("CompressionMethod") = Value::fromString(ki.compression_method.as_ref(), mr);
    s.field("NumChannels") = Value::scalar(keel::as<keel::f64>(ki.channels), mr);
    s.field("SampleRate") = Value::scalar(ki.sample_rate, mr);
    s.field("TotalSamples") = Value::scalar(keel::as<keel::f64>(ki.total_frames), mr);
    s.field("Duration") = Value::scalar(ki.duration_sec, mr);
    s.field("BitsPerSample") = Value::scalar(keel::as<keel::f64>(ki.bits_per_sample), mr);
    s.field("BitRate") = Value::scalar(keel::as<keel::f64>(ki.bit_rate_kbps), mr);
    s.field("Title") = Value::fromString(ki.metadata.title.as_ref(), mr);
    s.field("Artist") = Value::fromString(ki.metadata.artist.as_ref(), mr);
    s.field("Comment") = Value::fromString(ki.metadata.comment.as_ref(), mr);
    return s;
}

void midiread(keel::MutArrayRef<Value> outs, const Value &filename, const FsContext *fs, keel::Allocator *mr)
{
    const keel::String path = filename.toString();
    auto rp = resolveFs(fs).resolvePath(path.as_ref());
    if (!rp.fs || !rp.fs->exists(rp.path))
        throw Error(keel::format("midiread: file not found: {}", path),
                    0, 0, "midiread", "", "numkit:midiread:fileNotFound");

    auto reader = rp.fs->openRead(rp.path);
    auto res = keel::audiofile::decode_midi(*reader);
    if (!res)
        throw Error("midiread: invalid or unsupported MIDI file",
                    0, 0, "midiread", "", "numkit:midiread:midi");

    const auto &notes = res.value();
    const keel::usize n = notes.size();
    Value mat = Value::matrix(n, 6u, ValueType::DOUBLE, mr);
    if (n > 0u) {
        keel::f64 *d = mat.doubleDataMut();
        for (keel::usize i = 0u; i < n; ++i) {
            d[0u * n + i] = keel::as<keel::f64>(notes[i].track + 1u);
            d[1u * n + i] = keel::as<keel::f64>(notes[i].channel + 1u);
            d[2u * n + i] = keel::as<keel::f64>(notes[i].note_number);
            d[3u * n + i] = keel::as<keel::f64>(notes[i].velocity);
            d[4u * n + i] = notes[i].start_time_sec;
            d[5u * n + i] = notes[i].end_time_sec;
        }
    }
    if (outs.size() >= 1u) outs[0] = keel::move(mat);

    if (outs.size() >= 2u) {
        auto infoRes = keel::audiofile::read_midi_info(*reader);
        if (!infoRes)
            throw Error("midiinfo: invalid or unsupported MIDI file",
                        0, 0, "midiinfo", "", "numkit:midiinfo:midi");
        outs[1] = midiInfoStruct(infoRes.value(), mr);
    }
}

Value midiread(const Value &filename, const FsContext *fs, keel::Allocator *mr)
{
    Value out;
    midiread(keel::MutArrayRef<Value>(&out, 1u), filename, fs, mr);
    return out;
}

void midiwrite(const Value &filename, const Value &notesVal, const Value &tpqnArg,
               const Value &tempoArg, const FsContext *fs, keel::Allocator * /*mr*/)
{
    const keel::String path = filename.toString();

    keel::u16 tpqn = 480u;
    keel::f64 tempo = 120.0;
    if (!tpqnArg.isEmpty()) {
        if (!tpqnArg.isNumeric() || tpqnArg.isComplex() || tpqnArg.numel() != 1u)
            throw Error("midiwrite: ticks per quarter note must be a positive real numeric scalar",
                        0, 0, "midiwrite", "", "numkit:midiwrite:tpqn");
        const keel::f64 tpqnVal = tpqnArg.elemAsDouble(0u);
        if (!keel::is_finite(tpqnVal) || !keel::is_integer(tpqnVal) || tpqnVal < 1.0 || tpqnVal > 65535.0)
            throw Error("midiwrite: ticks per quarter note must be an integer in [1, 65535]",
                        0, 0, "midiwrite", "", "numkit:midiwrite:tpqn");
        tpqn = keel::as<keel::u16>(tpqnVal);
    }
    if (!tempoArg.isEmpty()) {
        if (!tempoArg.isNumeric() || tempoArg.isComplex() || tempoArg.numel() != 1u)
            throw Error("midiwrite: tempo must be a positive real numeric scalar",
                        0, 0, "midiwrite", "", "numkit:midiwrite:tempo");
        const keel::f64 tempoVal = tempoArg.elemAsDouble(0u);
        if (!keel::is_finite(tempoVal) || !(tempoVal > 0.0))
            throw Error("midiwrite: tempo must be finite and positive",
                        0, 0, "midiwrite", "", "numkit:midiwrite:tempo");
        tempo = tempoVal;
    }

    const auto &d = notesVal.dims();
    const keel::usize numNotes = d.rows();
    if (numNotes == 0u || d.cols() < 5u)
        throw Error("midiwrite: note matrix must be N x 6 [Track, Channel, Note, Velocity, Start, End]",
                    0, 0, "midiwrite", "", "numkit:midiwrite:dims");

    keel::Array<keel::audiofile::MidiNote> notes(numNotes);
    for (keel::usize i = 0u; i < numNotes; ++i) {
        const keel::i32 trk = (d.cols() >= 1u)
            ? keel::max(0, keel::as<keel::i32>(notesVal.elemAsDouble(0u * numNotes + i)) - 1) : 0;
        const keel::i32 ch = (d.cols() >= 2u)
            ? keel::clamp(keel::as<keel::i32>(notesVal.elemAsDouble(1u * numNotes + i)) - 1, 0, 15) : 0;
        const keel::i32 noteNum = (d.cols() >= 3u)
            ? keel::clamp(keel::as<keel::i32>(notesVal.elemAsDouble(2u * numNotes + i)), 0, 127) : 60;
        const keel::i32 vel = (d.cols() >= 4u)
            ? keel::clamp(keel::as<keel::i32>(notesVal.elemAsDouble(3u * numNotes + i)), 0, 127) : 64;
        const keel::f64 startSec = (d.cols() >= 5u)
            ? keel::max(0.0, notesVal.elemAsDouble(4u * numNotes + i)) : 0.0;
        const keel::f64 endSec = (d.cols() >= 6u)
            ? keel::max(startSec, notesVal.elemAsDouble(5u * numNotes + i)) : (startSec + 0.5);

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
    opts.ticks_per_quarter_note = tpqn;
    opts.tempo_bpm = tempo;

    auto res = keel::audiofile::encode_midi(notes.as_ref(), opts);
    if (!res)
        throw Error("midiwrite: failed to encode MIDI notes",
                    0, 0, "midiwrite", "", "numkit:midiwrite:encode");

    auto rp = resolveFs(fs).resolvePath(path.as_ref());
    if (!rp.fs)
        throw Error(keel::format("midiwrite: no filesystem for '{}'", path),
                    0, 0, "midiwrite", "", "numkit:midiwrite:fs");

    rp.fs->writeFileBytes(
        rp.path, keel::StringRef(reinterpret_cast<const char *>(res.value().data()), res.value().size()));
}

Value midiinfo(const Value &filename, const FsContext *fs, keel::Allocator *mr)
{
    const keel::String path = filename.toString();
    auto rp = resolveFs(fs).resolvePath(path.as_ref());
    if (!rp.fs || !rp.fs->exists(rp.path))
        throw Error(keel::format("midiinfo: file not found: {}", path),
                    0, 0, "midiinfo", "", "numkit:midiinfo:fileNotFound");

    auto reader = rp.fs->openRead(rp.path);
    auto res = keel::audiofile::read_midi_info(*reader);
    if (!res)
        throw Error("midiinfo: invalid or unsupported MIDI file",
                    0, 0, "midiinfo", "", "numkit:midiinfo:midi");

    return midiInfoStruct(res.value(), mr);
}

} // namespace numkit::audio
