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

#include <stem/audio.h>

#include <numkit/audio.hpp>
#include <numkit/sys/fs_context.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/value_type.hpp>
#include <numkit/value/value_factory.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/coercions.hpp>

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
    Value s = structs::create(mr);
    structs::fieldMut(s, "Format") = Value::scalar(keel::as<keel::f64>(ki.format), mr);
    structs::fieldMut(s, "NumTracks") = Value::scalar(keel::as<keel::f64>(ki.num_tracks), mr);
    structs::fieldMut(s, "TicksPerQuarterNote") = Value::scalar(keel::as<keel::f64>(ki.ticks_per_quarter_note), mr);
    structs::fieldMut(s, "InitialTempoBpm") = Value::scalar(ki.initial_tempo_bpm, mr);
    structs::fieldMut(s, "Duration") = Value::scalar(ki.duration_sec, mr);
    structs::fieldMut(s, "TotalNotes") = Value::scalar(keel::as<keel::f64>(ki.total_notes), mr);
    structs::fieldMut(s, "TrackName") = Value::fromString(ki.track_name.as_ref(), mr);
    return s;
}

} // namespace

void audioread(const Value &filename, const Value &samplesOrType, const Value &dataType,
               const FsContext *fs, keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (!filename.isText())
        throw Error("audioread: filename must be a string",
                    0, 0, "audioread", "", "numkit:audioread:type");

    static constexpr argcheck::EnumChoice<bool> kDataTypeChoices[] = {
        {"double", false},
        {"native", true},
    };

    const keel::String path = filename.toString();
    keel::i64 startSample = 1;
    keel::i64 endSample = -1;
    bool nativeType = false;

    argcheck::SlotParser slots("audioread", 2u, samplesOrType, dataType);
    slots.consumeTrailingEnum(nativeType, kDataTypeChoices, "dataType", "dataType");
    if (const Value *s = slots.consumeIfPresent(/*treatEmptyAsOmitted=*/true)) {
        const keel::i32 sPos = slots.argPos(slots.pos() - 1u);
        if (!s->isNumeric() || s->isComplex() || s->numel() != 2u) {
            throw Error(keel::format("audioread: input {} (samples) must be a 2-element real numeric vector [start finish].", sPos),
                        0, 0, "audioread", "", "numkit:audioread:samples");
        }
        keel::ArenaTemp sScratch = keel::get_scratch(mr);
        const auto sv = coerce::viewDouble(*s, sScratch);
        const keel::f64 s0 = sv[0];
        const keel::f64 s1 = sv[1];
        if (!keel::is_finite(s0) || !keel::is_integer(s0) || s0 < 1.0 || s0 > 9007199254740991.0) {
            throw Error("audioread: start sample must be a finite positive integer",
                        0, 0, "audioread", "", "numkit:audioread:samples");
        }
        startSample = keel::as<keel::i64>(s0);
        if (keel::is_inf(s1) && s1 > 0.0) {
            endSample = -1;
        } else {
            if (!keel::is_finite(s1) || !keel::is_integer(s1) || s1 < s0 || s1 > 9007199254740991.0) {
                throw Error("audioread: end sample must be an integer >= start sample or Inf",
                            0, 0, "audioread", "", "numkit:audioread:samples");
            }
            endSample = keel::as<keel::i64>(s1);
        }
    }
    slots.expectEnd();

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
    opts.widen_subword_pcm = true;
    opts.read_metadata = false;
    opts.layout = keel::audiofile::ChannelLayout::Planar;

    Value yOut;
    auto allocOut = [&](keel::u64 frames, keel::u32 channels,
                        keel::audiofile::SampleFormat sampleType) -> keel::Result<keel::MutByteRef> {
        const keel::usize nf = keel::as<keel::usize>(frames);
        const keel::usize nc = keel::as<keel::usize>(channels);
        switch (sampleType) {
            case keel::audiofile::SampleFormat::F64:
                yOut = Value::matrixUninit(nf, nc, ValueType::DOUBLE, mr);
                return keel::MutByteRef(reinterpret_cast<keel::u8 *>(yOut.dataMut<keel::f64>()),
                                        nf * nc * sizeof(keel::f64));
            case keel::audiofile::SampleFormat::F32:
                yOut = Value::matrixUninit(nf, nc, ValueType::SINGLE, mr);
                return keel::MutByteRef(reinterpret_cast<keel::u8 *>(yOut.dataMut<keel::f32>()),
                                        nf * nc * sizeof(keel::f32));
            case keel::audiofile::SampleFormat::U8:
                yOut = Value::matrixUninit(nf, nc, ValueType::UINT8, mr);
                return keel::MutByteRef(yOut.dataMut<keel::u8>(), nf * nc);
            case keel::audiofile::SampleFormat::I16:
                yOut = Value::matrixUninit(nf, nc, ValueType::INT16, mr);
                return keel::MutByteRef(reinterpret_cast<keel::u8 *>(yOut.dataMut<keel::i16>()),
                                        nf * nc * sizeof(keel::i16));
            case keel::audiofile::SampleFormat::I32:
                yOut = Value::matrixUninit(nf, nc, ValueType::INT32, mr);
                return keel::MutByteRef(reinterpret_cast<keel::u8 *>(yOut.dataMut<keel::i32>()),
                                        nf * nc * sizeof(keel::i32));
            case keel::audiofile::SampleFormat::I24:
            case keel::audiofile::SampleFormat::I8:
                break;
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
    }

    if (outs.size() >= 1u) outs[0] = keel::move(yOut);
    if (outs.size() >= 2u) outs[1] = Value::scalar(di.sample_rate, mr);
}

Value audioread(const Value &filename, const Value &samplesOrType, const Value &dataType,
                const FsContext *fs, keel::Allocator *mr)
{
    Value out;
    audioread(filename, samplesOrType, dataType, fs, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void audiowrite(const Value &filename, const Value &y, const Value &sampleRateVal,
                keel::ArrayRef<Value> opts, const FsContext *fs, keel::Allocator *mr)
{
    if (!filename.isText())
        throw Error("audiowrite: filename must be a string",
                    0, 0, "audiowrite", "", "numkit:audiowrite:type");
    if (!y.isNumeric())
        throw Error("audiowrite: audio data must be a numeric matrix",
                    0, 0, "audiowrite", "", "numkit:audiowrite:data");
    const keel::f64 sampleRate = argcheck::expectedReal(sampleRateVal, 3, "Fs", "audiowrite");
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
    argcheck::ArgParser parser(opts, "audiowrite", 4u);
    parser.parse(
        argcheck::optSize(bitsPerSample, "BitsPerSample", 1.0, 65535.0).tag("bitsPerSample"),
        argcheck::optString(title, "Title"),
        argcheck::optString(artist, "Artist"),
        argcheck::optString(comment, "Comment")
    );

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
    const keel::usize totalSamples = numFrames * numChannels;
    const keel::u32 nc32 = keel::as<keel::u32>(numChannels);
    keel::audiofile::AudioView view;
    if (y.type() == ValueType::UINT8) {
        view = keel::audiofile::AudioView::from_u8(
            keel::ArrayRef<keel::u8>(y.data<keel::u8>(), totalSamples),
            numFrames, nc32, sampleRate, keel::audiofile::ChannelLayout::Planar);
    } else if (y.type() == ValueType::INT8) {
        view = keel::audiofile::AudioView::from_i8(
            keel::ArrayRef<keel::i8>(y.data<keel::i8>(), totalSamples),
            numFrames, nc32, sampleRate, keel::audiofile::ChannelLayout::Planar);
    } else if (y.type() == ValueType::INT16) {
        view = keel::audiofile::AudioView::from_i16(
            keel::ArrayRef<keel::i16>(y.data<keel::i16>(), totalSamples),
            numFrames, nc32, sampleRate, keel::audiofile::ChannelLayout::Planar);
    } else if (y.type() == ValueType::INT32) {
        view = keel::audiofile::AudioView::from_i32(
            keel::ArrayRef<keel::i32>(y.data<keel::i32>(), totalSamples),
            numFrames, nc32, sampleRate, keel::audiofile::ChannelLayout::Planar);
    } else if (bitsPerSample == 32u && y.type() == ValueType::SINGLE) {
        view = keel::audiofile::AudioView::from_f32(
            keel::ArrayRef<keel::f32>(y.data<keel::f32>(), totalSamples),
            numFrames, nc32, sampleRate, keel::audiofile::ChannelLayout::Planar);
    } else {
        view = keel::audiofile::AudioView::from_f64(
            coerce::viewDouble(y, scratch),
            numFrames, nc32, sampleRate, keel::audiofile::ChannelLayout::Planar);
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
    if (!filename.isText())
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
    Value s = structs::create(mr);
    structs::fieldMut(s, "Filename") = Value::fromString(path.as_ref(), mr);
    structs::fieldMut(s, "CompressionMethod") = Value::fromString(ki.compression_method.as_ref(), mr);
    structs::fieldMut(s, "NumChannels") = Value::scalar(keel::as<keel::f64>(ki.channels), mr);
    structs::fieldMut(s, "SampleRate") = Value::scalar(ki.sample_rate, mr);
    structs::fieldMut(s, "TotalSamples") = Value::scalar(keel::as<keel::f64>(ki.total_frames), mr);
    structs::fieldMut(s, "Duration") = Value::scalar(ki.duration_sec, mr);
    structs::fieldMut(s, "BitsPerSample") = Value::scalar(keel::as<keel::f64>(ki.bits_per_sample), mr);
    structs::fieldMut(s, "BitRate") = Value::scalar(keel::as<keel::f64>(ki.bit_rate_kbps), mr);
    structs::fieldMut(s, "Title") = Value::fromString(ki.metadata.title.as_ref(), mr);
    structs::fieldMut(s, "Artist") = Value::fromString(ki.metadata.artist.as_ref(), mr);
    structs::fieldMut(s, "Comment") = Value::fromString(ki.metadata.comment.as_ref(), mr);
    return s;
}

void midiread(const Value &filename, const FsContext *fs,
              keel::MutArrayRef<Value> outs, keel::Allocator *mr)
{
    if (filename.isStruct() && structs::hasField(filename, "__nk_midicontrols__")) {
        if (outs.size() > 1u)
            throw Error("midiread: too many output arguments for midicontrols.",
                        0, 0, "midiread", "", "numkit:midiread:maxargout");
        if (!outs.empty()) {
            outs[0] = structs::field(filename, "Values");
        }
        return;
    }
    if (!filename.isText())
        throw Error("midiread: input must be a midicontrols object or MIDI filename.",
                    0, 0, "midiread", "", "numkit:midiread:type");

    const keel::String path = filename.toString();
    auto rp = resolveFs(fs).resolvePath(path.as_ref());
    if (!rp.fs || !rp.fs->exists(rp.path))
        throw Error(keel::format("midiread: file not found: {}", path),
                    0, 0, "midiread", "", "numkit:midiread:fileNotFound");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    auto reader = rp.fs->openRead(rp.path);
    auto res = keel::audiofile::decode_midi(*reader, scratch.allocator());
    if (!res)
        throw Error("midiread: invalid or unsupported MIDI file",
                    0, 0, "midiread", "", "numkit:midiread:midi");

    const auto &notes = res.value();
    const keel::usize n = notes.size();
    Value mat = (n > 0u)
        ? Value::matrixUninit(n, 6u, ValueType::DOUBLE, mr)
        : Value::matrix(0u, 6u, ValueType::DOUBLE, mr);
    if (n > 0u) {
        keel::discard(keel::audiofile::midi_notes_to_matrix(
            notes.as_ref(),
            keel::MutMatRef<keel::f64>(keel::MutArrayRef<keel::f64>(mat.dataMut<keel::f64>(), n * 6u), n, 6u),
            1u));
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
    midiread(filename, fs, keel::MutArrayRef<Value>(&out, 1u), mr);
    return out;
}

void midiwrite(const Value &filename, const Value &notesVal, const Value &tpqnArg,
               const Value &tempoArg, const FsContext *fs, keel::Allocator *mr)
{
    if (!filename.isText())
        throw Error("midiwrite: filename must be a string",
                    0, 0, "midiwrite", "", "numkit:midiwrite:type");
    const keel::String path = filename.toString();

    keel::u16 tpqn = 480u;
    keel::f64 tempo = 120.0;
    argcheck::SlotParser slots("midiwrite", 3u, tpqnArg, tempoArg);
    slots.optionalSize(tpqn, "tpqn", 1.0, 65535.0, "tpqn", /*allowEmpty=*/true);
    slots.optionalReal(tempo, "tempo", 0.0, keel::Limits<keel::f64>::infinity(),
                       /*minInc=*/false, /*maxInc=*/false, "tempo", /*allowEmpty=*/true);
    slots.expectEnd();

    if (!notesVal.isNumeric() || notesVal.isComplex())
        throw Error("midiwrite: notes must be a real numeric matrix [Track, Channel, Note, Velocity, Start, End]",
                    0, 0, "midiwrite", "", "numkit:midiwrite:type");

    const auto &d = notesVal.dims();
    const keel::usize numNotes = d.rows();
    if (numNotes == 0u || d.cols() < 5u || d.ndim() > 2)
        throw Error("midiwrite: note matrix must be N x 6 [Track, Channel, Note, Velocity, Start, End]",
                    0, 0, "midiwrite", "", "numkit:midiwrite:dims");

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::audiofile::MidiEncodeOptions opts;
    opts.ticks_per_quarter_note = tpqn;
    opts.tempo_bpm = tempo;

    auto res = keel::audiofile::encode_midi_matrix(
        coerce::viewMatDouble(notesVal, scratch), opts, 1u, scratch.allocator());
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

Value midicontrols(keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    static constexpr argcheck::EnumChoice<bool> kModeChoices[] = {
        {"normalized", false},
        {"rawmidi", true},
    };

    bool rawmidi = false;
    keel::String midiDevice;
    argcheck::ArgParser parser(opts, "midicontrols", 1u);
    const Value *ctrlPos = parser.consumePositionalNonText();
    const Value *initPos = parser.consumePositionalNonText();
    parser.parse(
        argcheck::optEnum(rawmidi, "OutputMode", kModeChoices),
        argcheck::optString(midiDevice, "MIDIDevice")
    );

    if (ctrlPos && !ctrlPos->isEmpty()) {
        argcheck::require(
            *ctrlPos, "midicontrols", "controlNumbers", 1,
            argcheck::kNumericLogical, argcheck::Attr::Real | argcheck::Attr::Finite);
    }
    if (initPos && !initPos->isEmpty()) {
        argcheck::require(
            *initPos, "midicontrols", "initialValues", 2,
            argcheck::kNumericLogical, argcheck::Attr::Real | argcheck::Attr::Finite);
    }

    const bool hasCtrls = ctrlPos && !ctrlPos->isEmpty();
    const bool hasInit = initPos && !initPos->isEmpty();
    const keel::usize nCtrl = hasCtrls ? ctrlPos->numel() : (hasInit ? initPos->numel() : 1u);

    keel::ArenaTemp scratch = keel::get_scratch(mr);
    keel::Array<keel::f64> initBuf(0u, 0.0, scratch.allocator());
    keel::ArrayRef<keel::f64> initRef;
    if (!hasInit) {
        initBuf.assign(nCtrl, 0.0);
        initRef = initBuf.as_ref();
    } else if (initPos->numel() == 1u) {
        initBuf.assign(nCtrl, initPos->toScalar());
        initRef = initBuf.as_ref();
    } else if (initPos->numel() == nCtrl) {
        initRef = coerce::viewDouble(*initPos, scratch);
    } else {
        throw Error("midicontrols: initialValues size must be 1 or match controlNumbers.",
                    0, 0, "midicontrols", "", "numkit:midicontrols:sizeMismatch");
    }

    keel::Array<keel::f64> quantBuf(nCtrl, 0.0, scratch.allocator());
    keel::discard(stem::audio::quantize_midi_control_values(
        initRef, rawmidi, quantBuf.as_mut_ref()));

    Value st = structs::create(mr);
    structs::fieldMut(st, "__nk_midicontrols__") = Value::scalar(1.0, mr);
    structs::fieldMut(st, "Controls") = hasCtrls ? *ctrlPos : Value::matrix(0u, 0u, ValueType::DOUBLE, mr);
    structs::fieldMut(st, "Values") = fromBuffer(Dims{1u, nCtrl}, quantBuf.as_ref(), ValueType::DOUBLE, mr);
    structs::fieldMut(st, "OutputMode") = Value::fromString(rawmidi ? "rawmidi" : "normalized", mr);
    return st;
}

} // namespace numkit::audio
