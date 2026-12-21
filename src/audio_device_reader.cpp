// src/audio_device_reader.cpp
//
// Handle class `audioDeviceReader` backed by keel::audiodevice (lock-free SPSC ring buffer).

#include "audio_device_internal.hpp"

#include <keel/algo.h>
#include <keel/array.h>
#include <keel/atomic.h>
#include <keel/audiodevice.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/sync.h>
#include <keel/time.h>

#include <numkit/audio.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/cell_ops.hpp>
#include <numkit/value/coercions.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit::audio {

namespace {

using detail::OutputKind;

struct AudioDeviceReaderPayload final : NativePayload {
    keel::f64 sampleRate = 44100.0;
    keel::u32 samplesPerFrame = 1024u;
    keel::u32 numChannels = 1u;
    keel::String device = keel::String::from("Default");
    keel::String driver = keel::String::from("Auto");
    keel::String bitDepth = keel::String::from("32-bit float");
    OutputKind outputKind = OutputKind::Double;
    keel::String channelMappingSource = keel::String::from("Auto");
    keel::Array<keel::i32> channelMapping{};
    bool loopback = false;
    bool dummyRealtimeThread = true;

    keel::audiodevice::AudioContext audioCtx{};
    keel::audiodevice::AudioStream stream{};
    keel::audiodevice::AudioRingBuffer ring{};
    keel::String resolvedDeviceName{};
    keel::Atomic<keel::u32> pendingOverruns{0u};
    keel::Atomic<bool> deviceLost{false};
    keel::u64 nextLoopbackDeadlineNs = 0u;
    bool locked = false;

    ~AudioDeviceReaderPayload() override { releaseStream(); }

    keel::Arc<NativePayload> clone(keel::Allocator *alloc = nullptr) const override
    {
        auto p = keel::make_arc_in<AudioDeviceReaderPayload>(alloc ? alloc : keel::default_allocator());
        p->sampleRate = sampleRate;
        p->samplesPerFrame = samplesPerFrame;
        p->numChannels = numChannels;
        p->device = device.clone(alloc);
        p->driver = driver.clone(alloc);
        p->bitDepth = bitDepth.clone(alloc);
        p->outputKind = outputKind;
        p->channelMappingSource = channelMappingSource.clone(alloc);
        p->channelMapping = channelMapping.clone(alloc);
        p->loopback = loopback;
        p->dummyRealtimeThread = dummyRealtimeThread;
        return p;
    }

    keel::StringRef concreteClassName() const noexcept override { return "audioDeviceReader"; }

    void releaseStream() noexcept
    {
        if (stream.is_open()) stream.close();
        ring = keel::audiodevice::AudioRingBuffer{};
        audioCtx = keel::audiodevice::AudioContext{};
        resolvedDeviceName.clear();
        pendingOverruns.store(0u, keel::MemoryOrder::Release);
        deviceLost.store(false, keel::MemoryOrder::Release);
        nextLoopbackDeadlineNs = 0u;
        locked = false;
    }

    void setup(bool forceDummyManual = false)
    {
        if (locked) return;
        const auto backend = detail::parseDriverBackend(driver.as_ref(), "audioDeviceReader");
        auto ctxRes = keel::audiodevice::AudioContext::create(backend);
        if (ctxRes.is_err())
            throw Error("audioDeviceReader: failed to initialize audio backend.", 0, 0, "audioDeviceReader", "", "numkit:audioDeviceReader:BackendInit");
        audioCtx = keel::move(ctxRes.value());

        auto devsRes = audioCtx.enumerate_devices();
        keel::Array<keel::audiodevice::DeviceInfo> devs;
        if (devsRes.is_ok()) devs = keel::move(devsRes.value());

        const bool wantDefault = device.empty() || detail::asciiEqNoCase(device.as_ref(), "Default");
        keel::String targetId;
        keel::u32 availCh = 0u;
        if (wantDefault) {
            auto defRes = loopback ? audioCtx.default_output_device() : audioCtx.default_input_device();
            if (defRes.is_err())
                throw Error(loopback ? "audioDeviceReader: no default output device found for loopback capture."
                                     : "audioDeviceReader: no default input audio device found.",
                            0, 0, "audioDeviceReader", "", "numkit:audioDeviceReader:NoDevice");
            targetId = defRes.value().id.clone();
            resolvedDeviceName = defRes.value().name.clone();
            availCh = loopback ? defRes.value().output_channels : defRes.value().input_channels;
        } else {
            const keel::usize hit = keel::find_if(devs.as_ref(), [&](const keel::audiodevice::DeviceInfo &d) {
                const keel::u32 ch = loopback ? d.output_channels : d.input_channels;
                return ch > 0u && (!loopback || d.supports_loopback) &&
                       (d.id.as_ref() == device.as_ref() || d.name.as_ref() == device.as_ref());
            });
            if (hit == keel::kInvalidIndex)
                throw Error(keel::format("audioDeviceReader: audio device '{}' not found.", device), 0, 0, "audioDeviceReader", "", "numkit:audioDeviceReader:DeviceNotFound");
            targetId = devs[hit].id.clone();
            resolvedDeviceName = devs[hit].name.clone();
            availCh = loopback ? devs[hit].output_channels : devs[hit].input_channels;
        }

        keel::u32 firstCh = 0u;
        keel::u32 openCh = numChannels;
        if (detail::asciiEqNoCase(channelMappingSource.as_ref(), "Property") && !channelMapping.empty()) {
            const keel::i32 minCh = channelMapping[0];
            if (minCh < 1 || keel::as<keel::u32>(minCh) > availCh)
                throw Error("audioDeviceReader: ChannelMapping exceeds available device channels.", 0, 0, "audioDeviceReader", "", "numkit:audioDeviceReader:BadChannelMapping");
            firstCh = keel::as<keel::u32>(minCh - 1);
            openCh = keel::as<keel::u32>(channelMapping.size());
        }
        if (openCh == 0u || firstCh + openCh > availCh)
            throw Error(keel::format("audioDeviceReader: requested {} channel(s) unavailable (device has {}).", openCh, availCh),
                        0, 0, "audioDeviceReader", "", "numkit:audioDeviceReader:BadChannelCount");

        const keel::u32 sr = keel::max<keel::u32>(8000u, keel::as<keel::u32>(keel::round(sampleRate)));
        const keel::u32 ringCap = keel::max<keel::u32>(samplesPerFrame * 8u, sr);
        auto ringRes = keel::audiodevice::AudioRingBuffer::create(openCh, ringCap);
        if (ringRes.is_err())
            throw Error("audioDeviceReader: failed to allocate audio ring buffer.", 0, 0, "audioDeviceReader", "", "numkit:audioDeviceReader:AllocFailed");
        ring = keel::move(ringRes.value());
        pendingOverruns.store(0u, keel::MemoryOrder::Release);
        deviceLost.store(false, keel::MemoryOrder::Release);

        keel::audiodevice::StreamConfig cfg{};
        cfg.input.device_id = targetId.as_ref();
        cfg.input.channels = openCh;
        cfg.input.first_channel = firstCh;
        cfg.input.loopback = loopback;
        cfg.sample_rate = sr;
        cfg.buffer_frames = keel::clamp<keel::u32>(samplesPerFrame / 2u, 64u, 2048u);
        cfg.format = keel::audiodevice::SampleFormat::F32;
        cfg.layout = keel::audiodevice::ChannelLayout::Planar;
        cfg.fixed_block_size = false;
        cfg.minimize_latency = true;
        cfg.flush_denormals = true;
        cfg.detect_rt_allocations = true;
        cfg.dummy_realtime_thread = forceDummyManual ? false : dummyRealtimeThread;
        cfg.stream_name = "numkit_audioDeviceReader";

        auto streamRes = audioCtx.open_stream(cfg, [this](keel::audiodevice::ProcessContext &pctx) {
            if (pctx.frame_position > 0u &&
                keel::audiodevice::has_status(pctx.status, keel::audiodevice::StreamStatus::InputOverflow))
                pendingOverruns.fetch_add(1u, keel::MemoryOrder::Relaxed);
            const keel::u32 nch = keel::min(pctx.input_channels, ring.channels());
            keel::StaticArray<keel::ArrayRef<keel::f32>, keel::audiodevice::kMaxChannels> planes{};
            detail::forIndexRange(0u, nch, [&](keel::usize c) {
                planes[c] = pctx.in_channel<keel::f32>(keel::as<keel::u32>(c));
            });
            const keel::u32 written =
                ring.write_planar(keel::ArrayRef<keel::ArrayRef<keel::f32>>(planes.data(), nch), pctx.frame_count);
            if (written < pctx.frame_count)
                pendingOverruns.fetch_add(pctx.frame_count - written, keel::MemoryOrder::Relaxed);
            return keel::audiodevice::CallbackResult::Continue;
        });
        if (streamRes.is_err()) {
            releaseStream();
            throw Error("audioDeviceReader: failed to open audio capture stream.", 0, 0, "audioDeviceReader", "", "numkit:audioDeviceReader:OpenFailed");
        }
        stream = keel::move(streamRes.value());
        keel::discard(stream.set_error_callback([this](keel::Error, keel::audiodevice::StreamStatus st) {
            if (keel::audiodevice::has_status(st, keel::audiodevice::StreamStatus::DeviceLost))
                deviceLost.store(true, keel::MemoryOrder::Release);
        }));
        if (stream.start().is_err()) {
            releaseStream();
            throw Error("audioDeviceReader: failed to start audio capture stream.", 0, 0, "audioDeviceReader", "", "numkit:audioDeviceReader:StartFailed");
        }
        numChannels = openCh;
        locked = true;
    }

    Value packFrame(keel::ArrayRef<keel::f32> planar, keel::u32 nFrames, keel::u32 nCh, keel::Allocator *mr) const
    {
        const keel::usize n = keel::as<keel::usize>(nFrames);
        const keel::usize ch = keel::as<keel::usize>(nCh);
        const keel::usize total = n * ch;
        switch (outputKind) {
        case OutputKind::Double: {
            Value v = Value::matrixUninit(n, ch, ValueType::DOUBLE, mr);
            keel::transform(planar.slice(0u, total), [](keel::f32 s) { return keel::as<keel::f64>(s); },
                            keel::MutArrayRef<keel::f64>(v.dataMut<keel::f64>(), total));
            return v;
        }
        case OutputKind::Single: {
            Value v = Value::matrixUninit(n, ch, ValueType::SINGLE, mr);
            keel::mem_copy(v.dataMut<keel::f32>(), planar.data(), total * sizeof(keel::f32));
            return v;
        }
        case OutputKind::Int16: {
            Value v = Value::matrixUninit(n, ch, ValueType::INT16, mr);
            keel::transform(planar.slice(0u, total), [](keel::f32 s) {
                return keel::as<keel::i16>(keel::round(keel::as<keel::f64>(keel::clamp(s, -1.0f, 1.0f)) * 32767.0));
            }, keel::MutArrayRef<keel::i16>(v.dataMut<keel::i16>(), total));
            return v;
        }
        case OutputKind::Int32: {
            Value v = Value::matrixUninit(n, ch, ValueType::INT32, mr);
            keel::transform(planar.slice(0u, total), [](keel::f32 s) {
                return keel::as<keel::i32>(keel::round(keel::as<keel::f64>(keel::clamp(s, -1.0f, 1.0f)) * 2147483647.0));
            }, keel::MutArrayRef<keel::i32>(v.dataMut<keel::i32>(), total));
            return v;
        }
        case OutputKind::UInt8: {
            Value v = Value::matrixUninit(n, ch, ValueType::UINT8, mr);
            keel::transform(planar.slice(0u, total), [](keel::f32 s) {
                return keel::as<keel::u8>(keel::round((keel::as<keel::f64>(keel::clamp(s, -1.0f, 1.0f)) * 0.5 + 0.5) * 255.0));
            }, keel::MutArrayRef<keel::u8>(v.dataMut<keel::u8>(), total));
            return v;
        }
        }
        return Value::matrix(n, ch, ValueType::DOUBLE, mr);
    }

    void readFrame(PluginContext *engine, Value &outFrame, keel::u32 &outOverrun, keel::Allocator *mr)
    {
        if (!locked) setup(false);
        const keel::u64 frameNs = keel::as<keel::u64>((keel::as<keel::f64>(samplesPerFrame) * 1e9) / keel::max(sampleRate, 1.0));
        const keel::u64 nowNs = keel::monotonic_ns();
        keel::u64 deadlineNs = nowNs + keel::max<keel::u64>(frameNs * 8ULL, 2000000000ULL);
        if (loopback) {
            if (ring.available_read() >= samplesPerFrame) {
                nextLoopbackDeadlineNs = nowNs + frameNs;
                deadlineNs = nowNs;
            } else if (nextLoopbackDeadlineNs == 0u || nowNs > nextLoopbackDeadlineNs + frameNs * 2ULL) {
                deadlineNs = nowNs + frameNs + 6000000ULL;
                nextLoopbackDeadlineNs = nowNs + frameNs * 2ULL;
            } else {
                deadlineNs = keel::max(nowNs, nextLoopbackDeadlineNs);
                nextLoopbackDeadlineNs = deadlineNs + frameNs;
            }
        }
        const bool gotFull = detail::waitRingFrames(ring, samplesPerFrame, deadlineNs, true, deviceLost, engine);
        if (loopback && gotFull) {
            nextLoopbackDeadlineNs = keel::monotonic_ns() + frameNs;
        }
        if (deviceLost.load(keel::MemoryOrder::Acquire)) {
            releaseStream();
            throw Error("audioDeviceReader: audio device was disconnected.", 0, 0, "audioDeviceReader", "", "numkit:audioDeviceReader:DeviceLost");
        }
        const keel::usize n = keel::as<keel::usize>(samplesPerFrame);
        const keel::usize ch = keel::as<keel::usize>(numChannels);
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        keel::Array<keel::f32> planar(n * ch, 0.0f, scratch.allocator());
        keel::StaticArray<keel::MutArrayRef<keel::f32>, keel::audiodevice::kMaxChannels> outSlices{};
        detail::forIndexRange(0u, ch, [&](keel::usize c) {
            outSlices[c] = keel::MutArrayRef<keel::f32>(planar.data() + c * n, n);
        });
        keel::discard(ring.read_planar(samplesPerFrame, keel::ArrayRef<keel::MutArrayRef<keel::f32>>(outSlices.data(), ch)));
        outOverrun = pendingOverruns.exchange(0u, keel::MemoryOrder::AcqRel);
        outFrame = packFrame(planar.as_ref(), samplesPerFrame, numChannels, mr);
    }

    void injectDummy(const Value &matrix, keel::Allocator *mr)
    {
        if (!detail::asciiEqNoCase(driver.as_ref(), "Dummy"))
            throw Error("audioDeviceReader: injectDummyInput requires Driver='Dummy'.", 0, 0, "audioDeviceReader", "", "numkit:audioDeviceReader:NotDummy");
        if (!matrix.isNumeric() || matrix.isComplex() || matrix.dims().ndim() > 2)
            throw Error("audioDeviceReader: injectDummyInput expects a real 2D numeric matrix.", 0, 0, "audioDeviceReader", "", "numkit:audioDeviceReader:InvalidInput");
        if (!locked) setup(true);
        const keel::usize rows = matrix.dims().rows();
        const keel::usize cols = matrix.dims().cols();
        if (rows == 0u || cols == 0u) return;
        if (cols < keel::as<keel::usize>(numChannels))
            throw Error("audioDeviceReader: injected matrix has fewer columns than NumChannels.", 0, 0, "audioDeviceReader", "", "numkit:audioDeviceReader:BadChannelCount");
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const auto dview = coerce::viewDouble(matrix, scratch);
        keel::Array<keel::f32> planar(rows * keel::as<keel::usize>(numChannels), 0.0f, scratch.allocator());
        keel::StaticArray<keel::ArrayRef<keel::f32>, keel::audiodevice::kMaxChannels> inSlices{};
        detail::forIndexRange(0u, keel::as<keel::usize>(numChannels), [&](keel::usize c) {
            keel::transform(dview.slice(c * rows, rows), [](keel::f64 x) { return keel::as<keel::f32>(x); },
                            keel::MutArrayRef<keel::f32>(planar.data() + c * rows, rows));
            inSlices[c] = keel::ArrayRef<keel::f32>(planar.data() + c * rows, rows);
        });
        if (stream.dummy_process_block(keel::as<keel::u32>(rows), keel::ArrayRef<keel::ArrayRef<keel::f32>>(inSlices.data(), keel::as<keel::usize>(numChannels))).is_err())
            throw Error("audioDeviceReader: dummy_process_block failed.", 0, 0, "audioDeviceReader", "", "numkit:audioDeviceReader:DummyInjectFailed");
    }
};

AudioDeviceReaderPayload *payloadMut(Value &self)
{
    ObjectState *st = objects::stateMut(self);
    if (!st || st->deleted || !st->native)
        throw Error("audioDeviceReader: object has been deleted or is invalid.", 0, 0, "audioDeviceReader", "", "numkit:audioDeviceReader:DeletedObject");
    return static_cast<AudioDeviceReaderPayload *>(st->native.get());
}

const AudioDeviceReaderPayload *payloadConst(const Value &self)
{
    const ObjectState *st = objects::stateConst(self);
    return (st && !st->deleted && st->native) ? static_cast<const AudioDeviceReaderPayload *>(st->native.get()) : nullptr;
}

void setReaderProperty(AudioDeviceReaderPayload &p, keel::StringRef name, const Value &val)
{
    if (p.locked)
        throw Error(keel::format("audioDeviceReader: cannot modify property '{}' while locked; call release() first.", name), 0, 0, "audioDeviceReader", "", "numkit:audioDeviceReader:Locked");
    if (detail::asciiEqNoCase(name, "SampleRate")) {
        const keel::f64 sr = val.toScalar();
        if (!keel::is_finite(sr) || sr < 8000.0 || sr > 384000.0)
            throw Error("audioDeviceReader: SampleRate must be in [8000, 384000].", 0, 0, "audioDeviceReader", "", "numkit:audioDeviceReader:InvalidSampleRate");
        p.sampleRate = sr;
    } else if (detail::asciiEqNoCase(name, "SamplesPerFrame")) {
        const keel::f64 spf = val.toScalar();
        if (!keel::is_finite(spf) || spf < 1.0 || spf > 1048576.0)
            throw Error("audioDeviceReader: SamplesPerFrame must be a positive integer.", 0, 0, "audioDeviceReader", "", "numkit:audioDeviceReader:InvalidSamplesPerFrame");
        p.samplesPerFrame = keel::as<keel::u32>(keel::round(spf));
    } else if (detail::asciiEqNoCase(name, "NumChannels")) {
        const keel::f64 nc = val.toScalar();
        if (!keel::is_finite(nc) || nc < 1.0 || nc > keel::as<keel::f64>(keel::audiodevice::kMaxChannels))
            throw Error("audioDeviceReader: NumChannels must be in [1, 64].", 0, 0, "audioDeviceReader", "", "numkit:audioDeviceReader:InvalidNumChannels");
        p.numChannels = keel::as<keel::u32>(keel::round(nc));
    } else if (detail::asciiEqNoCase(name, "Device")) {
        if (!val.isText()) throw Error("audioDeviceReader: Device must be text.");
        p.device = val.toString();
    } else if (detail::asciiEqNoCase(name, "Driver")) {
        if (!val.isText()) throw Error("audioDeviceReader: Driver must be text.");
        const keel::String ds = val.toString();
        keel::discard(detail::parseDriverBackend(ds.as_ref(), "audioDeviceReader"));
        p.driver = ds.clone();
    } else if (detail::asciiEqNoCase(name, "BitDepth")) {
        if (!val.isText() || !detail::validBitDepth(val.toString().as_ref()))
            throw Error("audioDeviceReader: unsupported BitDepth.", 0, 0, "audioDeviceReader", "", "numkit:audioDeviceReader:InvalidBitDepth");
        p.bitDepth = val.toString();
    } else if (detail::asciiEqNoCase(name, "OutputDataType")) {
        if (!val.isText()) throw Error("audioDeviceReader: OutputDataType must be text.");
        p.outputKind = detail::parseOutputDataType(val.toString().as_ref());
    } else if (detail::asciiEqNoCase(name, "ChannelMappingSource")) {
        if (!val.isText()) throw Error("audioDeviceReader: ChannelMappingSource must be text.");
        const keel::String s = val.toString();
        if (!detail::asciiEqNoCase(s.as_ref(), "Auto") && !detail::asciiEqNoCase(s.as_ref(), "Property"))
            throw Error("audioDeviceReader: ChannelMappingSource must be 'Auto' or 'Property'.");
        p.channelMappingSource = s.clone();
    } else if (detail::asciiEqNoCase(name, "ChannelMapping")) {
        keel::ArenaTemp scratch = keel::get_scratch();
        const auto dv = coerce::viewDouble(val, scratch);
        p.channelMapping.clear();
        p.channelMapping.reserve(dv.size());
        keel::for_each(dv, [&](keel::f64 x) { p.channelMapping.push_back(keel::as<keel::i32>(keel::round(x))); });
    } else if (detail::asciiEqNoCase(name, "Loopback")) {
        p.loopback = val.toBool();
    } else if (detail::asciiEqNoCase(name, "DummyRealtimeThread")) {
        p.dummyRealtimeThread = val.toBool();
    } else {
        throw Error(keel::format("audioDeviceReader: unknown property '{}'.", name), 0, 0, "audioDeviceReader", "", "numkit:audioDeviceReader:UnknownProperty");
    }
}

void doReadMethod(Value &self, keel::ArrayRef<Value> args, keel::usize nargout,
                  keel::MutArrayRef<Value> outs, CallContext &ctx)
{
    argcheck::checkNargin(args.size(), 0u, 0u, "audioDeviceReader");
    argcheck::checkNargout(nargout, 2u, "audioDeviceReader");
    AudioDeviceReaderPayload *p = payloadMut(self);
    keel::Allocator *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
    Value frame;
    keel::u32 overrun = 0u;
    p->readFrame(ctx.engine, frame, overrun, mr);
    if (!outs.empty()) outs[0] = keel::move(frame);
    if (outs.size() >= 2u && nargout >= 2u) outs[1] = Value::scalar(keel::as<keel::f64>(overrun), mr);
}

Value createAudioDeviceReader(keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::Allocator *alloc = mr ? mr : keel::default_allocator();
    auto payload = keel::make_arc_in<AudioDeviceReaderPayload>(alloc);
    keel::usize kvStart = 0u;
    if (kvStart < opts.size() && !opts[kvStart].isText()) {
        setReaderProperty(*payload, "SampleRate", opts[kvStart++]);
        if (kvStart < opts.size() && !opts[kvStart].isText()) {
            setReaderProperty(*payload, "SamplesPerFrame", opts[kvStart++]);
        }
    }
    const keel::usize rem = opts.size() - kvStart;
    if ((rem % 2u) != 0u)
        throw Error("audioDeviceReader: expected Name-Value argument pairs.", 0, 0, "audioDeviceReader", "", "numkit:audioDeviceReader:nargin");
    detail::forIndexRange(0u, rem / 2u, [&](keel::usize pairIdx) {
        const Value &k = opts[kvStart + pairIdx * 2u];
        if (!k.isText())
            throw Error("audioDeviceReader: property name must be text.", 0, 0, "audioDeviceReader", "", "numkit:audioDeviceReader:BadPropName");
        setReaderProperty(*payload, k.toString().as_ref(), opts[kvStart + pairIdx * 2u + 1u]);
    });
    auto st = keel::make_arc_in<ObjectState>(alloc, alloc);
    st->className = keel::String::from("audioDeviceReader", alloc);
    st->native = keel::move(payload);
    return objects::create("audioDeviceReader", keel::move(st), /*isHandle=*/true, alloc);
}

} // namespace

Value audioDeviceReader(keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return createAudioDeviceReader(opts, mr);
}

namespace detail {

BuiltinClass makeAudioDeviceReaderClass()
{
    BuiltinClass cls;
    cls.name = keel::String::from("audioDeviceReader");
    cls.isHandle = true;
    static constexpr keel::StringRef kProps[] = {
        "Driver", "Device", "SampleRate", "SamplesPerFrame", "NumChannels",
        "BitDepth", "OutputDataType", "ChannelMappingSource", "ChannelMapping", "Loopback"
    };
    keel::for_each(keel::ArrayRef<keel::StringRef>(kProps, 10u), [&](keel::StringRef n) {
        cls.propNames.push_back(keel::String::from(n));
    });
    cls.construct = [](keel::ArrayRef<Value> args, CallContext &ctx) -> Value {
        return createAudioDeviceReader(args, ctx.engine ? ctx.engine->allocator() : nullptr);
    };
    cls.propGet = [](const Value &self, keel::StringRef name, Value &out, CallContext &ctx) -> bool {
        const AudioDeviceReaderPayload *p = payloadConst(self);
        if (!p) return false;
        keel::Allocator *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
        if (asciiEqNoCase(name, "SampleRate")) { out = Value::scalar(p->sampleRate, mr); return true; }
        if (asciiEqNoCase(name, "SamplesPerFrame")) { out = Value::scalar(keel::as<keel::f64>(p->samplesPerFrame), mr); return true; }
        if (asciiEqNoCase(name, "NumChannels")) { out = Value::scalar(keel::as<keel::f64>(p->numChannels), mr); return true; }
        if (asciiEqNoCase(name, "Device")) { out = Value::fromString(p->device.as_ref(), mr); return true; }
        if (asciiEqNoCase(name, "Driver")) { out = Value::fromString(p->driver.as_ref(), mr); return true; }
        if (asciiEqNoCase(name, "BitDepth")) { out = Value::fromString(p->bitDepth.as_ref(), mr); return true; }
        if (asciiEqNoCase(name, "OutputDataType")) { out = Value::fromString(outputDataTypeName(p->outputKind), mr); return true; }
        if (asciiEqNoCase(name, "ChannelMappingSource")) { out = Value::fromString(p->channelMappingSource.as_ref(), mr); return true; }
        if (asciiEqNoCase(name, "Loopback")) { out = Value::logicalScalar(p->loopback, mr); return true; }
        if (asciiEqNoCase(name, "ChannelMapping")) {
            Value v = Value::matrix(1u, p->channelMapping.size(), ValueType::DOUBLE, mr);
            keel::transform(p->channelMapping.as_ref(), [](keel::i32 c) { return keel::as<keel::f64>(c); },
                            keel::MutArrayRef<keel::f64>(v.dataMut<keel::f64>(), p->channelMapping.size()));
            out = keel::move(v);
            return true;
        }
        return false;
    };
    cls.propSet = [](Value &self, keel::StringRef name, const Value &val, CallContext &) -> bool {
        setReaderProperty(*payloadMut(self), name, val);
        return true;
    };
    cls.subsref = &doReadMethod;
    cls.methods.put(keel::String::from("step"), &doReadMethod);
    cls.methods.put(keel::String::from("read"), &doReadMethod);
    cls.methods.put(keel::String::from("setup"), [](Value &self, keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> outs, CallContext &) {
        payloadMut(self)->setup(false);
        if (!outs.empty()) outs[0] = Value();
    });
    cls.methods.put(keel::String::from("release"), [](Value &self, keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> outs, CallContext &) {
        if (ObjectState *st = objects::stateMut(self); st && !st->deleted && st->native)
            static_cast<AudioDeviceReaderPayload *>(st->native.get())->releaseStream();
        if (!outs.empty()) outs[0] = Value();
    });
    cls.methods.put(keel::String::from("reset"), [](Value &self, keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> outs, CallContext &) {
        AudioDeviceReaderPayload *p = payloadMut(self);
        if (p->locked) {
            p->ring.clear();
            p->pendingOverruns.store(0u, keel::MemoryOrder::Release);
            p->nextLoopbackDeadlineNs = 0u;
        }
        if (!outs.empty()) outs[0] = Value();
    });
    cls.methods.put(keel::String::from("isLocked"), [](Value &self, keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx) {
        const AudioDeviceReaderPayload *p = payloadConst(self);
        if (!outs.empty()) outs[0] = Value::logicalScalar(p && p->locked, ctx.engine ? ctx.engine->allocator() : nullptr);
    });
    cls.methods.put(keel::String::from("getAudioDevices"), [](Value &self, keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx) {
        const AudioDeviceReaderPayload *p = payloadConst(self);
        keel::Allocator *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
        const auto backend = p ? parseDriverBackend(p->driver.as_ref(), "audioDeviceReader") : keel::audiodevice::Backend::Auto;
        auto ctxRes = keel::audiodevice::AudioContext::create(backend, mr);
        keel::Array<keel::String> names(mr);
        names.push_back(keel::String::from("Default", mr));
        if (ctxRes.is_ok()) {
            auto devs = ctxRes.value().enumerate_devices(mr);
            if (devs.is_ok()) {
                keel::for_each(devs.value().as_ref(), [&](const keel::audiodevice::DeviceInfo &d) {
                    const bool ok = (p && p->loopback) ? (d.output_channels > 0u && d.supports_loopback) : (d.input_channels > 0u);
                    if (ok) names.push_back(d.name.clone(mr));
                });
            }
        }
        Value cell = cells::create(names.size(), 1u, mr);
        forIndexRange(0u, names.size(), [&](keel::usize i) { cells::atMut(cell, i) = Value::fromString(names[i].as_ref(), mr); });
        if (!outs.empty()) outs[0] = keel::move(cell);
    });
    cls.methods.put(keel::String::from("info"), [](Value &self, keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx) {
        const AudioDeviceReaderPayload *p = payloadConst(self);
        keel::Allocator *mr = ctx.engine ? ctx.engine->allocator() : keel::default_allocator();
        Value s = structs::create(mr);
        structs::fieldMut(s, "Driver") = Value::fromString(p ? p->driver.as_ref() : keel::StringRef("Auto"), mr);
        structs::fieldMut(s, "Device") = Value::fromString((p && !p->resolvedDeviceName.empty()) ? p->resolvedDeviceName.as_ref() : (p ? p->device.as_ref() : keel::StringRef("Default")), mr);
        structs::fieldMut(s, "SampleRate") = Value::scalar(p ? p->sampleRate : 0.0, mr);
        structs::fieldMut(s, "SamplesPerFrame") = Value::scalar(p ? keel::as<keel::f64>(p->samplesPerFrame) : 0.0, mr);
        structs::fieldMut(s, "NumChannels") = Value::scalar(p ? keel::as<keel::f64>(p->numChannels) : 0.0, mr);
        structs::fieldMut(s, "Loopback") = Value::logicalScalar(p && p->loopback, mr);
        structs::fieldMut(s, "Locked") = Value::logicalScalar(p && p->locked, mr);
        if (!outs.empty()) outs[0] = keel::move(s);
    });
    cls.methods.put(keel::String::from("injectDummyInput"), [](Value &self, keel::ArrayRef<Value> args, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx) {
        argcheck::checkNargin(args.size(), 1u, 1u, "injectDummyInput");
        payloadMut(self)->injectDummy(args[0], ctx.engine ? ctx.engine->allocator() : keel::default_allocator());
        if (!outs.empty()) outs[0] = Value();
    });
    cls.methods.put(keel::String::from("delete"), [](Value &self, keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> outs, CallContext &) {
        if (ObjectState *st = objects::stateMut(self); st && !st->deleted) {
            if (st->native) {
                static_cast<AudioDeviceReaderPayload *>(st->native.get())->releaseStream();
                st->native.reset();
            }
            st->deleted = true;
        }
        if (!outs.empty()) outs[0] = Value();
    });
    cls.methods.put(keel::String::from("isvalid"), [](Value &self, keel::ArrayRef<Value>, keel::usize, keel::MutArrayRef<Value> outs, CallContext &ctx) {
        const ObjectState *st = objects::stateConst(self);
        if (!outs.empty()) outs[0] = Value::logicalScalar(st && !st->deleted, ctx.engine ? ctx.engine->allocator() : nullptr);
    });
    cls.dispText = [](const Value &self) -> keel::String {
        const AudioDeviceReaderPayload *p = payloadConst(self);
        if (!p) return keel::String::from("  deleted audioDeviceReader\n");
        return keel::format(
            "  audioDeviceReader with properties:\n\n"
            "          Driver: \"{}\"\n"
            "          Device: \"{}\"\n"
            "      SampleRate: {}\n"
            " SamplesPerFrame: {}\n"
            "     NumChannels: {}\n"
            "  OutputDataType: \"{}\"\n"
            "        Loopback: {}\n"
            "          Locked: {}\n",
            p->driver, p->device, p->sampleRate, p->samplesPerFrame,
            p->numChannels, outputDataTypeName(p->outputKind),
            p->loopback ? "true" : "false", p->locked ? "true" : "false");
    };
    return cls;
}

} // namespace detail
} // namespace numkit::audio
