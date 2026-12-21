// src/audio_device_info.cpp
//
// Live audio device discovery (`audiodevinfo`) over keel::audiodevice.

#include "audio_device_internal.hpp"

#include <keel/algo.h>
#include <keel/array.h>
#include <keel/audiodevice.h>
#include <keel/format.h>
#include <keel/math.h>
#include <keel/string.h>

#include <numkit/audio.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/error.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/value_factory.hpp>

namespace numkit::audio {

namespace {

struct DevEntry {
    keel::audiodevice::DeviceInfo info;
    keel::i32 id = 0;
};

keel::Array<DevEntry> collectDevices(keel::ArrayRef<keel::audiodevice::DeviceInfo> all,
                                     bool wantInput,
                                     keel::Allocator *mr)
{
    keel::Array<DevEntry> out(mr);
    keel::i32 nextId = 0;
    keel::for_each(all, [&](const keel::audiodevice::DeviceInfo &d) {
        const keel::u32 ch = wantInput ? d.input_channels : d.output_channels;
        if (ch > 0u) {
            out.push_back(DevEntry{d.clone(mr), nextId++});
        }
    });
    return out;
}

Value buildDeviceStructArray(keel::ArrayRef<DevEntry> entries, bool isInput, keel::Allocator *mr)
{
    const keel::usize n = entries.size();
    Value arr = structs::createArray(1u, n, mr);
    detail::forIndexRange(0u, n, [&](keel::usize i) {
        const DevEntry &e = entries[i];
        const keel::StringRef drv = detail::canonicalDriverName(e.info.backend);
        const keel::u32 ch = isInput ? e.info.input_channels : e.info.output_channels;
        const bool isDef = isInput ? e.info.is_default_input : e.info.is_default_output;
        structs::setField(arr, i, "Name", Value::fromString(e.info.name.as_ref(), mr));
        structs::setField(arr, i, "DriverVersion", Value::fromString(drv, mr));
        structs::setField(arr, i, "ID", Value::scalar(keel::as<keel::f64>(e.id), mr));
        structs::setField(arr, i, "DeviceID", Value::fromString(e.info.id.as_ref(), mr));
        structs::setField(arr, i, "NumChannels", Value::scalar(keel::as<keel::f64>(ch), mr));
        structs::setField(arr, i, "PreferredSampleRate",
                          Value::scalar(keel::as<keel::f64>(e.info.preferred_sample_rate), mr));
        structs::setField(arr, i, "IsDefault", Value::logicalScalar(isDef, mr));
        structs::setField(arr, i, "SupportsLoopback", Value::logicalScalar(e.info.supports_loopback, mr));
    });
    return arr;
}

bool supportsConfig(const keel::audiodevice::DeviceInfo &d,
                    bool isInput,
                    keel::f64 fs,
                    keel::i32 nBits,
                    keel::i32 nChans)
{
    if (!keel::is_finite(fs) || fs <= 0.0 || nChans <= 0) {
        return false;
    }
    const keel::u32 maxCh = isInput ? d.input_channels : d.output_channels;
    if (keel::as<keel::u32>(nChans) > maxCh) {
        return false;
    }
    const bool validBits = (nBits == 8 || nBits == 16 || nBits == 24 || nBits == 32 || nBits == 64);
    if (!validBits) {
        return false;
    }
    const keel::u32 reqRate = keel::as<keel::u32>(keel::round(fs));
    if (keel::abs(fs - keel::as<keel::f64>(reqRate)) > 1e-3) {
        return false;
    }
    if (d.sample_rates.empty()) {
        return true;
    }
    const keel::usize hit = keel::find_if(d.sample_rates.as_ref(), [&](keel::u32 r) {
        return r == reqRate;
    });
    return hit != keel::kInvalidIndex;
}

} // namespace

Value audiodevinfo(keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    keel::Allocator *alloc = mr ? mr : keel::default_allocator();
    keel::String driverName = keel::String::from("Auto", alloc);
    keel::Array<Value> pos(alloc);
    keel::usize nOpts = opts.size();

    // Extract optional trailing ('Driver', value) Name-Value pair.
    if (nOpts >= 2u && opts[nOpts - 2u].isText() &&
        detail::asciiEqNoCase(opts[nOpts - 2u].toString().as_ref(), "Driver")) {
        if (!opts[nOpts - 1u].isText()) {
            throw Error("audiodevinfo: 'Driver' value must be a text string.",
                        0, 0, "audiodevinfo", "", "numkit:audiodevinfo:InvalidDriver");
        }
        driverName = opts[nOpts - 1u].toString();
        nOpts -= 2u;
    }
    detail::forIndexRange(0u, nOpts, [&](keel::usize i) {
        pos.push_back(opts[i]);
    });

    if (pos.size() != 0u && pos.size() != 1u && pos.size() != 2u && pos.size() != 5u) {
        throw Error("audiodevinfo: expected 0, 1, 2, or 5 positional arguments.",
                    0, 0, "audiodevinfo", "", "numkit:audiodevinfo:nargin");
    }

    const keel::audiodevice::Backend backend = detail::parseDriverBackend(driverName.as_ref(), "audiodevinfo");
    auto ctxRes = keel::audiodevice::AudioContext::create(backend, alloc);
    keel::Array<keel::audiodevice::DeviceInfo> allDevs(alloc);
    if (ctxRes.is_ok()) {
        auto devRes = ctxRes.value().enumerate_devices(alloc);
        if (devRes.is_ok()) {
            allDevs = keel::move(devRes.value());
        }
    }

    const keel::Array<DevEntry> inputs = collectDevices(allDevs.as_ref(), true, alloc);
    const keel::Array<DevEntry> outputs = collectDevices(allDevs.as_ref(), false, alloc);

    if (pos.empty()) {
        Value s = structs::create(alloc);
        structs::fieldMut(s, "input") = buildDeviceStructArray(inputs.as_ref(), true, alloc);
        structs::fieldMut(s, "output") = buildDeviceStructArray(outputs.as_ref(), false, alloc);
        return s;
    }

    if (!pos[0].isNumeric() || !pos[0].isScalar() || pos[0].isComplex()) {
        throw Error("audiodevinfo: IO argument must be 0 (output) or 1 (input).",
                    0, 0, "audiodevinfo", "", "numkit:audiodevinfo:InvalidIO");
    }
    const keel::i32 ioVal = keel::as<keel::i32>(keel::round(pos[0].toScalar()));
    if (ioVal != 0 && ioVal != 1) {
        throw Error("audiodevinfo: IO argument must be 0 (output) or 1 (input).",
                    0, 0, "audiodevinfo", "", "numkit:audiodevinfo:InvalidIO");
    }
    const bool isInput = (ioVal == 1);
    const keel::ArrayRef<DevEntry> list = isInput ? inputs.as_ref() : outputs.as_ref();

    if (pos.size() == 1u) {
        return Value::scalar(keel::as<keel::f64>(list.size()), alloc);
    }

    if (pos.size() == 2u) {
        if (pos[1].isText()) {
            const keel::String target = pos[1].toString();
            const keel::usize idx = keel::find_if(list, [&](const DevEntry &e) {
                return e.info.name.as_ref() == target.as_ref() ||
                       e.info.id.as_ref() == target.as_ref();
            });
            return Value::scalar((idx == keel::kInvalidIndex) ? -1.0 : keel::as<keel::f64>(list[idx].id), alloc);
        }
        if (!pos[1].isNumeric() || !pos[1].isScalar() || pos[1].isComplex()) {
            throw Error("audiodevinfo: device selector must be a numeric ID or device name.",
                        0, 0, "audiodevinfo", "", "numkit:audiodevinfo:InvalidDevice");
        }
        const keel::i32 reqId = keel::as<keel::i32>(keel::round(pos[1].toScalar()));
        const keel::usize idx = keel::find_if(list, [&](const DevEntry &e) {
            return e.id == reqId;
        });
        if (idx == keel::kInvalidIndex) {
            throw Error(keel::format("audiodevinfo: device ID {} not found.", reqId),
                        0, 0, "audiodevinfo", "", "numkit:audiodevinfo:DeviceNotFound");
        }
        return Value::fromString(list[idx].info.name.as_ref(), alloc);
    }

    // 5-arg form: audiodevinfo(IO, ID, Fs, nBits, nChans)
    const keel::i32 reqId = keel::as<keel::i32>(keel::round(pos[1].toScalar()));
    const keel::f64 fs = pos[2].toScalar();
    const keel::i32 nBits = keel::as<keel::i32>(keel::round(pos[3].toScalar()));
    const keel::i32 nChans = keel::as<keel::i32>(keel::round(pos[4].toScalar()));
    const keel::usize idx = keel::find_if(list, [&](const DevEntry &e) {
        return e.id == reqId;
    });
    if (idx == keel::kInvalidIndex) {
        return Value::scalar(0.0, alloc);
    }
    return Value::scalar(supportsConfig(list[idx].info, isInput, fs, nBits, nChans) ? 1.0 : 0.0, alloc);
}

} // namespace numkit::audio
