// src/freq_scales.cpp
//
// Audio frequency-scale and loudness conversions — C++ Value API over stem::audio.

#include <keel/arena.h>
#include <keel/core.h>
#include <keel/memory.h>
#include <keel/ref.h>
#include <keel/string.h>
#include <keel/utf8.h>

#include <stem/audio.h>

#include <numkit/audio.hpp>
#include <numkit/value/argcheck.hpp>
#include <numkit/value/value.hpp>

namespace numkit::audio {

namespace {

using ScaleBatchFn = keel::Error (*)(keel::ArrayRef<keel::f64>, keel::MutArrayRef<keel::f64>) noexcept;
using LoudnessBatchFn = keel::Error (*)(keel::ArrayRef<keel::f64>, bool, keel::MutArrayRef<keel::f64>, keel::Allocator *);

Value applyScaleBatch(const Value &x, keel::Allocator *mr, ScaleBatchFn fn)
{
    const keel::usize n = x.numel();
    Value out = Value::forDims(x.dims(), ValueType::DOUBLE, mr);
    if (n > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        (void)fn(x.viewDouble(scratch), keel::MutArrayRef<keel::f64>(out.doubleDataMut(), n));
    }
    return out;
}

Value applyLoudnessBatch(const Value &x, const Value &standard, const char *fnName,
                         keel::Allocator *mr, LoudnessBatchFn fn)
{
    static constexpr argcheck::EnumChoice<bool> kIsoChoices[] = {
        {"ISO 532-1", false},
        {"ISO 532-2", true},
    };
    bool iso532_2 = false;
    argcheck::SlotParser slots(fnName, 2u, standard);
    slots.consumeTrailingEnum(iso532_2, kIsoChoices, "standard");
    slots.expectEnd();

    const keel::usize n = x.numel();
    Value out = Value::forDims(x.dims(), ValueType::DOUBLE, mr);
    if (n > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        (void)fn(x.viewDouble(scratch), iso532_2,
                 keel::MutArrayRef<keel::f64>(out.doubleDataMut(), n), mr);
    }
    return out;
}

} // namespace

Value hz2mel(const Value &hz, keel::Allocator *mr)
{
    return applyScaleBatch(hz, mr, &stem::audio::hz_to_mel);
}

Value mel2hz(const Value &mel, keel::Allocator *mr)
{
    return applyScaleBatch(mel, mr, &stem::audio::mel_to_hz);
}

Value hz2bark(const Value &hz, keel::Allocator *mr)
{
    return applyScaleBatch(hz, mr, &stem::audio::hz_to_bark);
}

Value bark2hz(const Value &bark, keel::Allocator *mr)
{
    return applyScaleBatch(bark, mr, &stem::audio::bark_to_hz);
}

Value hz2erb(const Value &hz, keel::Allocator *mr)
{
    return applyScaleBatch(hz, mr, &stem::audio::hz_to_erb);
}

Value erb2hz(const Value &erb, keel::Allocator *mr)
{
    return applyScaleBatch(erb, mr, &stem::audio::erb_to_hz);
}

Value phon2sone(const Value &phon, const Value &standard, keel::Allocator *mr)
{
    return applyLoudnessBatch(phon, standard, "phon2sone", mr, &stem::audio::phon_to_sone);
}

Value sone2phon(const Value &sone, const Value &standard, keel::Allocator *mr)
{
    return applyLoudnessBatch(sone, standard, "sone2phon", mr, &stem::audio::sone_to_phon);
}

} // namespace numkit::audio
