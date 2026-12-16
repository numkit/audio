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
#include <numkit/value/error.hpp>
#include <numkit/value/value.hpp>
#include <numkit/value/coercions.hpp>

namespace numkit::audio {

namespace {

using ScaleBatchF64Fn = keel::Error (*)(keel::ArrayRef<keel::f64>, keel::MutArrayRef<keel::f64>) noexcept;
using ScaleBatchF32Fn = keel::Error (*)(keel::ArrayRef<keel::f32>, keel::MutArrayRef<keel::f32>) noexcept;
using MelBatchF64Fn = keel::Error (*)(keel::ArrayRef<keel::f64>, stem::audio::MelStyle, keel::MutArrayRef<keel::f64>) noexcept;
using MelBatchF32Fn = keel::Error (*)(keel::ArrayRef<keel::f32>, stem::audio::MelStyle, keel::MutArrayRef<keel::f32>) noexcept;
using LoudnessBatchF64Fn = keel::Error (*)(keel::ArrayRef<keel::f64>, bool, keel::MutArrayRef<keel::f64>, keel::Allocator *);
using LoudnessBatchF32Fn = keel::Error (*)(keel::ArrayRef<keel::f32>, bool, keel::MutArrayRef<keel::f32>, keel::Allocator *);

stem::audio::MelStyle parseMelStyle(keel::ArrayRef<Value> opts, keel::StringRef fnName)
{
    static constexpr argcheck::EnumChoice<stem::audio::MelStyle> kMelChoices[] = {
        {"oshaughnessy", stem::audio::MelStyle::Oshaughnessy},
        {"slaney", stem::audio::MelStyle::Slaney},
    };
    auto style = stem::audio::MelStyle::Oshaughnessy;
    if (!opts.empty()) {
        argcheck::ArgParser parser(opts, fnName, 2u);
        parser.parse(argcheck::optEnum(style, "MelStyle", kMelChoices));
    }
    return style;
}

Value applyScaleBatch(const Value &x, keel::StringRef fnName, keel::Allocator *mr,
                      ScaleBatchF64Fn fn64, ScaleBatchF32Fn fn32)
{
    argcheck::require(x, fnName, "x", 1, argcheck::kNumericLogical | argcheck::ClsEmp, argcheck::Attr::Real);
    const keel::usize n = x.numel();
    const bool wantSingle = (x.type() == ValueType::SINGLE);
    Value out = Value::forDims(x.dims(), wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    if (n > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        if (wantSingle) {
            keel::discard(fn32(coerce::viewSingle(x, scratch), keel::MutArrayRef<keel::f32>(out.dataMut<keel::f32>(), n)));
        } else {
            keel::discard(fn64(coerce::viewDouble(x, scratch), keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), n)));
        }
    }
    return out;
}

Value applyMelBatch(const Value &x, keel::ArrayRef<Value> opts, keel::StringRef fnName,
                    keel::Allocator *mr, MelBatchF64Fn fn64, MelBatchF32Fn fn32)
{
    argcheck::require(x, fnName, "x", 1, argcheck::kNumericLogical | argcheck::ClsEmp, argcheck::Attr::Real);
    const stem::audio::MelStyle style = parseMelStyle(opts, fnName);
    const keel::usize n = x.numel();
    const bool wantSingle = (x.type() == ValueType::SINGLE);
    Value out = Value::forDims(x.dims(), wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    if (n > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        if (wantSingle) {
            keel::discard(fn32(coerce::viewSingle(x, scratch), style, keel::MutArrayRef<keel::f32>(out.dataMut<keel::f32>(), n)));
        } else {
            keel::discard(fn64(coerce::viewDouble(x, scratch), style, keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), n)));
        }
    }
    return out;
}

Value applyLoudnessBatch(const Value &x, const Value &standard, keel::StringRef fnName,
                         keel::Allocator *mr, LoudnessBatchF64Fn fn64, LoudnessBatchF32Fn fn32)
{
    argcheck::require(x, fnName, "x", 1, argcheck::kNumericLogical | argcheck::ClsEmp, argcheck::Attr::Real);
    static constexpr argcheck::EnumChoice<bool> kIsoChoices[] = {
        {"ISO 532-1", false},
        {"ISO 532-2", true},
    };
    bool iso532_2 = false;
    argcheck::SlotParser slots(fnName, 2u, standard);
    slots.consumeTrailingEnum(iso532_2, kIsoChoices, "standard");
    slots.expectEnd();

    const keel::usize n = x.numel();
    const bool wantSingle = (x.type() == ValueType::SINGLE);
    Value out = Value::forDims(x.dims(), wantSingle ? ValueType::SINGLE : ValueType::DOUBLE, mr);
    if (n > 0u) {
        keel::ArenaTemp scratch = keel::get_scratch(mr);
        const keel::Error err = wantSingle
            ? fn32(coerce::viewSingle(x, scratch), iso532_2, keel::MutArrayRef<keel::f32>(out.dataMut<keel::f32>(), n), mr)
            : fn64(coerce::viewDouble(x, scratch), iso532_2, keel::MutArrayRef<keel::f64>(out.dataMut<keel::f64>(), n), mr);
        if (!err.is_ok()) {
            throw Error(keel::format("{}: loudness input must be finite and nonnegative.", fnName),
                        0, 0, fnName, "", keel::format("numkit:{}:expectedNonnegative", fnName));
        }
    }
    return out;
}

} // namespace

Value hz2mel(const Value &hz, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return applyMelBatch(hz, opts, "hz2mel", mr, &stem::audio::hz_to_mel, &stem::audio::hz_to_mel);
}

Value mel2hz(const Value &mel, keel::ArrayRef<Value> opts, keel::Allocator *mr)
{
    return applyMelBatch(mel, opts, "mel2hz", mr, &stem::audio::mel_to_hz, &stem::audio::mel_to_hz);
}

Value hz2bark(const Value &hz, keel::Allocator *mr)
{
    return applyScaleBatch(hz, "hz2bark", mr, &stem::audio::hz_to_bark, &stem::audio::hz_to_bark);
}

Value bark2hz(const Value &bark, keel::Allocator *mr)
{
    return applyScaleBatch(bark, "bark2hz", mr, &stem::audio::bark_to_hz, &stem::audio::bark_to_hz);
}

Value hz2erb(const Value &hz, keel::Allocator *mr)
{
    return applyScaleBatch(hz, "hz2erb", mr, &stem::audio::hz_to_erb, &stem::audio::hz_to_erb);
}

Value erb2hz(const Value &erb, keel::Allocator *mr)
{
    return applyScaleBatch(erb, "erb2hz", mr, &stem::audio::erb_to_hz, &stem::audio::erb_to_hz);
}

Value phon2sone(const Value &phon, const Value &standard, keel::Allocator *mr)
{
    return applyLoudnessBatch(phon, standard, "phon2sone", mr, &stem::audio::phon_to_sone, &stem::audio::phon_to_sone);
}

Value sone2phon(const Value &sone, const Value &standard, keel::Allocator *mr)
{
    return applyLoudnessBatch(sone, standard, "sone2phon", mr, &stem::audio::sone_to_phon, &stem::audio::sone_to_phon);
}

} // namespace numkit::audio
