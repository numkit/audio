// modules/audio/tests/audio_device_test.cpp
//
// Deterministic unit & integration tests for `audiodevinfo` and `audioDeviceReader`.

#include <gtest/gtest.h>

#include <keel/thread.h>
#include <keel/time.h>

#include <numkit/bundle/standard_engine.hpp>
#include <numkit/value/struct_ops.hpp>
#include <numkit/value/subscripts.hpp>

using namespace numkit;

TEST(AudioDeviceTest, AudioDevInfoDummyOverloads)
{
    auto eng = makeStandardEngine();
    eng->eval("info = audiodevinfo('Driver', 'Dummy');");
    const Value nin = eng->eval("audiodevinfo(1, 'Driver', 'Dummy');");
    const Value nout = eng->eval("audiodevinfo(0, 'Driver', 'Dummy');");
    EXPECT_GE(nin.toScalar(), 1.0);
    EXPECT_GE(nout.toScalar(), 1.0);

    const Value name0 = eng->eval("audiodevinfo(1, 0, 'Driver', 'Dummy');");
    EXPECT_TRUE(name0.isText());
    EXPECT_FALSE(name0.toString().empty());

    const Value id0 = eng->eval("audiodevinfo(1, audiodevinfo(1, 0, 'Driver', 'Dummy'), 'Driver', 'Dummy');");
    EXPECT_DOUBLE_EQ(id0.toScalar(), 0.0);

    const Value idMissing = eng->eval("audiodevinfo(1, 'NoSuchDeviceXYZ', 'Driver', 'Dummy');");
    EXPECT_DOUBLE_EQ(idMissing.toScalar(), -1.0);

    const Value okCfg = eng->eval("audiodevinfo(1, 0, 48000, 32, 2, 'Driver', 'Dummy');");
    const Value badCfg = eng->eval("audiodevinfo(1, 0, 48000, 32, 99, 'Driver', 'Dummy');");
    EXPECT_DOUBLE_EQ(okCfg.toScalar(), 1.0);
    EXPECT_DOUBLE_EQ(badCfg.toScalar(), 0.0);
}

TEST(AudioDeviceTest, DeterministicDummyInjectionAndSpectralPeak)
{
    auto eng = makeStandardEngine();
    // Includes `clear;` to exercise dynamic-scope 0-arg and multi-output callable dispatch.
    eng->eval(
        "clear;\n"
        "Fs = 48000;\n"
        "N = 1024;\n"
        "r = audioDeviceReader('Driver', 'Dummy', 'SampleRate', Fs, 'SamplesPerFrame', N, 'NumChannels', 1);\n"
        "t = (0:(N-1))' / Fs;\n"
        "tone = 0.8 * sin(2 * pi * 1500 * t);\n"
        "r.injectDummyInput(tone);\n"
        "[frame, ov] = r();\n"
        "spec = abs(fft(frame, 1024));\n"
        "[~, pkIdx] = max(spec(1:512));\n"
        "pkHz = (pkIdx - 1) * Fs / 1024;\n"
        "lockedAfter = r.isLocked();\n"
        "release(r);\n"
        "lockedAfterRelease = r.isLocked();\n"
    );
    EXPECT_EQ(eng->getVariable("frame")->dims().rows(), 1024u);
    EXPECT_EQ(eng->getVariable("frame")->dims().cols(), 1u);
    EXPECT_DOUBLE_EQ(eng->getVariable("ov")->toScalar(), 0.0);
    EXPECT_NEAR(eng->getVariable("pkHz")->toScalar(), 1500.0, 50.0);
    EXPECT_TRUE(eng->getVariable("lockedAfter")->toBool());
    EXPECT_FALSE(eng->getVariable("lockedAfterRelease")->toBool());
}

TEST(AudioDeviceTest, ThreadedDummyCaptureOutputTypesAndLifecycle)
{
    auto eng = makeStandardEngine();
    eng->eval(
        "r = audioDeviceReader('Driver', 'Dummy', 'SampleRate', 48000, 'SamplesPerFrame', 256, 'OutputDataType', 'single');\n"
        "x = r();\n"
        "devs = r.getAudioDevices();\n"
        "meta = r.info();\n"
        "reset(r);\n"
        "v1 = isvalid(r);\n"
        "delete(r);\n"
        "v2 = isvalid(r);\n"
    );
    EXPECT_EQ(eng->getVariable("x")->type(), ValueType::SINGLE);
    EXPECT_EQ(eng->getVariable("x")->dims().rows(), 256u);
    EXPECT_TRUE(eng->getVariable("devs")->isCell());
    EXPECT_GE(eng->getVariable("devs")->numel(), 2u);
    EXPECT_TRUE(structs::field(*eng->getVariable("meta"), "Locked").toBool());
    EXPECT_TRUE(eng->getVariable("v1")->toBool());
    EXPECT_FALSE(eng->getVariable("v2")->toBool());

    // Int16 conversion check with deterministic injection
    eng->eval(
        "r2 = audioDeviceReader('Driver', 'Dummy', 'SampleRate', 48000, 'SamplesPerFrame', 64, 'OutputDataType', 'int16');\n"
        "r2.injectDummyInput(0.5 * ones(64, 1));\n"
        "x16 = r2();\n"
        "release(r2);\n"
    );
    EXPECT_EQ(eng->getVariable("x16")->type(), ValueType::INT16);
    EXPECT_NEAR(keel::as<keel::f64>(eng->getVariable("x16")->data<keel::i16>()[0]), 16384.0, 2.0);

    // Positional (SampleRate, SamplesPerFrame) constructor form
    eng->eval(
        "rPos = audioDeviceReader(48000, 512, 'Driver', 'Dummy');\n"
        "srPos = rPos.SampleRate;\n"
        "spfPos = rPos.SamplesPerFrame;\n"
        "release(rPos);\n"
    );
    EXPECT_DOUBLE_EQ(eng->getVariable("srPos")->toScalar(), 48000.0);
    EXPECT_DOUBLE_EQ(eng->getVariable("spfPos")->toScalar(), 512.0);
}

TEST(AudioDeviceTest, CooperativeCancelAbortsBlockingRead)
{
    auto eng = makeStandardEngine();
    eng->eval(
        "r = audioDeviceReader('Driver', 'Dummy', 'SampleRate', 48000, "
        "'SamplesPerFrame', 4096, 'DummyRealtimeThread', false);\n"
        "setup(r);\n"
    );
    auto cancelThr = keel::Thread::spawn([&]() {
        keel::sleep_ms(15u);
        eng->requestCancel();
    }, "audio-cancel-test");
    ASSERT_TRUE(cancelThr.is_ok());

    const keel::u64 t0 = keel::monotonic_ns();
    EXPECT_THROW(keel::discard(eng->eval("y = r();")), numkit::Error);
    const keel::u64 elapsedMs = (keel::monotonic_ns() - t0) / 1000000ULL;
    cancelThr.value().join();
    eng->clearCancel();
    eng->eval("release(r);");
    EXPECT_LT(elapsedMs, 500ULL);
}

TEST(AudioDeviceTest, IdleSliceHookFiresDuringBlockingRead)
{
    auto eng = makeStandardEngine();
    keel::Atomic<keel::u32> idleSlices{0u};
    eng->setIdleSliceHook([&]() {
        idleSlices.fetch_add(1u, keel::MemoryOrder::Relaxed);
    });
    eng->eval(
        "r = audioDeviceReader('Driver', 'Dummy', 'SampleRate', 48000, "
        "'SamplesPerFrame', 4096, 'DummyRealtimeThread', false);\n"
        "setup(r);\n"
    );
    auto cancelThr = keel::Thread::spawn([&]() {
        keel::sleep_ms(20u);
        eng->requestCancel();
    }, "audio-idle-test");
    ASSERT_TRUE(cancelThr.is_ok());

    EXPECT_THROW(keel::discard(eng->eval("y = r();")), numkit::Error);
    cancelThr.value().join();
    eng->clearCancel();
    eng->setIdleSliceHook(nullptr);
    eng->eval("release(r);");
    EXPECT_GE(idleSlices.load(keel::MemoryOrder::Relaxed), 2u);
}
