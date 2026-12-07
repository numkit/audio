#include <numkit/audio/c_api.h>
#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>

TEST(NumkitAudioCApi, Hz2MelRoundtrip)
{
    const int64_t base = numkit_debug_live_values();
    numkit_error err{};
    numkit_audio_ctx *ctx = numkit_audio_ctx_create(&err);
    ASSERT_NE(ctx, nullptr) << err.message;

    numkit_val *hz = numkit_val_scalar(1000.0);
    const numkit_val *a1[1] = {hz};
    numkit_val *mel = nullptr;
    ASSERT_EQ(numkit_audio_call(ctx, "hz2mel", a1, 1, 1, &mel, &err), 0) << err.message;

    const numkit_fn *mel2hzFn = numkit_audio_resolve(ctx, "mel2hz");
    ASSERT_NE(mel2hzFn, nullptr);
    const numkit_val *a2[1] = {mel};
    numkit_val *hzBack = nullptr;
    ASSERT_EQ(numkit_audio_invoke(ctx, mel2hzFn, a2, 1, 1, &hzBack, &err), 0) << err.message;
    EXPECT_NEAR(numkit_val_as_double(hzBack, &err), 1000.0, 1e-9);

    numkit_val_release(hzBack);
    numkit_val_release(mel);
    numkit_val_release(hz);
    numkit_audio_ctx_destroy(ctx);
    EXPECT_EQ(numkit_debug_live_values(), base);
}

TEST(NumkitAudioCApi, NativeFsAudiowriteAndAudioread)
{
    const int64_t base = numkit_debug_live_values();
    numkit_error err{};
    numkit_audio_ctx *ctx = numkit_audio_ctx_create(&err);
    ASSERT_NE(ctx, nullptr) << err.message;

    const auto tmpPath = (std::filesystem::temp_directory_path() / "numkit_audio_c_api_test.wav").string();
    std::remove(tmpPath.c_str());

    const double samples[4] = {0.0, 0.25, -0.25, 0.0};
    const size_t dims[2] = {4, 1};
    numkit_val *pathVal = numkit_val_string(tmpPath.c_str());
    numkit_val *yVal = numkit_val_array_copy(samples, NUMKIT_DTYPE_DOUBLE, dims, 2, &err);
    ASSERT_NE(yVal, nullptr) << err.message;
    numkit_val *fsVal = numkit_val_scalar(8000.0);

    const numkit_val *wArgs[3] = {pathVal, yVal, fsVal};
    ASSERT_EQ(numkit_audio_call(ctx, "audiowrite", wArgs, 3, 0, nullptr, &err), 0) << err.message;

    const numkit_val *rArgs[1] = {pathVal};
    numkit_val *rOuts[2] = {nullptr, nullptr};
    ASSERT_EQ(numkit_audio_call(ctx, "audioread", rArgs, 1, 2, rOuts, &err), 0) << err.message;
    EXPECT_EQ(numkit_val_numel(rOuts[0]), 4u);
    EXPECT_DOUBLE_EQ(numkit_val_as_double(rOuts[1], &err), 8000.0);

    numkit_val_release(rOuts[0]);
    numkit_val_release(rOuts[1]);
    numkit_val_release(fsVal);
    numkit_val_release(yVal);
    numkit_val_release(pathVal);
    std::remove(tmpPath.c_str());
    numkit_audio_ctx_destroy(ctx);
    EXPECT_EQ(numkit_debug_live_values(), base);
}
