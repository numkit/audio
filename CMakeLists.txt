cmake_minimum_required(VERSION 3.20)
project(numkit_audio CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(NUMKIT_WITH_SIMD "Enable Highway SIMD acceleration" ON)
option(NUMKIT_BUILD_TESTS "Build GoogleTest suite" OFF)
option(NUMKIT_BUILD_C_TESTS "Build standalone C-ABI GoogleTest suite" OFF)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(_NUMKIT_TOP_BUILD_TESTS ${NUMKIT_BUILD_TESTS})
    set(NUMKIT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
endif()

include(FetchContent)

# Fast-path: reuse prebuilt foundation libraries from ../numkit/build when available
set(_numkit_prebuilt_dir "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build")
find_library(_numkit_lib_value NAMES numkit_value PATHS "${_numkit_prebuilt_dir}/_deps/numkit_value" "${_numkit_prebuilt_dir}/_deps/numkit_value/Release" NO_DEFAULT_PATH)
find_library(_numkit_lib_sys   NAMES numkit_sys   PATHS "${_numkit_prebuilt_dir}/_deps/numkit_sys"   "${_numkit_prebuilt_dir}/_deps/numkit_sys/Release"   NO_DEFAULT_PATH)
find_library(_numkit_lib_ops   NAMES numkit_ops   PATHS "${_numkit_prebuilt_dir}/_deps/numkit_ops"   "${_numkit_prebuilt_dir}/_deps/numkit_ops/Release"   NO_DEFAULT_PATH)
find_library(_numkit_lib_hwy   NAMES hwy          PATHS "${_numkit_prebuilt_dir}/_deps/highway-build" "${_numkit_prebuilt_dir}/_deps/highway-build/Release" NO_DEFAULT_PATH)
find_library(_numkit_lib_hwy_c NAMES hwy_contrib  PATHS "${_numkit_prebuilt_dir}/_deps/highway-build" "${_numkit_prebuilt_dir}/_deps/highway-build/Release" NO_DEFAULT_PATH)

if(NOT TARGET numkit_value AND _numkit_lib_value AND _numkit_lib_sys AND _numkit_lib_ops AND _numkit_lib_hwy AND _numkit_lib_hwy_c AND EXISTS "${_numkit_prebuilt_dir}/_deps/highway-src/hwy/highway.h")
    message(STATUS "Using prebuilt foundation libraries from ${_numkit_prebuilt_dir}")
    find_package(Threads REQUIRED)
    add_library(numkit_value STATIC IMPORTED GLOBAL)
    set_target_properties(numkit_value PROPERTIES
        IMPORTED_LOCATION "${_numkit_lib_value}"
        INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/../value/include"
    )
    add_library(numkit::value ALIAS numkit_value)

    add_library(numkit_sys STATIC IMPORTED GLOBAL)
    set_target_properties(numkit_sys PROPERTIES
        IMPORTED_LOCATION "${_numkit_lib_sys}"
        INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/../sys/include"
        INTERFACE_LINK_LIBRARIES "numkit_value"
    )
    add_library(numkit::sys ALIAS numkit_sys)

    add_library(hwy STATIC IMPORTED GLOBAL)
    set_target_properties(hwy PROPERTIES
        IMPORTED_LOCATION "${_numkit_lib_hwy}"
        INTERFACE_INCLUDE_DIRECTORIES "${_numkit_prebuilt_dir}/_deps/highway-src"
    )
    add_library(hwy_contrib STATIC IMPORTED GLOBAL)
    set_target_properties(hwy_contrib PROPERTIES
        IMPORTED_LOCATION "${_numkit_lib_hwy_c}"
        INTERFACE_INCLUDE_DIRECTORIES "${_numkit_prebuilt_dir}/_deps/highway-src"
        INTERFACE_LINK_LIBRARIES "hwy"
    )

    add_library(numkit_ops STATIC IMPORTED GLOBAL)
    set_target_properties(numkit_ops PROPERTIES
        IMPORTED_LOCATION "${_numkit_lib_ops}"
        INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/../ops/include"
        INTERFACE_COMPILE_DEFINITIONS "NUMKIT_WITH_SIMD=1;NUMKIT_WITH_THREADS=1"
        INTERFACE_LINK_LIBRARIES "numkit_value;hwy;hwy_contrib;Threads::Threads"
    )
    add_library(numkit::ops ALIAS numkit_ops)
endif()

# Dependency: numkit/value
if(NOT TARGET numkit_value)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../value/CMakeLists.txt")
        message(STATUS "Using local numkit/value from ${CMAKE_CURRENT_SOURCE_DIR}/../value")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../value" _deps/numkit_value)
    else()
        FetchContent_Declare(
            numkit_value
            GIT_REPOSITORY https://github.com/numkit/value.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit_value)
    endif()
endif()

if(NOT TARGET numkit_value_c AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../value/src/c_api.cpp")
    add_library(numkit_value_c SHARED "${CMAKE_CURRENT_SOURCE_DIR}/../value/src/c_api.cpp")
    add_library(numkit::value_c ALIAS numkit_value_c)
    target_compile_definitions(numkit_value_c PRIVATE NUMKIT_VALUE_C_BUILD=1)
    target_link_libraries(numkit_value_c PUBLIC numkit_value)
endif()

# Dependency: numkit/sys
if(NOT TARGET numkit_sys)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../sys/CMakeLists.txt")
        message(STATUS "Using local numkit/sys from ${CMAKE_CURRENT_SOURCE_DIR}/../sys")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../sys" _deps/numkit_sys)
    else()
        FetchContent_Declare(
            numkit_sys
            GIT_REPOSITORY https://github.com/numkit/sys.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit_sys)
    endif()
endif()

# Dependency: numkit/ops
if(NOT TARGET numkit_ops)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../ops/CMakeLists.txt")
        message(STATUS "Using local numkit/ops from ${CMAKE_CURRENT_SOURCE_DIR}/../ops")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../ops" _deps/numkit_ops)
    else()
        FetchContent_Declare(
            numkit_ops
            GIT_REPOSITORY https://github.com/numkit/ops.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit_ops)
    endif()
endif()

# Dependency: numkit/signal
if(NOT TARGET numkit_signal_core)
    if(MSVC AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../signal/build/Release/numkit_signal_core.lib")
        add_library(numkit_signal_core STATIC IMPORTED)
        set_target_properties(numkit_signal_core PROPERTIES
            IMPORTED_LOCATION "${CMAKE_CURRENT_SOURCE_DIR}/../signal/build/Release/numkit_signal_core.lib"
            INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/../signal/include"
            INTERFACE_LINK_LIBRARIES "numkit_value;numkit_sys;numkit_ops"
        )
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../signal/CMakeLists.txt")
        message(STATUS "Using local numkit/signal from ${CMAKE_CURRENT_SOURCE_DIR}/../signal")
        add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../signal" _deps/numkit_signal)
    else()
        FetchContent_Declare(
            numkit_signal
            GIT_REPOSITORY https://github.com/numkit/signal.git
            GIT_TAG main
        )
        FetchContent_MakeAvailable(numkit_signal)
    endif()
endif()

# Dependency: keelcpp/audiofile & stemcpp/audio (strictly PRIVATE to numkit_audio_core)
foreach(_keel_pair
    "KEEL:keel"
    "KEEL_FFT:fft"
    "KEEL_AUDIOFILE:audiofile"
)
    string(REPLACE ":" ";" _keel_parts "${_keel_pair}")
    list(GET _keel_parts 0 _keel_var)
    list(GET _keel_parts 1 _keel_dir)
    if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_${_keel_var})
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../keelcpp/${_keel_dir}/CMakeLists.txt")
            set(FETCHCONTENT_SOURCE_DIR_${_keel_var}
                "${CMAKE_CURRENT_SOURCE_DIR}/../../../keelcpp/${_keel_dir}"
                CACHE PATH "")
        elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/${_keel_dir}/CMakeLists.txt")
            set(FETCHCONTENT_SOURCE_DIR_${_keel_var}
                "${CMAKE_CURRENT_SOURCE_DIR}/../../keelcpp/${_keel_dir}"
                CACHE PATH "")
        endif()
    endif()
endforeach()

foreach(_stem_pair
    "STEM_INTERP:interp"
    "STEM_AUDIO:audio"
)
    string(REPLACE ":" ";" _stem_parts "${_stem_pair}")
    list(GET _stem_parts 0 _stem_var)
    list(GET _stem_parts 1 _stem_dir)
    if(NOT DEFINED FETCHCONTENT_SOURCE_DIR_${_stem_var})
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/${_stem_dir}/CMakeLists.txt")
            set(FETCHCONTENT_SOURCE_DIR_${_stem_var}
                "${CMAKE_CURRENT_SOURCE_DIR}/../../../stemcpp/${_stem_dir}"
                CACHE PATH "")
        elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../stemcpp/${_stem_dir}/CMakeLists.txt")
            set(FETCHCONTENT_SOURCE_DIR_${_stem_var}
                "${CMAKE_CURRENT_SOURCE_DIR}/../../stemcpp/${_stem_dir}"
                CACHE PATH "")
        endif()
    endif()
endforeach()

set(KEEL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(KEEL_AUDIOFILE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(STEM_AUDIO_BUILD_TESTS OFF CACHE BOOL "" FORCE)

if(NOT TARGET keel::keel)
    find_package(keel QUIET CONFIG)
endif()
if(NOT TARGET keel::keel)
    FetchContent_Declare(
        keel
        GIT_REPOSITORY https://github.com/keelcpp/keel.git
        GIT_TAG        2a47a391be8a449d9d0e3ddfe495a0fdfd7be37b
    )
    FetchContent_MakeAvailable(keel)
endif()

if(NOT TARGET keel::audiofile)
    find_package(keel_audiofile QUIET CONFIG)
    if(TARGET keel::keel_audiofile AND NOT TARGET keel::audiofile)
        add_library(keel::audiofile ALIAS keel::keel_audiofile)
    endif()
endif()
if(NOT TARGET keel::audiofile)
    FetchContent_Declare(
        keel_audiofile
        GIT_REPOSITORY https://github.com/keelcpp/audiofile.git
        GIT_TAG        510d659b3ae4c91d927b34f0731988477721c152
    )
    FetchContent_MakeAvailable(keel_audiofile)
endif()

if(NOT TARGET stem::audio)
    find_package(stem_audio QUIET CONFIG)
    if(TARGET stem::stem_audio AND NOT TARGET stem::audio)
        add_library(stem::audio ALIAS stem::stem_audio)
    endif()
endif()
if(NOT TARGET stem::audio)
    FetchContent_Declare(
        stem_audio
        GIT_REPOSITORY https://github.com/stemcpp/audio.git
        GIT_TAG        f53b0515634a5a0fd12a063bf4b37295e7a7dd68
    )
    FetchContent_MakeAvailable(stem_audio)
endif()

file(GLOB_RECURSE AUDIO_COMPUTE_SOURCES
    "src/features/*.cpp"
    "src/io/*.cpp"
    "src/scale/*.cpp"
    "src/spectral/*.cpp"
)

file(GLOB_RECURSE AUDIO_PLUGIN_SOURCES
    "src/register/*.cpp"
    "src/module.cpp"
    "src/c_api.cpp"
)

if(NOT NUMKIT_WITH_SIMD)
    list(FILTER AUDIO_COMPUTE_SOURCES EXCLUDE REGEX ".*_highway\\.cpp$")
else()
    list(FILTER AUDIO_COMPUTE_SOURCES EXCLUDE REGEX ".*_portable\\.cpp$")
endif()

add_library(numkit_audio_core STATIC ${AUDIO_COMPUTE_SOURCES})
add_library(numkit::audio_core ALIAS numkit_audio_core)
set_target_properties(numkit_audio_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(numkit_audio_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(numkit_audio_core
    PUBLIC numkit_value numkit_sys numkit_ops numkit_signal_core
    PRIVATE keel::audiofile stem::audio
)

if(NUMKIT_WITH_SIMD)
    target_compile_definitions(numkit_audio_core PUBLIC NUMKIT_WITH_SIMD=1)
endif()

if(MSVC)
    target_compile_options(numkit_audio_core PRIVATE /W4 /MP /bigobj)
else()
    target_compile_options(numkit_audio_core PRIVATE -Wall -Wextra -fPIC)
endif()

# Shared plugin module
add_library(numkit_audio SHARED ${AUDIO_PLUGIN_SOURCES})
add_library(numkit::audio ALIAS numkit_audio)

target_compile_definitions(numkit_audio PRIVATE NUMKIT_PLUGIN_BUILD=1)

target_include_directories(numkit_audio
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(numkit_audio PUBLIC numkit_audio_core numkit_value numkit_sys numkit_ops numkit_signal_core numkit_value_c)
if(APPLE)
    set_target_properties(numkit_audio PROPERTIES
        BUILD_RPATH "@loader_path;@loader_path/..;@loader_path/../../lib;@loader_path/../../../lib"
        INSTALL_RPATH "@loader_path;@loader_path/../lib"
    )
elseif(UNIX)
    set_target_properties(numkit_audio PROPERTIES
        BUILD_RPATH "$ORIGIN;$ORIGIN/..;$ORIGIN/../../lib;$ORIGIN/../../../lib"
        INSTALL_RPATH "$ORIGIN;$ORIGIN/../lib"
    )
endif()

if(MSVC)
    target_compile_options(numkit_audio PRIVATE /W4 /MP /bigobj)
else()
    target_compile_options(numkit_audio PRIVATE -Wall -Wextra -fPIC)
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(NUMKIT_BUILD_TESTS ${_NUMKIT_TOP_BUILD_TESTS} CACHE BOOL "" FORCE)
endif()

if(NUMKIT_BUILD_TESTS AND CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    enable_testing()
    if(NOT TARGET numkit)
        if(MSVC AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build/Release/numkit.lib")
            add_library(numkit STATIC IMPORTED)
            set_target_properties(numkit PROPERTIES
                IMPORTED_LOCATION "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build/Release/numkit.lib"
                INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/include"
                INTERFACE_LINK_LIBRARIES "numkit_value;numkit_sys;numkit_ops"
            )
        else()
            set(NUMKIT_BUILD_CLI OFF CACHE BOOL "" FORCE)
            set(NUMKIT_BUILD_TESTS OFF CACHE BOOL "" FORCE)
            if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/CMakeLists.txt")
                add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/../numkit" _deps/numkit)
            else()
                FetchContent_Declare(
                    numkit_core
                    GIT_REPOSITORY https://github.com/numkit/numkit.git
                    GIT_TAG main
                )
                FetchContent_MakeAvailable(numkit_core)
            endif()
            set(NUMKIT_BUILD_TESTS ON CACHE BOOL "" FORCE)
        endif()
    endif()

    if(NOT TARGET GTest::gtest_main)
        if(MSVC AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build/lib/Release/gtest_main.lib")
            add_library(GTest::gtest STATIC IMPORTED)
            set_target_properties(GTest::gtest PROPERTIES
                IMPORTED_LOCATION "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build/lib/Release/gtest.lib"
                INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build/_deps/googletest-src/googletest/include"
            )
            add_library(GTest::gtest_main STATIC IMPORTED)
            set_target_properties(GTest::gtest_main PROPERTIES
                IMPORTED_LOCATION "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build/lib/Release/gtest_main.lib"
                INTERFACE_LINK_LIBRARIES "GTest::gtest"
            )
        else()
            set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
            set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
            set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
            if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build/_deps/googletest-src/CMakeLists.txt")
                set(FETCHCONTENT_SOURCE_DIR_GOOGLETEST "${CMAKE_CURRENT_SOURCE_DIR}/../numkit/build/_deps/googletest-src" CACHE PATH "" FORCE)
            endif()
            FetchContent_Declare(
                googletest
                GIT_REPOSITORY https://github.com/google/googletest.git
                GIT_TAG v1.14.0
            )
            FetchContent_MakeAvailable(googletest)
        endif()
    endif()

    file(GLOB AUDIO_TEST_SOURCES "tests/*_test.cpp")
    add_executable(numkit_audio_test ${AUDIO_TEST_SOURCES})
    target_include_directories(numkit_audio_test PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${CMAKE_CURRENT_SOURCE_DIR}/tests
    )
    target_link_libraries(numkit_audio_test PRIVATE
        numkit_audio_core
        numkit
        GTest::gtest_main
    )
    if(NUMKIT_WITH_SIMD)
        target_link_libraries(numkit_audio_test PRIVATE hwy hwy_contrib)
    endif()
    add_dependencies(numkit_audio_test numkit_audio)
    if(MSVC)
        target_compile_options(numkit_audio_test PRIVATE /W3 /MP /bigobj)
    endif()
    add_test(NAME numkit_audio_test COMMAND numkit_audio_test)
endif()

if(NUMKIT_BUILD_C_TESTS OR NUMKIT_BUILD_TESTS)
    enable_testing()
    if(NOT TARGET GTest::gtest_main)
        set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
        set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
        set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            googletest
            GIT_REPOSITORY https://github.com/google/googletest.git
            GIT_TAG v1.14.0
            GIT_SHALLOW TRUE
        )
        FetchContent_MakeAvailable(googletest)
    endif()
    add_executable(numkit_audio_c_test tests/c_api/audio_c_api.cpp)
    target_link_libraries(numkit_audio_c_test PRIVATE numkit_audio GTest::gtest_main)
    add_test(NAME numkit_audio_c_test COMMAND numkit_audio_c_test)
endif()
