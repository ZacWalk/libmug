cmake_minimum_required(VERSION 3.21)

project(libmug LANGUAGES CXX VERSION 0.1.0)

# Faces in pictures: YuNet finds them and SFace makes each a vector, both run on libmug's own kernels, written
# over Highway and dispatched at run time to the processor's best instruction set. Plain C++20 over the standard
# library and Highway, so it builds wherever its consumers do - Windows and Linux, x64, x86 and ARM64 - and
# leaves the CRT choice to them. The networks' weights are compiled in (cmake/models.cmake).

# The networks are nearly all arithmetic, so this directory's targets are compiled for speed in every configuration,
# whatever a consumer's flags favour elsewhere. Highway's operations are functions until they are inlined: built
# without optimisation, recognising one face takes seconds, in a consumer's Debug build as in libmug's tests. Built
# for size, or for whole-program optimisation with MSVC's /GL, the kernels lose a tenth of their speed. The flags are
# this directory's copy, so a consumer's own targets keep theirs; the run-time checks optimisation excludes are left
# out of libmug's alone.
option(LIBMUG_OPTIMIZE "Compile libmug for speed in every configuration, whatever the consumer's flags favour" ON)

# Recognition is SFace: a 38.7 MB file fetched and converted as the build runs, and the embedder over it. A consumer
# that only finds faces turns it off and builds detection alone - the detector, the image views and the template fit.
option(LIBMUG_RECOGNITION "Build recognition - SFace's weights and the embedder - as well as detection" ON)

if(LIBMUG_OPTIMIZE)
    if(MSVC)
        string(REGEX REPLACE "/RTC[1csu]+|/Od|/Ob0" "" CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG}")
        string(APPEND CMAKE_CXX_FLAGS_DEBUG " /O2")
        set(CMAKE_MSVC_RUNTIME_CHECKS "")
        foreach(_libmug_config RELEASE MINSIZEREL RELWITHDEBINFO)
            string(REGEX REPLACE "/O[1s]" "/O2" CMAKE_CXX_FLAGS_${_libmug_config} "${CMAKE_CXX_FLAGS_${_libmug_config}}")
        endforeach()

        # Whole-program optimisation, which a consumer may ask of every target, in either of CMake's two ways.
        get_property(_libmug_options DIRECTORY PROPERTY COMPILE_OPTIONS)
        list(FILTER _libmug_options EXCLUDE REGEX "/GL")
        set_property(DIRECTORY PROPERTY COMPILE_OPTIONS "${_libmug_options}")
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF)
    else()
        string(APPEND CMAKE_CXX_FLAGS_DEBUG " -O2")
        foreach(_libmug_config RELEASE MINSIZEREL RELWITHDEBINFO)
            string(REGEX REPLACE "-O[sz]" "-O2" CMAKE_CXX_FLAGS_${_libmug_config} "${CMAKE_CXX_FLAGS_${_libmug_config}}")
        endforeach()
    endif()
endif()

include(cmake/highway.cmake)
include(cmake/models.cmake)

add_library(libmug STATIC
    include/libmug/detect.h
    include/libmug/image.h
    include/libmug/result.h
    src/blob.cpp
    src/blob.h
    src/detect.cpp
    src/image.cpp
    src/kernels.cpp
    src/kernels.h
    src/memory.h
    src/network.h
    src/result.cpp
    ${LIBMUG_MODEL_SOURCES}
)
add_library(libmug::libmug ALIAS libmug)

# libmug/version.h, from the project's version and options, beside the public headers.
set(LIBMUG_HAS_RECOGNITION ${LIBMUG_RECOGNITION})
configure_file(cmake/version.h.in "${CMAKE_CURRENT_BINARY_DIR}/include/libmug/version.h" @ONLY)
target_sources(libmug PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/include/libmug/version.h")

if(LIBMUG_RECOGNITION)
    target_sources(libmug PRIVATE include/libmug/embed.h src/embed.cpp)
endif()

target_compile_features(libmug PUBLIC cxx_std_20)
target_include_directories(libmug PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_BINARY_DIR}/include")
# Highway's foreach_target.h includes kernels.cpp again by the name HWY_TARGET_INCLUDE gives, which a compiler finds
# through the include path, not beside the file.
target_include_directories(libmug PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(libmug PRIVATE ${LIBMUG_HIGHWAY})

# Highway's headers are not clean at GCC's -Wpedantic, and are not libmug's to fix: they are read as system headers.
get_target_property(_libmug_highway_target ${LIBMUG_HIGHWAY} ALIASED_TARGET)
if(NOT _libmug_highway_target)
    set(_libmug_highway_target ${LIBMUG_HIGHWAY})
endif()
target_include_directories(libmug SYSTEM PRIVATE
    "$<TARGET_PROPERTY:${_libmug_highway_target},INTERFACE_INCLUDE_DIRECTORIES>")

# mug.lib on Windows and libmug.a elsewhere, rather than liblibmug.a.
set_target_properties(libmug PROPERTIES OUTPUT_NAME mug)

if(MSVC)
    target_compile_options(libmug PRIVATE /EHsc /W4 /permissive- /utf-8)
else()
    target_compile_options(libmug PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Only when built directly; a consumer that fetches libmug does not want its tests.
if(PROJECT_IS_TOP_LEVEL)
    enable_testing()
    include(cmake/tests.cmake)

    add_executable(libmug_tests
        tests/detect_tests.cpp
        tests/image_tests.cpp
        tests/kernel_tests.cpp
        tests/main.cpp
        tests/pictures.cpp
        tests/pictures.h
        tests/test.h
    )
    if(LIBMUG_RECOGNITION)
        target_sources(libmug_tests PRIVATE tests/embed_tests.cpp)
    endif()
    target_link_libraries(libmug_tests PRIVATE libmug::libmug libmug-facedetection libmug-stb ${LIBMUG_HIGHWAY})
    target_include_directories(libmug_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    # libfacedetection's sample photographs, from the fetched archive.
    target_compile_definitions(libmug_tests PRIVATE LIBMUG_FACE_SAMPLES="${facedetection_SOURCE_DIR}/mobile/Android/FaceDetection/app/src/main/assets")

    if(MSVC)
        target_compile_options(libmug_tests PRIVATE /EHsc /W4 /permissive- /utf-8)
    else()
        target_compile_options(libmug_tests PRIVATE -Wall -Wextra)
    endif()

    add_test(NAME libmug COMMAND libmug_tests)
    set_tests_properties(libmug PROPERTIES LABELS "libmug;headless")
endif()
