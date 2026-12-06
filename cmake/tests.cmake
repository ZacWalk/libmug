# What libmug's tests need beyond libmug, built only when libmug is built directly: stb_image, to decode
# libfacedetection's sample photographs, and libfacedetection's own Highway detector over the same weights, which
# the detection tests hold libmug's to. Both fetched at their pins (cmake/dd-dependencies.json) and built here
# from upstream's sources, unmodified. CMakeLists.txt includes this; models.cmake has fetched libfacedetection.

include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/../cmake/dependencies.cmake")

dd_dependency_arguments("${CMAKE_CURRENT_LIST_DIR}/dd-dependencies.json" stb _libmug_stb_acquisition)
FetchContent_Declare(stb ${_libmug_stb_acquisition} SOURCE_SUBDIR "no-cmake-project")
FetchContent_MakeAvailable(stb)

add_library(libmug-stb STATIC "${CMAKE_CURRENT_LIST_DIR}/../tests/stb_image.cpp")
target_include_directories(libmug-stb PUBLIC "${stb_SOURCE_DIR}")
# Upstream is not warning-clean, and it is not libmug's to fix.
target_compile_options(libmug-stb PRIVATE -w)

set(_libmug_fd "${facedetection_SOURCE_DIR}")

# libfacedetection's Highway library as its own build makes it, fdt_hw_kernels, with the weights it reads. Its
# AVX2 intrinsics file stays on its scalar bodies: FDT_HW_ENABLE_X86_AVX2 is not defined.
add_library(libmug-facedetection STATIC
    "${_libmug_fd}/src/facedetectcnn-data.cpp"
    "${_libmug_fd}/highway/src/facedetect_hw.cpp"
    "${_libmug_fd}/highway/src/hw_blob.cpp"
    "${_libmug_fd}/highway/src/hw_filter.cpp"
    "${_libmug_fd}/highway/src/hw_image.cpp"
    "${_libmug_fd}/highway/src/hw_kernels_hw.cpp"
    "${_libmug_fd}/highway/src/hw_kernels_intrinsics.cpp"
    "${_libmug_fd}/highway/src/hw_kernels_scalar.cpp"
    "${_libmug_fd}/highway/src/hw_layers.cpp"
    "${_libmug_fd}/highway/src/hw_model.cpp"
    "${_libmug_fd}/highway/src/hw_network.cpp"
    "${_libmug_fd}/highway/src/hw_postprocess.cpp")
target_include_directories(libmug-facedetection PUBLIC "${_libmug_fd}/highway/include" "${_libmug_fd}/highway/src")
target_include_directories(libmug-facedetection PRIVATE "${_libmug_fd}/src")
target_link_libraries(libmug-facedetection PRIVATE ${LIBMUG_HIGHWAY})
target_compile_features(libmug-facedetection PRIVATE cxx_std_17)
target_compile_options(libmug-facedetection PRIVATE -w)
