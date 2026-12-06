# The networks' weights, compiled into libmug: YuNet's from libfacedetection's archive and, unless
# LIBMUG_RECOGNITION is off, SFace's ONNX file, each fetched at its pin (cmake/dd-dependencies.json) and converted by
# tools/models.py into a source file in the build tree, LIBMUG_MODEL_SOURCES. The archive is fetched as
# facedetection, so a consumer reads its sample photographs from facedetection_SOURCE_DIR. CMakeLists.txt includes
# this.

include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/../cmake/dependencies.cmake")

find_package(Python3 REQUIRED COMPONENTS Interpreter)

dd_dependency_arguments("${CMAKE_CURRENT_LIST_DIR}/dd-dependencies.json" facedetection _libmug_facedetection_acquisition)
FetchContent_Declare(facedetection ${_libmug_facedetection_acquisition} SOURCE_SUBDIR "no-cmake-project")
FetchContent_MakeAvailable(facedetection)

# SFace's weights are one file rather than an archive, so they are fetched beside libmug's build rather than
# among FetchContent's sources, which dd verifies as archives. A file already there is checked against the pin
# rather than trusted; FETCHCONTENT_SOURCE_DIR_SFACE names a folder holding the file instead.
function(_libmug_fetch_file name file_name out_path)
    set(manifest "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/dd-dependencies.json")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${manifest}")
    file(READ "${manifest}" pins)
    string(JSON url GET "${pins}" dependencies ${name} url)
    string(JSON sha256 GET "${pins}" dependencies ${name} sha256)
    string(TOUPPER "${name}" upper_name)

    if(FETCHCONTENT_SOURCE_DIR_${upper_name})
        set(${out_path} "${FETCHCONTENT_SOURCE_DIR_${upper_name}}/${file_name}" PARENT_SCOPE)
        return()
    endif()

    set(path "${CMAKE_CURRENT_BINARY_DIR}/models/${file_name}")
    set(held "")
    if(EXISTS "${path}")
        file(SHA256 "${path}" held)
    endif()

    if(NOT held STREQUAL sha256)
        message(STATUS "Fetching ${name}")
        file(DOWNLOAD "${url}" "${path}" EXPECTED_HASH SHA256=${sha256} TLS_VERIFY ON STATUS status)
        list(GET status 0 code)
        if(NOT code EQUAL 0)
            file(REMOVE "${path}")
            message(FATAL_ERROR "${name} could not be fetched from ${url}: ${status}")
        endif()
    endif()

    set(${out_path} "${path}" PARENT_SCOPE)
endfunction()

set(_libmug_generated "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(_libmug_converter "${CMAKE_CURRENT_LIST_DIR}/../tools/models.py")

add_custom_command(OUTPUT "${_libmug_generated}/yunet.cpp"
    COMMAND "${Python3_EXECUTABLE}" "${_libmug_converter}" yunet "${facedetection_SOURCE_DIR}/src/facedetectcnn-data.cpp"
            "${_libmug_generated}/yunet.cpp"
    DEPENDS "${facedetection_SOURCE_DIR}/src/facedetectcnn-data.cpp" "${_libmug_converter}"
    COMMENT "Converting YuNet into libmug's form"
    VERBATIM)

set(LIBMUG_MODEL_SOURCES "${_libmug_generated}/yunet.cpp")

if(LIBMUG_RECOGNITION)
    _libmug_fetch_file(sface face_recognition_sface_2021dec.onnx _libmug_sface_onnx)

    add_custom_command(OUTPUT "${_libmug_generated}/sface.cpp"
        COMMAND "${Python3_EXECUTABLE}" "${_libmug_converter}" sface "${_libmug_sface_onnx}" "${_libmug_generated}/sface.cpp"
        DEPENDS "${_libmug_sface_onnx}" "${_libmug_converter}"
        COMMENT "Converting SFace into libmug's form"
        VERBATIM)

    list(APPEND LIBMUG_MODEL_SOURCES "${_libmug_generated}/sface.cpp")
endif()
