# Highway, which libmug's kernels are written over. A consumer that already builds it can name its target in
# LIBMUG_HIGHWAY_TARGET so an application links one copy; when LIBMUG_HIGHWAY_TARGET is empty and libfiles::highway
# already exists in the build, libmug reuses it automatically. Otherwise Highway is fetched at its pin
# (cmake/dd-dependencies.json) and the sources run-time dispatch needs are built here as libmug::highway. Either way
# LIBMUG_HIGHWAY is the target to link. CMakeLists.txt includes this.

include_guard(GLOBAL)

if(NOT DEFINED LIBMUG_HIGHWAY_TARGET)
    set(LIBMUG_HIGHWAY_TARGET "" CACHE STRING "A Highway target the consumer builds, linked instead of fetching Highway")
endif()

if(LIBMUG_HIGHWAY_TARGET)
    if(NOT TARGET ${LIBMUG_HIGHWAY_TARGET})
        message(FATAL_ERROR "LIBMUG_HIGHWAY_TARGET names ${LIBMUG_HIGHWAY_TARGET}, which is not a target")
    endif()

    set(LIBMUG_HIGHWAY ${LIBMUG_HIGHWAY_TARGET})
    return()
elseif(TARGET libfiles::highway)
    message(STATUS "libmug: reusing existing Highway target libfiles::highway")
    set(LIBMUG_HIGHWAY libfiles::highway)
    return()
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../cmake/dependencies.cmake")

dd_dependency_arguments("${CMAKE_CURRENT_LIST_DIR}/dd-dependencies.json" highway _libmug_highway_acquisition)
FetchContent_Declare(highway ${_libmug_highway_acquisition} SOURCE_SUBDIR "no-cmake-project")
FetchContent_MakeAvailable(highway)

add_library(libmug-highway STATIC
    "${highway_SOURCE_DIR}/hwy/abort.cc"
    "${highway_SOURCE_DIR}/hwy/aligned_allocator.cc"
    "${highway_SOURCE_DIR}/hwy/per_target.cc"
    "${highway_SOURCE_DIR}/hwy/print.cc"
    "${highway_SOURCE_DIR}/hwy/targets.cc"
    "${highway_SOURCE_DIR}/hwy/timer.cc")
add_library(libmug::highway ALIAS libmug-highway)

target_include_directories(libmug-highway PUBLIC "${highway_SOURCE_DIR}")
target_compile_features(libmug-highway PUBLIC cxx_std_17)
set_target_properties(libmug-highway PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(WIN32)
    target_compile_definitions(libmug-highway PRIVATE UNICODE _UNICODE)
endif()

# Upstream is not warning-clean, and it is not libmug's to fix.
target_compile_options(libmug-highway PRIVATE -w)

set(LIBMUG_HIGHWAY libmug::highway)
