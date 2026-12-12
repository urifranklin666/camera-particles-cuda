cmake_minimum_required(VERSION 3.20)
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" CAMERA_PARTICLES_VERSION LIMIT_COUNT 1)
project(camera-particles-cuda VERSION "${CAMERA_PARTICLES_VERSION}" LANGUAGES CXX)

find_package(Threads REQUIRED)
add_library(camera-particles-cuda MODULE plugin.cpp tracking.cpp hand-motion.cpp
    spectrum-source.cpp spectrum-analysis.cpp)
set_target_properties(camera-particles-cuda PROPERTIES PREFIX "" CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
target_include_directories(camera-particles-cuda SYSTEM PRIVATE .deps/include)
target_compile_definitions(camera-particles-cuda PRIVATE CAMERA_PARTICLES_VERSION="${PROJECT_VERSION}")
target_compile_options(camera-particles-cuda PRIVATE -Wall -Wextra -Wpedantic
    "-ffile-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=.")

if(WIN32)
    # scripts/build-windows.sh unpacks obs.dll and the matching libobs headers here.
    set(OBS_WINDOWS_SDK "${CMAKE_CURRENT_SOURCE_DIR}/.deps/windows/obs" CACHE PATH "OBS Studio for Windows SDK")
    if(NOT EXISTS "${OBS_WINDOWS_SDK}/bin/obs.dll" OR NOT EXISTS "${OBS_WINDOWS_SDK}/include/obs-module.h")
        message(FATAL_ERROR "Run ./scripts/build-windows.sh to fetch OBS Studio for Windows")
    endif()
    # The module finds onnxruntime.dll in its runtime folder when tracking starts, so only libobs is linked.
    target_sources(camera-particles-cuda PRIVATE windows/camera-particles-cuda.def)
    target_include_directories(camera-particles-cuda SYSTEM PRIVATE "${OBS_WINDOWS_SDK}/include")
    target_compile_definitions(camera-particles-cuda PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _WIN32_WINNT=0x0A00)
    target_link_libraries(camera-particles-cuda PRIVATE "${OBS_WINDOWS_SDK}/bin/obs.dll" Threads::Threads)

    install(TARGETS camera-particles-cuda LIBRARY DESTINATION camera-particles-cuda/bin/64bit)
    install(FILES camera-particles-controls.effect DESTINATION camera-particles-cuda/data)
else()
    find_package(libobs CONFIG REQUIRED)
    set(ORT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.deps/runtime/onnxruntime/capi")
    set(ORT_LIBRARY "${ORT_DIR}/libonnxruntime.so.1.24.4")
    if(NOT EXISTS "${ORT_LIBRARY}")
        message(FATAL_ERROR "Run ./setup.sh to install the ONNX Runtime GPU wheel")
    endif()
    # The wheel ships the versioned library but omits its ELF soname link.
    if(NOT EXISTS "${ORT_DIR}/libonnxruntime.so.1")
        file(CREATE_LINK "libonnxruntime.so.1.24.4" "${ORT_DIR}/libonnxruntime.so.1" SYMBOLIC)
    endif()
    set_target_properties(camera-particles-cuda PROPERTIES INSTALL_RPATH "$ORIGIN/runtime/onnxruntime/capi")
    target_link_libraries(camera-particles-cuda PRIVATE OBS::libobs Threads::Threads "${ORT_LIBRARY}" ${CMAKE_DL_LIBS})

    install(TARGETS camera-particles-cuda LIBRARY DESTINATION camera-particles-cuda)
    install(FILES camera-particles-controls.effect DESTINATION camera-particles-cuda/data)
    install(FILES
        .deps/models/rvm_mobilenetv3_fp32.onnx
        .deps/models/palm_detection_mediapipe_2023feb.onnx
        .deps/models/handpose_estimation_mediapipe_2023feb.onnx
        .deps/models/face_detection_yunet_2023mar.onnx
        DESTINATION camera-particles-cuda/data/models)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(hand-motion-test tests/hand-motion-test.cpp hand-motion.cpp)
    target_include_directories(hand-motion-test PRIVATE .)
    target_compile_features(hand-motion-test PRIVATE cxx_std_17)
    add_test(NAME hand-motion COMMAND hand-motion-test)

    add_executable(spectrum-test tests/spectrum-test.cpp spectrum-analysis.cpp)
    target_include_directories(spectrum-test PRIVATE .)
    target_compile_features(spectrum-test PRIVATE cxx_std_17)
    add_test(NAME spectrum COMMAND spectrum-test)
endif()
