cmake_minimum_required(VERSION 3.20)
project(driver4vr_cpp_engine VERSION 0.2.0 LANGUAGES C CXX)

option(DRIVER4VR_BUILD_TESTS "Build engine tests" ON)
option(DRIVER4VR_BUILD_KINECT_VIEWER "Build the live Kinect v1 depth viewer" ON)
option(DRIVER4VR_BUILD_RECORDING_VIEWER "Build the offline Kinect recording GUI" ON)
option(DRIVER4VR_ENABLE_ONLYKINECT_TRACE "Compile detailed OnlyKinect diagnostics for offline profiling" OFF)

# OnlyKinect's depth-only body-part segmentation and 3D skeleton fitting.
# Build only the CPU algorithm sources; no USB backend, GUI, CUDA or Metal.
set(ONLYKINECT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/onlykinect")
add_library(driver4vr_onlykinect_skeleton STATIC
    ${ONLYKINECT_ROOT}/src/Humanoid.cpp
    ${ONLYKINECT_ROOT}/src/HumanoidDetector.cpp
    ${ONLYKINECT_ROOT}/src/SkeletonEstimator.cpp
)
target_include_directories(driver4vr_onlykinect_skeleton
    PUBLIC "${ONLYKINECT_ROOT}/include"
    PRIVATE "${ONLYKINECT_ROOT}/src"
)
target_compile_features(driver4vr_onlykinect_skeleton PUBLIC cxx_std_17)
target_compile_definitions(driver4vr_onlykinect_skeleton PRIVATE
    ONLYKINECT_HAS_V1=0
    ONLYKINECT_HAS_V2=0
)
if(DRIVER4VR_ENABLE_ONLYKINECT_TRACE)
    target_compile_definitions(driver4vr_onlykinect_skeleton PRIVATE ONLYKINECT_TRACE)
endif()
set_target_properties(driver4vr_onlykinect_skeleton PROPERTIES
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)
if(NOT MSVC)
    target_compile_options(driver4vr_onlykinect_skeleton PRIVATE -Wall -Wextra)
endif()

add_library(driver4vr_core
    src/depth_frame.cpp
    src/depth_processing.cpp
    src/pgm_sequence.cpp
    src/camera_calibration.cpp
    src/tracking_types.cpp
    src/temporal_filter.cpp
    src/depth_anchor_detector.cpp
    src/hand_identity_tracker.cpp
    src/depth_tracking_pipeline.cpp
    src/onlykinect_skeleton_adapter.cpp
)
target_include_directories(driver4vr_core PUBLIC include)
target_link_libraries(driver4vr_core PRIVATE driver4vr_onlykinect_skeleton)
if(DRIVER4VR_ENABLE_ONLYKINECT_TRACE)
    # The macro changes upstream public struct layouts; every consumer must match.
    target_compile_definitions(driver4vr_core PRIVATE ONLYKINECT_TRACE)
endif()
target_compile_features(driver4vr_core PUBLIC cxx_std_20)
set_target_properties(driver4vr_core PROPERTIES CXX_EXTENSIONS OFF)

if(MSVC)
    target_compile_options(driver4vr_core PRIVATE /W4 /permissive-)
else()
    target_compile_options(driver4vr_core PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
endif()

add_executable(driver4vr_depth_inspect src/main.cpp)
target_link_libraries(driver4vr_depth_inspect PRIVATE driver4vr_core)

add_executable(driver4vr_depth_sequence_inspect src/sequence_inspect.cpp)
target_link_libraries(driver4vr_depth_sequence_inspect PRIVATE driver4vr_core)

if(DRIVER4VR_BUILD_KINECT_VIEWER OR DRIVER4VR_BUILD_RECORDING_VIEWER)
    find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui)
endif()

if(DRIVER4VR_BUILD_KINECT_VIEWER)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "The libfreenect live viewer is currently supported on Linux only.")
    endif()

    find_package(PkgConfig REQUIRED)
    pkg_check_modules(LIBUSB REQUIRED IMPORTED_TARGET libusb-1.0)
    find_package(Threads REQUIRED)

    # Build the already-vendored OpenKinect sources. This avoids requiring a
    # separately installed libfreenect and does not duplicate its source tree.
    set(LIBFREENECT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/libfreenect")
    add_library(driver4vr_libfreenect STATIC
        ${LIBFREENECT_ROOT}/src/core.c
        ${LIBFREENECT_ROOT}/src/tilt.c
        ${LIBFREENECT_ROOT}/src/cameras.c
        ${LIBFREENECT_ROOT}/src/flags.c
        ${LIBFREENECT_ROOT}/src/usb_libusb10.c
        ${LIBFREENECT_ROOT}/src/registration.c
        ${LIBFREENECT_ROOT}/src/audio.c
        ${LIBFREENECT_ROOT}/src/loader.c
    )
    target_include_directories(driver4vr_libfreenect
        PUBLIC "${LIBFREENECT_ROOT}/include"
        PRIVATE "${LIBFREENECT_ROOT}/src"
    )
    set_target_properties(driver4vr_libfreenect PROPERTIES
        C_STANDARD 99
        C_STANDARD_REQUIRED ON
        C_EXTENSIONS ON
        POSITION_INDEPENDENT_CODE ON
    )
    target_link_libraries(driver4vr_libfreenect
        PUBLIC PkgConfig::LIBUSB Threads::Threads
    )
    if(UNIX AND NOT APPLE)
        target_link_libraries(driver4vr_libfreenect PUBLIC m)
    endif()

    add_executable(driver4vr_kinect_viewer src/kinect_depth_viewer.cpp)
    target_compile_features(driver4vr_kinect_viewer PRIVATE cxx_std_20)
    target_include_directories(driver4vr_kinect_viewer PRIVATE ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(driver4vr_kinect_viewer
        PRIVATE driver4vr_core driver4vr_libfreenect ${OpenCV_LIBS}
    )
    if(NOT MSVC)
        target_compile_options(driver4vr_kinect_viewer PRIVATE
            -Wall -Wextra -Wpedantic -Wconversion -Wshadow
        )
    endif()
endif()

if(DRIVER4VR_BUILD_RECORDING_VIEWER)
    add_executable(driver4vr_recording_viewer src/recording_viewer.cpp)
    target_compile_features(driver4vr_recording_viewer PRIVATE cxx_std_20)
    target_include_directories(driver4vr_recording_viewer PRIVATE ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(driver4vr_recording_viewer
        PRIVATE driver4vr_core ${OpenCV_LIBS}
    )
    if(NOT MSVC)
        target_compile_options(driver4vr_recording_viewer PRIVATE
            -Wall -Wextra -Wpedantic -Wconversion -Wshadow
        )
    endif()
endif()

if(DRIVER4VR_BUILD_TESTS)
    enable_testing()
    add_executable(driver4vr_core_tests tests/core_tests.cpp)
    target_link_libraries(driver4vr_core_tests PRIVATE driver4vr_core)
    add_test(NAME driver4vr_core_tests COMMAND driver4vr_core_tests)

endif()
