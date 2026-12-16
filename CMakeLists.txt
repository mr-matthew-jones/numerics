cmake_minimum_required(VERSION 3.14)
project(FastFloatRounding)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/03597a01ee50ed33e9dfd640b249b4be3799d395.zip
)
# For Windows: Prevent overriding the parent project's compiler/linker settings
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

enable_testing()

add_executable(
  TestLibrary
        test/round_cast_boundaries.cpp
        test/distribution/cosine_hemisphere.cpp
        test/distribution/exponential.cpp
        test/distribution/normal.cpp
        test/distribution/uniform_hemisphere.cpp
        test/distribution/uniform_sphere.cpp
        include/round_cast.hpp
        test/fixed_point.cpp
        test/round_cast.cpp
        include/distribution/normal.hpp
)

target_link_libraries(
  TestLibrary
  GTest::gtest_main
)

target_include_directories(TestLibrary
        PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

include(GoogleTest)
gtest_discover_tests(TestLibrary)