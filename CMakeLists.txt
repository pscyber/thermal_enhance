cmake_minimum_required(VERSION 3.10)
project(thermal_enhance VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(OpenCV 4 REQUIRED COMPONENTS core imgproc imgcodecs highgui)
find_package(OpenMP)

message(STATUS "OpenCV version: ${OpenCV_VERSION}")

add_library(thermal_enhance_core STATIC
  src/filters.cpp
  src/sbnuc.cpp
  src/temporal.cpp
  src/pipeline.cpp
  src/io.cpp
  src/display.cpp
  src/outlier_mask.cpp
)

target_include_directories(thermal_enhance_core
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(thermal_enhance_core PUBLIC ${OpenCV_LIBS})

if(OpenMP_CXX_FOUND)
  target_link_libraries(thermal_enhance_core PUBLIC OpenMP::OpenMP_CXX)
  message(STATUS "OpenMP enabled: per-pixel loops will run in parallel")
endif()

target_compile_options(thermal_enhance_core PRIVATE -Wall -Wextra -O3)

add_executable(thermal_enhance src/main.cpp)
target_link_libraries(thermal_enhance PRIVATE thermal_enhance_core)
target_compile_options(thermal_enhance PRIVATE -Wall -Wextra -O3)
