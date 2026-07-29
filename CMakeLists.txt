# Require a modern CMake version that supports this project configuration.
cmake_minimum_required(VERSION 3.20)

# Define the project name, version, and C++ language.
project(YoloDentInspector VERSION 1.0.0 LANGUAGES CXX)

# Compile all C++ files using the C++17 standard without compiler extensions.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Find the OpenCV modules used for images, GUI display, and neural networks.
find_package(OpenCV 4 REQUIRED COMPONENTS
    core
    dnn
    highgui
    imgcodecs
    imgproc
)

# Build the main dent_inspector executable from all application source files.
add_executable(dent_inspector
    src/main.cpp
    src/YoloDetector.cpp
    src/DamageAnalyzer.cpp
    src/ReportWriter.cpp
    src/Visualizer.cpp
)

# Allow source files to find project headers and OpenCV headers.
target_include_directories(dent_inspector PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS}
)

# Link the OpenCV libraries required by the application.
target_link_libraries(dent_inspector PRIVATE ${OpenCV_LIBS})

# Enable strong compiler warnings for Microsoft or GCC/Clang compilers.
if(MSVC)
    target_compile_options(dent_inspector PRIVATE /W4 /permissive-)
else()
    target_compile_options(dent_inspector PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Place the built executable in build/bin.
set_target_properties(dent_inspector PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)