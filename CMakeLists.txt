cmake_minimum_required(VERSION 3.10)
project(imgsense VERSION 1.0 LANGUAGES CXX)

add_executable(imgsense imgsense.cpp)
target_compile_features(imgsense PRIVATE cxx_std_17)

if (MSVC)
    target_compile_options(imgsense PRIVATE /W3 /utf-8)
else()
    target_compile_options(imgsense PRIVATE -Wall -Wextra)
endif()
