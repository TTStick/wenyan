cmake_minimum_required(VERSION 3.16)
project(wenyan-engine C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# 温言引擎：链接一份 llama.cpp 源码（只用它的库，不要示例、测试和服务端）。
set(WENYAN_LLAMA_DIR "" CACHE PATH "Path to a llama.cpp checkout")
if(NOT WENYAN_LLAMA_DIR)
    message(FATAL_ERROR "Pass -DWENYAN_LLAMA_DIR=/path/to/llama.cpp")
endif()

set(LLAMA_STANDALONE OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_UI OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_MTMD OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(LLAMA_LLGUIDANCE OFF CACHE BOOL "" FORCE)
set(LLAMA_SUBPROCESS OFF CACHE BOOL "" FORCE)
# 整个引擎编成一个可执行文件：adb push 一个文件就能跑。
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)

add_subdirectory(${WENYAN_LLAMA_DIR} ${CMAKE_CURRENT_BINARY_DIR}/llama.cpp EXCLUDE_FROM_ALL)

add_executable(wenyan-engine
    src/main.cpp
    src/engine.cpp
    src/llm.cpp
    src/style.cpp
    src/tasks.cpp
    src/guard.cpp
    src/server.cpp
)
target_include_directories(wenyan-engine PRIVATE
    ${WENYAN_LLAMA_DIR}/include
    ${WENYAN_LLAMA_DIR}/ggml/include
    ${WENYAN_LLAMA_DIR}/common
    ${WENYAN_LLAMA_DIR}/vendor
)
target_link_libraries(wenyan-engine PRIVATE llama-common llama)


add_executable(wenyan-probe probe/probe.cpp)
target_include_directories(wenyan-probe PRIVATE ${WENYAN_LLAMA_DIR}/include ${WENYAN_LLAMA_DIR}/ggml/include)
target_link_libraries(wenyan-probe PRIVATE llama)
