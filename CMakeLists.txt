cmake_minimum_required(VERSION 3.27)

project(lmvi VERSION 1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT MLX_ROOT AND DEFINED ENV{MLX_ROOT})
  set(MLX_ROOT "$ENV{MLX_ROOT}")
endif()

list(APPEND CMAKE_PREFIX_PATH
     "${MLX_ROOT}"
     "/opt/homebrew/opt/mlx"
     "/usr/local")

# Some MLX installs ship jacclTargets.cmake without a jacclConfig.cmake,
# and MLXConfig.cmake does not load it.
foreach(_mlx_prefix IN LISTS CMAKE_PREFIX_PATH)
  if(NOT TARGET jaccl::jaccl
     AND EXISTS "${_mlx_prefix}/lib/cmake/jaccl/jacclTargets.cmake")
    include("${_mlx_prefix}/lib/cmake/jaccl/jacclTargets.cmake")
  endif()
endforeach()
find_package(MLX 0.33 CONFIG REQUIRED)

include(FetchContent)

FetchContent_Declare(
  json
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz)
FetchContent_MakeAvailable(json)

find_program(_CHAT_CARGO_EXECUTABLE cargo)
if(NOT _CHAT_CARGO_EXECUTABLE)
  message(FATAL_ERROR "cargo is required to build lmvi")
endif()
# tokenizers-cpp expands ${CARGO_EXECUTABLE} unquoted, so a CMake list works.
# Disable Cargo's LINKEDIT strip; recent macOS linkers reject the rewritten
# archive and the failure only shows up after a clean tokenizers rebuild.
set(CARGO_EXECUTABLE
    ${CMAKE_COMMAND}
    -E
    env
    CARGO_PROFILE_RELEASE_STRIP=none
    ${_CHAT_CARGO_EXECUTABLE})

set(_chat_policy_min_saved "${CMAKE_POLICY_VERSION_MINIMUM}")
if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.31")
  set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
endif()

FetchContent_Declare(
  tokenizers_cpp
  GIT_REPOSITORY https://github.com/mlc-ai/tokenizers-cpp.git
  GIT_TAG c586c52f93f7b060753bd2388eb96a105cb7374d
  GIT_SUBMODULES_RECURSE TRUE)
FetchContent_MakeAvailable(tokenizers_cpp)

FetchContent_Declare(
  minja
  GIT_REPOSITORY https://github.com/google/minja.git
  GIT_TAG 021c2293c187789ef13d56c6cfd89c9b134fd80f
  SOURCE_SUBDIR minja-header-only)
FetchContent_MakeAvailable(minja)

set(_chat_viewer OFF)
if(APPLE AND MLX_BUILD_METAL)
  enable_language(OBJC)
  enable_language(OBJCXX)
  set(_chat_viewer ON)
  set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
  set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(
    glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG 3.4)
  FetchContent_MakeAvailable(glfw)
  # GLFW 3.4 ships Objective-C .m files. Compiling them as Objective-C++
  # rejects implicit void* conversions.
  file(GLOB _chat_glfw_m "${glfw_SOURCE_DIR}/src/*.m")
  set_source_files_properties(${_chat_glfw_m} PROPERTIES LANGUAGE OBJC)

  FetchContent_Declare(
    imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG v1.91.8)
  FetchContent_GetProperties(imgui)
  if(NOT imgui_POPULATED)
    FetchContent_Populate(imgui)
  endif()
endif()

if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.31")
  if(_chat_policy_min_saved STREQUAL "")
    unset(CMAKE_POLICY_VERSION_MINIMUM)
  else()
    set(CMAKE_POLICY_VERSION_MINIMUM "${_chat_policy_min_saved}")
  endif()
endif()

set(_chat_src ${CMAKE_CURRENT_SOURCE_DIR}/src)

set(_chat_sources
    ${_chat_src}/main.cpp
    ${_chat_src}/generate.cpp
    ${_chat_src}/models/qwen3_5.cpp
    ${_chat_src}/models/qwen4/qwen4_moe.cpp
    ${_chat_src}/blocks/gated_delta.cpp
    ${_chat_src}/blocks/attention.cpp
    ${_chat_src}/blocks/linear_attention.cpp
    ${_chat_src}/models/llama.cpp
    ${_chat_src}/blocks/moe.cpp
    ${_chat_src}/blocks/layers.cpp
    ${_chat_src}/models/model.cpp
    ${_chat_src}/gguf_load.cpp
    ${_chat_src}/tokenizer.cpp
    ${_chat_src}/chat_template.cpp
    ${_chat_src}/probe.cpp
    ${_chat_src}/transport.cpp
    ${_chat_src}/loop_detector.cpp)

if(_chat_viewer)
  list(APPEND _chat_sources ${_chat_src}/viewer.mm)
else()
  list(APPEND _chat_sources ${_chat_src}/viewer_stub.cpp)
endif()

add_executable(chat ${_chat_sources})
target_link_libraries(chat PRIVATE mlx tokenizers_cpp)
target_include_directories(
  chat PRIVATE ${_chat_src} ${_chat_src}/blocks ${_chat_src}/models
               ${_chat_src}/models/qwen4 ${json_SOURCE_DIR}/single_include
               ${json_SOURCE_DIR}/include ${minja_SOURCE_DIR}/include)
target_compile_features(chat PRIVATE cxx_std_20)

if(_chat_viewer)
  target_compile_definitions(chat PRIVATE CHAT_HAS_VIEWER=1)
  target_include_directories(
    chat PRIVATE ${imgui_SOURCE_DIR} ${imgui_SOURCE_DIR}/backends
                 ${glfw_SOURCE_DIR}/include)
  target_sources(
    chat
    PRIVATE ${imgui_SOURCE_DIR}/imgui.cpp
            ${imgui_SOURCE_DIR}/imgui_draw.cpp
            ${imgui_SOURCE_DIR}/imgui_tables.cpp
            ${imgui_SOURCE_DIR}/imgui_widgets.cpp
            ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
            ${imgui_SOURCE_DIR}/backends/imgui_impl_metal.mm)
  target_link_libraries(chat PRIVATE glfw "-framework Cocoa"
                                    "-framework Metal" "-framework QuartzCore"
                                    "-framework IOKit" "-framework CoreVideo")
  set_source_files_properties(
    ${imgui_SOURCE_DIR}/backends/imgui_impl_metal.mm ${_chat_src}/viewer.mm
    PROPERTIES COMPILE_FLAGS "-fobjc-arc")
endif()

# MLX looks for mlx.metallib next to the running binary first. The copy also
# keeps lmvi working if the original MLX build tree is removed.
if(MLX_BUILD_METAL)
  find_file(
    MLX_METALLIB
    NAMES mlx.metallib
    PATHS ${MLX_LIBRARY_DIRS} "${MLX_ROOT}/lib" "/opt/homebrew/opt/mlx/lib"
    NO_DEFAULT_PATH)
  if(MLX_METALLIB)
    add_custom_command(
      TARGET chat
      POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different "${MLX_METALLIB}"
              "$<TARGET_FILE_DIR:chat>/mlx.metallib"
      COMMENT "Copy mlx.metallib next to chat")
  endif()
endif()
