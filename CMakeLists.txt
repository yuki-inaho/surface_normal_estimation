cmake_minimum_required(VERSION 3.18...3.31)
project(depth_normals VERSION 0.1.0 LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build configuration" FORCE)
endif()

find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_VARIABLE nanobind_ROOT
  OUTPUT_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE nanobind_LOOKUP_STATUS)
if(NOT nanobind_LOOKUP_STATUS EQUAL 0)
  message(FATAL_ERROR "nanobind must be installed in the selected Python environment")
endif()
find_package(nanobind CONFIG REQUIRED)

option(PATCHNORMALS_ENABLE_OPENMP "Use OpenMP when available" ON)
if(PATCHNORMALS_ENABLE_OPENMP)
  find_package(OpenMP QUIET COMPONENTS CXX)
endif()

# Keep numerical code out of nanobind's size-optimized binding target.
add_library(depth_normals_core STATIC cpp/core.cpp cpp/geometry.cpp cpp/radius_pca.cpp cpp/vendor/tftn/surface_normal_estimator.cpp)
target_include_directories(depth_normals_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/cpp/vendor/tftn/include")
target_compile_features(depth_normals_core PUBLIC cxx_std_17)
set_target_properties(depth_normals_core PROPERTIES
  POSITION_INDEPENDENT_CODE ON CXX_EXTENSIONS OFF
  CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
if(MSVC)
  target_compile_options(depth_normals_core PRIVATE /O2 /fp:strict /W4)
  set(PATCHNORMALS_CORE_OPTIMIZATION "O2;fp:strict")
else()
  target_compile_options(depth_normals_core PRIVATE
    -O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Wpedantic)
  # WLS reports domain errors through pixel status and never inspects errno.
  # Permit packed sqrt while retaining IEEE values and explicit FMA semantics.
  set_source_files_properties(cpp/core.cpp PROPERTIES COMPILE_OPTIONS -fno-math-errno)
  set(PATCHNORMALS_CORE_OPTIMIZATION "O3;no-fast-math;fp-contract=off;WLS:no-math-errno")
endif()
if(OpenMP_CXX_FOUND AND PATCHNORMALS_ENABLE_OPENMP)
  target_link_libraries(depth_normals_core PUBLIC OpenMP::OpenMP_CXX)
endif()

# Compile the same WLS source twice on x86. The portable entry tests CPU support
# once per image, keeping calls to std::fma in the inner loop fused on either path.
option(PATCHNORMALS_ENABLE_FMA "Build the runtime-selected x86 WLS FMA kernel" ON)
if(PATCHNORMALS_ENABLE_FMA AND NOT MSVC AND CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang)$"
   AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|i[3-6]86)$")
  add_library(depth_normals_wls_fma OBJECT cpp/core.cpp)
  target_compile_features(depth_normals_wls_fma PRIVATE cxx_std_17)
  set_target_properties(depth_normals_wls_fma PROPERTIES POSITION_INDEPENDENT_CODE ON
    CXX_EXTENSIONS OFF CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
  target_compile_options(depth_normals_wls_fma PRIVATE
    $<TARGET_PROPERTY:depth_normals_core,COMPILE_OPTIONS> -mfma)
  target_compile_definitions(depth_normals_wls_fma PRIVATE PATCHNORMALS_FMA_VARIANT)
  target_compile_definitions(depth_normals_core PRIVATE PATCHNORMALS_DISPATCH_FMA)
  if(OpenMP_CXX_FOUND AND PATCHNORMALS_ENABLE_OPENMP)
    target_link_libraries(depth_normals_wls_fma PRIVATE OpenMP::OpenMP_CXX)
  endif()
  target_sources(depth_normals_core PRIVATE $<TARGET_OBJECTS:depth_normals_wls_fma>)
endif()

nanobind_add_module(_native NB_STATIC cpp/bindings.cpp cpp/methods_bindings.cpp)
target_link_libraries(_native PRIVATE depth_normals_core)
target_compile_features(_native PRIVATE cxx_std_17)
set_target_properties(_native PROPERTIES CXX_EXTENSIONS OFF)
# Metadata describes this build, rather than guessing from the host at runtime.
string(REPLACE ";" " " PATCHNORMALS_CORE_OPTIMIZATION "${PATCHNORMALS_CORE_OPTIMIZATION}")
target_compile_definitions(_native PRIVATE
  PATCHNORMALS_COMPILER_ID="${CMAKE_CXX_COMPILER_ID}"
  PATCHNORMALS_COMPILER_VERSION="${CMAKE_CXX_COMPILER_VERSION}"
  PATCHNORMALS_BUILD_TYPE="$<CONFIG>"
  PATCHNORMALS_CORE_OPTIMIZATION="${PATCHNORMALS_CORE_OPTIMIZATION}")

install(TARGETS _native LIBRARY DESTINATION depth_normals RUNTIME DESTINATION depth_normals)
