#------------------------------------------------------------------------------#
# Copyright (c) 2014 Los Alamos National Security, LLC
# All rights reserved.
#------------------------------------------------------------------------------#

cmake_minimum_required(VERSION 3.9)
cmake_policy(SET CMP0074 NEW)

#~----------------------------------------------------------------------------~#
# VPIC project configuration
#~----------------------------------------------------------------------------~#

project(vpic CXX)

#------------------------------------------------------------------------------#
# If a C++17 compiler is available, then set the appropriate flags
# Note: As of February 2021, VPIC requires only C++11, but requiring C++14
# makes building Kokkos easier.  If you are adventurous and using your own
# Kokkos build, feel free to try a lower standard.
# Fixing the this capture requires C++17, but if you don't mind the warnings,
# feel free to experiment with lower standards.
# Kokkos 5.0 requires C++20.
#------------------------------------------------------------------------------#

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_SHARED_LIBRARY_ENABLE_EXPORTS ON)
set(CMAKE_EXECUTABLE_ENABLE_EXPORTS ON)

#------------------------------------------------------------------------------#
# MPI detection
#------------------------------------------------------------------------------#

# TODO: it seems like Cmake version 3.12 (and likely others) have a bug/change
# where it has a hard time detecting MPI. Cmake version. 3.9.0 works great
# though..
find_package(MPI REQUIRED)
list(APPEND MPI_CXX_COMPILE_FLAGS -DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX )
include_directories(${MPI_C_INCLUDE_PATH})
include_directories(${MPI_CXX_INCLUDE_PATH})

#------------------------------------------------------------------------------#
# Add build options
#------------------------------------------------------------------------------#

option(ENABLE_INTEGRATED_TESTS "enable integrated tests" OFF)

option(ENABLE_UNIT_TESTS "enable unit tests" OFF)

option(USE_V4_ALTIVEC "Enable V4 Altivec" OFF)

option(USE_V4_PORTABLE "Enable V4 Portable" OFF)

option(USE_V4_SSE "Enable V4 SSE" OFF)

option(ENABLE_OPENSSL "Enable OpenSSL support for checksums" OFF)

option(ENABLE_KOKKOS_OPENMP "Enable Kokkos OpenMP" ON)

option(ENABLE_KOKKOS_CUDA "Enable Kokkos CUDA" OFF)

option(BUILD_INTERNAL_KOKKOS "Have VPIC build it's own Kokkos rather than look in $CMAKE_PREFIX_PATH" OFF)

option(VPIC_DUMP_ENERGIES "If the code should dump energies everytimestep for debugging" OFF)

option(VPIC_USE_LEGACY_PARTICLE_ARRAY "Use the legacy particle array for compatibility" ON)

option(VPIC_ENABLE_AUTO_TUNING "Enable automatic tuning based on architecture" ON)

option(VPIC_ENABLE_HIERARCHICAL "Enable hierarchical parallelism" OFF)

option(VPIC_ENABLE_TEAM_REDUCTION "Enable team reduction for current accumulation" OFF)

option(VPIC_ENABLE_VECTORIZATION "Enable improved vectorization for CPUs" OFF)

option(VPIC_ENABLE_ACCUMULATORS "Enable explicit accumulators for better performnace on CPUs" OFF)

option(VPIC_ENABLE_GPU_AWARE_MPI "Enable GPU aware MPI to speedup communication" OFF)

option(VPIC_ENABLE_HDF5 "Enable HDF5 output support" OFF)
option(VPIC_HDF5_SERIAL_ONLY "Enforce that HDF5 be loaded as serial" OFF)
option(VPIC_ENABLE_HDF5_ASYNC "Enable HDF5 Async support (Experimental)" OFF)

add_definitions(-DUSE_KOKKOS)
set(VPIC_CPPFLAGS "${VPIC_CPPFLAGS} -DUSE_KOKKOS") # Set it here for ./deck/ files

# Turn a single link item into something safe to paste on a compiler command
# line. Bare library names (eg "dl", which an external Kokkos built with
# Kokkos_ENABLE_LIBDL=ON puts in its INTERFACE_LINK_LIBRARIES) must become
# "-ldl", or the linker treats them as file names and fails.
function(normalize_link_item item output_var)
    if(item MATCHES "^-" OR EXISTS ${item})
        # Already a linker flag, or a real file on disk
        set(${output_var} ${item} PARENT_SCOPE)
    elseif(item MATCHES "^[A-Za-z0-9_.+-]+$")
        # Prepend with "-l"
        set(${output_var} "-l${item}" PARENT_SCOPE)
    else()
        # Anything else is irrelevant
        set(${output_var} "" PARENT_SCOPE)
    endif()
endfunction()

# Function to recursively resolve target libraries to actual paths
function(resolve_target_libraries target output_var)
    set(resolved_libs "")

    if(TARGET ${target})
        # Get the link libraries for this target
        get_target_property(target_libs ${target} INTERFACE_LINK_LIBRARIES)
        
        if(target_libs)
            foreach(lib ${target_libs})
                if(TARGET ${lib})
                    # Recursively resolve if it's a target
                    resolve_target_libraries(${lib} nested_libs)
                    list(APPEND resolved_libs ${nested_libs})
                else()
                    # Linker flags, file paths and bare library names
                    normalize_link_item(${lib} normalized)
                    if(normalized)
                        list(APPEND resolved_libs ${normalized})
                    endif()
                endif()
            endforeach()
        endif()
        
        # Also get the location of the target itself if it's a library
        get_target_property(target_type ${target} TYPE)
        if(target_type MATCHES "LIBRARY" OR target_type MATCHES "ARCHIVE")
            get_target_property(target_location ${target} LOCATION)
            if(target_location)
                list(APPEND resolved_libs ${target_location})
            endif()
        endif()
        
        # Get imported location for imported targets
        get_target_property(is_imported ${target} IMPORTED)
        if(is_imported)
            get_target_property(imported_location ${target} IMPORTED_LOCATION)
            if(NOT imported_location)
                get_target_property(imported_location ${target} IMPORTED_LOCATION_RELEASE)
            endif()
            if(NOT imported_location)
                get_target_property(imported_location ${target} IMPORTED_LOCATION_RELWITHDEBINFO)
            endif()
            if(imported_location)
                list(APPEND resolved_libs ${imported_location})
            endif()
        endif()
    else()
        # Not a target, treat as a library name or path
        normalize_link_item(${target} normalized)
        if(normalized)
            list(APPEND resolved_libs ${normalized})
        endif()
    endif()
    
    list(REMOVE_DUPLICATES resolved_libs)
    set(${output_var} ${resolved_libs} PARENT_SCOPE)
endfunction()

#------------------------------------------------------------------------------#
# Create include and link aggregates
#
# NOTE: These must be set before creating the compile scripts below.
#------------------------------------------------------------------------------#

set(CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR})

set(VPIC_CPPFLAGS)
if(MPI_CPPFLAGS)
  string(REPLACE ";" " " string_cppflags "${MPI_CPPFLAGS}")
  set(VPIC_CPPFLAGS "${string_cppflags}")
endif(MPI_CPPFLAGS)

# Append extra implicit includes
string(REPLACE ";" " -I" string_cppflags "${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES}")
set(VPIC_CPPFLAGS "${VPIC_CPPFLAGS} -I${string_cppflags}")
#message(${CMAKE_CXX_IMPLICIT_INCLUDE_DIRECTORIES})
#message(${VPIC_CPPFLAGS})


string(REPLACE ";" " -I" string_includes "${MPI_C_INCLUDE_PATH}")
if(NOT ${string_includes} STREQUAL "")
  set(VPIC_CXX_FLAGS "-I${string_includes} ${MPI_C_LINK_FLAGS}")
endif(NOT ${string_includes} STREQUAL "")
set(VPIC_CXX_FLAGS "${CMAKE_CXX20_STANDARD_COMPILE_OPTION} ${VPIC_CXX_FLAGS}")

# Add Debug flags to VPIC_CXX_FLAGS
if("${CMAKE_BUILD_TYPE}" STREQUAL "Debug")
  set(VPIC_CXX_FLAGS "${VPIC_CXX_FLAGS} ${CMAKE_CXX_FLAGS_DEBUG}")
endif("${CMAKE_BUILD_TYPE}" STREQUAL "Debug")

# Add RelWithDebInfo flags to VPIC_CXX_FLAGS
if("${CMAKE_BUILD_TYPE}" STREQUAL "RelWithDebInfo")
  set(VPIC_CXX_FLAGS "${VPIC_CXX_FLAGS} ${CMAKE_CXX_FLAGS_RELWITHDEBINFO}")
endif("${CMAKE_BUILD_TYPE}" STREQUAL "RelWithDebInfo")

# Add Release flags to VPIC_CXX_FLAGS
if("${CMAKE_BUILD_TYPE}" STREQUAL "Release")
  set(VPIC_CXX_FLAGS "${VPIC_CXX_FLAGS} ${CMAKE_CXX_FLAGS_RELEASE}")
endif("${CMAKE_BUILD_TYPE}" STREQUAL "Release")

string(REPLACE ";" " " string_libraries "${MPI_CXX_LIBRARIES} ${MPI_C_LIBRARIES}")
set(VPIC_CXX_LIBRARIES "${string_libraries}")

# The two-stage deck scripts invoke the compiler directly, so they do not get
# CMake's automatic runtime paths for linked MPI libraries. Carry those paths
# into the shared link flags used by both build-tree and installed scripts.
if(NOT CMAKE_SKIP_RPATH)
  set(_vpic_mpi_runtime_dirs "")
  foreach(_vpic_mpi_library IN LISTS MPI_CXX_LIBRARIES MPI_C_LIBRARIES)
    if(IS_ABSOLUTE "${_vpic_mpi_library}" AND EXISTS "${_vpic_mpi_library}"
        AND NOT "${_vpic_mpi_library}" MATCHES "\\.a$")
      get_filename_component(_vpic_mpi_dir "${_vpic_mpi_library}" DIRECTORY)
      list(APPEND _vpic_mpi_runtime_dirs "${_vpic_mpi_dir}")
    endif()
  endforeach()
  list(REMOVE_DUPLICATES _vpic_mpi_runtime_dirs)
  foreach(_vpic_mpi_dir IN LISTS _vpic_mpi_runtime_dirs)
    # These flags become shell source in the generated scripts.
    string(REPLACE "'" "'\"'\"'" _vpic_mpi_dir_quoted "${_vpic_mpi_dir}")
    string(APPEND VPIC_CXX_LIBRARIES " -Wl,-rpath,'${_vpic_mpi_dir_quoted}'")
  endforeach()
endif()

#------------------------------------------------------------------------------#
# OpenMP
#------------------------------------------------------------------------------#

find_package(OpenMP)

# FIXME: Sometimes OpenMP is not found fully, when it really should be. Is this
# a CMAKE issue?
if (OPENMP_FOUND)
  set (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
  set(VPIC_CXX_FLAGS "${OpenMP_CXX_FLAGS} ${VPIC_CXX_FLAGS}")
  #set (CMAKE_Fortran_FLAGS "${CMAKE_Fortran_FLAGS} ${OpenMP_Fortran_FLAGS}")
else()
  message("OpenMP not found...")
endif()

# Allow files to be references from the root, (eg #include "src/vpic/vpic.h")
include_directories(${PROJECT_SOURCE_DIR})

#------------------------------------------------------------------------------#
# Kokkos
#------------------------------------------------------------------------------#
set(Kokkos_ENABLE_DEBUG OFF)

option(VPIC_KOKKOS_DEBUG "Enable Debug In Kokkos" OFF)

if (VPIC_KOKKOS_DEBUG)
    set(Kokkos_ENABLE_DEBUG ON)
endif(VPIC_KOKKOS_DEBUG)

set(Kokkos_ENABLE_EXPLICIT_INSTANTIATION OFF)

set(Kokkos_ENABLE_SERIAL ON CACHE BOOL "Default allow serial execution")

if(ENABLE_KOKKOS_OPENMP)
  if (OPENMP_FOUND)
    set(Kokkos_ENABLE_OPENMP ON CACHE BOOL "Use OpenMP if found")
  endif()
else()
    set(Kokkos_ENABLE_OPENMP OFF)
endif()

if(ENABLE_KOKKOS_CUDA)
  find_package(CUDAToolkit)
  if (CUDAToolkit_FOUND)
    add_definitions(-DENABLE_KOKKOS_CUDA)

    # --- Ensure the CUDA driver library (libcuda) is linked into deck builds ---
    find_library(CUDA_DRIVER_LIB cuda
      HINTS
        ${CUDA_TOOLKIT_ROOT_DIR}/lib64/stubs${CUDA_TOOLKIT_ROOT_DIR}/targets/x86_64-linux/lib/stubs
        /usr/lib64
    )
    if(CUDA_DRIVER_LIB)
      get_filename_component(_cuda_dir "${CUDA_DRIVER_LIB}" DIRECTORY)
      string(APPEND VPIC_CXX_LIBRARIES " -L${_cuda_dir} -lcuda ")
      message(STATUS "Added CUDA driver lib: ${CUDA_DRIVER_LIB}")
    else()
      message(WARNING "libcuda not found; deck link may fail")
    endif()

    # If not on a Cray system, this can cause CMake to stall
    if(DEFINED ENV{CRAYPE_VERSION})
      set(ENV{NVCC_WRAPPER_DEFAULT_COMPILER} ${CMAKE_CXX_COMPILER})
    endif()
    set(Kokkos_ENABLE_CUDA ON CACHE BOOL "Use Cuda with Kokkos")
    set(Kokkos_ENABLE_CUDA_LAMBDA ON CACHE BOOL "Enable cuda lambda support")
    #set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} --expt-extended-lambda")

    # turn off -std=gnu++ to avoid error: identifier "__float128" is undefined issue
    # see https://github.com/UoB-HPC/BabelStream/issues/16
    set(CMAKE_CXX_EXTENSIONS OFF)

    # Don't use intel intrinsics if we are using CUDA
    option(USE_V4_ALTIVEC "Enable V4 Altivec" OFF)
    option(USE_V4_PORTABLE "Enable V4 Portable" OFF)
    option(USE_V4_SSE "Enable V4 SSE" OFF)

  else()
    message("CUDA not found and options not changed")
  endif()
endif()

# Disable platform specific options
if (APPLE)
  set(Kokkos_ENABLE_LIBRT OFF CACHE BOOL "librt is not available on macOS")
endif()



# TODO: This is only need for non-linux platforms
set(Kokkos_ENABLE_LIBDL OFF)
set(Kokkos_ENABLE_PROFILING OFF) # NO libDL => no profiling


if (BUILD_INTERNAL_KOKKOS)
  message("Building our own kokkos..")
  add_subdirectory(kokkos)
  set(Kokkos_ENABLE_LIBDL OFF)
  set(Kokkos_ENABLE_PROFILING OFF) # NO libDL => no profiling
  #include_directories(${Kokkos_INCLUDE_DIRS_RET})
  #set(KOKKOS_INCLUDE_DIRS ${Kokkos_INCLUDE_DIRS_RET})
else()
  # CONSIDER ADDING --expt-extended-lambda
#  find_package(KOKKOS REQUIRED)
  find_package(Kokkos REQUIRED)

  #get_target_property(KOKKOS_INCLUDE_DIRS Kokkos::kokkos INTERFACE_INCLUDE_DIRECTORIES)
  #get_target_property(KOKKOS_LIB_DIR Kokkos::kokkos INTERFACE_LINK_LIBRARIES)
  #message(${KOKKOS_INCLUDE_DIRS})
  #link_directories(${KOKKOS_INCLUDE_DIRS}/../lib) # TODO: bad idea..
endif(BUILD_INTERNAL_KOKKOS)


get_target_property(KOKKOS_COMPILE_OPTIONS Kokkos::kokkoscore INTERFACE_COMPILE_OPTIONS)
get_target_property(KOKKOS_INCLUDE_DIRS Kokkos::kokkoscore INTERFACE_INCLUDE_DIRECTORIES)
get_target_property(KOKKOS_INCLUDE_CONTAINERS Kokkos::kokkoscontainers INTERFACE_INCLUDE_DIRECTORIES)
get_target_property(KOKKOS_INCLUDE_ALGORITHMS Kokkos::kokkosalgorithms INTERFACE_INCLUDE_DIRECTORIES)
get_target_property(KOKKOS_INCLUDE_SIMD Kokkos::kokkossimd INTERFACE_INCLUDE_DIRECTORIES)

set(KOKKOS_CORE_INCLUDES_FILE ${PROJECT_BINARY_DIR}/kokkos_core_includes)
set(KOKKOS_CONTAINER_INCLUDES_FILE ${PROJECT_BINARY_DIR}/kokkos_container_includes)
set(KOKKOS_ALGORITHM_INCLUDES_FILE ${PROJECT_BINARY_DIR}/kokkos_algorithm_includes)
set(KOKKOS_COMPILE_OPTIONS_FILE ${PROJECT_BINARY_DIR}/kokkos_compile_options)
set(KOKKOS_INCLUDES_FILE ${PROJECT_BINARY_DIR}/kokkos_includes)

# For an "external" build these will be the same, but for an internal we need to gather both
file(GENERATE OUTPUT ${KOKKOS_CORE_INCLUDES_FILE} CONTENT "${KOKKOS_INCLUDE_DIRS}")
file(GENERATE OUTPUT ${KOKKOS_CONTAINER_INCLUDES_FILE} CONTENT "${KOKKOS_INCLUDE_CONTAINERS}")
file(GENERATE OUTPUT ${KOKKOS_ALGORITHM_INCLUDES_FILE} CONTENT "${KOKKOS_INCLUDE_ALGORITHMS}")
# Flatten and strip COMPILE_LANGUAGE generator-expression wrappers so the
# emitted file contains plain, tool-consumable flags (file(GENERATE) can't
# evaluate$<COMPILE_LANGUAGE:...> outside a real compile context).
string(REPLACE ";" " " kokkos_compile_options_raw "${KOKKOS_COMPILE_OPTIONS}")
string(REPLACE "$<$<COMPILE_LANGUAGE:CXX>:" "" opts_no_start "${kokkos_compile_options_raw}")
string(REPLACE ">" "" opts_clean "${opts_no_start}")
file(GENERATE OUTPUT ${KOKKOS_COMPILE_OPTIONS_FILE} CONTENT "${opts_clean}")
if(NOT "${KOKKOS_INCLUDE_DIRS}" STREQUAL "${KOKKOS_INCLUDE_CONTAINERS}")
  set(KOKKOS_INCLUDE_DIRS "${KOKKOS_INCLUDE_DIRS};${KOKKOS_INCLUDE_CONTAINERS}")
endif()
if(NOT "${KOKKOS_INCLUDE_DIRS}" STREQUAL "${KOKKOS_INCLUDE_ALGORITHMS}")
  set(KOKKOS_INCLUDE_DIRS "${KOKKOS_INCLUDE_DIRS};${KOKKOS_INCLUDE_ALGORITHMS}")
endif()
if(NOT "${KOKKOS_INCLUDE_DIRS}" STREQUAL "${KOKKOS_INCLUDE_SIMD}")
  set(KOKKOS_INCLUDE_DIRS "${KOKKOS_INCLUDE_DIRS};${KOKKOS_INCLUDE_SIMD}")
endif()
file(GENERATE OUTPUT ${KOKKOS_INCLUDES_FILE} CONTENT "${KOKKOS_INCLUDE_DIRS}")

# Libs
string(REPLACE ";" " " string_libraries "${KOKKOS_LIBS} ${KOKKOS_LDFLAGS}")
set(VPIC_CXX_LIBRARIES "${VPIC_CXX_LIBRARIES} ${string_libraries}")

# Get Kokkos link libraries - resolve all targets to actual paths
get_target_property(KOKKOS_LINK_LIBS Kokkos::kokkoscore INTERFACE_LINK_LIBRARIES)
if(NOT KOKKOS_LINK_LIBS)
  set(KOKKOS_LINK_LIBS "")
endif()

message("KOKKOS_LINK_LIBS are ${KOKKOS_LINK_LIBS}")

# Resolve all target dependencies to actual library paths
set(KOKKOS_RESOLVED_LIBS "")
foreach(lib ${KOKKOS_LINK_LIBS})
    resolve_target_libraries(${lib} resolved)
    list(APPEND KOKKOS_RESOLVED_LIBS ${resolved})
endforeach()

# For CUDA builds, explicitly add CUDA libraries
if(ENABLE_KOKKOS_CUDA AND CUDA_FOUND)
    if(CUDA_CUDA_LIBRARY)
        list(APPEND KOKKOS_RESOLVED_LIBS ${CUDA_CUDA_LIBRARY})
    endif()
    if(CUDA_CUDART_LIBRARY)
        list(APPEND KOKKOS_RESOLVED_LIBS ${CUDA_CUDART_LIBRARY})
    endif()
    # Also check for libraries in standard locations
    find_library(CUDA_DRIVER_LIBRARY cuda HINTS ${CUDA_TOOLKIT_ROOT_DIR}/lib64 ${CUDA_TOOLKIT_ROOT_DIR}/lib/stubs)
    if(CUDA_DRIVER_LIBRARY)
        list(APPEND KOKKOS_RESOLVED_LIBS ${CUDA_DRIVER_LIBRARY})
    endif()
endif()

# For HIP/ROCm builds
if(Kokkos_ENABLE_HIP)
    find_package(hip QUIET)
    if(hip_FOUND)
        list(APPEND KOKKOS_RESOLVED_LIBS ${HIP_LIBRARIES})
    endif()
    # Also try direct paths
    find_library(AMDHIP64_LIBRARY amdhip64 HINTS /opt/rocm/lib)
    if(AMDHIP64_LIBRARY)
        list(APPEND KOKKOS_RESOLVED_LIBS ${AMDHIP64_LIBRARY})
    endif()
endif()

# Add OpenMP libraries if found
# This is redundant with the resolved libs above
if(OPENMP_FOUND AND OpenMP_CXX_LIBRARIES)
    list(APPEND KOKKOS_RESOLVED_LIBS ${OpenMP_CXX_LIBRARIES})
endif()

# Add other system libraries that Kokkos might need
list(APPEND KOKKOS_RESOLVED_LIBS "-ldl")
if(NOT APPLE)
    list(APPEND KOKKOS_RESOLVED_LIBS "-lrt")
endif()

# Clean up the list
list(REMOVE_DUPLICATES KOKKOS_RESOLVED_LIBS)

# Save to file for vpic script
set(KOKKOS_LINK_LIBS_FILE ${PROJECT_BINARY_DIR}/kokkos_link_libs)
string(REPLACE ";" " " kokkos_link_libs_str "${KOKKOS_RESOLVED_LIBS}")
file(GENERATE OUTPUT ${KOKKOS_LINK_LIBS_FILE} CONTENT "${kokkos_link_libs_str}")

#------------------------------------------------------------------------------#
# OpenSSL
#------------------------------------------------------------------------------#

if(ENABLE_OPENSSL)
  find_package(OpenSSL REQUIRED)

  include_directories(${OPENSSL_INCLUDE_DIR})
  string(REPLACE ";" " " string_libraries "${OPENSSL_LIBRARIES}")
  set(VPIC_CXX_LIBRARIES "${VPIC_CXX_LIBRARIES} ${string_libraries}")
endif(ENABLE_OPENSSL)

find_package(Threads REQUIRED)

#----------------------------------------------------------------------------#
# HDF5 Configuration
#----------------------------------------------------------------------------#

if(VPIC_ENABLE_HDF5)
  enable_language(C)
  # Check if user wants to force serial HDF5
  if(VPIC_HDF5_SERIAL_ONLY)
    message(STATUS "VPIC: Forcing serial HDF5 (VPIC_HDF5_SERIAL_ONLY=ON)")
    set(HDF5_PREFER_PARALLEL OFF)
    add_definitions(-DVPIC_HDF5_SERIAL_ONLY)
  else()
    set(HDF5_PREFER_PARALLEL ON)
  endif()
  
  # Find HDF5 package
  find_package(HDF5 COMPONENTS C HL REQUIRED)

  add_definitions(-DVPIC_ENABLE_HDF5)
  include_directories(${HDF5_INCLUDE_DIRS})

  # -----------------------------------------------------------------------------
  # RESOLVE HDF5 LIBRARIES (h5pcc Interrogation + CMake Fallback)
  # -----------------------------------------------------------------------------
  set(HDF5_VPIC_LIBS "")  # This will hold actual library objects for target_link_libraries

  # Determine which wrapper to use based on serial-only flag
  if(VPIC_HDF5_SERIAL_ONLY)
    find_program(H5_WRAPPER_EXECUTABLE h5cc)
    set(WRAPPER_NAME "h5cc")
  else()
    find_program(H5_WRAPPER_EXECUTABLE h5pcc)
    set(WRAPPER_NAME "h5pcc")
  endif()

  if(H5_WRAPPER_EXECUTABLE)
      execute_process(
          COMMAND ${H5_WRAPPER_EXECUTABLE} -show
          OUTPUT_VARIABLE H5_SHOW_OUTPUT
          OUTPUT_STRIP_TRAILING_WHITESPACE
      )
      
      message(STATUS "VPIC: ${WRAPPER_NAME} output: ${H5_SHOW_OUTPUT}")
      
      # Extract -L directory using regex (captures the path after -L)
      string(REGEX MATCH "-L([^ ]+)" HDF5_L_MATCH "${H5_SHOW_OUTPUT}")
      
      if(CMAKE_MATCH_1)
          set(HDF5_LIB_PATH "${CMAKE_MATCH_1}")
          message(STATUS "VPIC: HDF5 library path extracted: ${HDF5_LIB_PATH}")
          
          # Try to find the actual library files
          find_library(HDF5_HL_LIBRARY 
                       NAMES hdf5_hl libhdf5_hl 
                       PATHS ${HDF5_LIB_PATH} 
                       NO_DEFAULT_PATH)
          find_library(HDF5_LIBRARY 
                       NAMES hdf5 libhdf5 
                       PATHS ${HDF5_LIB_PATH} 
                       NO_DEFAULT_PATH)
          
          if(HDF5_HL_LIBRARY AND HDF5_LIBRARY)
              # Found actual paths - use them (best option, enables RPATH)
              list(APPEND HDF5_VPIC_LIBS ${HDF5_HL_LIBRARY} ${HDF5_LIBRARY})
              message(STATUS "VPIC: HDF5 libraries found:")
              message(STATUS "  HL: ${HDF5_HL_LIBRARY}")
              message(STATUS "  Core: ${HDF5_LIBRARY}")
          else()
              # find_library failed - let linker search using -L flag
              message(WARNING "VPIC: find_library failed. Using linker flags.")
              link_directories(${HDF5_LIB_PATH})
              list(APPEND HDF5_VPIC_LIBS "hdf5_hl" "hdf5")
          endif()
      else()
          message(WARNING "VPIC: Could not extract -L path from h5pcc output")
          list(APPEND HDF5_VPIC_LIBS "hdf5_hl" "hdf5")
      endif()
  else()
      # No h5pcc found - try CMake's discovered libraries
      if(HDF5_LIBRARIES)
          set(HDF5_VPIC_LIBS ${HDF5_LIBRARIES})
          message(STATUS "VPIC: Using CMake-discovered HDF5 libraries: ${HDF5_LIBRARIES}")
      else()
          # Last resort: bare library names
          list(APPEND HDF5_VPIC_LIBS "hdf5_hl" "hdf5")
          message(WARNING "VPIC: h5pcc not found, using default library names")
      endif()
  endif()

  # -----------------------------------------------------------------------------
  # ADD TO SHELL WRAPPER (Keep existing behavior for bin/vpic script)
  # -----------------------------------------------------------------------------
  # Convert to space-separated string for the wrapper script
  # Convert to space-separated string for the wrapper script
  string(REPLACE ";" " " HDF5_LIB_STRING "${HDF5_VPIC_LIBS}")

  # Determine the directory containing the HDF5 libs so we can bake an rpath.
  # Prefer the path extracted from h5pcc; otherwise derive it from the
  # resolved library file.
  set(HDF5_RPATH_DIR "")
  if(DEFINED HDF5_LIB_PATH)
    set(HDF5_RPATH_DIR "${HDF5_LIB_PATH}")
  elseif(HDF5_LIBRARY)
    get_filename_component(HDF5_RPATH_DIR "${HDF5_LIBRARY}" DIRECTORY)
  endif()

  if(HDF5_RPATH_DIR)
    set(VPIC_CXX_LIBRARIES "${VPIC_CXX_LIBRARIES} -L${HDF5_RPATH_DIR} -Wl,-rpath,${HDF5_RPATH_DIR} ${HDF5_LIB_STRING}")
  else()
    set(VPIC_CXX_LIBRARIES "${VPIC_CXX_LIBRARIES} ${HDF5_LIB_STRING}")
  endif()

  # Status Reporting
  if(VPIC_HDF5_SERIAL_ONLY)
    message(STATUS "VPIC: HDF5 Serial Forced by User (VPIC_HDF5_SERIAL_ONLY)")
  elseif(HDF5_IS_PARALLEL)
    message(STATUS "VPIC: HDF5 Parallel Enabled")
    add_definitions(-DVPIC_HDF5_PARALLEL)
  else()
    message(STATUS "VPIC: HDF5 Serial Enabled")
  endif()
endif()

#------------------------------------------------------------------------------#
# Act on build options set in project.cmake
#------------------------------------------------------------------------------#

if (VPIC_USE_LEGACY_PARTICLE_ARRAY)
    add_definitions(-DUSE_LEGACY_PARTICLE_ARRAY)
endif(VPIC_USE_LEGACY_PARTICLE_ARRAY)

if (VPIC_DUMP_ENERGIES)
    add_definitions(-DDUMP_ENERGIES)
endif(VPIC_DUMP_ENERGIES)

message("-- VPIC Optimization Settings")
if(VPIC_ENABLE_AUTO_TUNING)
  add_definitions(-DVPIC_ENABLE_AUTO_TUNING)
  message("--     VPIC: Enabled automatic tuning.  Optimizations will be selected during compilation.")
endif(VPIC_ENABLE_AUTO_TUNING)

if(VPIC_ENABLE_TEAM_REDUCTION)
  add_definitions(-DVPIC_DISABLE_AUTOSETTINGS -DVPIC_ENABLE_HIERARCHICAL -DVPIC_ENABLE_TEAM_REDUCTION)
  set(VPIC_ENABLE_HIERARCHICAL ON CACHE INTERNAL "Enable Hierarchical parallelism")
  message("--     VPIC: Enabled reduction optimization")
endif(VPIC_ENABLE_TEAM_REDUCTION)

if (VPIC_ENABLE_VECTORIZATION)
  add_definitions(-DVPIC_DISABLE_AUTOSETTINGS -DVPIC_ENABLE_HIERARCHICAL -DVPIC_ENABLE_VECTORIZATION)
  set(VPIC_ENABLE_HIERARCHICAL ON CACHE INTERNAL "Enable Hierarchical parallelism")
  message("--     VPIC: Enabled improved CPU vectorization")
endif(VPIC_ENABLE_VECTORIZATION)

if (VPIC_ENABLE_HIERARCHICAL)
  add_definitions(-DVPIC_DISABLE_AUTOSETTINGS -DVPIC_ENABLE_HIERARCHICAL)
  message("--     VPIC: Enabled hierarchical parallelism")
endif(VPIC_ENABLE_HIERARCHICAL)

if (VPIC_ENABLE_ACCUMULATORS)
  add_definitions(-DVPIC_DISABLE_AUTOSETTINGS -DVPIC_ENABLE_ACCUMULATORS)
  message("--     VPIC: Enabled accumulators")
endif(VPIC_ENABLE_ACCUMULATORS)

if (VPIC_ENABLE_GPU_AWARE_MPI)
  add_definitions(-DVPIC_ENABLE_GPU_AWARE_MPI)
  message("--     VPIC: Enabled GPU-aware MPI")
endif(VPIC_ENABLE_GPU_AWARE_MPI)

set(USE_V4)
if(USE_V4_ALTIVEC)
  add_definitions(-DUSE_V4_ALTIVEC)
  set(USE_V4 True)
endif(USE_V4_ALTIVEC)

if(USE_V4_PORTABLE)
  add_definitions(-DUSE_V4_PORTABLE)
  set(USE_V4 True)
endif(USE_V4_PORTABLE)

if(USE_V4_SSE)
  add_definitions(-DUSE_V4_SSE)
  set(USE_V4 True)
endif(USE_V4_SSE)

if(ENABLE_OPENSSL)
  add_definitions(-DENABLE_OPENSSL)
endif(ENABLE_OPENSSL)

#------------------------------------------------------------------------------#
# Output log variables
#------------------------------------------------------------------------------#
FIND_PACKAGE(Git)
IF(GIT_FOUND AND IS_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/.git)
    EXECUTE_PROCESS(
        COMMAND           ${GIT_EXECUTABLE} log --pretty=format:%H -n 1
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        OUTPUT_VARIABLE   VPIC_GIT_COMMIT_HASH
        )
ELSE()
    SET(VPIC_GIT_COMMIT_HASH "Not a git repository")
ENDIF()
string(TIMESTAMP _build_time_stamp)

MESSAGE(STATUS "VPIC Revision = '${VPIC_GIT_COMMIT_HASH}'")
#add_definitions("-DVPIC_GIT_HASH=${VPIC_GIT_COMMIT_HASH}")

configure_file (
    "${PROJECT_SOURCE_DIR}/cmake/git_version.h.in"
    "${PROJECT_BINARY_DIR}/include/git_version.h"
)

include_directories(${PROJECT_BINARY_DIR}/include) # for generated git_version.h

#------------------------------------------------------------------------------#
# Handle vpic compile script last
#------------------------------------------------------------------------------#

# Allow files to be references from the root, (eg #include "src/vpic/vpic.h")
#include_directories(${PROJECT_SOURCE_DIR})

if(BUILD_SHARED_LIBS)
    set(VPIC_CXX_FLAGS "-rdynamic ${VPIC_CXX_FLAGS}")
endif(BUILD_SHARED_LIBS)

if(ENABLE_COVERAGE_BUILD)
    set(VPIC_CXX_FLAGS "${VPIC_CXX_FLAGS} --coverage")
endif(ENABLE_COVERAGE_BUILD)

# process Makefile.run.in to get a simple Makefile.run for a run. Points to
# local built exe wrapper, and has example deck/platform.
configure_file(
    ${CMAKE_SOURCE_DIR}/sample/Makefile.run.in
    ${CMAKE_BINARY_DIR}/bin/Makefile.run
)

#The compile definitions are associated with a directory, and won't automatically be available for the deck compile scripts.
get_directory_property( DirDefs COMPILE_DEFINITIONS )
string(REPLACE ";" " -D" DirDefs "-D${DirDefs}")

# install script
configure_file(
    ${CMAKE_SOURCE_DIR}/bin/vpic.in
    ${CMAKE_BINARY_DIR}${CMAKE_FILES_DIRECTORY}/vpic-install
    @ONLY
)

install(FILES ${CMAKE_BINARY_DIR}${CMAKE_FILES_DIRECTORY}/vpic-install
  DESTINATION bin
  RENAME vpic
  PERMISSIONS
    OWNER_READ OWNER_WRITE OWNER_EXECUTE
    GROUP_READ GROUP_EXECUTE
    WORLD_READ WORLD_EXECUTE
    )

install(FILES ${CMAKE_SOURCE_DIR}/deck/main.cc
  DESTINATION share/vpic)
install(FILES ${CMAKE_SOURCE_DIR}/deck/wrapper.cc
  DESTINATION share/vpic)

if(ENABLE_KOKKOS_CUDA AND DEFINED ENV{CRAYPE_VERSION})
# local script
configure_file(
  ${CMAKE_SOURCE_DIR}/bin/vpic-localCrayA100.in
    ${CMAKE_BINARY_DIR}${CMAKE_FILES_DIRECTORY}/vpic
    @ONLY
)
else()
# local script
configure_file(
    ${CMAKE_SOURCE_DIR}/bin/vpic-local.in
    ${CMAKE_BINARY_DIR}${CMAKE_FILES_DIRECTORY}/vpic
    @ONLY
)
endif()

file(COPY ${CMAKE_BINARY_DIR}${CMAKE_FILES_DIRECTORY}/vpic
  DESTINATION ${CMAKE_BINARY_DIR}/bin
  FILE_PERMISSIONS
    OWNER_READ OWNER_WRITE OWNER_EXECUTE
    GROUP_READ GROUP_EXECUTE
    WORLD_READ WORLD_EXECUTE
)

#------------------------------------------------------------------------------#
# Add library target
#------------------------------------------------------------------------------#

file(GLOB_RECURSE VPIC_SRC src/*.c src/*.cc)
file(GLOB_RECURSE VPIC_NOT_SRC src/util/v4/test/v4.cc src/util/rng/test/rng.cc)
list(REMOVE_ITEM VPIC_SRC ${VPIC_NOT_SRC})
option(NO_LIBVPIC "Don't build a libvpic, but all in one" OFF)
if(NO_LIBVPIC)
  set(VPIC_EXPOSE "INTERFACE")
  add_library(vpic INTERFACE)
else()
  set(VPIC_EXPOSE "PRIVATE")
  # TODO: this does a bad job of detecting when changes are need in ./bin/vpic
  # for example if you delete ./bin/vpic it won't get rebuilt
  add_library(vpic ${VPIC_SRC})
  set(VPIC_SRC)
  install(TARGETS vpic LIBRARY DESTINATION lib ARCHIVE DESTINATION lib)
endif()
target_include_directories(vpic INTERFACE ${CMAKE_SOURCE_DIR}/src)
target_link_libraries(vpic ${VPIC_EXPOSE} ${MPI_CXX_LIBRARIES} ${CMAKE_THREAD_LIBS_INIT} ${OPENSSL_LIBRARIES} ${CMAKE_DL_LIBS} Kokkos::kokkos)
# Link HDF5 if enabled
if(VPIC_ENABLE_HDF5 AND HDF5_VPIC_LIBS)
  target_link_libraries(vpic ${VPIC_EXPOSE} ${HDF5_VPIC_LIBS})
endif()
target_compile_options(vpic ${VPIC_EXPOSE} ${MPI_C_COMPILE_FLAGS} ${KOKKOS_COMPILE_OPTIONS})

macro(build_a_vpic name deck)
  if(NOT EXISTS ${deck})
    message(FATAL_ERROR "Could not find deck '${deck}'")
  endif()
  add_executable(${name} ${CMAKE_SOURCE_DIR}/deck/main.cc ${CMAKE_SOURCE_DIR}/deck/wrapper.cc ${VPIC_SRC})
  target_link_libraries(${name} vpic Kokkos::kokkos)
  target_compile_definitions(${name} PRIVATE INPUT_DECK="${deck}")
endmacro(build_a_vpic)

if(USER_DECKS)
  foreach(DECK ${USER_DECK})
    get_filename_component(NAME "${DECK}" NAME_WE)
    get_filename_component(DECKDIR "${DECK}" DIRECTORY)
    if(NOT DECKDIR)
      set(DECK "${CMAKE_CURRENT_BINARY_DIR}/${DECK}")
    endif()
    build_a_vpic(${NAME} ${DECK})
  endforeach()
endif()

#------------------------------------------------------------------------------#
# Add VPIC integrated test mechanism
#------------------------------------------------------------------------------#

if(ENABLE_INTEGRATED_TESTS OR ENABLE_UNIT_TESTS)
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/VpicMPILauncher.cmake)
endif()

if(ENABLE_INTEGRATED_TESTS)
  enable_testing()

  # NOTE: This can also be done by a subdirectory (useful when we have multiple tests)
  # Add includes for Catch2
  set(TEST_DIR "./test/include")
  include_directories(${TEST_DIR})

  add_subdirectory(test/integrated)

endif(ENABLE_INTEGRATED_TESTS)

if(ENABLE_UNIT_TESTS)

  enable_testing()

  # NOTE: This can also be done by a subdirectory (useful when we have multiple tests)
  # Add includes for Catch2
  set(TEST_DIR "./test/include")
  include_directories(${TEST_DIR})

  # Add tests individually
  if (USE_V4)
    add_executable(v4 src/util/v4/test/v4.cc)
    add_test(NAME v4 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1 ${VPIC_TEST_MPI_PREFLAGS} ./v4 ${MPIEXEC_POSTFLAGS})
  endif(USE_V4)

  # RNG tests
  add_executable(rng src/util/rng/test/rng.cc)
  target_link_libraries(rng vpic Kokkos::kokkos)
  get_target_property(OUT rng LINK_LIBRARIES)

  add_test(NAME rng COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1 ${VPIC_TEST_MPI_PREFLAGS} ./rng ${MPIEXEC_POSTFLAGS})

  add_subdirectory(test/unit)

endif(ENABLE_UNIT_TESTS)
#~---------------------------------------------------------------------------~-#
# vim: set tabstop=2 shiftwidth=2 expandtab :
#~---------------------------------------------------------------------------~-#
