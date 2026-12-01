#ifndef _kokkos_tuning_h_
#define _kokkos_tuning_h_

#include <Kokkos_Macros.hpp>

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_CUDA_UVM) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(KOKKOS_ENABLE_OPENMPTARGET) 
  #define USE_GPU
#endif

// CMake chooses the optimizations below for the Kokkos backend it found and
// passes that backend as VPIC_CMAKE_BACKEND.  If it differs from the backend
// this file is being compiled for, the choices are for the wrong hardware:
// results are still correct but may be much slower.  boot.cc warns at
// compile time and every run prints a warning.
#if defined( KOKKOS_ENABLE_CUDA )
  #define VPIC_KOKKOS_BACKEND 1
  #define VPIC_KOKKOS_BACKEND_NAME "CUDA"
#elif defined( KOKKOS_ENABLE_HIP )
  #define VPIC_KOKKOS_BACKEND 2
  #define VPIC_KOKKOS_BACKEND_NAME "HIP"
#elif defined( KOKKOS_ENABLE_SYCL )
  #define VPIC_KOKKOS_BACKEND 3
  #define VPIC_KOKKOS_BACKEND_NAME "SYCL"
#elif defined( KOKKOS_ENABLE_OPENMPTARGET )
  #define VPIC_KOKKOS_BACKEND 4
  #define VPIC_KOKKOS_BACKEND_NAME "OpenMPTarget"
#else
  #define VPIC_KOKKOS_BACKEND 0
  #define VPIC_KOKKOS_BACKEND_NAME "CPU"
#endif
#if defined( VPIC_CMAKE_BACKEND ) && VPIC_CMAKE_BACKEND != VPIC_KOKKOS_BACKEND
  #define VPIC_BACKEND_MISMATCH
#endif

// VPIC_ENABLE_HIERARCHICAL, VPIC_ENABLE_TEAM_REDUCTION,
// VPIC_ENABLE_VECTORIZATION, and VPIC_ENABLE_ACCUMULATORS are set by CMake,
// which makes the automatic choices for the Kokkos backend.  Team reduction
// and vectorization need hierarchical parallelism.
#if ( defined( VPIC_ENABLE_TEAM_REDUCTION ) || defined( VPIC_ENABLE_VECTORIZATION ) ) \
    && !defined( VPIC_ENABLE_HIERARCHICAL )
  #define VPIC_ENABLE_HIERARCHICAL
#endif

// Vectorization (CPU only)
#if defined( VPIC_ENABLE_VECTORIZATION ) && defined( USE_GPU )
  #undef VPIC_ENABLE_VECTORIZATION
#endif
#if defined( VPIC_ENABLE_VECTORIZATION ) && !defined( USE_GPU )
  #define LANE lane
  #define BEGIN_THREAD_BLOCK Kokkos::parallel_for(Kokkos::TeamThreadRange(team_member, num_iters), [&] (size_t lane) {
  #define END_THREAD_BLOCK });
  #define BEGIN_VECTOR_BLOCK Kokkos::parallel_for_simd(Kokkos::ThreadVectorRange(team_member, num_iters), [&] (size_t lane) {
  #define END_VECTOR_BLOCK });
#else
  #define LANE 0
  #define BEGIN_THREAD_BLOCK
  #define END_THREAD_BLOCK
  #define BEGIN_VECTOR_BLOCK
  #define END_VECTOR_BLOCK
#endif

// Hierarchical parallelism
#ifdef VPIC_ENABLE_HIERARCHICAL
  #ifdef KOKKOS_ARCH_VOLTA70
    #ifdef VPIC_ENABLE_TEAM_REDUCTION
      #define LEAGUE_SIZE 65536
      #define TEAM_SIZE 32
    #else
      #define LEAGUE_SIZE 4096
      #define TEAM_SIZE 512
    #endif
  #elif !defined( USE_GPU )
    #define LEAGUE_SIZE Kokkos::num_threads()
    #define TEAM_SIZE 1
  #else
    #define LEAGUE_SIZE ((g->nv)/4)
    #define TEAM_SIZE Kokkos::AUTO
  #endif
#endif

// Sorting
// VPIC_SORT_ORDER selects the order: 1 standard, 2 strided, 3 tiled, 4 tiled
// strided.  CMake always sets it, making the automatic choice (see
// VPIC_SORT_ORDER in CMakeLists.txt).  The order does not depend on the
// hierarchical or team reduction options: team reduction works with any order
// (it checks whether a team's particles share a cell).
#if !defined( VPIC_SORT_ORDER )
  #error "VPIC_SORT_ORDER is not defined; it is set by CMake (VPIC_SORT_ORDER in CMakeLists.txt)"
#elif VPIC_SORT_ORDER == 1
  #define DEFAULT_SORT_ORDER StandardSortOrder
  #define SORT standard_sort
#elif VPIC_SORT_ORDER == 2
  #define DEFAULT_SORT_ORDER StridedSortOrder
  #define SORT strided_sort
#elif VPIC_SORT_ORDER == 3
  #define DEFAULT_SORT_ORDER TiledSortOrder
  #define SORT tiled_sort
#elif VPIC_SORT_ORDER == 4
  #define DEFAULT_SORT_ORDER TiledStridedSortOrder
  #define SORT tiled_strided_sort
#else
  #error "VPIC_SORT_ORDER must be 1-4"
#endif

// Tile size, used only by the tiled orders: the number of particles taken
// from a cell at a time for TILED, the number of cells per tile for
// TILED_STRIDED.  CMake sets VPIC_SORT_TILE_SIZE for the tiled orders; the
// other orders ignore it.
#if defined( VPIC_SORT_TILE_SIZE )
  #define SORT_TILE_SIZE VPIC_SORT_TILE_SIZE
#else
  #define SORT_TILE_SIZE 1
#endif

// VPIC_SORTER (set by CMake) selects how the sort is done: 1 PreAllocSorter
// (the default; Kokkos bin sort with buffers kept between sorts),
// 2 SortByKeySorter (Kokkos sort_by_key), 3 DefaultSorter (Kokkos bin sort,
// allocating each time)
#if !defined( VPIC_SORTER ) || VPIC_SORTER == 0 || VPIC_SORTER == 1
  #define DEFAULT_SORTER PreAllocSorter
#elif VPIC_SORTER == 2
  #define DEFAULT_SORTER SortByKeySorter
#elif VPIC_SORTER == 3
  #define DEFAULT_SORTER DefaultSorter
#else
  #error "VPIC_SORTER must be 0 (automatic) or 1-3"
#endif

#endif // _kokkos_tuning_h_

