#ifndef _kokkos_tuning_h_
#define _kokkos_tuning_h_

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_CUDA_UVM) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL) || defined(KOKKOS_ENABLE_OPENMPTARGET) 
  #define USE_GPU
#endif

#if defined(KOKKOS_ENABLE_THREADS) || defined(KOKKOS_ENABLE_OPENMP)
  #define USE_CPU
#endif

#ifdef VPIC_ENABLE_AUTO_TUNING
  #undef VPIC_ENABLE_HIERARCHICAL
  #undef VPIC_ENABLE_TEAM_REDUCTION
  #undef VPIC_ENABLE_VECTORIZATION
  #undef VPIC_ENABLE_ACCUMULATORS
  #ifdef USE_GPU
    #if (!defined(KOKKOS_ENABLE_CUDA) && !defined(KOKKOS_ENABLE_HIP))
      #define VPIC_ENABLE_HIERARCHICAL
      #define VPIC_ENABLE_TEAM_REDUCTION
    #endif
  #else
    #define VPIC_ENABLE_HIERARCHICAL
    #define VPIC_ENABLE_TEAM_REDUCTION
    #define VPIC_ENABLE_VECTORIZATION
    #define VPIC_ENABLE_ACCUMULATORS
  #endif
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
// The sort order depends only on the backend, not on the hierarchical or team
// reduction options.  Team reduction works with any order (it checks whether
// a team's particles share a cell), and on GPUs the standard order was
// 2.5-45x slower than the orders below, with or without those options.
#if defined(KOKKOS_ENABLE_CUDA)
  // NVIDIA: the tiled order, 4 particles from a cell at a time, was 10-35%
  // faster than the strided order on V100, A100, and GH200
  #define DEFAULT_SORT_ORDER TiledSortOrder
  #define SORT tiled_sort
  #define SORT_TILE_SIZE 4
#elif defined(KOKKOS_ENABLE_HIP)
  #define DEFAULT_SORT_ORDER StridedSortOrder
  #define SORT strided_sort
#else
  #define DEFAULT_SORT_ORDER StandardSortOrder
  #define SORT standard_sort
#endif

// Tile size, used only by the tiled orders: the number of particles taken
// from a cell at a time for TILED, the number of cells per tile for
// TILED_STRIDED
#ifndef SORT_TILE_SIZE
  #define SORT_TILE_SIZE 1
#endif

#endif // _kokkos_tuning_h_

