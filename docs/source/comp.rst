Compiling VPIC
==============

Compiling VPIC consists of two steps: compiling or finding a Kokkos install, and building VPIC against that Kokkos install.

Quickstart
**********

Compile Kokkos and VPIC
-----------------------

1. Do a *recursive* clone of this repo, this will pull down a copy of Kokkos for you.  ``git clone --recursive git@github.com:lanl/vpic-kokkos.git``  If you switch branches, the Kokkos submodule will not automatically switch to the version that branch is using.  ``git submodule update --init`` will do that.  If you are running on very new hardware, you may want to update Kokkos to the most recent release or even an experimental branch.
2. Load modules for CMake, your compiler, MPI, and any platform specific packages like CUDA.  GNU compilers are the most consistent and most tested, but not always the fastest (see Performance Guidance below).  Other compilers might perform differently and/or break the build system and/or break physics and/or cause any maner of problems.
3. Find a file in `arch/` that is close to your intended system and modify as necessary.  "Cray" means "Cray."  As in, it's for Cray systems.  People seem to not understand that.  Pay particular attention to lines like::
    
    -DENABLE_KOKKOS_CUDA=ON
    -DKokkos_ARCH_VOLTA70=ON
    -DKokkos_ARCH_POWER9=ON

4. Make a build directory and run the arch file, keeping in mind that the arch files expect the source directory to be its parent.  (You may need to set the ``NVCC_WRAPPER_DEFAULT_COMPILER`` environment variable to something compatible with your version of CUDA.)
5. Type ``make``.

This should give you a simple working of the code, and if you selected the correct backend (CUDA/HIP) and architecture optimization targets, there's a good chance VPIC will select the best performance optimizations too.  Especially if you are using different compilers or non-standard options, you will likely want to run the CTest suite (``make test``), which can catch many errors.

Build a deck
------------

Compiling VPIC creates a script `bin/vpic` that compiles decks.  From the folder your deck is in, type ``$BUILD_PATH/bin/vpic MyDeck.cxx`` to produce an executable.

Sample decks are located in `sample`, but note that most have not been updated to work with the Kokkos version of VPIC (or even legacy VPIC as of ~2015).  `sample/short_pulse.cxx` is a likely a good, up-to-date starting point.

Run the executable
------------------

The executable can be run with a simple MPI command: ``mpirun -np $NUM_PROCS MyDeck.Linux``.  Consider saving the stdout and stderr to a text file by appending ``2>&1 | tee out.txt``.

Examine `sample/short_pulse.slurm` for an example submission script.  We recommend using one MPI rank per CPU core or one rank per GPU as a baseline, but that may not work best for your simulation on your hardware.

Manual Kokkos Install (more powerful, more effort)
**************************************************

It is possible to have a version of Kokkos tuned for a specific machine that may outperform VPIC's internal Kokkos build.  This does not seem to be very popular at present, and VPIC's builds are generally very good with the right architectures and backends set, but you can link to an external Kokkos build.  Make sure the `BUILD_INTERNAL_KOKKOS` option is off.

Optimization Options
********************

VPIC has compilation flags for enabling/disabling various optimizations. VPIC will automatically select optimizations settings based on hardware targets according to developer experience and extensive testing on the Darwin testbed cluster using decks based on `sample/benchmark.cxx`, which should be representative of many, but not all user's decks. Users can supply their own settings for potentially better performance.

Each option defaults to `AUTO`, which uses the choice for your Kokkos backend (see below).  Set any one of them to try a different value while the rest stay automatic.  CMake prints the setting used for each and whether it was chosen automatically.

1. `VPIC_ENABLE_HIERARCHICAL=AUTO` (`AUTO`, `ON`, or `OFF`)

  Allow finer control over how work is distributed among threads. Automatically enabled by certain optimizations (Team reduction, Vectorization) that require explicit control over threads and vector lanes. Performance is highly dependent on how work is distributed. See kokkos_tuning.hpp for setting the number of leagues (thread teams) and team size (threads per team).

2. `VPIC_ENABLE_TEAM_REDUCTION=AUTO` (`AUTO`, `ON`, or `OFF`)

  Reduce number of atomic writes in the particle push. Checks if all the particles being processed by active threads / vector lanes belong to the same cell. If so, use fast register based methods to reduce current so that only 1 thread/lane needs to update the fields.

3. `VPIC_ENABLE_VECTORIZATION=AUTO` (`AUTO`, `ON`, or `OFF`)

  Enables vectorization with OpenMP SIMD for greater performance on the CPU

4. `VPIC_ENABLE_ACCUMULATORS=AUTO` (`AUTO`, `ON`, or `OFF`)

  Use an explicit accumulator for collecting current in advance_p. The accumulator results in better memory access patterns when writing current. This is useful on CPUs but not necessary on GPUs which have better random access characteristics.

5. `VPIC_SORT_ORDER=AUTO`

  The order particles are sorted into.  `STANDARD` sorts by cell, so each cell's particles are together.  `STRIDED` takes one particle from each cell in turn, so neighboring particles in memory are in different cells.  `TILED` is like `STRIDED` but takes several particles from a cell at a time.  `TILED_STRIDED` groups neighboring cells into tiles and takes one particle from each cell of a tile in turn.  `AUTO` chooses by backend (see below).

6. `VPIC_SORT_TILE_SIZE=AUTO`

  The tile size for the two tiled orders: for `TILED`, how many particles are taken from a cell at a time; for `TILED_STRIDED`, how many cells are in a tile.  `AUTO` uses 4 for `TILED` and 32 for `TILED_STRIDED`.  The other orders ignore it.

7. `VPIC_SORTER=AUTO`

  How the sort is done: `PREALLOC` (Kokkos bin sort with buffers kept between sorts, the default), `SORT_BY_KEY` (Kokkos sort_by_key), or `BINSORT` (Kokkos bin sort, allocating each time).

Team reduction and vectorization need hierarchical parallelism: turning either on also turns on hierarchical parallelism if it is `AUTO`, and setting `VPIC_ENABLE_HIERARCHICAL=OFF` turns them off unless they are set `ON`, which is an error.

`VPIC_ENABLE_AUTO_TUNING` is deprecated.  If it is set (older build directories have it cached as `ON`), `ON` chooses the four `VPIC_ENABLE_*` options automatically regardless of their settings, as before, and `OFF` makes any of them left at `AUTO` off.  To set the options individually in an older build directory, remove it and the options' old cached values (older versions cached them as `OFF`) with ``cmake -UVPIC_ENABLE_AUTO_TUNING -UVPIC_ENABLE_HIERARCHICAL -UVPIC_ENABLE_TEAM_REDUCTION -UVPIC_ENABLE_VECTORIZATION -UVPIC_ENABLE_ACCUMULATORS``, or use a new build directory.

Automatic choices
-----------------

For options left at `AUTO`, VPIC chooses the following based on the Kokkos backend.  `VPIC_SORTER=AUTO` is `PREALLOC` on every backend.

.. list-table::
   :header-rows: 1

   * - Backend
     - Hierarchical
     - Team reduction
     - Vectorization
     - Accumulators
     - Sort order
   * - CUDA
     - OFF
     - OFF
     - OFF
     - OFF
     - tiled, 4 particles at a time
   * - HIP
     - OFF
     - OFF
     - OFF
     - OFF
     - strided
   * - Other GPU backends
     - ON
     - ON
     - OFF
     - OFF
     - strided
   * - CPU (OpenMP, Serial)
     - ON
     - ON
     - ON
     - ON
     - standard

The automatic sort order is chosen by device type first (strided on any GPU, standard on CPUs), then refined for specific backends where testing showed something better (tiled on CUDA).  The choices for SYCL and OpenMPTarget have not been tested.

The choices are made in `CMakeLists.txt`.  If CMake's view of the Kokkos backend differs from the one the code is compiled for, the build and every run print a warning, since the settings would then be meant for different hardware.

Performance Guidance
********************

The defaults above are a good starting point on most hardware.  The suggestions below come from testing a range of CPUs and GPUs on LANL's Darwin testbed cluster in 2026.  They are worth checking for production runs, but the best settings can depend on the simulation.  The particle sort interval in particular can matter a great deal, but the optimum depends more on the simulation than the hardware.

Compilers
---------

On x86 CPUs and on NVIDIA Grace, Clang usually builds a noticeably faster VPIC than GCC (often 20-40%).  GCC remains the most tested choice.  If you switch compilers, run the CTest suite and compare a short run's energy diagnostics against a GCC build before trusting the results.

* The Intel compilers enable fast floating point math by default.  Add ``-fp-model=precise`` unless you have checked that fast math is acceptable for your problem.
* NVHPC builds of VPIC are much slower on CPUs than GCC or Clang builds.

Running on CPUs
---------------

Use one MPI rank per physical core.  On CPUs with hyperthreading, also give each rank its core's second hardware thread and run two threads per rank::

    srun -n <cores> -c 2 --cpu-bind=cores ./MyDeck.Linux --tpp 2

Here ``-c 2`` (``--cpus-per-task``) reserves two hardware threads for each rank and ``--cpu-bind=cores`` keeps them on one core, so each rank gets a whole core and both of its hardware threads.  Whether ``-c`` counts hardware threads or cores depends on the site's Slurm configuration, so check how it is set up on your machine.

Avoid one rank per hardware thread, which can be several times slower, and avoid packing many threads into a few ranks.  On CPUs without hyperthreading, one rank per core without ``--tpp`` is a good default.  VPIC supports at most 64 threads per rank.

The automatic optimization settings are well suited to CPUs; turning the options off can cost a factor of two or more.  The sorter (`VPIC_SORTER`) made only a few percent difference on CPUs.

Running on GPUs
---------------

Use one MPI rank per GPU (per GCD on AMD MI250 and similar parts), and have Kokkos assign devices by rank::

    srun -n <gpus> ./MyDeck.Linux --kokkos-map-device-id-by=mpi_rank

The automatic settings turn the optimization options off on NVIDIA and AMD GPUs and choose the sort order for the vendor.  Hierarchical parallelism and team reduction rarely help on GPUs, but each option can be tried on its own while the rest stay automatic.

* The sort order matters more than any other optimization options on GPUs, and the best one can vary between GPU generations.  Use `VPIC_SORT_ORDER` and `VPIC_SORT_TILE_SIZE` to compare them.  `STANDARD` is much slower on GPUs.  On some GPUs, hierarchical parallelism with `TILED_STRIDED` is substantially faster than the default, but that order needs scratch memory proportional to the number of cells times the particle count of the most crowded cell; use it only when there is plenty of GPU memory to spare.
* Team reduction and the sort order interact.  Team reduction can only combine current writes when the particles a team is processing are in the same cell, so how well it works depends on how the particles are ordered, and the best sort order with team reduction can differ from the best without it and from one GPU to another.  When trying `VPIC_ENABLE_TEAM_REDUCTION=ON` on a GPU, also try different values of `VPIC_SORT_ORDER`; with the automatic sort order it can be much slower than the default.
* `VPIC_ENABLE_GPU_AWARE_MPI` lets MPI send field data directly from GPU memory.  It requires an MPI built with support for your GPUs (for AMD GPUs, UCX built with ROCm), and the gain is usually small because particle exchange is still staged through the host.

GPU nodes with more than one CPU socket
---------------------------------------

On the less common GPU nodes whose GPUs are attached to different CPU sockets, bind each rank to the socket its GPU is attached to.  The scheduler's default placement and Kokkos's rank-order GPU assignment don't know about each other: Slurm, for example, alternates ranks between sockets while Kokkos gives rank *n* GPU *n*, so about half the ranks drive a GPU on the other socket, which can slow the run noticeably.

* Where Slurm manages the GPUs (they appear as GRES), ``srun --gpus-per-task=1`` gives each rank one GPU on its own socket.  Avoid ``--gpu-bind=closest``, which shows each rank every GPU on its socket and can leave ranks sharing a GPU.
* Otherwise, give each rank an explicit CPU mask on its GPU's socket, for example with ``srun --cpu-bind=mask_cpu:...``.  ``nvidia-smi topo -m`` or ``rocm-smi --showtoponuma`` shows which NUMA node each GPU is on.
