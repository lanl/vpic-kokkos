Testing
=======

Running the tests
*****************

Configure with ``-DENABLE_TESTS=ON`` (the files in ``arch/`` already do; the old ``ENABLE_UNIT_TESTS`` and ``ENABLE_INTEGRATED_TESTS`` still work but are deprecated), build, and run ``make test`` from the build directory.  ``make test`` does not show why a test failed; rerun with ``ctest --output-on-failure`` (add ``-R <name>`` for just that test) to see its output.  Each test takes a few seconds except ``perform_2stage_compile``, which compiles a deck and can take about a minute with nvcc.  If a run hangs, each test fails after 120 s; change this with ``-DVPIC_TEST_TIMEOUT=<seconds>``.

Every test is labeled, so you can run a subset with ``ctest -L <label>`` or skip one with ``ctest -LE <label>``:

- ``kernels``: single components (sorting, charge and hydro deposition, RNG, v4) checked directly; quick.
- ``communication``: field and particle exchange between ranks.
- ``physics``: short simulations checked against exact results or a gold file, including the Weibel instability.
- ``runs``: simulations, restarts and the 2-stage compile, which only have to run to completion.
- ``serial``, ``mpi`` and ``threads``: one rank, several ranks, or several Kokkos host threads per rank.

``ctest -j N`` is safe: each test tells ctest how many cores it uses (ranks times threads), so ``N`` should be the number of cores you have.  Tests with host threads are only added when Kokkos has the OpenMP or Threads backend.

With Open MPI, the tests pass ``--oversubscribe``, because inside a Slurm allocation Open MPI allows only as many ranks as the allocation has tasks, so ``srun -N1 ctest`` would otherwise give it one.  Other MPI implementations may need an allocation with enough tasks for 27 ranks.  Depending on where you're testing, you may want to exclude the multi-rank tests with ``ctest -LE mpi`` (or just ignore their results).

On GPUs, current deposition uses atomic adds, so the rounding, and hence the results, differ slightly from run to run.  The tests are written to pass despite this, but a test that fails only occasionally on a GPU is worth reporting.

Writing tests
*************

If you are developing a feature and want it to exist somewhere other than your branch that no one will ever see, a test or two will greatly help your PR.  The tests are in ``test/``, one directory per group, and each group is also a ctest label (see `Running the tests`_):

- ``test/kernels``: single components checked directly against a reference, e.g. ``rho_p`` and ``hydro_p`` against a double-precision sum of the same contributions.
- ``test/communication``: field and particle exchange across rank decompositions.
- ``test/physics``: short simulations checked against exact results or a gold file.
- ``test/runs``: decks that only have to run to completion, restarts, and the 2-stage compile.

The ``rng`` and ``v4`` tests stay next to their sources in ``src/util``, since those components may not stay in the Kokkos version for long.

Adding a test
-------------

Register tests with ``vpic_add_test`` from ``cmake/VpicTesting.cmake`` rather than ``add_test``::

    vpic_add_test(NAME simple_np2_t2 NP 2 THREADS 2 COMMAND simple)

``COMMAND`` is a target (from ``add_executable`` or ``build_a_vpic``) or a path, followed by its arguments.  The helper builds the ``mpiexec`` line, adds ``--oversubscribe`` and ``--bind-to none`` for Open MPI, passes ``--kokkos-num-threads``, and sets the labels, the processor count used by ``ctest -j``, and the timeout.  Tests with ``THREADS`` greater than 1 are skipped when Kokkos has no threaded host backend.  Each test runs in its own directory, ``run/<name>`` in the group's build directory, so tests that write files with the same names do not collide under ``ctest -j``; tests that must share files, like a checkpoint and its restart, pass the same ``WORKING_DIRECTORY`` and are ordered with ctest fixtures.

Keep tests short, or build infrastructure for longer tests that don't run often.  The tests must also fail when the code is wrong: check that a small deliberate error (e.g. scaling a term by 1+1e-5) makes it fail.

Weibel tests and gold files
---------------------------

``test/physics`` has two Weibel instability tests, each with its own gold file of energies:

- ``weibel_legacy`` (``energies_gold``) is the original test, kept unchanged because it has caught many problems in the past that other tests missed.  Each rank loads its own particles, so it only matches its gold file on one rank.
- ``weibel_driver`` (``energies_gold_driver``) loads the same particles at any decomposition, so it is also run at 2 and 4 ranks, 4 threads, and 2 ranks by 2 threads.  It compares the field and particle energies over steps 50-99 and the growth rate of the magnetic energy over steps 60-159.

The comparison stops before the instability saturates, around step 150.  After that the run is chaotic, and on GPUs the run-to-run variation from atomic current deposition grows until runs no longer match the gold file or each other.

The Weibel tests are regression tests, not correctness tests.  If changes to the physics are intended, the gold files will need to be regenerated.
