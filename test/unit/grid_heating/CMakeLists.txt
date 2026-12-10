# One executable, two Catch test cases selected by tag; see the header of
# grid_heating.cc.  Each case is its own ctest, since only one can run per
# process.
set(MPI_NUMPROC 1)

add_executable(grid_heating ./grid_heating.cc)
target_link_libraries(grid_heating vpic Kokkos::kokkos)

foreach(variant symmetric asymmetric)
    set(test grid_heating_${variant})

    add_test(NAME ${test}
             COMMAND ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} ${MPI_NUMPROC}
                     ${MPIEXEC_PREFLAGS} ./grid_heating "[${variant}]"
                     --tpp 16)

    # OpenMPI binds a lone rank to one core, which would put all 16 threads
    # there
    set_tests_properties(${test} PROPERTIES
        ENVIRONMENT "OMPI_MCA_hwloc_base_binding_policy=none")
endforeach()
