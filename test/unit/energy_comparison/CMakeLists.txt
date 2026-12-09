LIST(APPEND TESTS weibel_driver)

list(APPEND gold_file "${CMAKE_CURRENT_SOURCE_DIR}/energies_gold")
add_definitions(-DGOLD_ENERGY_FILE="${gold_file}")

foreach (test ${TESTS})
    add_executable(${test} ./${test}.cc)
    target_link_libraries(${test} vpic Kokkos::kokkos)
    add_test(NAME ${test} COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1 ${VPIC_TEST_MPI_PREFLAGS} ./${test} ${MPIEXEC_POSTFLAGS})
endforeach(test)
