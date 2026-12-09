# add the tests
set(MPI_NUM_RANKS 1)
set(ARGS "1 1")

list(APPEND DEFAULT_ARG_TESTS accel cyclo inbndj interpe) # outbndj)
list(APPEND ALL_TESTS ${DEFAULT_ARG_TESTS}) # pcomm)

foreach(test ${ALL_TESTS})
  build_a_vpic(${test} ${CMAKE_CURRENT_SOURCE_DIR}/${test}.deck)
endforeach()

foreach(test ${DEFAULT_ARG_TESTS})
  add_test(${test} ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1 ${VPIC_TEST_MPI_PREFLAGS} ${test} ${MPIEXEC_POSTFLAGS} ${ARGS})
endforeach()

# TODO: re-enable PCOM once MPI is ready
#add_test(pcomm ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 8 ${VPIC_TEST_MPI_PREFLAGS} pcomm ${MPIEXEC_POSTFLAGS} ${ARGS})
