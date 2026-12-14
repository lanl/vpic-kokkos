# Decomposition-invariance test for particle boundary communication. The
# 1-rank run writes a reference that the multi-rank runs compare against.

build_a_vpic(pcomm_invariance ${CMAKE_CURRENT_SOURCE_DIR}/pcomm_invariance.deck)
set(PCOMM_INV_REF ${CMAKE_CURRENT_BINARY_DIR}/pcomm_invariance_ref.bin)

add_test(NAME pcomm_invariance_1x1x1
  COMMAND ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} 1 ${MPIEXEC_PREFLAGS} ./pcomm_invariance ${MPIEXEC_POSTFLAGS} --ref ${PCOMM_INV_REF})
set_tests_properties(pcomm_invariance_1x1x1 PROPERTIES FIXTURES_SETUP pcomm_invariance_ref)

foreach(t 2 3)
  math(EXPR np "${t}*${t}*${t}")
  add_test(NAME pcomm_invariance_${t}x${t}x${t}
    COMMAND ${MPIEXEC} ${MPIEXEC_NUMPROC_FLAG} ${np} --oversubscribe ${MPIEXEC_PREFLAGS} ./pcomm_invariance ${MPIEXEC_POSTFLAGS} --ref ${PCOMM_INV_REF} --kokkos-num-threads=1 --kokkos-map-device-id-by=mpi_rank)
  set_tests_properties(pcomm_invariance_${t}x${t}x${t} PROPERTIES
    FIXTURES_REQUIRED pcomm_invariance_ref
    PASS_REGULAR_EXPRESSION ": pass"
    FAIL_REGULAR_EXPRESSION "FAIL")
endforeach()
