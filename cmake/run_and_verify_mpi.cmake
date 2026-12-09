# MPI writer tests require a successful independent readback, not just a launch.
if(NOT VERIFY OR NOT EXISTS "${VERIFY}" OR NOT EXISTS "${VERIFY_SCRIPT}")
  message(FATAL_ERROR "Writer verification unavailable: interpreter='${VERIFY}', script='${VERIFY_SCRIPT}'")
endif()

# A prior failed run may have left valid-looking files at deterministic paths.
# Keep failures for debugging, but never let a retry read their output.
string(RANDOM LENGTH 12 ALPHABET 0123456789abcdef nonce)
set(run_dir "${CMAKE_CURRENT_BINARY_DIR}/run-${nonce}")
file(MAKE_DIRECTORY "${run_dir}")
message(STATUS "Writer test output: ${run_dir}")

execute_process(
  COMMAND "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} "${MPI_RANKS}" ${MPIEXEC_PREFLAGS}
          "${TEST_EXEC}" ${MPIEXEC_POSTFLAGS}
  WORKING_DIRECTORY "${run_dir}"
  RESULT_VARIABLE deck_result
  OUTPUT_VARIABLE deck_output
  ERROR_VARIABLE deck_error
)
if(NOT deck_result STREQUAL "0")
  message(FATAL_ERROR "Deck execution failed (Exit: ${deck_result}):\nSTDOUT: ${deck_output}\nSTDERR: ${deck_error}")
endif()

execute_process(
  COMMAND "${VERIFY}" "${VERIFY_SCRIPT}" ${VERIFY_ARGS}
  WORKING_DIRECTORY "${run_dir}"
  RESULT_VARIABLE verify_result
  OUTPUT_VARIABLE verify_output
  ERROR_VARIABLE verify_error
)
message("${verify_output}")
if(NOT verify_result STREQUAL "0")
  message(FATAL_ERROR "Verification failed (Exit: ${verify_result}):\n${verify_error}")
endif()

file(REMOVE_RECURSE "${run_dir}")
