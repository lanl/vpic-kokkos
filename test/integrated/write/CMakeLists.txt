# Deterministic binary and optional HDF5 writer verification.
find_package(Python3 REQUIRED COMPONENTS Interpreter)

# Use the shared launcher configuration established before test registration.
function(vpic_add_writer_test name target ranks verifier mode)
  set(output_dir "${CMAKE_CURRENT_BINARY_DIR}/${name}")
  file(MAKE_DIRECTORY "${output_dir}")
  add_test(
    NAME ${name}
    COMMAND "${CMAKE_COMMAND}"
      "-DMPIEXEC_EXECUTABLE=${MPIEXEC_EXECUTABLE}"
      "-DMPIEXEC_NUMPROC_FLAG=${MPIEXEC_NUMPROC_FLAG}"
      "-DMPI_RANKS=${ranks}"
      "-DMPIEXEC_PREFLAGS=${VPIC_TEST_MPI_PREFLAGS}"
      "-DMPIEXEC_POSTFLAGS=${MPIEXEC_POSTFLAGS}"
      "-DTEST_EXEC=$<TARGET_FILE:${target}>"
      "-DVERIFY=${Python3_EXECUTABLE}"
      "-DVERIFY_SCRIPT=${CMAKE_CURRENT_SOURCE_DIR}/${verifier}"
      "-DVERIFY_ARGS=--mode;${mode}"
      -P "${CMAKE_SOURCE_DIR}/cmake/run_and_verify_mpi.cmake"
    WORKING_DIRECTORY "${output_dir}"
  )
  set_tests_properties(${name} PROPERTIES PROCESSORS ${ranks} TIMEOUT 300)
endfunction()

add_test(NAME vpic_io_particle_association_oracle
  COMMAND "${Python3_EXECUTABLE}" -S "${CMAKE_CURRENT_SOURCE_DIR}/common/test_particle_associations.py")
set_tests_properties(vpic_io_particle_association_oracle PROPERTIES LABELS "io;correctness")

add_subdirectory(binary)

if(VPIC_ENABLE_HDF5)
  # h5py supplies the independent HDF5 reader (and itself depends on NumPy).
  # Fail at configure time rather than discovering a hidden dependency in CTest.
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import h5py"
    RESULT_VARIABLE vpic_io_h5py_status
    ERROR_VARIABLE vpic_io_h5py_error
  )
  if(NOT vpic_io_h5py_status STREQUAL "0")
    message(FATAL_ERROR
      "HDF5 writer verification requires h5py in ${Python3_EXECUTABLE}. "
      "Select an interpreter with h5py using -DPython3_EXECUTABLE=... "
      "or disable HDF5 for this test build. Import error: ${vpic_io_h5py_error}")
  endif()
  add_subdirectory(hdf5)
endif()
