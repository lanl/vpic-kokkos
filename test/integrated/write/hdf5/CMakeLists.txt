# Optional HDF5 writer verification. The parent checks for h5py.
build_a_vpic(test_io_hdf5_single ${CMAKE_CURRENT_SOURCE_DIR}/write_correctness.cxx)
build_a_vpic(test_io_hdf5_4rank ${CMAKE_CURRENT_SOURCE_DIR}/write_correctness_4rank.cxx)

vpic_add_writer_test(vpic_io_hdf5_single test_io_hdf5_single 1 verify_hdf5.py single)
vpic_add_writer_test(vpic_io_hdf5_4rank test_io_hdf5_4rank 4 verify_hdf5.py 4rank)
set_tests_properties(vpic_io_hdf5_single PROPERTIES LABELS "io;hdf5;correctness" TIMEOUT 300)
set_tests_properties(vpic_io_hdf5_4rank PROPERTIES LABELS "io;hdf5;correctness;parallel" TIMEOUT 300)
if(NOT HDF5_IS_PARALLEL OR VPIC_HDF5_SERIAL_ONLY)
  set_tests_properties(vpic_io_hdf5_4rank PROPERTIES DISABLED TRUE)
  message(STATUS "HDF5 4-rank test disabled (requires parallel HDF5)")
endif()

install(FILES write_correctness.cxx write_correctness_4rank.cxx verify_hdf5.py
  DESTINATION share/vpic/tests/io/hdf5 COMPONENT tests)
