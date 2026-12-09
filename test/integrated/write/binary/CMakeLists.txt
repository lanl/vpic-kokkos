# Binary writer verification uses only the Python standard library.
build_a_vpic(test_io_binary_single ${CMAKE_CURRENT_SOURCE_DIR}/write_correctness.cxx)
build_a_vpic(test_io_binary_4rank ${CMAKE_CURRENT_SOURCE_DIR}/write_correctness_4rank.cxx)

vpic_add_writer_test(vpic_io_binary_single test_io_binary_single 1 verify_binary.py single)
vpic_add_writer_test(vpic_io_binary_4rank test_io_binary_4rank 4 verify_binary.py 4rank)
set_tests_properties(vpic_io_binary_single PROPERTIES LABELS "io;binary;correctness")
set_tests_properties(vpic_io_binary_4rank PROPERTIES
  LABELS "io;binary;correctness;multirank" TIMEOUT 600)

install(FILES write_correctness.cxx write_correctness_4rank.cxx verify_binary.py
  DESTINATION share/vpic/tests/io/binary COMPONENT tests)
install(FILES ../common/verify_utils.py
  DESTINATION share/vpic/tests/io/common COMPONENT tests)
