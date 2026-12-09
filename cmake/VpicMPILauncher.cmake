# Share FindMPI's launcher and flags across all tests, including I/O tests.
# Keep user/cache settings intact; optional flags are local to this configure.
include_guard(GLOBAL)

if(NOT MPIEXEC_EXECUTABLE)
  message(FATAL_ERROR "MPI tests require an MPI launcher, but FindMPI found none.")
endif()

set(VPIC_TEST_MPI_PREFLAGS ${MPIEXEC_PREFLAGS})

# Identify the selected launcher, not the linked MPI library or an unrelated
# ompi_info on PATH. An Open MPI application launched with srun must not receive
# Open MPI launcher flags. This queries a version only; it never starts a job.
get_filename_component(_vpic_launcher_name "${MPIEXEC_EXECUTABLE}" NAME)
if(_vpic_launcher_name MATCHES "^(mpiexec|mpirun|orterun)([.-].*)?$")
  execute_process(
    COMMAND "${MPIEXEC_EXECUTABLE}" --version
    RESULT_VARIABLE _vpic_launcher_result
    OUTPUT_VARIABLE _vpic_launcher_stdout
    ERROR_VARIABLE _vpic_launcher_stderr
    TIMEOUT 5)
  # Debian/Ubuntu alternatives resolve to mpirun.openmpi. Some Open MPI 5
  # packages cannot print --version because PRRTE help files are missing;
  # neither a successful exit nor a normal version banner is guaranteed.
  get_filename_component(_vpic_launcher_realpath "${MPIEXEC_EXECUTABLE}" REALPATH)
  get_filename_component(_vpic_launcher_realname "${_vpic_launcher_realpath}" NAME)
  set(_vpic_launcher_output "${_vpic_launcher_stdout}\n${_vpic_launcher_stderr}")
  if(_vpic_launcher_realname MATCHES "^(mpirun|mpiexec)\\.openmpi$|^orterun$|^prterun$" OR
      _vpic_launcher_output MATCHES "Open MPI|OpenRTE|PRRTE|help-prte-[A-Za-z0-9_-]+\\.txt")
    if(NOT "--oversubscribe" IN_LIST VPIC_TEST_MPI_PREFLAGS AND
        NOT "--nooversubscribe" IN_LIST VPIC_TEST_MPI_PREFLAGS)
      list(APPEND VPIC_TEST_MPI_PREFLAGS --oversubscribe)
    endif()
  endif()
endif()

message(STATUS "VPIC test MPI launcher: ${MPIEXEC_EXECUTABLE}")
message(STATUS "VPIC test MPI process-count flag: ${MPIEXEC_NUMPROC_FLAG}")
message(STATUS "VPIC test MPI pre-flags: ${VPIC_TEST_MPI_PREFLAGS}")
message(STATUS "VPIC test MPI post-flags: ${MPIEXEC_POSTFLAGS}")
