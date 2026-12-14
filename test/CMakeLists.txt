# No need should be inherited from neso-particles set(CMAKE_CXX_STANDARD 17)

# add_definitions(-DGPU_SELECTOR=0)

find_package(GTest QUIET)

if(NOT GTest_FOUND)
  include(FetchContent)
  FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/054a986a8513149e8374fc669a5fe40117ca6b41.zip
        DOWNLOAD_EXTRACT_TIMESTAMP
        FALSE)
  # For Windows: Prevent overriding the parent project's compiler/linker
  # settings
  set(gtest_force_shared_crt
      ON
      CACHE BOOL "" FORCE)
  FetchContent_MakeAvailable(googletest)
endif()

set(TEST_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(TEST_SRCS
    ${TEST_DIR}/test_benchmarks.cpp
    ${TEST_DIR}/test_algorithms_a.cpp
    ${TEST_DIR}/test_algorithms_b.cpp
    ${TEST_DIR}/test_algorithms_c.cpp
    ${TEST_DIR}/test_algorithms_dsmc.cpp
    ${TEST_DIR}/test_algorithms_dsmc_no_replacement.cpp
    ${TEST_DIR}/test_algorithms_dsmc_no_replacement_masked.cpp
    ${TEST_DIR}/test_algorithms_unseen_value_extractor.cpp
    ${TEST_DIR}/test_algorithms_nd_local_array_looping.cpp
    ${TEST_DIR}/test_algorithms_subdivision_cells.cpp
    ${TEST_DIR}/test_boundary_mesh_interface_a.cpp
    ${TEST_DIR}/test_boundary_pbc.cpp
    ${TEST_DIR}/test_boundary_truncation.cpp
    ${TEST_DIR}/test_boundary_reflection.cpp
    ${TEST_DIR}/test_buffers.cpp
    ${TEST_DIR}/test_cell_dat.cpp
    ${TEST_DIR}/test_cartesian_h_mesh.cpp
    ${TEST_DIR}/test_cartesian_h_mesh_collision_cells.cpp
    ${TEST_DIR}/test_cartesian_h_mesh_surface_functions.cpp
    ${TEST_DIR}/test_cartesian_h_mesh_surface_functions_integration.cpp
    ${TEST_DIR}/test_communication.cpp
    ${TEST_DIR}/test_copy_selector.cpp
    ${TEST_DIR}/test_device_functions.cpp
    ${TEST_DIR}/test_dmplex_helper_functions.cpp
    ${TEST_DIR}/test_dmplex_mesh_function_interface.cpp
    ${TEST_DIR}/test_ephemeral_dats.cpp
    ${TEST_DIR}/test_error_propagate.cpp
    ${TEST_DIR}/test_examples.cpp
    ${TEST_DIR}/test_examples_b.cpp
    ${TEST_DIR}/test_external_common.cpp
    ${TEST_DIR}/test_global_array.cpp
    ${TEST_DIR}/test_int_key_value_map.cpp
    ${TEST_DIR}/test_index_map.cpp
    ${TEST_DIR}/test_local_array.cpp
    ${TEST_DIR}/test_local_decomp_mesh.cpp
    ${TEST_DIR}/test_mesh_hierarchy.cpp
    ${TEST_DIR}/test_mesh_function_interface.cpp
    ${TEST_DIR}/test_parallel_initialisation.cpp
    ${TEST_DIR}/test_petsc_dsmc.cpp
    ${TEST_DIR}/test_petsc_interface.cpp
    ${TEST_DIR}/test_petsc_interface_3d.cpp
    ${TEST_DIR}/test_petsc_interface_from_plex.cpp
    ${TEST_DIR}/test_petsc_boundary_interface_a.cpp
    ${TEST_DIR}/test_petsc_boundary_interface_b.cpp
    ${TEST_DIR}/test_petsc_boundary_interface_c.cpp
    ${TEST_DIR}/test_petsc_boundary_interface_d.cpp
    ${TEST_DIR}/test_petsc_boundary_interface_surface_functions.cpp
    ${TEST_DIR}/test_petsc_project_evaluate.cpp
    ${TEST_DIR}/test_petsc_project_evaluate_3d.cpp
    ${TEST_DIR}/test_petsc_utility.cpp
    ${TEST_DIR}/test_particle_dat.cpp
    ${TEST_DIR}/test_packing_unpacking.cpp
    ${TEST_DIR}/test_particle_group_cell_move.cpp
    ${TEST_DIR}/test_particle_group.cpp
    ${TEST_DIR}/test_particle_group_b.cpp
    ${TEST_DIR}/test_particle_group_global_move.cpp
    ${TEST_DIR}/test_particle_group_hybrid_move.cpp
    ${TEST_DIR}/test_particle_group_local_move.cpp
    ${TEST_DIR}/test_particle_group_stencil_move.cpp
    ${TEST_DIR}/test_particle_h5part.cpp
    ${TEST_DIR}/test_particle_loop.cpp
    ${TEST_DIR}/test_particle_loop_cell_info.cpp
    ${TEST_DIR}/test_particle_loop_direct.cpp
    ${TEST_DIR}/test_particle_loop_iteration_set.cpp
    ${TEST_DIR}/test_particle_loop_local_array.cpp
    ${TEST_DIR}/test_particle_loop_local_memory.cpp
    ${TEST_DIR}/test_particle_loop_range_execute.cpp
    ${TEST_DIR}/test_particle_loop_reduction_a.cpp
    ${TEST_DIR}/test_particle_loop_rng.cpp
    ${TEST_DIR}/test_particle_loop_tuple_rng.cpp
    ${TEST_DIR}/test_particle_loop_rng_device_block.cpp
    ${TEST_DIR}/test_particle_loop_sym_vector.cpp
    ${TEST_DIR}/test_particle_mask.cpp
    ${TEST_DIR}/test_particle_pair_loop_a.cpp
    ${TEST_DIR}/test_particle_pair_loop_b.cpp
    ${TEST_DIR}/test_particle_pair_loop_c.cpp
    ${TEST_DIR}/test_particle_pair_loop_cell_dat_const.cpp
    ${TEST_DIR}/test_particle_pair_loop_products.cpp
    ${TEST_DIR}/test_particle_pair_loop_rng.cpp
    ${TEST_DIR}/test_particle_remover.cpp
    ${TEST_DIR}/test_particle_set.cpp
    ${TEST_DIR}/test_particle_set_device.cpp
    ${TEST_DIR}/test_particle_sub_group_a.cpp
    ${TEST_DIR}/test_particle_sub_group_b.cpp
    ${TEST_DIR}/test_particle_sub_group_c.cpp
    ${TEST_DIR}/test_particle_sub_group_d.cpp
    ${TEST_DIR}/test_particle_sub_group_e.cpp
    ${TEST_DIR}/test_particle_sub_group_f.cpp
    ${TEST_DIR}/test_particle_sub_group_g.cpp
    ${TEST_DIR}/test_particle_sub_group_h.cpp
    ${TEST_DIR}/test_particle_sub_group_i.cpp
    ${TEST_DIR}/test_particle_sub_group_partition_a.cpp
    ${TEST_DIR}/test_particle_sub_group_partition_b.cpp
    ${TEST_DIR}/test_particle_sub_group_partition_c.cpp
    ${TEST_DIR}/test_product_matrix.cpp
    ${TEST_DIR}/test_profiling.cpp
    ${TEST_DIR}/test_mask_array.cpp
    ${TEST_DIR}/test_nd_array.cpp
    ${TEST_DIR}/test_resource_stack.cpp
    ${TEST_DIR}/test_reduction_cellwise_bins.cpp
    ${TEST_DIR}/test_serial_container.cpp
    ${TEST_DIR}/test_selector_exclusive_scan.cpp
    ${TEST_DIR}/test_selector_a.cpp
    ${TEST_DIR}/test_standard_boundary_a.cpp
    ${TEST_DIR}/test_standard_boundary_b.cpp
    ${TEST_DIR}/test_sycl_target.cpp
    ${TEST_DIR}/test_tuple.cpp
    ${TEST_DIR}/test_utility.cpp
    ${TEST_DIR}/test_vtk.cpp)

# Check that the files added above are not missing any files in the test
# directory.
set(TEST_SRCS_IGNORE ${TEST_DIR}/main.cpp)
check_added_file_list(${CMAKE_CURRENT_SOURCE_DIR} cpp "${TEST_SRCS}"
                      "${TEST_SRCS_IGNORE}")

set(EXECUTABLE testNESOParticles)
set(TEST_MAIN ${CMAKE_CURRENT_SOURCE_DIR}/main.cpp)
# Build the tests individually
include(GoogleTest)
# Add a a target so we can build all the tests "make tests"
add_custom_target(tests)
foreach(TEST ${TEST_SRCS})
  get_filename_component(TEST_NAME ${TEST} NAME_WLE)
  message(STATUS "Found test - ${TEST_NAME}")
  set(TEST_LIST ${TEST_LIST} ${TEST})

  set(TEST_SOURCES ${TEST_MAIN} ${TEST})
  add_executable(${TEST_NAME} ${TEST_SOURCES})
  target_link_libraries(${TEST_NAME} PRIVATE NESO-Particles GTest::gtest)
  target_compile_definitions(${TEST_NAME} PRIVATE GPU_SELECTOR=0)
  target_compile_definitions(${TEST_NAME}
                             PRIVATE NESO_PARTICLES_TEST_COMPILATION)
  target_compile_definitions(
    ${TEST_NAME} PRIVATE CMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX})
  if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    target_compile_definitions(${TEST_NAME}
                               PRIVATE NESO_PARTICLES_SINGLE_COMPILED_LOOP)
  endif()
  target_compile_options(${TEST_NAME} PRIVATE "-Wpedantic;-Wall;-Wextra")
  # exclude from all so indiviual tests aren't built for install
  set_target_properties(${TEST_NAME} PROPERTIES EXCLUDE_FROM_ALL TRUE)
  # Make usre the dummy target depends on each tests
  add_dependencies(tests ${TEST_NAME})
  add_sycl_to_target(TARGET ${TEST_NAME} SOURCES ${TEST_SOURCES})
  gtest_add_tests(TARGET ${TEST_NAME})

  set_target_properties(
    ${TEST_NAME}
    PROPERTIES CXX_STANDARD ${CMAKE_CXX_STANDARD}
               CXX_STANDARD_REQUIRED ON
               CXX_EXTENSIONS OFF)

endforeach()

# Build a global test suite
add_executable(${EXECUTABLE} ${TEST_MAIN} ${TEST_LIST})

target_link_libraries(${EXECUTABLE} PRIVATE NESO-Particles GTest::gtest)
target_compile_definitions(${EXECUTABLE} PRIVATE GPU_SELECTOR=0)
target_compile_definitions(${EXECUTABLE}
                           PRIVATE NESO_PARTICLES_TEST_COMPILATION)
target_compile_definitions(${EXECUTABLE}
                           PRIVATE CMAKE_INSTALL_PREFIX=${CMAKE_INSTALL_PREFIX})
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  target_compile_definitions(${EXECUTABLE}
                             PRIVATE NESO_PARTICLES_SINGLE_COMPILED_LOOP)
endif()
target_compile_options(${EXECUTABLE} PRIVATE "-Wpedantic;-Wall;-Wextra")

set_target_properties(
  ${EXECUTABLE}
  PROPERTIES CXX_STANDARD ${CMAKE_CXX_STANDARD}
             CXX_STANDARD_REQUIRED ON
             CXX_EXTENSIONS OFF)

# define the test executable as a sycl target
add_sycl_to_target(TARGET ${EXECUTABLE} SOURCES ${TEST_MAIN} ${TEST_LIST})
gtest_add_tests(TARGET ${EXECUTABLE} SOURCES ${TEST_MAIN})

# install the combined test binary
install(TARGETS ${EXECUTABLE} DESTINATION bin)
