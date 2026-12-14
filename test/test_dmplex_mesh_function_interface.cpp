#ifdef NESO_PARTICLES_PETSC
#include "include/test_neso_particles.hpp"
#include <neso_particles/external_interfaces/petsc/petsc_interface.hpp>

TEST(PETSc, dmplex_mesh_function_interface) {
  std::filesystem::path gmsh_filepath;
  GET_TEST_RESOURCE(gmsh_filepath, "gmsh/reference_all_types_square_0.2.msh");

  PETSCCHK(PetscInitializeNoArguments());
  DM dm;
  PETSCCHK(DMPlexCreateGmshFromFile(MPI_COMM_WORLD,
                                    gmsh_filepath.generic_string().c_str(),
                                    (PetscBool)1, &dm));
  PetscInterface::generic_distribute(&dm);

  auto mesh =
      std::make_shared<PetscInterface::DMPlexInterface>(dm, 0, MPI_COMM_WORLD);
  const int ndim = mesh->get_ndim();
  const int cell_count = mesh->get_cell_count();
  auto sycl_target =
      std::make_shared<SYCLTarget>(GPU_SELECTOR, mesh->get_comm());
  auto mapper =
      std::make_shared<PetscInterface::DMPlexLocalMapper>(sycl_target, mesh);
  auto domain = std::make_shared<Domain>(mesh, mapper);

  auto qpm = std::make_shared<ExternalCommon::QuadraturePointMapper>(
      sycl_target, domain);
  std::vector<std::vector<double>> positions;
  std::vector<int> cells;

  PetscInterface::uniform_within_dmplex_cells(mesh, 2, positions, cells);

  ParticleSpec particle_spec{
      ParticleProp(Sym<REAL>("P"), ndim, true), ParticleProp(Sym<REAL>("Q"), 1),
      ParticleProp(Sym<REAL>("Q4"), 4), ParticleProp(Sym<REAL>("R"), 1),
      ParticleProp(Sym<INT>("CELL_ID"), 1, true)};
  auto A = std::make_shared<ParticleGroup>(domain, particle_spec, sycl_target);

  const int npart_per_cell = 17;
  PetscInterface::uniform_within_dmplex_cells(mesh, npart_per_cell, positions,
                                              cells);
  const int N = cells.size();
  ParticleSet initial_distribution(N, particle_spec);

  for (int px = 0; px < N; px++) {
    for (int dimx = 0; dimx < ndim; dimx++) {
      initial_distribution[Sym<REAL>("P")][px][dimx] =
          positions.at(dimx).at(px);
    }
    initial_distribution[Sym<INT>("CELL_ID")][px][0] = cells.at(px);
    initial_distribution[Sym<REAL>("Q")][px][0] = cells.at(px) + 1.0;
  }
  A->add_particles_local(initial_distribution);

  std::map<PetscInt, std::vector<PetscInt>> boundary_groups;
  boundary_groups[0] = {100, 200, 300, 400, 500, 600};

  auto dm_smi = std::make_shared<PetscInterface::DMPlexSubMeshInterface>(
      sycl_target, mesh, boundary_groups);

  ASSERT_EQ(dm_smi->map_dimension_to_sub_meshes.count(2), 1);
  ASSERT_EQ(dm_smi->map_dimension_to_sub_meshes.count(1), 1);

  auto sub_mesh_volume = dm_smi->map_dimension_to_sub_meshes.at(2).at(0);
  auto sub_mesh_boundary = dm_smi->map_dimension_to_sub_meshes.at(1).at(0);

  ASSERT_EQ(sub_mesh_volume.label, 0);
  ASSERT_EQ(sub_mesh_boundary.label, 1);

  auto fs_volume_dg = dm_smi->get_function_space(sub_mesh_volume, "DG", 0);
  auto fs_volume_bary =
      dm_smi->get_function_space(sub_mesh_volume, "Barycentric", 1);
  auto fs_boundary_dg = dm_smi->get_function_space(sub_mesh_boundary, "DG", 0);
  auto fs_boundary_bary =
      dm_smi->get_function_space(sub_mesh_boundary, "Barycentric", 1);

  ASSERT_EQ(fs_volume_dg.sub_mesh, sub_mesh_volume);
  ASSERT_EQ(fs_volume_bary.sub_mesh, sub_mesh_volume);
  ASSERT_EQ(fs_volume_dg.label, 1);
  ASSERT_EQ(fs_volume_bary.label, 2);
  ASSERT_EQ(fs_volume_dg.order, 0);
  ASSERT_EQ(fs_volume_bary.order, 1);

  ASSERT_EQ(dm_smi->get_function_space_name(fs_volume_dg.label), "DG");
  ASSERT_EQ(dm_smi->get_function_space_name(fs_volume_bary.label),
            "Barycentric");
  ASSERT_EQ(dm_smi->get_function_space_name(fs_boundary_dg.label), "DG");
  ASSERT_EQ(dm_smi->get_function_space_name(fs_boundary_bary.label),
            "Barycentric");

  auto f_volume_dg0_2 = dm_smi->create_function(fs_volume_dg, 2);
  auto f_volume_b1_2 = dm_smi->create_function(fs_volume_bary, 2);

  ASSERT_EQ(f_volume_dg0_2->function_space, fs_volume_dg);
  ASSERT_EQ(f_volume_b1_2->function_space, fs_volume_bary);

  auto lcast = [](auto ptr) {
    return std::dynamic_pointer_cast<PetscInterface::DMPlexFunction>(ptr);
  };

  ASSERT_EQ(lcast(f_volume_dg0_2)->mesh, mesh);
  ASSERT_EQ(lcast(f_volume_b1_2)->mesh, mesh);
  ASSERT_EQ(lcast(f_volume_dg0_2)->polynomial_order, 0);
  ASSERT_EQ(lcast(f_volume_b1_2)->polynomial_order, 1);
  ASSERT_EQ(lcast(f_volume_dg0_2)->num_components, 2);
  ASSERT_EQ(lcast(f_volume_b1_2)->num_components, 2);

  std::vector<INT> cells_local(cell_count);
  mesh->dmh->get_cell_petsc_indices(cells_local);
  ASSERT_EQ(lcast(f_volume_dg0_2)->cells_local, cells_local);
  ASSERT_EQ(lcast(f_volume_b1_2)->cells_local, cells_local);

  particle_loop(
      A,
      [=](auto CELL_INFO_NPART, auto INDEX, auto Q4) {
        for (int dx = 0; dx < 4; dx++) {
          Q4.at(dx) =
              dx * INDEX.cell / static_cast<REAL>(CELL_INFO_NPART.npart_cell);
        }
      },
      Access::read(CellInfoNPart{}), Access::read(ParticleLoopIndex{}),
      Access::write(Sym<REAL>("Q4")))
      ->execute();

  dm_smi->function_project(A, Sym<REAL>("Q4"), FunctionComponentMap(2, 0, 2),
                           f_volume_dg0_2);

  dm_smi->free();
  sycl_target->free();
  mesh->free();
  PETSCCHK(DMDestroy(&dm));
  PETSCCHK(PetscFinalize());
}

#endif
