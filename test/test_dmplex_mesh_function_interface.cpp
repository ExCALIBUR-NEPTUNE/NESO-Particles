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

  ParticleSpec particle_spec{ParticleProp(Sym<REAL>("P"), ndim, true),
                             ParticleProp(Sym<REAL>("Q"), 1),
                             ParticleProp(Sym<REAL>("R"), 1),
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

  dm_smi->free();
  sycl_target->free();
  mesh->free();
  PETSCCHK(DMDestroy(&dm));
  PETSCCHK(PetscFinalize());
}

#endif
