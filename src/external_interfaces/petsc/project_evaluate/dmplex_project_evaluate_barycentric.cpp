#ifdef NESO_PARTICLES_PETSC
#include <neso_particles/common_impl.hpp>
#include <neso_particles/external_interfaces/petsc/project_evaluate/dmplex_project_evaluate_barycentric.hpp>

namespace NESO::Particles::PetscInterface {

std::vector<VTK::UnstructuredCell>
DMPlexProjectEvaluateBarycentric::get_vtk_data(const std::string name) {
  const int cell_count = this->mesh->get_cell_count();
  const int ncomp = this->ncomp_active;
  const int nrow = this->cdc_project->nrow;
  const int stride = nrow * this->cdc_project->ncol;
  auto sycl_target = this->cdc_project->sycl_target;

  auto h_data =
      get_resource<BufferHost<REAL>, ResourceStackInterfaceBufferHost<REAL>>(
          sycl_target->resource_stack_map, ResourceStackKeyBufferHost<REAL>{},
          sycl_target);
  h_data->realloc_no_copy(cell_count * stride);

  sycl_target->queue
      .memcpy(h_data->ptr, this->cdc_project->device_ptr(),
              cell_count * stride * sizeof(REAL))
      .wait_and_throw();

  std::vector<VTK::UnstructuredCell> data =
      this->mesh->dmh->get_vtk_cell_data();
  for (int cellx = 0; cellx < cell_count; cellx++) {
    const int num_vertices = data.at(cellx).num_points;
    NESOASSERT((3 <= num_vertices) && (num_vertices <= 4),
               "Bad number of vertices.");

    for (int cx = 0; cx < ncomp; cx++) {
      data.at(cellx).point_data[name + "_" + std::to_string(cx)].reserve(
          num_vertices);
    }

    for (int vx = 0; vx < num_vertices; vx++) {
      for (int cx = 0; cx < ncomp; cx++) {
        const REAL v = h_data->ptr[cellx * stride + nrow * vx + cx];
        data.at(cellx).point_data[name + "_" + std::to_string(cx)].push_back(v);
      }
    }
  }

  restore_resource(sycl_target->resource_stack_map,
                   ResourceStackKeyBufferHost<REAL>{}, h_data);
  return data;
}

DMPlexProjectEvaluateBarycentric::DMPlexProjectEvaluateBarycentric(
    ExternalCommon::QuadraturePointMapperSharedPtr qpm,
    std::string function_space, int polynomial_order, const bool testing)
    : qpm(qpm), function_space(function_space),
      polynomial_order(polynomial_order) {

  std::map<std::string, std::pair<int, int>> map_allowed;
  map_allowed["Barycentric"] = {1, 1};

  NESOASSERT(this->qpm != nullptr, "QuadraturePointMapper is nullptr");
  NESOASSERT(map_allowed.count(function_space),
             "Only function space: " + function_space + " not recognised.");
  const int p_min = map_allowed.at(function_space).first;
  const int p_max = map_allowed.at(function_space).second;
  NESOASSERT(((p_min <= polynomial_order) && (polynomial_order <= p_max)),
             "Polynomial order " + std::to_string(polynomial_order) +
                 " outside of acceptable range [" + std::to_string(p_min) +
                 ", " + std::to_string(p_max) + "] for function space " +
                 function_space + ".");

  this->mesh = std::dynamic_pointer_cast<PetscInterface::DMPlexInterface>(
      this->qpm->domain->mesh);
  this->cell_count = this->qpm->domain->mesh->get_cell_count();
  this->sycl_target = this->qpm->sycl_target;
  NESOASSERT(this->mesh != nullptr,
             "Mesh is not descendent from PetscInterface::DMPlexInterface");
  NESOASSERT(this->mesh->get_ndim() == 2, "Only implemented for 2D domains.");

  this->setup_cell_dat_consts(testing);
  this->setup_matrices_qpm();
}

DMPlexProjectEvaluateBarycentric::DMPlexProjectEvaluateBarycentric(
    DMPlexInterfaceSharedPtr mesh, SYCLTargetSharedPtr sycl_target,
    std::string function_space, int polynomial_order)
    : qpm(nullptr), function_space(function_space),
      polynomial_order(polynomial_order) {
  std::map<std::string, std::pair<int, int>> map_allowed;
  map_allowed["Barycentric"] = {1, 1};
  NESOASSERT(map_allowed.count(function_space),
             "Only function space: " + function_space + " not recognised.");
  const int p_min = map_allowed.at(function_space).first;
  const int p_max = map_allowed.at(function_space).second;
  NESOASSERT(((p_min <= polynomial_order) && (polynomial_order <= p_max)),
             "Polynomial order " + std::to_string(polynomial_order) +
                 " outside of acceptable range [" + std::to_string(p_min) +
                 ", " + std::to_string(p_max) + "] for function space " +
                 function_space + ".");
  this->mesh = mesh;
  this->cell_count = this->mesh->get_cell_count();
  this->sycl_target = sycl_target;
  NESOASSERT(this->mesh != nullptr,
             "Mesh is not descendent from PetscInterface::DMPlexInterface");
  NESOASSERT(this->mesh->get_ndim() == 2, "Only implemented for 2D domains.");

  this->setup_cell_dat_consts(false);
}

DMPlexFunctionSharedPtr
DMPlexProjectEvaluateBarycentric::create_function(const int num_components) {

  return std::make_shared<DMPlexFunction>(
      this->mesh, this->sycl_target, this->mesh->get_ndim(),
      this->mesh->get_cell_count(), "Barycentric", this->polynomial_order,
      num_components, 0);
}

void DMPlexProjectEvaluateBarycentric::project(
    ParticleGroupSharedPtr particle_group, Sym<REAL> sym) {
  this->project_inner(particle_group, sym);
}

void DMPlexProjectEvaluateBarycentric::project(
    ParticleSubGroupSharedPtr particle_sub_group, Sym<REAL> sym) {
  this->project_inner(particle_sub_group, sym);
}

void DMPlexProjectEvaluateBarycentric::project(
    ParticleGroupSharedPtr particle_group, Sym<REAL> sym,
    const FunctionComponentMap function_component_map,
    DMPlexFunctionSharedPtr func) {
  this->project_initialise(func);
  this->project_contribute(particle_group, sym, function_component_map, func);
  this->project_finalise(func);
}

void DMPlexProjectEvaluateBarycentric::project(
    ParticleSubGroupSharedPtr particle_sub_group, Sym<REAL> sym,
    const FunctionComponentMap function_component_map,
    DMPlexFunctionSharedPtr func) {
  this->project_initialise(func);
  this->project_contribute(particle_sub_group, sym, function_component_map,
                           func);
  this->project_finalise(func);
}

void DMPlexProjectEvaluateBarycentric::project_initialise(
    DMPlexFunctionSharedPtr func) {
  func->fill(0.0);
}

void DMPlexProjectEvaluateBarycentric::project_contribute(
    ParticleGroupSharedPtr particle_group, Sym<REAL> sym,
    const FunctionComponentMap function_component_map,
    DMPlexFunctionSharedPtr func) {

  this->project_contribute_inner(particle_group, sym, function_component_map,
                                 func);
}

void DMPlexProjectEvaluateBarycentric::project_contribute(
    ParticleSubGroupSharedPtr particle_sub_group, Sym<REAL> sym,
    const FunctionComponentMap function_component_map,
    DMPlexFunctionSharedPtr func) {

  this->project_contribute_inner(particle_sub_group, sym,
                                 function_component_map, func);
}

void DMPlexProjectEvaluateBarycentric::project_finalise(
    DMPlexFunctionSharedPtr func) {

  const REAL *RESTRICT k_inverse_volumes = this->cdc_volumes->device_ptr();
  REAL *RESTRICT k_dofs = func->get_dofs_device_pointer();

  this->sycl_target->queue
      .parallel_for(
          sycl::range<1>(this->cell_count),
          [=](sycl::id<1> idx) { k_dofs[idx] *= k_inverse_volumes[idx]; })
      .wait_and_throw();
}

void DMPlexProjectEvaluateBarycentric::evaluate(
    ParticleGroupSharedPtr particle_group, Sym<REAL> sym) {

  this->evaluate_inner(particle_group, sym);
}

void DMPlexProjectEvaluateBarycentric::evaluate(
    ParticleSubGroupSharedPtr particle_sub_group, Sym<REAL> sym) {

  this->evaluate_inner(particle_sub_group, sym);
}

void DMPlexProjectEvaluateBarycentric::evaluate(
    ParticleGroupSharedPtr particle_group, Sym<REAL> sym,
    const FunctionComponentMap function_component_map,
    DMPlexFunctionSharedPtr func) {

  this->evaluate_inner(particle_group, sym, function_component_map, func);
}

void DMPlexProjectEvaluateBarycentric::evaluate(
    ParticleSubGroupSharedPtr particle_sub_group, Sym<REAL> sym,
    const FunctionComponentMap function_component_map,
    DMPlexFunctionSharedPtr func) {

  this->evaluate_inner(particle_sub_group, sym, function_component_map, func);
}

} // namespace NESO::Particles::PetscInterface
#endif
