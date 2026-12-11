#ifndef _NESO_PARTICLES_DMPLEX_MESH_FUNCTION_INTERFACE_HPP_
#define _NESO_PARTICLES_DMPLEX_MESH_FUNCTION_INTERFACE_HPP_

#include "../../mesh_interface/mesh_function_interface.hpp"
#include "boundary_interaction/boundary_interaction_2d.hpp"
#include "boundary_interaction/boundary_interaction_3d.hpp"
#include "project_evaluate/dmplex_function.hpp"
#include "project_evaluate/dmplex_project_evaluate_barycentric.hpp"
#include "project_evaluate/dmplex_project_evaluate_base.hpp"
#include "project_evaluate/dmplex_project_evaluate_dg.hpp"

#include <map>
#include <memory>
#include <optional>

namespace NESO::Particles::PetscInterface {

/**
 * SubMeshInterface for DMPlex meshes.
 *
 * @ingroup external_interfaces_petsc_dmplex_mesh_interface
 */
class DMPlexSubMeshInterface : public SubMeshInterface {
protected:
  DMPlexInterfaceSharedPtr mesh;
  SYCLTargetSharedPtr sycl_target;
  std::shared_ptr<BoundaryInteraction2D> boundary_interaction_2d;
  std::shared_ptr<BoundaryInteraction3D> boundary_interaction_3d;
  BoundaryInteractionCommon *boundary_interaction_common;
  int ndim;
  std::map<SubMesh, int> map_sub_mesh_to_dimension;

  std::map<std::string, int> map_function_space_to_label = {{"DG", 1},
                                                            {"Barycentric", 2}};
  std::map<int, std::string> map_label_to_function_space = {
      {1, "DG"},
      {2, "Barycentric"},
  };

  std::map<FunctionSpace, std::shared_ptr<DMPlexProjectEvaluateBase>>
      map_function_space_to_impl;

  inline DMPlexFunctionSharedPtr cast(FunctionSharedPtr ptr) {
    DMPlexFunctionSharedPtr c = std::dynamic_pointer_cast<DMPlexFunction>(ptr);
    NESOASSERT(
        c != nullptr,
        "Bad pointer cast. Is the passed function actually a DMPlexFunction?");
    return c;
  }

  inline bool is_valid(const SubMesh &sub_mesh) {
    NESOASSERT(this->map_sub_mesh_to_dimension.count(sub_mesh),
               "Unknown SubMesh.");
    return true;
  }

  inline bool is_valid(const FunctionSpace &function_space) {
    NESOASSERT(this->map_label_to_function_space.count(function_space.label),
               "Unknown FunctionSpace.");
    this->is_valid_function_space_label(function_space.label);
    return true;
  }

  inline bool is_valid_function_space_name(const std::string name) {
    NESOASSERT(this->map_function_space_to_label.count(name),
               "Unknown FunctionSpace name: " + name);
    return true;
  }

  inline bool is_valid_function_space_label(const int label) {
    NESOASSERT(this->map_label_to_function_space.count(label),
               "Unknown FunctionSpace label:" + std::to_string(label));
    return true;
  }

  inline bool is_valid_backend_exists(const FunctionSpace &function_space) {
    NESOASSERT(this->map_function_space_to_impl.count(function_space),
               "No backend exists for the passed function.");
    return true;
  }

  inline bool is_boundary(const SubMesh &sub_mesh) {
    this->is_valid(sub_mesh);
    return this->map_sub_mesh_to_dimension[sub_mesh] == this->ndim - 1;
  }

  inline bool is_boundary(const FunctionSpace &function_space) {
    return this->is_boundary(function_space.sub_mesh);
  }

  inline bool is_boundary(const FunctionSharedPtr &func) {
    return this->is_boundary(func->function_space);
  }

  inline bool is_valid_function_component_map(
      const FunctionComponentMap &function_component_map) {

    NESOASSERT(function_component_map.is_constant_width(),
               "Passed FunctionComponentMap is not bijective.");
    NESOASSERT(function_component_map.source.start >= 0,
               "Passed FunctionComponentMap has a bad source start.");
    NESOASSERT(function_component_map.destination.start >= 0,
               "Passed FunctionComponentMap has a bad destination start.");
    return true;
  }

  inline void
  create_function_space_backend(const FunctionSpace &function_space) {
    if (!this->map_function_space_to_impl.count(function_space)) {

      const std::string name =
          this->get_function_space_name(function_space.label);
      this->is_valid_function_space_name(name);

      std::shared_ptr<DMPlexProjectEvaluateBase> p = nullptr;

      if (name == "DG") {
        p = std::make_shared<DMPlexProjectEvaluateDG>(
            this->mesh, this->sycl_target, name, function_space.order);
      } else if (name == "Barycentric") {
        p = std::make_shared<DMPlexProjectEvaluateBarycentric>(
            this->mesh, this->sycl_target, name, function_space.order);
      } else {
        NESOASSERT(false, "Error not implemented.");
      }

      NESOASSERT(p != nullptr, "Failure to create implementation.");
      this->map_function_space_to_impl[function_space] = p;
    }
  }

public:
  virtual ~DMPlexSubMeshInterface() = default;

  /// Map from dimensions to SubGroups
  std::map<PetscInt, std::map<PetscInt, SubMesh>> map_dimension_to_sub_meshes;

  /**
   * Create a mesh function interface on a DMPlex mesh.
   *
   * @param sycl_target Compute device for functions created on this mesh.
   * @param mesh DMPlex mesh object.
   * @param boundary_groups Boundary groups, e.g. map from integer labels to
   * DMPlex labels that form the group.
   * @param tol Tolerance for boundary intersections, default 0.0.
   */
  DMPlexSubMeshInterface(
      SYCLTargetSharedPtr sycl_target, DMPlexInterfaceSharedPtr mesh,
      std::map<PetscInt, std::vector<PetscInt>> &boundary_groups,
      const REAL tol = 0.0,
      std::optional<Sym<REAL>> previous_position_sym = std::nullopt) {

    this->mesh = mesh;
    this->sycl_target = sycl_target;
    this->ndim = mesh->get_ndim();
    NESOASSERT((ndim == 2) || (ndim == 3), "Unknown number of dimensions.");

    if (this->ndim == 2) {
      this->boundary_interaction_2d = std::make_shared<BoundaryInteraction2D>(
          sycl_target, mesh, boundary_groups, tol, previous_position_sym);
      this->boundary_interaction_common =
          std::dynamic_pointer_cast<BoundaryInteractionCommon>(
              this->boundary_interaction_2d)
              .get();
    } else {
      this->boundary_interaction_3d = std::make_shared<BoundaryInteraction3D>(
          sycl_target, mesh, boundary_groups, tol, previous_position_sym);
      this->boundary_interaction_common =
          std::dynamic_pointer_cast<BoundaryInteractionCommon>(
              this->boundary_interaction_3d)
              .get();
    }

    SubMesh interior_sub_mesh;
    interior_sub_mesh.label = 0;
    this->map_dimension_to_sub_meshes[this->ndim][0] = interior_sub_mesh;
    this->map_sub_mesh_to_dimension[interior_sub_mesh] = this->ndim;

    for (auto &bx : boundary_groups) {
      SubMesh boundary_sub_mesh;
      boundary_sub_mesh.label = bx.first;
      this->map_dimension_to_sub_meshes[this->ndim - 1][bx.first] =
          boundary_sub_mesh;
      this->map_sub_mesh_to_dimension[boundary_sub_mesh] = this->ndim - 1;
    }
  }

  virtual FunctionSpace get_function_space(const SubMesh &sub_mesh,
                                           const std::string name,
                                           const int order) override {

    this->is_valid(sub_mesh);
    this->is_valid_function_space_name(name);
    return {sub_mesh, this->map_function_space_to_label.at(name), order};
  }

  virtual std::string get_function_space_name(const int label) override {
    this->is_valid_function_space_label(label);
    return this->map_label_to_function_space.at(label);
  }

  virtual void
  pre_integration(std::shared_ptr<ParticleGroup> particles) override {
    return this->boundary_interaction_common->pre_integration(particles);
  }
  virtual void
  pre_integration(std::shared_ptr<ParticleSubGroup> particles) override {
    return this->boundary_interaction_common->pre_integration(particles);
  }

protected:
  template <typename GROUP>
  [[nodiscard]] inline std::map<SubMesh, ParticleSubGroupSharedPtr>
  post_integration_inner(std::shared_ptr<GROUP> particles) {
    auto groups =
        this->boundary_interaction_common->post_integration(particles);
    std::map<SubMesh, ParticleSubGroupSharedPtr> o;
    for (auto &gx : groups) {
      o[SubMesh{gx.first}] = gx.second;
    }
    return o;
  }

public:
  [[nodiscard]] virtual std::map<SubMesh, ParticleSubGroupSharedPtr>
  post_integration(std::shared_ptr<ParticleGroup> particles) override {
    return this->post_integration_inner(particles);
  }
  [[nodiscard]] virtual std::map<SubMesh, ParticleSubGroupSharedPtr>
  post_integration(std::shared_ptr<ParticleSubGroup> particles) override {
    return this->post_integration_inner(particles);
  }

protected:
  template <typename GROUP>
  inline void
  function_project_inner(std::shared_ptr<GROUP> particle_sub_group,
                         Sym<REAL> sym,
                         const FunctionComponentMap function_component_map,
                         FunctionSharedPtr func) {

    this->function_project_initialise(func);
    this->function_project_contribute(particle_sub_group, sym,
                                      function_component_map, func);
    this->function_project_finalise(func);
  }

public:
  virtual void
  function_project(ParticleSubGroupSharedPtr particle_sub_group, Sym<REAL> sym,
                   const FunctionComponentMap function_component_map,
                   FunctionSharedPtr func) override {
    return this->function_project_inner(particle_sub_group, sym,
                                        function_component_map, func);
  }

  virtual void
  function_project(ParticleGroupSharedPtr particle_group, Sym<REAL> sym,
                   const FunctionComponentMap function_component_map,
                   FunctionSharedPtr func) override {
    return this->function_project_inner(particle_group, sym,
                                        function_component_map, func);
  }

  virtual void function_project_initialise(FunctionSharedPtr func) override {
    if (this->is_boundary(func)) {
      return this->boundary_interaction_common->function_project_initialise(
          this->cast(func));
    } else {
      const auto function_space = func->function_space;
      this->is_valid_backend_exists(function_space);
      auto p = this->map_function_space_to_impl.at(function_space);
      p->project_initialise(this->cast(func));
    }
  }

  virtual void
  function_project_contribute(ParticleSubGroupSharedPtr particle_sub_group,
                              Sym<REAL> sym,
                              const FunctionComponentMap function_component_map,
                              FunctionSharedPtr func) override {

    this->is_valid_function_component_map(function_component_map);

    if (this->is_boundary(func)) {
      NESOASSERT(function_component_map.source.get_width() == 1,
                 "Only implemented for one component.");

      const bool is_ephemeral = particle_sub_group->contains_ephemeral_dat(sym);

      return this->boundary_interaction_common->function_project_contribute(
          particle_sub_group, sym, function_component_map.source.start,
          is_ephemeral, this->cast(func));
    } else {
      const auto function_space = func->function_space;
      this->is_valid_backend_exists(function_space);
      auto p = this->map_function_space_to_impl.at(function_space);
      p->project_contribute(particle_sub_group, sym, function_component_map,
                            this->cast(func));
    }
  }

  virtual void
  function_project_contribute(ParticleGroupSharedPtr particle_group,
                              Sym<REAL> sym,
                              const FunctionComponentMap function_component_map,
                              FunctionSharedPtr func) override {

    this->is_valid_function_component_map(function_component_map);

    if (this->is_boundary(func)) {
      NESOASSERT(false, "Cannot project a ParticleGroup onto a boundary.");
    } else {
      const auto function_space = func->function_space;
      this->is_valid_backend_exists(function_space);
      auto p = this->map_function_space_to_impl.at(function_space);
      p->project_contribute(particle_group, sym, function_component_map,
                            this->cast(func));
    }
  }

  virtual void function_project_finalise(FunctionSharedPtr func) override {
    if (this->is_boundary(func)) {
      this->boundary_interaction_common->function_project_finalise(
          this->cast(func));
    } else {
      const auto function_space = func->function_space;
      this->is_valid_backend_exists(function_space);
      auto p = this->map_function_space_to_impl.at(function_space);
      p->project_finalise(this->cast(func));
    }
  }

  virtual void
  function_evaluate(ParticleSubGroupSharedPtr particle_sub_group, Sym<REAL> sym,
                    const FunctionComponentMap function_component_map,
                    FunctionSharedPtr func) override {

    if (this->is_boundary(func)) {
      NESOASSERT(function_component_map.source.get_width() == 1,
                 "Only implemented for one component.");

      const bool is_ephemeral = particle_sub_group->contains_ephemeral_dat(sym);
      this->boundary_interaction_common->function_evaluate(
          particle_sub_group, sym, function_component_map.source.start,
          is_ephemeral, this->cast(func));
    } else {
      const auto function_space = func->function_space;
      this->is_valid_backend_exists(function_space);
      auto p = this->map_function_space_to_impl.at(function_space);
      p->evaluate(particle_sub_group, sym, function_component_map,
                  this->cast(func));
    }
  }

  virtual void
  function_evaluate(ParticleGroupSharedPtr particle_group, Sym<REAL> sym,
                    const FunctionComponentMap function_component_map,
                    FunctionSharedPtr func) override {
    if (this->is_boundary(func)) {
      NESOASSERT(false, "Cannot project a ParticleGroup onto a boundary.");
    } else {
      const auto function_space = func->function_space;
      this->is_valid_backend_exists(function_space);
      auto p = this->map_function_space_to_impl.at(function_space);
      p->evaluate(particle_group, sym, function_component_map,
                  this->cast(func));
    }
  }

  virtual void free() override {
    if (this->boundary_interaction_common != nullptr) {
      this->boundary_interaction_common->free();
    }
  }

  /**
   * Create a function on a function space.
   *
   * @param function_space Function space on which to create a new function.
   * @param num_components Number of components the new function should have.
   * @returns New function object.
   */
  virtual FunctionSharedPtr create_function(const FunctionSpace &function_space,
                                            const int num_components) override {

    this->is_valid(function_space);
    if (this->is_boundary(function_space)) {
      auto p = this->boundary_interaction_common->create_function(
          function_space.sub_mesh.label,
          this->get_function_space_name(function_space.label),
          function_space.order, num_components);
      return std::dynamic_pointer_cast<Function>(p);
    } else {
      this->create_function_space_backend(function_space);
      auto p = this->map_function_space_to_impl.at(function_space)
                   ->create_function(num_components);
      return std::dynamic_pointer_cast<Function>(p);
    }
  }
};

} // namespace NESO::Particles::PetscInterface

#endif
