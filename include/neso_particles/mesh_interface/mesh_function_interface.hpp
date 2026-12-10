#ifndef _NESO_PARTICLES_MESH_INTERFACE_MESH_FUNCTION_INTERFACE_HPP_
#define _NESO_PARTICLES_MESH_INTERFACE_MESH_FUNCTION_INTERFACE_HPP_

#include "../particle_spec.hpp"
#include "../typedefs.hpp"
#include <map>
#include <memory>
#include <string>

/**
 * @defgroup mesh_function_interface Mesh Function Interface
 * @details The Mesh Function Interface (MFI) is a UFL inspired abstraction for
 * operations involving mesh regions and functions defined over portions of a
 * mesh.
 */

namespace NESO::Particles {

class ParticleGroup;
class ParticleSubGroup;
using ParticleGroupSharedPtr = std::shared_ptr<ParticleGroup>;
using ParticleSubGroupSharedPtr = std::shared_ptr<ParticleSubGroup>;

class SubMeshInterface;
class SubMesh;
class FunctionSpace;
class Function;
using SubMeshInterfaceSharedPtr = std::shared_ptr<SubMeshInterface>;
using FunctionSharedPtr = std::shared_ptr<Function>;

/**
 * Common context type that all downstream objects can inherit.
 */
class SubMeshInterfaceContext {};

/**
 * This type references a portion of mesh. This portion could be the entire mesh
 * or a sub set, e.g. one or more boundary regions.
 *
 * @ingroup mesh_function_interface
 */
class SubMesh {
protected:
  std::weak_ptr<SubMeshInterfaceContext> context;

public:
  /// The index of the region within the mesh.
  int label;

  ~SubMesh() = default;
  SubMesh() = default;

  /**
   * @param label Label for SubMesh.
   */
  SubMesh(const int label) : label(label) {}

  bool operator<(const SubMesh &sub_mesh) const {
    return this->label < sub_mesh.label;
  }
  bool operator==(const SubMesh &sub_mesh) const {
    return this->label == sub_mesh.label;
  }
};

/**
 * This type is a handle to a function space defined over a SubMesh.
 *
 * @ingroup mesh_function_interface
 */
class FunctionSpace {
protected:
  std::weak_ptr<SubMeshInterfaceContext> context;

public:
  /// The mesh region that the function space is defined on.
  SubMesh sub_mesh;
  /// The label of the function space.
  int label;
  /// The order, e.g. polynomial order, of the function space.
  int order;

  ~FunctionSpace() = default;
  FunctionSpace() = default;

  /**
   * @param sub_mesh SubMesh the FunctionSpace exists on.
   * @param label Integer label of the FunctionSpace family.
   * @param order Order of the function space.
   */
  FunctionSpace(const SubMesh sub_mesh, const int label, const int order)
      : sub_mesh(sub_mesh), label(label), order(order) {}

  bool operator<(const FunctionSpace &function_space) const {
    return (this->sub_mesh < function_space.sub_mesh) &&
           (this->label < function_space.label) &&
           (this->order < function_space.order);
  }
  bool operator==(const FunctionSpace &function_space) const {
    return (this->sub_mesh == function_space.sub_mesh) &&
           (this->label == function_space.label) &&
           (this->order == function_space.order);
  }
};

/**
 * Abstract handle for a function in a FunctionSpace.
 *
 * @ingroup mesh_function_interface
 */
class Function {
protected:
  std::weak_ptr<SubMeshInterfaceContext> context;

public:
  virtual ~Function() = default;
  Function() = default;

  /// The function space for this function.
  FunctionSpace function_space;
};

/**
 * Class to store a source range of components. i.e. values in the
 * range [start, end).
 *
 * @ingroup mesh_function_interface
 */
class FunctionComponentRange {
protected:
public:
  /// First component of range.
  int start{0};
  /// Last component plus one of range.
  int end{1};

  ~FunctionComponentRange() = default;

  /**
   * Default range is [0, 1).
   */
  FunctionComponentRange() : start(0), end(1) {}

  /**
   * Create a range [start, end).
   *
   * @param start First component.
   * @param end Last component plus one.
   */
  FunctionComponentRange(const int start, const int end)
      : start(start), end(end) {}
};

/**
 * Class to store a source range and a destination range. i.e. values will be
 * mapped from [source.start, source.end) to [destination.start,
 * destination.end).
 *
 * @ingroup mesh_function_interface
 */
class FunctionComponentMap {
protected:
public:
  /// Source range.
  FunctionComponentRange source;
  /// Destination range.
  FunctionComponentRange destination;

  ~FunctionComponentMap() = default;

  /**
   * Default constructor maps [0,1) to [0,1).
   */
  FunctionComponentMap() : source({0, 1}), destination({0, 1}) {}

  /**
   * Maps [i, i+1) to [i, i+1).
   *
   * @param i Component index for i.
   */
  FunctionComponentMap(const int i)
      : source({i, i + 1}), destination({i, i + 1}) {}

  /**
   * Maps [i, i+w) to [j, j+w).
   *
   * @param i Component index for i.
   * @param j Component index for j.
   * @param w Range width, default 1.
   */
  FunctionComponentMap(const int i, const int j, const int w = 1)
      : source({i, i + w}), destination({j, j + w}) {}

  /**
   * Maps source range to destination range.
   *
   * @param source Source range.
   * @param destination Destination range.
   */
  FunctionComponentMap(const FunctionComponentRange source,
                       const FunctionComponentRange destination)
      : source(source), destination(destination) {}
};

/**
 * This type wraps all the regions of the mesh that can be interfaced with in
 * some way by particles. e.g. the interior volume is a SubMesh and collections
 * of boundaries form SubMeshes.
 *
 * @ingroup mesh_function_interface
 */
class SubMeshInterface {
protected:
public:
  virtual ~SubMeshInterface() = default;

  /**
   * Get the FunctionSpace instance that correponds to the provided mesh and
   * family name. This method exists to convert names of function spaces to
   * integer labels.
   *
   * @param sub_mesh SubMesh on which the FunctionSpace is defined.
   * @param name Name of function space.
   * @param order Order, e.g. polynomial order, of the FunctionSpace.
   * @returns FunctionSpace object.
   */
  virtual FunctionSpace get_function_space(const SubMesh &sub_mesh,
                                           const std::string name,
                                           const int order) = 0;

  /**
   * Get the FunctionSpace name that corresponds to a FunctionSpace label.
   *
   * @param label Input label to retrieve name for.
   * @returns FunctionSpace name as string.
   */
  virtual std::string get_function_space_name(const int label) = 0;

  /**
   * This method should be called with a collection of particles prior to
   * updating the positions of these particles.
   *
   * @param particles ParticleGroup or ParticleSubGroup of particles whose
   * positions are about to be updated, e.g. in a time stepping operation.
   */
  virtual void pre_integration(std::shared_ptr<ParticleGroup> particles) = 0;

  /**
   * This method should be called with a collection of particles prior to
   * updating the positions of these particles.
   *
   * @param particles ParticleGroup or ParticleSubGroup of particles whose
   * positions are about to be updated, e.g. in a time stepping operation.
   */
  virtual void pre_integration(std::shared_ptr<ParticleSubGroup> particles) = 0;

  /**
   * Call after updating to find particles whose trajectories intersect a
   * SubMesh which is a boundary.
   *
   * @param particles Collection of particles, either a ParticleGroup or
   * ParticleSubGroup, to identify trajectory-boundary intersections of.
   * @returns Map from sub meshes to a ParticleSubGroup of particles which
   * crossed the boundary elements which form the sub mesh.
   */
  [[nodiscard]] virtual std::map<SubMesh, ParticleSubGroupSharedPtr>
  post_integration(std::shared_ptr<ParticleGroup> particles) = 0;

  /**
   * Call after updating to find particles whose trajectories intersect a
   * SubMesh which is a boundary.
   *
   * @param particles Collection of particles, either a ParticleGroup or
   * ParticleSubGroup, to identify trajectory-boundary intersections of.
   * @returns Map from sub meshes to a ParticleSubGroup of particles which
   * crossed the boundary elements which form the SubMesh.
   */
  [[nodiscard]] virtual std::map<SubMesh, ParticleSubGroupSharedPtr>
  post_integration(std::shared_ptr<ParticleSubGroup> particles) = 0;

  /**
   * Create a new function on a given function space.
   *
   * @param function_space Function space on which to create a new function.
   * @param num_components Number of components the new function should have.
   * @returns New function object.
   */
  virtual FunctionSharedPtr create_function(const FunctionSpace &function_space,
                                            const int num_components) = 0;

  /**
   * Project particle data onto a function. This function call is
   * equivalent to calling:
   *
   * function_project_initialise(func);
   * function_project_contribute(particle_sub_group, sym, component,
   *                             is_ephemeral, func);
   * function_project_finalise(func);
   *
   * Must be called collectively on the communicator.
   *
   * @param particle_sub_group ParticleSubGroup to project onto function.
   * @param sym Sym<REAL> Particle property to use as source weights.
   * @param component Component of particle property to use as source weights.
   * @param is_ephemeral Indicate if the particle weights are in an EphemeralDat
   * or ParticleDat.
   * @param func Function to project onto.
   */
  virtual void function_project(ParticleSubGroupSharedPtr particle_sub_group,
                                Sym<REAL> sym, const int component,
                                const bool is_ephemeral,
                                FunctionSharedPtr func) = 0;

  /**
   * Project particle data onto a function. This function call is
   * equivalent to calling:
   *
   * function_project_initialise(func);
   * function_project_contribute(particle_group, sym, component,
   *                             is_ephemeral, func);
   * function_project_finalise(func);
   *
   * Must be called collectively on the communicator.
   *
   * @param particle_group ParticleGroup to project onto function.
   * @param sym Sym<REAL> Particle property to use as source weights.
   * @param component Component of particle property to use as source weights.
   * @param is_ephemeral Indicate if the particle weights are in an EphemeralDat
   * or ParticleDat.
   * @param func Function to project onto.
   */
  virtual void function_project(ParticleGroupSharedPtr particle_group,
                                Sym<REAL> sym, const int component,
                                const bool is_ephemeral,
                                FunctionSharedPtr func) = 0;

  /**
   * A function_project call is equivalent to calling:
   *
   * function_project_initialise(func);
   * function_project_contribute(particle_sub_group, sym, component,
   *                             is_ephemeral, func);
   * function_project_finalise(func);
   *
   * This method initialises the destination function for projection. Must be
   * called collectively on the communicator.
   *
   * @param func Function to project onto.
   */
  virtual void function_project_initialise(FunctionSharedPtr func) = 0;

  /**
   * A function_project call is equivalent to calling:
   *
   * function_project_initialise(func);
   * function_project_contribute(particle_sub_group, sym, component,
   *                             is_ephemeral, func);
   * function_project_finalise(func);
   *
   * This method adds the contributions from the particles in the
   * particle_sub_group to the projection. Must be called collectively on the
   * communicator.
   *
   * @param particle_sub_group ParticleSubGroup to project onto function.
   * @param sym Sym<REAL> Particle property to use as source weights.
   * @param component Component of particle property to use as source weights.
   * @param is_ephemeral Indicate if the particle weights are in an EphemeralDat
   * or ParticleDat.
   * @param func Function to project onto.
   */
  virtual void function_project_contribute(
      ParticleSubGroupSharedPtr particle_sub_group, Sym<REAL> sym,
      const int component, const bool is_ephemeral, FunctionSharedPtr func) = 0;

  /**
   * A function_project call is equivalent to calling:
   *
   * function_project_initialise(func);
   * function_project_contribute(particle_group, sym, component,
   *                             is_ephemeral, func);
   * function_project_finalise(func);
   *
   * This method adds the contributions from the particles in the
   * particle_sub_group to the projection. Must be called collectively on the
   * communicator.
   *
   * @param particle_group ParticleGroup to project onto function.
   * @param sym Sym<REAL> Particle property to use as source weights.
   * @param component Component of particle property to use as source weights.
   * @param is_ephemeral Indicate if the particle weights are in an EphemeralDat
   * or ParticleDat.
   * @param func Function to project onto.
   */
  virtual void function_project_contribute(
      ParticleGroupSharedPtr particle_group, Sym<REAL> sym, const int component,
      const bool is_ephemeral, FunctionSharedPtr func) = 0;

  /**
   * A function_project call is equivalent to calling:
   *
   * function_project_initialise(func);
   * function_project_contribute(particle_sub_group, sym, component,
   *                             is_ephemeral, func);
   * function_project_finalise(func);
   *
   * This method must be called after all contributions to the projection have
   * been made with function_project_contribute. Must be called collectively on
   * the communicator.
   *
   * @param func Function to project onto.
   */
  virtual void function_project_finalise(FunctionSharedPtr func) = 0;

  /**
   * Evaluate particle data from a function. Must be called collectively on the
   * communicator.
   *
   * @param particle_sub_group ParticleSubGroup to containing destination
   * particles for evaluation.
   * @param sym Sym<REAL> Particle property to overwrite with function
   * evaluations.
   * @param component Component of particle property to write evalauations to.
   * @param is_ephemeral Indicate if the particle evaluations are in an
   * EphemeralDat or ParticleDat.
   * @param func Function to evaluate at particle locations.
   */
  virtual void function_evaluate(ParticleSubGroupSharedPtr particle_sub_group,
                                 Sym<REAL> sym, const int component,
                                 const bool is_ephemeral,
                                 FunctionSharedPtr func) = 0;

  /**
   * Evaluate particle data from a function. Must be called collectively on the
   * communicator.
   *
   * @param particle_group ParticleGroup to containing destination
   * particles for evaluation.
   * @param sym Sym<REAL> Particle property to overwrite with function
   * evaluations.
   * @param component Component of particle property to write evalauations to.
   * @param is_ephemeral Indicate if the particle evaluations are in an
   * EphemeralDat or ParticleDat.
   * @param func Function to evaluate at particle locations.
   */
  virtual void function_evaluate(ParticleGroupSharedPtr particle_group,
                                 Sym<REAL> sym, const int component,
                                 const bool is_ephemeral,
                                 FunctionSharedPtr func) = 0;

  /**
   * Free the instance. Must be called. Collective on the communicator.
   */
  virtual void free() = 0;
};
} // namespace NESO::Particles

#endif
