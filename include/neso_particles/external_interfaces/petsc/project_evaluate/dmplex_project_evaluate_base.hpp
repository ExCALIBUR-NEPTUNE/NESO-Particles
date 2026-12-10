#ifndef _NESO_PARTICLES_EXTERNAL_PETSC_DMPLEX_PROJECT_EVALUATE_BASE_H_
#define _NESO_PARTICLES_EXTERNAL_PETSC_DMPLEX_PROJECT_EVALUATE_BASE_H_

#include "../../common/quadrature_point_mapper.hpp"
#include "../../petsc/dmplex_interface.hpp"
#include "../../vtk/vtk.hpp"
#include "dmplex_function.hpp"

#include "../../../particle_group.hpp"
#include "../../../particle_sub_group/particle_sub_group_base.hpp"

namespace NESO::Particles::PetscInterface {

/**
 * Abstract base class for Projection/Evaluation implementations.
 */
class DMPlexProjectEvaluateBase {
protected:
public:
  /**
   * Create a new DMPlexFunction object.
   *
   * @param num_components Number of components in new function.
   * @returns New function object.
   */
  virtual DMPlexFunctionSharedPtr create_function(const int num_components) = 0;

  /**
   * Projects values from particle data onto the values in the
   * QuadraturePointMapper.
   *
   * @param particle_group ParticleGroup of particles containing data to deposit
   * onto the grid.
   * @param sym Sym objects which indices which particle data to deposit. This
   * projects into the QuadraturePointMapper particle group into the particle
   * properties given by calling QuadraturePointMapper::get_sym(ncomp).
   */
  virtual inline void project(ParticleGroupSharedPtr particle_group,
                              Sym<REAL> sym) = 0;

  /**
   * Projects values from particle data onto the values in the
   * QuadraturePointMapper.
   *
   * @param particle_sub_group ParticleSubGroup of particles containing data to
   * deposit onto the grid.
   * @param sym Sym objects which indices which particle data to deposit. This
   * projects into the QuadraturePointMapper particle group into the particle
   * properties given by calling QuadraturePointMapper::get_sym(ncomp).
   */
  virtual inline void project(ParticleSubGroupSharedPtr particle_sub_group,
                              Sym<REAL> sym) = 0;

  /**
   * Projects values from particle data onto the values in the
   * DMPlexFunction.
   *
   * @param particle_group ParticleGroup of particles containing data to deposit
   * onto the grid.
   * @param sym Sym objects which indices which particle data to deposit.
   * @param function Output DMPlex function.
   */
  virtual inline void project(ParticleGroupSharedPtr particle_group,
                              Sym<REAL> sym, DMPlexFunctionSharedPtr func) = 0;

  /**
   * Projects values from particle data onto the values in the
   * DMPlexFunction.
   *
   * @param particle_sub_group ParticleGroup of particles containing data to
   * deposit onto the grid.
   * @param sym Sym objects which indices which particle data to deposit.
   * @param function Output DMPlex function.
   */
  virtual inline void project(ParticleSubGroupSharedPtr particle_sub_group,
                              Sym<REAL> sym, DMPlexFunctionSharedPtr func) = 0;

  /**
   * Zero the DOFs of a function.
   *
   * @param func DMPlexFunction to zero the DOFs for.
   */
  virtual inline void project_initialise(DMPlexFunctionSharedPtr func) = 0;

  /**
   * Adds values from particle data onto the values in the
   * DMPlexFunction.
   *
   * @param particle_group ParticleGroup of particles containing data to deposit
   * onto the grid.
   * @param sym Sym objects which indices which particle data to deposit.
   * @param function Output DMPlex function.
   */
  virtual inline void project_contribute(ParticleGroupSharedPtr particle_group,
                                         Sym<REAL> sym,
                                         DMPlexFunctionSharedPtr func) = 0;

  /**
   * Adds values from particle data onto the values in the
   * DMPlexFunction.
   *
   * @param particle_sub_group ParticleGroup of particles containing data to
   * deposit onto the grid.
   * @param sym Sym objects which indices which particle data to deposit.
   * @param function Output DMPlex function.
   */
  virtual inline void
  project_contribute(ParticleSubGroupSharedPtr particle_sub_group,
                     Sym<REAL> sym, DMPlexFunctionSharedPtr func) = 0;

  /**
   * Create the function after all contributions from particles have been added,
   * e.g. perform mass matrix solve.
   *
   * @param func DMPlexFunction to zero the DOFs for.
   */
  virtual inline void project_finalise(DMPlexFunctionSharedPtr func) = 0;

  /**
   * If the output sym has ncomp components then this method evaluates the
   * function defined in the point properties given by
   * QuadraturePointMapper::get_sym(ncomp) at the location of each particle.
   *
   * @param particle_group Set of particles to evaluate the deposited function
   * at.
   * @param sym Output particle property on which to place evaluations.
   */
  virtual inline void evaluate(ParticleGroupSharedPtr particle_group,
                               Sym<REAL> sym) = 0;

  /**
   * If the output sym has ncomp components then this method evaluates the
   * function defined in the point properties given by
   * QuadraturePointMapper::get_sym(ncomp) at the location of each particle.
   *
   * @param particle_sub_group Set of particles to evaluate the deposited
   * function at.
   * @param sym Output particle property on which to place evaluations.
   */
  virtual inline void evaluate(ParticleSubGroupSharedPtr particle_sub_group,
                               Sym<REAL> sym) = 0;

  /**
   * If the output sym has ncomp components then this method evaluates the
   * function provided (with ncomp dimensions).
   *
   * @param particle_group Set of particles to evaluate the function
   * at.
   * @param sym Output particle property on which to place evaluations.
   * @param func Input function to evaluate at particle positions.
   */
  virtual inline void evaluate(ParticleGroupSharedPtr particle_group,
                               Sym<REAL> sym, DMPlexFunctionSharedPtr func) = 0;

  /**
   * If the output sym has ncomp components then this method evaluates the
   * function provided (with ncomp dimensions).
   *
   * @param particle_sub_group Set of particles to evaluate the function
   * at.
   * @param sym Output particle property on which to place evaluations.
   * @param func Input function to evaluate at particle positions.
   */
  virtual inline void evaluate(ParticleSubGroupSharedPtr particle_sub_group,
                               Sym<REAL> sym, DMPlexFunctionSharedPtr func) = 0;

  /**
   * Get a representation of the internal state which can be passed to the
   * VTKHDF writer.
   *
   * @param name Name to assign to field in output data. Default "value".
   * @returns Data for VTKHDF unstructured grid writer.
   */
  virtual inline std::vector<VTK::UnstructuredCell>
  get_vtk_data(const std::string name = "value") = 0;
};

} // namespace NESO::Particles::PetscInterface

#endif
