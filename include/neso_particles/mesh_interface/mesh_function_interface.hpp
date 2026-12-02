#ifndef _NESO_PARTICLES_MESH_INTERFACE_MESH_FUNCTION_INTERFACE_HPP_
#define _NESO_PARTICLES_MESH_INTERFACE_MESH_FUNCTION_INTERFACE_HPP_

#include <memory>
#include <map>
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
using SubMeshSharedPtr = std::shared_ptr<SubMesh>;
using FunctionSpaceSharedPtr = std::shared_ptr<FunctionSpace>;
using FunctionSharedPtr = std::shared_ptr<Function>;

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
  

  /**
   * This method should be called with a collection of particles prior to
   * updating the positions of these particles.
   *
   * @param particles ParticleGroup or ParticleSubGroup of particles whose
   * positions are about to be updated, e.g. in a time stepping operation.
   */
  void pre_integration(std::shared_ptr<ParticleGroup> particles);

  /**
   * This method should be called with a collection of particles prior to
   * updating the positions of these particles.
   *
   * @param particles ParticleGroup or ParticleSubGroup of particles whose
   * positions are about to be updated, e.g. in a time stepping operation.
   */
  void pre_integration(std::shared_ptr<ParticleSubGroup> particles);

  /**
   * Call after updating to find particles whose trajectories intersect a
   * SubMesh which is a boundary.
   *
   * @param particles Collection of particles, either a ParticleGroup or
   * ParticleSubGroup, to identify trajectory-boundary intersections of.
   * @returns Map from sub meshes to a ParticleSubGroup of particles which
   * crossed the boundary elements which form the sub mesh.
   */
  [[nodiscard]] std::map<SubMeshSharedPtr, ParticleSubGroupSharedPtr>
  post_integration(std::shared_ptr<ParticleGroup> particles);

  /**
   * Call after updating to find particles whose trajectories intersect a
   * SubMesh which is a boundary.
   *
   * @param particles Collection of particles, either a ParticleGroup or
   * ParticleSubGroup, to identify trajectory-boundary intersections of.
   * @returns Map from sub meshes to a ParticleSubGroup of particles which
   * crossed the boundary elements which form the SubMesh.
   */
  [[nodiscard]] std::map<SubMeshSharedPtr, ParticleSubGroupSharedPtr>
  post_integration(std::shared_ptr<ParticleSubGroup> particles);

  /**
   * Free the instance. Must be called. Collective on the communicator.
   */
  virtual void free() = 0;
};

/**
 * This type references a portion of mesh. This portion could be the entire mesh
 * or a sub set, e.g. one or more boundary regions.
 *
 * @ingroup mesh_function_interface
 */
class SubMesh {
protected:
public:
  /// The SubMeshInterface that created this SubMesh instance.
  

};

/**
 * This type is a handle to a function space defined over a SubMesh.
 *
 * @ingroup mesh_function_interface
 */
class FunctionSpace {
protected:
public:

};

/**
 * Abstract handle for a function in a FunctionSpace.
 *
 * @ingroup mesh_function_interface
 */
class Function {
protected:
public:

};

/**
 * TODO
 *
 * @ingroup mesh_function_interface
 *
 * @param sub_mesh_interface SubMeshInterface containing the sub mesh with the
 * given ID.
 * @param sub_mesh_id Integer identifier for the SubMesh to obtain.
 * @returns SubMesh corresponding to identifer.
 */
[[nodiscard]] inline SubMeshSharedPtr get_sub_mesh(
    const SubMeshInterfaceSharedPtr sub_mesh_interface,
    const int sub_mesh_id
){
  return nullptr;
}

/**
 * TODO
 *
 * @ingroup mesh_function_interface
 *
 * @param sub_mesh SubMesh describing the mesh the function is defined over.
 * @param function_space_name Identifying name for the function space.
 * @param order Order, e.g. polynomial order, of the function space.
 */
[[nodiscard]] inline FunctionSpaceSharedPtr function_space(
    const SubMeshSharedPtr sub_mesh_interface,
    const std::string function_space_name,
    const int order
){
  return nullptr;
}

/**
 * TODO
 *
 * @ingroup mesh_function_interface
 *
 * @param function_space Function space to create a new function in.
 * @param function_space_name Identifying name for the function space.
 * @param order Order, e.g. polynomial order, of the function space.
 */
[[nodiscard]] inline FunctionSpaceSharedPtr function(
    const FunctionSpaceSharedPtr function_space
){
  return nullptr;
}










/**
 + get_sub_mesh(int identifier): SubMesh
 + pre_integration()
 + post_integration()
 + free()
}
abstract class SubMesh {
 + sub_mesh_interface: SubMeshInterface
 + create_function_space(name, order): FunctionSpace
}
abstract class FunctionSpace {
 + sub_mesh: SubMesh
 + create_function(): Function
 + function_project_initialise()
 + function_project_contribute()
 + function_project_finalise()
 + function_project()
 + function_evaluate()
}
abstract class Function {
 + function_space: FunctionSpace
}
*/



}

#endif
