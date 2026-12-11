#ifndef _NESO_PARTICLES_EXTERNAL_PETSC_DMPLEX_PROJECT_EVALUATE_BARYCENTRIC_H_
#define _NESO_PARTICLES_EXTERNAL_PETSC_DMPLEX_PROJECT_EVALUATE_BARYCENTRIC_H_

#include "../../../algorithms/cellwise_methods.hpp"
#include "../../common/coordinate_mapping.hpp"
#include "../petsc_utility.hpp"
#include "dmplex_project_evaluate_base.hpp"

namespace NESO::Particles::PetscInterface {

/**
 * Implementation to deposit particle data into and evalute from DG1 function
 * spaces by using Barycentric interpolation.
 *
 * @ingroup external_interfaces_petsc_dmplex_proj_eval
 */
class DMPlexProjectEvaluateBarycentric : public DMPlexProjectEvaluateBase {
protected:
  std::shared_ptr<CellDatConst<REAL>> cdc_project;
  std::shared_ptr<CellDatConst<REAL>> cdc_volumes;
  std::shared_ptr<CellDatConst<int>> cdc_num_vertices;
  std::shared_ptr<CellDatConst<REAL>> cdc_vertices;
  std::shared_ptr<CellDatConst<REAL>> cdc_matrices;
  DMPlexInterfaceSharedPtr mesh;
  int ncomp_active{0};
  int cell_count;
  SYCLTargetSharedPtr sycl_target;
  std::shared_ptr<BufferDevice<REAL>> d_barycentric_coords;

  inline void setup_cell_dat_consts(const bool testing) {
    this->cdc_project = std::make_shared<CellDatConst<REAL>>(
        this->sycl_target, this->cell_count, 1, 4);
    this->cdc_num_vertices = std::make_shared<CellDatConst<int>>(
        this->sycl_target, this->cell_count, 1, 1);
    this->cdc_vertices = std::make_shared<CellDatConst<REAL>>(
        this->sycl_target, this->cell_count, 4, 2);
    this->cdc_matrices = nullptr;

    // For each cell record the verticies.
    std::vector<std::vector<REAL>> vertices;
    std::vector<int> h_num_vertices(this->cell_count);
    for (int cx = 0; cx < this->cell_count; cx++) {
      this->mesh->dmh->get_cell_vertices(cx, vertices);
      const int num_verts = vertices.size();
      h_num_vertices[cx] = num_verts;
      NESOASSERT(testing || ((2 < num_verts) && (num_verts < 5)),
                 "Unexpected number of vertices (expected 3 or 4).");
      this->cdc_num_vertices->set_value(cx, 0, 0, num_verts);
      for (int vx = 0; vx < num_verts; vx++) {
        for (int dx = 0; dx < 2; dx++) {
          this->cdc_vertices->set_value(cx, vx, dx, vertices.at(vx).at(dx));
        }
      }
    }
    this->cdc_volumes = std::make_shared<CellDatConst<REAL>>(
        this->sycl_target, this->cell_count, 1, 1);

    // For each cell record the volume.
    for (int cx = 0; cx < this->cell_count; cx++) {
      const REAL volume = this->mesh->dmh->get_cell_volume(cx);
      const int num_vertices = h_num_vertices.at(cx);
      this->cdc_volumes->set_value(cx, 0, 0, num_vertices / volume);
    }
  }

  inline void check_setup() {
    if (this->qpm != nullptr) {
      NESOASSERT(this->qpm->points_added(),
                 "QuadraturePointMapper needs points adding to it.");
    }
  }
  inline void check_ncomp(const int ncomp) {
    if (this->cdc_project->nrow < ncomp) {
      const int cell_count = this->mesh->get_cell_count();
      this->cdc_project = std::make_shared<CellDatConst<REAL>>(
          this->sycl_target, cell_count, ncomp, 4);
    }
  }

  inline void setup_matrices_qpm() {
    if (this->cdc_matrices == nullptr) {
      NESOASSERT(this->qpm->points_added(),
                 "Requires the QuadraturePointMapper to be fully setup.");
      // Validate the QPM
      const int cell_count = this->qpm->domain->mesh->get_cell_count();
      auto cdc_check_qpm = std::make_shared<CellDatConst<int>>(
          this->qpm->sycl_target, cell_count, 5, 1);
      cdc_check_qpm->fill(0);

      particle_loop(
          this->qpm->particle_group,
          [&](auto CHECK_QPM, auto NUM_VERTICES, auto MASK) {
            const auto quad_index = MASK.at(3);
            const auto num_vertices = NUM_VERTICES.at(0, 0);
            if ((-1 < quad_index) && (quad_index < num_vertices)) {
              CHECK_QPM.fetch_add(0, 0, 1);
              CHECK_QPM.fetch_add(quad_index + 1, 0, 1);
            }
          },
          Access::add(cdc_check_qpm), Access::read(this->cdc_num_vertices),
          Access::read(Sym<INT>("ADDING_RANK_INDEX")))
          ->execute();

      for (int cellx = 0; cellx < cell_count; cellx++) {
        auto c = cdc_check_qpm->get_cell(cellx);
        auto num_vertices = this->cdc_num_vertices->get_value(cellx, 0, 0);
        NESOASSERT(c->at(0, 0) == num_vertices,
                   "Number of quadrature points found is not the required "
                   "number for this element. Found: " +
                       std::to_string(c->at(0, 0)) + " expected " +
                       std::to_string(num_vertices) + ".");
        for (int vx = 0; vx < num_vertices; vx++) {
          NESOASSERT(c->at(vx + 1, 0) == 1,
                     "Duplicate quadrature point indices detected.");
        }
      }

      this->compute_barycentric_coordinates(this->qpm->particle_group);

      this->cdc_matrices = std::make_shared<CellDatConst<REAL>>(
          this->sycl_target, cell_count, 4, 4);
      // These bary centric values sum to 1 and are positive hence this is a
      // valid mask value.
      const REAL mask_value = -100.0;
      this->cdc_matrices->fill(mask_value);

      particle_loop(
          this->qpm->particle_group,
          [=](auto NUM_VERTICES, auto B, auto MASK, auto MATRIX) {
            const auto quad_index = MASK.at(3);
            const auto num_vertices = NUM_VERTICES.at(0, 0);
            if ((-1 < quad_index) && (quad_index < num_vertices)) {
              for (int vx = 0; vx < num_vertices; vx++) {
                const auto lx = B.at(vx);
                MATRIX.at(quad_index, vx) = lx;
              }
            }
          },
          Access::read(this->cdc_num_vertices),
          Access::read(sym_barycentric_coords),
          Access::read(Sym<INT>("ADDING_RANK_INDEX")),
          Access::write(this->cdc_matrices))
          ->execute();

      // compute the inverses
      REAL L[16], M[16];
      for (int cellx = 0; cellx < cell_count; cellx++) {
        const auto num_vertices =
            this->cdc_num_vertices->get_value(cellx, 0, 0);
        const auto Mdata = this->cdc_matrices->get_cell(cellx);
        for (int rx = 0; rx < num_vertices; rx++) {
          for (int cx = 0; cx < num_vertices; cx++) {
            REAL v = Mdata->at(rx, cx);
            NESOASSERT(v != mask_value,
                       "Bad Barycentric coordinate for quadrature point.");
            v = std::max(0.0, std::min(1.0, v));
            L[rx * num_vertices + cx] = v;
          }
        }
        PetscInterface::invert_matrix(num_vertices, L, M);
        for (int rx = 0; rx < num_vertices; rx++) {
          for (int cx = 0; cx < num_vertices; cx++) {
            Mdata->at(rx, cx) = M[rx * num_vertices + cx];
          }
        }
        this->cdc_matrices->set_cell(cellx, Mdata);
      }
    }
  }

  template <typename T>
  inline void
  compute_barycentric_coordinates(std::shared_ptr<T> particle_sub_group) {
    auto particle_group = get_particle_group(particle_sub_group);

    // Add the particle property for the Barycentric coordinates if it does not
    // exist already.
    if (!particle_group->contains_dat(sym_barycentric_coords)) {
      particle_group->add_particle_dat(sym_barycentric_coords,
                                       ncomp_barycentric_coords);
    }
    // Compute the Barycentric coordinates for all the particles in the
    // ParticleGroup.
    particle_loop(
        "DMPlexProjectEvaluateBarycentric::compute_barycentric_coordinates",
        particle_sub_group,
        [=](auto P, auto B, auto NUM_VERTICES, auto VERTICES) {
          const int num_vertices = NUM_VERTICES.at(0, 0);
          if (num_vertices == 3) {
            // Is triangle
            ExternalCommon::triangle_cartesian_to_barycentric(
                VERTICES.at(0, 0), VERTICES.at(0, 1), VERTICES.at(1, 0),
                VERTICES.at(1, 1), VERTICES.at(2, 0), VERTICES.at(2, 1),
                P.at(0), P.at(1), &B.at(0), &B.at(1), &B.at(2));
          } else {
            // Is quad
            ExternalCommon::quad_cartesian_to_barycentric(
                VERTICES.at(0, 0), VERTICES.at(0, 1), VERTICES.at(1, 0),
                VERTICES.at(1, 1), VERTICES.at(2, 0), VERTICES.at(2, 1),
                VERTICES.at(3, 0), VERTICES.at(3, 1), P.at(0), P.at(1),
                &B.at(0), &B.at(1), &B.at(2), &B.at(3));
          }
        },
        Access::read(particle_group->position_dat),
        Access::write(sym_barycentric_coords),
        Access::read(this->cdc_num_vertices), Access::read(this->cdc_vertices))
        ->execute();
  }

  template <typename T>
  inline REAL *
  get_barycentric_coordinates(std::shared_ptr<T> particle_sub_group) {

    const std::size_t npart_local = particle_sub_group->get_npart_local();
    this->d_barycentric_coords =
        get_resource<BufferDevice<REAL>,
                     ResourceStackInterfaceBufferDevice<REAL>>(
            sycl_target->resource_stack_map,
            ResourceStackKeyBufferDevice<REAL>{}, sycl_target);
    this->d_barycentric_coords->realloc_no_copy(npart_local *
                                                ncomp_barycentric_coords);
    REAL *RESTRICT k_barycentric_coords = this->d_barycentric_coords->ptr;

    auto particle_group = get_particle_group(particle_sub_group);

    // Compute the Barycentric coordinates for all the particles in the
    // ParticleGroup.
    particle_loop(
        "DMPlexProjectEvaluateBarycentric::compute_barycentric_coordinates",
        particle_sub_group,
        [=](auto P, auto INDEX, auto NUM_VERTICES, auto VERTICES) {
          const int num_vertices = NUM_VERTICES.at(0, 0);
          const auto idx = INDEX.get_loop_linear_index();
          if (num_vertices == 3) {
            // Is triangle
            ExternalCommon::triangle_cartesian_to_barycentric(
                VERTICES.at(0, 0), VERTICES.at(0, 1), VERTICES.at(1, 0),
                VERTICES.at(1, 1), VERTICES.at(2, 0), VERTICES.at(2, 1),
                P.at(0), P.at(1), &k_barycentric_coords[0 * npart_local + idx],
                &k_barycentric_coords[1 * npart_local + idx],
                &k_barycentric_coords[2 * npart_local + idx]);
          } else {
            // Is quad
            ExternalCommon::quad_cartesian_to_barycentric(
                VERTICES.at(0, 0), VERTICES.at(0, 1), VERTICES.at(1, 0),
                VERTICES.at(1, 1), VERTICES.at(2, 0), VERTICES.at(2, 1),
                VERTICES.at(3, 0), VERTICES.at(3, 1), P.at(0), P.at(1),
                &k_barycentric_coords[0 * npart_local + idx],
                &k_barycentric_coords[1 * npart_local + idx],
                &k_barycentric_coords[2 * npart_local + idx],
                &k_barycentric_coords[3 * npart_local + idx]);
          }
        },
        Access::read(particle_group->position_dat),
        Access::read(ParticleLoopIndex{}), Access::read(this->cdc_num_vertices),
        Access::read(this->cdc_vertices))
        ->execute();

    return k_barycentric_coords;
  }

  inline void restore_barycentric_coordinates() {
    restore_resource(this->sycl_target->resource_stack_map,
                     ResourceStackKeyBufferDevice<REAL>{},
                     this->d_barycentric_coords);
  }

  template <typename T>
  inline void evaluate_inner(std::shared_ptr<T> particle_sub_group,
                             Sym<REAL> sym) {

    /*
      If:
        1) Quadrature point i has Barycentric coordinates li1, li2, li3 and
      evaluation ui. 2) The vertices have values q1, q2 and q3.

      Then
        | l11 l12 l13 |   |q1|   |u1|
        | l21 l22 l23 | x |q2| = |u2|
        | l31 l32 l33 |   |q3|   |u3|
    */
    const REAL *RESTRICT k_barycentric_coords =
        this->get_barycentric_coordinates(particle_sub_group);
    const std::size_t npart_local = particle_sub_group->get_npart_local();
    auto dat = get_particle_group(particle_sub_group)->get_dat(sym);

    const int ncomp = dat->ncomp;
    this->check_ncomp(ncomp);
    this->ncomp_active = ncomp;

    if (this->qpm != nullptr) {
      auto source_dat = this->qpm->get_sym(ncomp);
      this->cdc_project->fill(0.0);

      // Copy from the quadrature point values into the CellDatConst
      particle_loop(
          "DMPlexProjectEvaluateBarycentric::evaluate_0",
          this->qpm->particle_group,
          [=](auto NUM_VERTICES, auto MATRIX, auto SRC, auto DST, auto MASK) {
            /*
              Using the identity

              | m11 m12 m13 |  |u_1|   | m11 m12 m13 |  |u_1|
              | m21 m22 m23 |  |u_2| = | m21 m22 m23 |  | 0 | +
              | m31 m32 m33 |  |u_3|   | m31 m32 m33 |  | 0 |

                                       | m11 m12 m13 |  | 0 |
                                       | m21 m22 m23 |  |u_2| +
                                       | m31 m32 m33 |  | 0 |

                                       | m11 m12 m13 |  | 0 |
                                       | m21 m22 m23 |  | 0 |
                                       | m31 m32 m33 |  |u_3|

              quad_index is a row in the above matrix equation. Hence this
              kernel is performing

              | m11 m12 m13 |  | 0 |   |u_i m1i|
              | m21 m22 m23 |  |u_i| = |u_i m2i|
              | m31 m32 m33 |  | 0 |   |u_i m3i|

              where i is quad_index. Hence the kernel scales the i^th column by
              the contribution. Then atomically adding the values across all the
              quad indices.
             */
            const auto num_vertices = NUM_VERTICES.at(0, 0);
            const auto quad_index = MASK.at(3);
            if ((-1 < quad_index) && (quad_index < num_vertices)) {
              for (int vx = 0; vx < num_vertices; vx++) {
                for (int cx = 0; cx < ncomp; cx++) {
                  const REAL value = SRC.at(cx);
                  const REAL weight = MATRIX.at(vx, quad_index) * value;
                  DST.combine(cx, vx, weight);
                }
              }
            }
          },
          Access::read(this->cdc_num_vertices),
          Access::read(this->cdc_matrices), Access::read(source_dat),
          Access::reduce(this->cdc_project, Kernel::plus<REAL>()),
          Access::read(Sym<INT>("ADDING_RANK_INDEX")))
          ->execute();
    }

    // Copy from the CellDatConst to the output particle group
    particle_loop(
        "DMPlexProjectEvaluateBarycentric::evaluate_1", particle_sub_group,
        [=](auto INDEX, auto NUM_VERTICES, auto SRC, auto DST) {
          const auto num_vertices = NUM_VERTICES.at(0, 0);
          const auto idx = INDEX.get_loop_linear_index();
          for (int cx = 0; cx < ncomp; cx++) {
            REAL tmp = 0.0;
            for (int vx = 0; vx < num_vertices; vx++) {
              tmp +=
                  k_barycentric_coords[vx * npart_local + idx] * SRC.at(cx, vx);
            }
            DST.at(cx) = tmp;
          }
        },
        Access::read(ParticleLoopIndex{}), Access::read(this->cdc_num_vertices),
        Access::read(this->cdc_project), Access::write(sym))
        ->execute();

    this->restore_barycentric_coordinates();
  }

  template <typename T>
  inline void evaluate_inner(std::shared_ptr<T> particle_sub_group,
                             Sym<REAL> sym,
                             const FunctionComponentMap &function_component_map,
                             DMPlexFunctionSharedPtr func) {

    this->check_inputs(particle_sub_group, sym,
                       function_component_map.destination, func->num_components,
                       function_component_map.source);

    auto dat = get_particle_group(particle_sub_group)->get_dat(sym);

    const int ncomp_func = func->num_components;
    const int k_stride_vertices = ncomp_func;
    const int k_stride_cells = k_stride_vertices * ncomp_barycentric_coords;

    const REAL *RESTRICT k_barycentric_coords =
        this->get_barycentric_coordinates(particle_sub_group);
    const std::size_t npart_local = particle_sub_group->get_npart_local();

    REAL const *const RESTRICT k_dofs = func->get_dofs_device_pointer();

    const auto k_source_start = function_component_map.source.start;
    const auto k_destination_start = function_component_map.destination.start;
    const int k_width = function_component_map.source.get_width();

    particle_loop(
        "DMPlexProjectEvaluateBarycentric::evaluate_1", particle_sub_group,
        [=](auto INDEX, auto NUM_VERTICES, auto DST) {
          const auto num_vertices = NUM_VERTICES.at(0, 0);
          const auto idx = INDEX.get_loop_linear_index();
          for (int cx = 0; cx < k_width; cx++) {
            REAL tmp = 0.0;
            const int function_cx = cx + k_source_start;
            for (int vx = 0; vx < num_vertices; vx++) {
              const REAL dof = k_dofs[INDEX.cell * k_stride_cells +
                                      vx * k_stride_vertices + function_cx];

              tmp += k_barycentric_coords[vx * npart_local + idx] * dof;
            }
            DST.at(k_destination_start + cx) = tmp;
          }
        },
        Access::read(ParticleLoopIndex{}), Access::read(this->cdc_num_vertices),
        Access::write(sym))
        ->execute();

    this->restore_barycentric_coordinates();
  }

  template <typename T>
  inline void
  project_contribute_inner(std::shared_ptr<T> particle_sub_group, Sym<REAL> sym,
                           const FunctionComponentMap function_component_map,
                           DMPlexFunctionSharedPtr func) {

    this->check_inputs(particle_sub_group, sym, function_component_map.source,
                       func->num_components,
                       function_component_map.destination);

    REAL *RESTRICT k_dofs = func->get_dofs_device_pointer();
    auto dat = get_particle_group(particle_sub_group)->get_dat(sym);

    const auto k_source_start = function_component_map.source.start;
    const auto k_destination_start = function_component_map.destination.start;
    const int k_width = function_component_map.source.get_width();

    const int ncomp_func = func->num_components;
    this->check_ncomp(k_width);
    this->ncomp_active = k_width;

    const REAL *RESTRICT k_barycentric_coords =
        this->get_barycentric_coordinates(particle_sub_group);
    const std::size_t npart_local = particle_sub_group->get_npart_local();

    // Barycentric interpolation onto the CellDatConst
    this->cdc_project->fill(0.0);
    particle_loop(
        "DMPlexProjectEvaluateBarycentric::project_0", particle_sub_group,
        [=](auto INDEX, auto NUM_VERTICES, auto SRC, auto DST) {
          const int num_vertices = NUM_VERTICES.at(0, 0);
          const auto idx = INDEX.get_loop_linear_index();
          for (int vx = 0; vx < num_vertices; vx++) {
            for (int cx = 0; cx < k_width; cx++) {
              const int dat_cx = cx + k_source_start;
              const REAL lx = k_barycentric_coords[vx * npart_local + idx];
              DST.combine(cx, vx, lx * SRC.at(dat_cx));
            }
          }
        },
        Access::read(ParticleLoopIndex{}), Access::read(this->cdc_num_vertices),
        Access::read(sym),
        Access::reduce(this->cdc_project, Kernel::plus<REAL>()))
        ->execute();

    // These two stages could be combined by having two separate loops for the
    // ParticleGroup and ParticleSubGroup case.
    const REAL *RESTRICT k_contrib = this->cdc_project->device_ptr();
    const auto k_stride_vertices = this->cdc_project->nrow;
    const auto k_stride_cells = this->cdc_project->ncol * k_stride_vertices;

    const std::size_t k_dofs_stride_vertices = ncomp_func;
    const std::size_t k_dofs_stride_cells =
        ncomp_func * ncomp_barycentric_coords;

    this->sycl_target->queue
        .parallel_for(
            sycl::range<3>(this->cell_count, ncomp_barycentric_coords, k_width),
            [=](sycl::id<3> idx) {
              const auto cell = idx.get(0);
              const auto vertex = idx.get(1);
              const auto component = idx.get(2);
              const auto component_func = component + k_destination_start;
              const REAL src =
                  k_contrib[cell * k_stride_cells + vertex * k_stride_vertices +
                            component];

              k_dofs[cell * k_dofs_stride_cells +
                     vertex * k_dofs_stride_vertices + component_func] += src;
            })
        .wait_and_throw();

    this->restore_barycentric_coordinates();
  }

  template <typename T>
  inline void project_inner(std::shared_ptr<T> particle_sub_group,
                            Sym<REAL> sym) {
    auto dat = get_particle_group(particle_sub_group)->get_dat(sym);

    const int ncomp = dat->ncomp;
    this->check_ncomp(ncomp);
    this->ncomp_active = ncomp;

    const REAL *RESTRICT k_barycentric_coords =
        this->get_barycentric_coordinates(particle_sub_group);
    const std::size_t npart_local = particle_sub_group->get_npart_local();

    // Barycentric interpolation onto the CellDatConst
    this->cdc_project->fill(0.0);
    particle_loop(
        "DMPlexProjectEvaluateBarycentric::project_0", particle_sub_group,
        [=](auto INDEX, auto NUM_VERTICES, auto SRC, auto DST) {
          const int num_vertices = NUM_VERTICES.at(0, 0);
          const auto idx = INDEX.get_loop_linear_index();
          for (int vx = 0; vx < num_vertices; vx++) {
            for (int cx = 0; cx < ncomp; cx++) {
              const REAL lx = k_barycentric_coords[vx * npart_local + idx];
              DST.combine(cx, vx, lx * SRC.at(cx));
            }
          }
        },
        Access::read(ParticleLoopIndex{}), Access::read(this->cdc_num_vertices),
        Access::read(sym),
        Access::reduce(this->cdc_project, Kernel::plus<REAL>()))
        ->execute();

    cell_dat_const_loop_element_wise(
        this->cdc_project,
        [](auto DOFS, auto INVERSE_VOL) { return DOFS * INVERSE_VOL; },
        this->cdc_project, this->cdc_volumes);

    if (this->qpm != nullptr) {
      // Read the CellDatConst values onto the quadrature point values
      particle_loop(
          "DMPlexProjectEvaluateBarycentric::project_1",
          this->qpm->particle_group,
          [=](auto B, auto NUM_VERTICES, auto SRC, auto DST, auto MASK) {
            const int num_vertices = NUM_VERTICES.at(0, 0);
            const auto quad_index = MASK.at(3);
            if ((-1 < quad_index) && (quad_index < num_vertices)) {
              for (int cx = 0; cx < ncomp; cx++) {
                REAL tmp_accumulation = 0.0;
                for (int vx = 0; vx < num_vertices; vx++) {
                  tmp_accumulation += B.at(vx) * SRC.at(cx, vx);
                }
                DST.at(cx) = tmp_accumulation;
              }
            }
          },
          Access::read(sym_barycentric_coords),
          Access::read(this->cdc_num_vertices), Access::read(this->cdc_project),
          Access::write(this->qpm->get_sym(ncomp)),
          Access::read(Sym<INT>("ADDING_RANK_INDEX")))
          ->execute();
    }

    this->restore_barycentric_coordinates();
  }

public:
  ExternalCommon::QuadraturePointMapperSharedPtr qpm;
  std::string function_space;
  int polynomial_order;
  virtual ~DMPlexProjectEvaluateBarycentric() = default;
  DMPlexProjectEvaluateBarycentric() = default;
  static inline const Sym<REAL> sym_barycentric_coords =
      Sym<REAL>("NESO_PARTICLES_DMPLEX_PROJ_EVAL_BARY_COORDS");
  static inline constexpr int ncomp_barycentric_coords = 4;

  /**
   * Get a representation of the internal state which can be passed to the
   * VTKHDF writer.
   *
   * @param name Name to assign to field in output data. Default "value".
   * @returns Data for VTKHDF unstructured grid writer.
   */
  virtual std::vector<VTK::UnstructuredCell>
  get_vtk_data(const std::string name = "value") override;

  /**
   * Create a DG1 project/evaluate instance from a QuadraturePointMapper which
   * uses Barycentric interpolation.
   *
   * @param qpm QuadraturePointMapper with a single point per cell.
   * @param function_space Should be "Barycentric".
   * @param polynomial_order Should be 1.
   * @param testing Enable testing mode.
   */
  DMPlexProjectEvaluateBarycentric(
      ExternalCommon::QuadraturePointMapperSharedPtr qpm,
      std::string function_space, int polynomial_order,
      const bool testing = false);

  /**
   * Create a DG1 project/evaluate instance.
   *
   * @param mesh DMPlexInterface mesh object to use as domain for functions.
   * @param sycl_target Compute device that will be used.
   * @param function_space Function space to use, should be "Barycentric".
   * @param polynomial_order Polynomial order to use, should be 1.
   */
  DMPlexProjectEvaluateBarycentric(DMPlexInterfaceSharedPtr mesh,
                                   SYCLTargetSharedPtr sycl_target,
                                   std::string function_space,
                                   int polynomial_order);
  /**
   * Create a new DMPlexFunction object.
   *
   * @param num_components Number of components in new function.
   * @returns New function object.
   */
  virtual DMPlexFunctionSharedPtr
  create_function(const int num_components) override;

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
  virtual void project(ParticleGroupSharedPtr particle_group,
                       Sym<REAL> sym) override;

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
  virtual void project(ParticleSubGroupSharedPtr particle_sub_group,
                       Sym<REAL> sym) override;

  /**
   * Projects values from particle data onto the values in the
   * DMPlexFunction.
   *
   * @param particle_group ParticleGroup of particles containing data to deposit
   * onto the grid.
   * @param sym Sym objects which indices which particle data to deposit.
   * @param function_component_map Map from source components to destination
   * components.
   * @param function Output DMPlex function.
   */
  virtual void project(ParticleGroupSharedPtr particle_group, Sym<REAL> sym,
                       const FunctionComponentMap function_component_map,
                       DMPlexFunctionSharedPtr func) override;

  /**
   * Projects values from particle data onto the values in the
   * DMPlexFunction.
   *
   * @param particle_sub_group ParticleGroup of particles containing data to
   * deposit onto the grid.
   * @param sym Sym objects which indices which particle data to deposit.
   * @param function_component_map Map from source components to destination
   * components.
   * @param function Output DMPlex function.
   */
  virtual void project(ParticleSubGroupSharedPtr particle_sub_group,
                       Sym<REAL> sym,
                       const FunctionComponentMap function_component_map,
                       DMPlexFunctionSharedPtr func) override;

  /**
   * Zero the DOFs of a function.
   *
   * @param func DMPlexFunction to zero the DOFs for.
   */
  virtual void project_initialise(DMPlexFunctionSharedPtr func) override;

  /**
   * Adds values from particle data onto the values in the
   * DMPlexFunction.
   *
   * @param particle_group ParticleGroup of particles containing data to deposit
   * onto the grid.
   * @param sym Sym objects which indices which particle data to deposit.
   * @param function_component_map Map from source components to destination
   * components.
   * @param function Output DMPlex function.
   */
  virtual void
  project_contribute(ParticleGroupSharedPtr particle_group, Sym<REAL> sym,
                     const FunctionComponentMap function_component_map,
                     DMPlexFunctionSharedPtr func) override;

  /**
   * Adds values from particle data onto the values in the
   * DMPlexFunction.
   *
   * @param particle_sub_group ParticleGroup of particles containing data to
   * deposit onto the grid.
   * @param sym Sym objects which indices which particle data to deposit.
   * @param function_component_map Map from source components to destination
   * components.
   * @param function Output DMPlex function.
   */
  virtual void
  project_contribute(ParticleSubGroupSharedPtr particle_sub_group,
                     Sym<REAL> sym,
                     const FunctionComponentMap function_component_map,
                     DMPlexFunctionSharedPtr func) override;

  /**
   * Create the function after all contributions from particles have been added,
   * e.g. perform mass matrix solve.
   *
   * @param func DMPlexFunction to zero the DOFs for.
   */
  virtual void project_finalise(DMPlexFunctionSharedPtr func) override;

  /**
   * If the output sym has ncomp components then this method evaluates the
   * function defined in the point properties given by
   * QuadraturePointMapper::get_sym(ncomp) at the location of each particle.
   *
   * @param particle_group Set of particles to evaluate the deposited function
   * at.
   * @param sym Output particle property on which to place evaluations.
   */
  virtual void evaluate(ParticleGroupSharedPtr particle_group,
                        Sym<REAL> sym) override;
  /**
   * If the output sym has ncomp components then this method evaluates the
   * function defined in the point properties given by
   * QuadraturePointMapper::get_sym(ncomp) at the location of each particle.
   *
   * @param particle_sub_group Set of particles to evaluate the deposited
   * function at.
   * @param sym Output particle property on which to place evaluations.
   */
  virtual void evaluate(ParticleSubGroupSharedPtr particle_sub_group,
                        Sym<REAL> sym) override;

  /**
   * If the output sym has ncomp components then this method evaluates the
   * function provided (with ncomp dimensions).
   *
   * @param particle_group Set of particles to evaluate the function
   * at.
   * @param sym Output particle property on which to place evaluations.
   * @param function_component_map Map from source components to destination
   * components.
   * @param func Input function to evaluate at particle positions.
   */
  virtual void evaluate(ParticleGroupSharedPtr particle_group, Sym<REAL> sym,
                        const FunctionComponentMap function_component_map,
                        DMPlexFunctionSharedPtr func) override;

  /**
   * If the output sym has ncomp components then this method evaluates the
   * function provided (with ncomp dimensions).
   *
   * @param particle_sub_group Set of particles to evaluate the function
   * at.
   * @param sym Output particle property on which to place evaluations.
   * @param function_component_map Map from source components to destination
   * components.
   * @param func Input function to evaluate at particle positions.
   */
  virtual void evaluate(ParticleSubGroupSharedPtr particle_sub_group,
                        Sym<REAL> sym,
                        const FunctionComponentMap function_component_map,
                        DMPlexFunctionSharedPtr func) override;
};

} // namespace NESO::Particles::PetscInterface

#endif
