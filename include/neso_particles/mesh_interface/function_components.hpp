#ifndef _NESO_PARTICLES_MESH_INTERFACE_FUNCTION_COMPONENTS_HPP_
#define _NESO_PARTICLES_MESH_INTERFACE_FUNCTION_COMPONENTS_HPP_

namespace NESO::Particles {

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

  /**
   * @returns The width of the range.
   */
  inline int get_width() const { return this->end - this->start; }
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

  /**
   * @returns True when then source and destination ranges have the same width.
   */
  inline bool is_constant_width() const {
    return this->source.get_width() == this->destination.get_width();
  }
};
} // namespace NESO::Particles
#endif
