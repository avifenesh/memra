#include <cstddef>

template <unsigned Group>
__device__ __forceinline__ std::size_t packed_tile_index(unsigned input, unsigned output,
                                                    unsigned inputs, unsigned outputs) {
  if constexpr (Group == 0) return static_cast<size_t>(input) * outputs + output;
  else return (static_cast<size_t>(output / Group) * inputs + input) * Group + output % Group;
}
