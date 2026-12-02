#include "sam.h"
#include "full_eval_sam.h"
#include "reactive_sam.h"

#include <utility>

namespace sam {

state initialize_from_resources(resources r) {
  const int n = r.cfg.storage_size;
  const int c = r.cfg.c;
  if (n <= 0 || n >= std::numeric_limits<int>::digits) {
    throw std::invalid_argument("SAM address width exceeds supported int domain size");
  }
  if (c < 2 || c > n || n % c != 0) {
    throw std::invalid_argument("SAM level count must be at least two and divide address width");
  }
  full_eval::check_value_bits(r.cfg.value_bits);
  const auto levels = static_cast<std::size_t>(c - 1);
  if (r.cfg.capacity.size() != levels || r.cfg.child_writes.size() != levels) {
    throw std::invalid_argument("SAM parameters must match level count");
  }
  if (r.pi.size() != static_cast<std::size_t>(logical_capacity(r))) {
    throw std::invalid_argument("SAM root permutation size must match capacity");
  }
  const int level_bits = n / c;
  const auto branching = std::size_t{1} << level_bits;
  const auto leaf_count = std::size_t{1} << (n - level_bits);
  if (r.reactive_resources.size() != levels || r.full_eval_resources.size() != leaf_count) {
    throw std::invalid_argument("SAM resource levels and leaf count must match tree shape");
  }

  state s {.prep = std::move(r), .t_alloc = 0, .reactive_states = {}, .full_eval_states = {}};
  s.reactive_states.resize(levels);
  std::size_t node_count = 1;
  for (std::size_t level = 0; level < levels; ++level) {
    auto& nodes = s.prep.reactive_resources[level];
    if (nodes.size() != node_count) {
      throw std::invalid_argument("SAM reactive node count must match tree shape");
    }
    const int domain = static_cast<int>(std::uint32_t{1} << (n - static_cast<int>(level) * level_bits));
    auto& states = s.reactive_states[level];
    states.reserve(node_count);
    for (auto& node : nodes) {
      if (node.rsrc.planning || node.rsrc.storage_size != domain ||
          node.rsrc.value_bits != s.prep.cfg.value_bits) {
        throw std::invalid_argument("SAM reactive resources must match node domain and value width");
      }
      states.push_back({reactive::initialize_from_resources(std::move(node.rsrc)), 0});
    }
    node_count *= branching;
  }
  s.full_eval_states.reserve(leaf_count);
  for (auto& leaf : s.prep.full_eval_resources) {
    if (leaf.planning || leaf.storage_size != static_cast<int>(branching) ||
        leaf.value_bits != s.prep.cfg.value_bits) {
      throw std::invalid_argument("SAM leaf resources must match leaf domain and value width");
    }
    s.full_eval_states.push_back(full_eval::initialize_from_resources(std::move(leaf)));
  }
  return s;
}

} // namespace sam
