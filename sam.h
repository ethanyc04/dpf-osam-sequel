#ifndef SAM_H
#define SAM_H

#include "dpf.h"
#include "util.h"
#include "reactive_sam.h"
#include "full_eval_sam.h"
#include "dealer_shuffle.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <variant>
#include <vector>

namespace sam {

using ::word;

struct config {
  int storage_size; // Address width n; the overall domain size is N = 2^n.
  int value_bits = word_bits;
  int c; // number of levels in the SAM tree
  int lambda;
  std::vector<std::size_t> capacity;     // Writes before eviction at each reactive level (c-1 entries).
  std::vector<std::size_t> child_writes; // Padded writes per child (B_i) at each reactive level (c-1 entries).
};

struct reactive_node_budget {
  std::size_t dpf_corrs = 0;
  std::size_t evictions = 0;
};

struct preprocessing_budget {
  std::vector<std::vector<reactive_node_budget>> reactive_budget; // [level][node]
  std::vector<std::size_t> leaf_writes;
};

using shuffle_resource = std::variant<
    dealer_shuffle::p0_state,
    dealer_shuffle::p1_state>;

struct eviction_resources {
  shuffle_resource shuffle;
  std::vector<dpf_corr::additive_correlation> padding_corrs;
};

struct reactive_node_resources {
  reactive::resources rsrc;
  // One fresh bundle per planned eviction, containing only this party's resources.
  std::vector<eviction_resources> eviction_rsrc;
};

struct reactive_node_state {
  reactive::state state;
  // Index into preprocessed eviction resources.
  std::size_t next_eviction = 0;
};

struct resources {
  bool planning = false;
  config cfg;
  std::vector<int> pi;
  // [level][node], for levels implemented using reactive SAMs.
  std::vector<std::vector<reactive_node_resources>> reactive_resources;
  // Bottom-level Full Eval SAMs.
  std::vector<full_eval::resources> full_eval_resources;
};

struct state {
  resources prep;
  std::size_t t_alloc;
  std::vector<std::vector<reactive_node_state>> reactive_states;
  std::vector<full_eval::state> full_eval_states;
};

inline int logical_capacity(const resources& r) {
  const int n = r.cfg.storage_size;
  if (n < 0 || n >= std::numeric_limits<int>::digits) {
    throw std::invalid_argument("SAM address width exceeds supported int domain size");
  }
  return static_cast<int>(std::uint32_t{1} << n);
}

inline int logical_capacity(const state& s) {
  return logical_capacity(s.prep);
}

inline int logical_addr_bits(const state& s) {
  return lg(logical_capacity(s));
}

// Offline dealer: return P0/P1 resources. Supports c>=2 and c dividing n.
std::array<resources, 2> preprocess_dealer(
    const config& cfg, const preprocessing_budget& budget);

state initialize_from_resources(resources r);

int alloc(state& s);

void write(state& s, int addr_share, word val_share);

word read_opened(state& s, int addr);

word read(state& s, int addr_share);

void evict(state& s, std::size_t level, std::size_t node);

} // namespace sam

#endif
