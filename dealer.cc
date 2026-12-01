#include "dpf.h"
#include "full_eval_sam.h"
#include "reactive_sam.h"
#include "dealer_shuffle.h"
#include "sam.h"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <numeric>
#include <utility>

namespace {

std::array<std::vector<int>, 2> sample_permutation_shares(int n) {
  // Fisher-Yates with unbiased bounded draws, then fresh shares of each entry.
  std::array<std::vector<int>, 2> out;
  std::vector<int> permutation(n);
  std::iota(permutation.begin(), permutation.end(), 0);
  prg g;
  for (int remaining = n; remaining > 1; --remaining) {
    std::swap(permutation[remaining - 1], permutation[g.draw_int(remaining)]);
  }
  for (int i = 0; i < n; ++i) {
    const int first_share = g.draw_int(n);
    out[0].push_back(first_share);
    out[1].push_back(permutation[i] ^ first_share);
  }
  return out;
}

} // namespace

namespace dpf_corr {

std::array<additive_correlation, 2> preprocess_dealer_additive(std::size_t lgn) {
  const auto domain = dpf::detail::domain_size(lgn);
  const auto mask = static_cast<std::uint32_t>(domain - 1);
  prg g;
  const auto alpha = g.draw_u32() & mask;
  auto keys = dpf::generate_dealer(lgn, static_cast<int>(alpha));
  const auto alpha0 = g.draw_u32() & mask;
  const auto alpha1 = (alpha - alpha0) & mask;
  return {additive_correlation {alpha0, std::move(keys[0])},
          additive_correlation {alpha1, std::move(keys[1])}};
}

std::array<correlation, 2> preprocess_dealer(std::size_t lgn, std::size_t prefix_depth) {
  const auto domain = dpf::detail::domain_size(lgn);
  if (prefix_depth > lgn) {
    throw std::invalid_argument("DPF prefix depth exceeds full depth");
  }

  prg g;
  const auto mask = domain - 1;
  const int alpha = static_cast<int>(g.draw_u32() & mask);
  auto keys = dpf::generate_dealer(lgn, alpha, prefix_depth);
  const int alpha1 = static_cast<int>(g.draw_u32() & mask);
  const int alpha2 = alpha ^ alpha1;

  return { correlation { alpha1, std::move(keys[0]) },
           correlation { alpha2, std::move(keys[1]) } };
}

} // namespace dpf_corr

namespace sam::full_eval {

std::array<resources, 2> preprocess_dealer(int capacity, int max_writes, int value_bits) {
  if (!is_power_of_two(capacity)) {
    throw std::invalid_argument("SAM capacity must be a positive power of two");
  }
  if (max_writes < 0) {
    throw std::invalid_argument("SAM write budget must be non-negative");
  }
  check_value_bits(value_bits);

  std::array<resources, 2> out;
  for (auto& r : out) {
    r.storage_size = capacity;
    r.value_bits = value_bits;
    r.pi.resize(capacity);
    r.write_corrs.reserve(max_writes);
  }

  auto shares = sample_permutation_shares(capacity);
  out[0].pi = std::move(shares[0]);
  out[1].pi = std::move(shares[1]);

  const auto depth = static_cast<std::size_t>(lg(capacity));
  for (int i = 0; i < max_writes; ++i) {
    auto correlations = dpf_corr::preprocess_dealer(depth);
    out[0].write_corrs.push_back(std::move(correlations[0]));
    out[1].write_corrs.push_back(std::move(correlations[1]));
  }
  return out;
}

} // namespace sam::full_eval

namespace sam::reactive {

std::array<resources, 2> preprocess_dealer(
    int capacity, int max_dpf_corrs, int value_bits, std::size_t prefix_depth) {
  if (!is_power_of_two(capacity)) {
    throw std::invalid_argument("SAM capacity must be a positive power of two");
  }
  if (max_dpf_corrs < 0) {
    throw std::invalid_argument("DPF correlation budget must be non-negative");
  }
  check_value_bits(value_bits);
  const auto depth = static_cast<std::size_t>(lg(capacity));
  if (prefix_depth > depth) {
    throw std::invalid_argument("DPF prefix depth exceeds reactive SAM address width");
  }

  std::array<resources, 2> out;
  for (auto& r : out) {
    r.storage_size = capacity;
    r.value_bits = value_bits;
    r.pi.resize(capacity);
    r.dpf_corrs.reserve(max_dpf_corrs);
  }

  auto shares = sample_permutation_shares(capacity);
  out[0].pi = std::move(shares[0]);
  out[1].pi = std::move(shares[1]);

  for (int i = 0; i < max_dpf_corrs; ++i) {
    auto correlations = dpf_corr::preprocess_dealer(depth, prefix_depth);
    out[0].dpf_corrs.push_back(std::move(correlations[0]));
    out[1].dpf_corrs.push_back(std::move(correlations[1]));
  }
  return out;
}

} // namespace sam::reactive  

namespace dealer_shuffle {

std::pair<p0_state, p1_state> preprocess_dealer(
    std::size_t slot_count, const std::vector<int>& slot_widths) {
  const auto slot_bits = validate_slot_widths(slot_widths);
  (void)packed_slot_bytes(slot_count, slot_bits);
  if (slot_count > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("Shuffle slot count exceeds supported permutation range");
  }
  const std::size_t words_per_slot = slot_widths.size();
  p0_state p0;
  p1_state p1;
  if (slot_count > p0.s.max_size() / words_per_slot) {
    throw std::length_error("Shuffle mask size exceeds supported vector size");
  }
  if (slot_count != 0) {
    prg g;
    p0.seed = g();
    p1.seed = g();
  }
  prepare_p0(p0, slot_count, slot_widths);
  prepare_p1(p1, slot_count, slot_widths);

  auto r1 = permute(p0.pi0, p1.r, words_per_slot);
  for (std::size_t i = 0; i < r1.size(); ++i) {
    r1[i] ^= p0.s[i];
  }
  p0.r2 = permute(p1.pi1, r1, words_per_slot);
  for (std::size_t i = 0; i < p0.r2.size(); ++i) {
    p0.r2[i] ^= p1.t[i];
  }
  return {std::move(p0), std::move(p1)};
}

} // namespace dealer_shuffle

namespace sam {

namespace {

struct preprocessing_sizes {
  int domain;
  int branching;
  std::vector<std::size_t> node_counts;
  std::vector<std::size_t> shuffle_size;
};

preprocessing_sizes validate_preprocessing(
    const config& cfg, const preprocessing_budget& budget) {
  const int n = cfg.storage_size;
  if (n <= 0 || n >= std::numeric_limits<int>::digits) {
    throw std::invalid_argument("SAM address width exceeds supported int domain size");
  }
  if (cfg.c < 2 || cfg.c > n || n % cfg.c != 0) {
    throw std::invalid_argument("SAM level count must be at least two and divide address width");
  }
  if (cfg.value_bits <= 0 || cfg.value_bits > word_bits) {
    throw std::invalid_argument("SAM value width out of range");
  }
  const auto levels = static_cast<std::size_t>(cfg.c - 1);
  if (cfg.capacity.size() != levels || cfg.child_writes.size() != levels ||
      budget.reactive_budget.size() != levels) {
    throw std::invalid_argument("SAM parameters and budgets must match level count");
  }
  const auto max_int = static_cast<std::size_t>(std::numeric_limits<int>::max());
  const int branching = static_cast<int>(std::uint32_t{1} << (n / cfg.c)); // Branching factor: 2^(n/c)
  preprocessing_sizes prep_sizes {
    static_cast<int>(std::uint32_t{1} << n), branching,
    std::vector<std::size_t>(cfg.c, 1), std::vector<std::size_t>(levels),
  };
  for (std::size_t level = 0; level < levels; ++level) {
    if (cfg.capacity[level] == 0 || cfg.child_writes[level] == 0) {
      throw std::invalid_argument("SAM eviction capacities and child write counts must be positive");
    }
    const auto count = prep_sizes.node_counts[level];
    if (budget.reactive_budget[level].size() != count) {
      throw std::invalid_argument("SAM reactive node budget count does not match tree shape");
    }
    if (cfg.child_writes[level] > max_int / static_cast<std::size_t>(branching)) {
      throw std::invalid_argument("SAM shuffle slot count exceeds supported int range");
    }
    prep_sizes.shuffle_size[level] = static_cast<std::size_t>(branching) * cfg.child_writes[level];
    if (cfg.capacity[level] > prep_sizes.shuffle_size[level]) {
      throw std::invalid_argument("SAM capacity exceeds padded write count");
    }
    for (const auto& node : budget.reactive_budget[level]) {
      if (node.dpf_corrs > max_int) {
        throw std::invalid_argument("SAM DPF correlation budget exceeds supported int range");
      }
    }
    prep_sizes.node_counts[level + 1] = count * static_cast<std::size_t>(branching);
  }
  if (budget.leaf_writes.size() != prep_sizes.node_counts.back()) {
    throw std::invalid_argument("SAM leaf budget count does not match tree shape");
  }
  for (auto writes : budget.leaf_writes) {
    if (writes > max_int) {
      throw std::invalid_argument("SAM leaf write budget exceeds supported int range");
    }
  }
  return prep_sizes;
}

} // namespace

std::array<resources, 2> preprocess_dealer(
    const config& cfg, const preprocessing_budget& budget) {
  const auto prep_sizes = validate_preprocessing(cfg, budget);
  std::array<resources, 2> out;
  for (auto& party : out) {
    party.cfg = cfg;
    party.reactive_resources.resize(budget.reactive_budget.size());
    for (std::size_t level = 0; level < budget.reactive_budget.size(); ++level) {
      party.reactive_resources[level].resize(prep_sizes.node_counts[level]);
    }
    party.full_eval_resources.resize(prep_sizes.node_counts.back());
  }
  auto permutation = sample_permutation_shares(prep_sizes.domain);
  out[0].pi = std::move(permutation[0]);
  out[1].pi = std::move(permutation[1]);

  for (std::size_t level = 0; level < budget.reactive_budget.size(); ++level) {
    const int address_bits = cfg.storage_size - static_cast<int>(level) * (cfg.storage_size / cfg.c);
    const int domain = static_cast<int>(std::uint32_t{1} << address_bits);
    const std::vector<int> layout {address_bits, cfg.value_bits};
    const auto prefix_depth = static_cast<std::size_t>(cfg.storage_size / cfg.c);
    for (std::size_t node = 0; node < prep_sizes.node_counts[level]; ++node) {
      const auto& counts = budget.reactive_budget[level][node];
      auto memory = reactive::preprocess_dealer(
          domain, static_cast<int>(counts.dpf_corrs), cfg.value_bits, prefix_depth);
      auto& p0 = out[0].reactive_resources[level][node];
      auto& p1 = out[1].reactive_resources[level][node];
      p0.rsrc = std::move(memory[0]);
      p1.rsrc = std::move(memory[1]);
      p0.eviction_rsrc.reserve(counts.evictions);
      p1.eviction_rsrc.reserve(counts.evictions);
      for (std::size_t eviction = 0; eviction < counts.evictions; ++eviction) {
        std::array<eviction_resources, 2> bundles;
        for (auto& bundle : bundles) {
          bundle.padding_corrs.reserve(prep_sizes.branching - 1);
        }
        const auto dummy_count = prep_sizes.shuffle_size[level] - cfg.capacity[level];
        // Include the end boundary D, even when D is a power of two.
        const auto padding_depth = static_cast<std::size_t>(std::bit_width(dummy_count));
        for (int child = 1; child < prep_sizes.branching; ++child) {
          auto correlations = dpf_corr::preprocess_dealer_additive(padding_depth);
          for (std::size_t party = 0; party < 2; ++party) {
            bundles[party].padding_corrs.push_back(std::move(correlations[party]));
          }
        }
        auto shuffle = dealer_shuffle::preprocess_dealer(prep_sizes.shuffle_size[level], layout);
        bundles[0].shuffle = std::move(shuffle.first);
        bundles[1].shuffle = std::move(shuffle.second);
        p0.eviction_rsrc.push_back(std::move(bundles[0]));
        p1.eviction_rsrc.push_back(std::move(bundles[1]));
      }
    }
  }
  for (std::size_t leaf = 0; leaf < budget.leaf_writes.size(); ++leaf) {
    auto memory = full_eval::preprocess_dealer(
        prep_sizes.branching, static_cast<int>(budget.leaf_writes[leaf]), cfg.value_bits);
    out[0].full_eval_resources[leaf] = std::move(memory[0]);
    out[1].full_eval_resources[leaf] = std::move(memory[1]);
  }
  return out;
}

} // namespace sam
