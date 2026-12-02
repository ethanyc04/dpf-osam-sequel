#include "sam.h"
#include "full_eval_sam.h"
#include "reactive_sam.h"
#include "share.h"

#include <bit>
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

int alloc(state& s) {
  if (s.t_alloc >= s.prep.pi.size()) {
    throw std::runtime_error("SAM allocation budget exhausted");
  }
  const int addr = s.prep.pi[s.t_alloc++];
  if (addr < 0 || addr >= logical_capacity(s)) {
    throw std::runtime_error("SAM allocation permutation produced invalid address");
  }
  return addr;
}

void write(state& s, int addr_share, word val_share) {
  auto& root = s.reactive_states[0][0].state;
  reactive::write(root, addr_share, val_share);
  if (root.writes.size() == s.prep.cfg.capacity[0]) {
    evict(s, 0, 0);
  }
}

void evict(state& s, std::size_t level, std::size_t node) {
  if (level >= s.reactive_states.size() || node >= s.reactive_states[level].size()) {
    throw std::invalid_argument("SAM eviction requires an existing reactive node");
  }
  const auto& writes = s.reactive_states[level][node].state.writes;
  if (writes.size() != s.prep.cfg.capacity[level]) {
    throw std::invalid_argument("SAM eviction requires a full write buffer");
  }
  const auto prefix_depth = static_cast<std::size_t>(s.prep.cfg.storage_size / s.prep.cfg.c);
  const auto address_bits = static_cast<std::size_t>(s.prep.cfg.storage_size) - level * prefix_depth;
  for (const auto& write : writes) {
    if (write.key.size() != address_bits + 1 || write.key.prefix_depth != prefix_depth) {
      throw std::invalid_argument("SAM eviction write key domain and prefix must match its level");
    }
  }

  const auto branching = std::size_t{1} << prefix_depth;
  const auto child_writes = s.prep.cfg.child_writes[level];
  const auto dummy_count = branching * child_writes - writes.size();
  const auto padding_depth = static_cast<std::size_t>(std::bit_width(dummy_count));
  const auto padding_domain = dpf::detail::domain_size(padding_depth);
  const auto address_mask = static_cast<std::uint32_t>(padding_domain - 1);
  auto& current = s.reactive_states[level][node];
  auto& pool = s.prep.reactive_resources[level][node].eviction_rsrc;
  if (current.next_eviction >= pool.size()) {
    throw std::runtime_error("SAM eviction resource budget exhausted");
  }
  const auto& next = pool[current.next_eviction];
  if (next.padding_corrs.size() != branching - 1) {
    throw std::invalid_argument("SAM padding correlation count must match branching factor");
  }
  for (const auto& corr : next.padding_corrs) {
    if (corr.key.size() != padding_depth + 1 || corr.addr_share >= padding_domain) {
      throw std::invalid_argument("SAM padding correlation must match padding domain");
    }
  }
  const int party = party_id();
  if ((party == 0 && !std::holds_alternative<dealer_shuffle::p0_state>(next.shuffle)) ||
      (party == 1 && !std::holds_alternative<dealer_shuffle::p1_state>(next.shuffle))) {
    throw std::invalid_argument("SAM eviction shuffle resource must match party");
  }

  // Compute histogram
  std::vector<dpf::histogram_word> histogram(branching);
  for (const auto& write : writes) {
    dpf::full_prefix_shift_into(write.key, write.offset, histogram);
  }

  // Generate dummies
  std::vector<word> dummies(dummy_count);
  auto bundle = std::move(pool[current.next_eviction++]);
  if (dummy_count != 0) {
    std::uint32_t cumulative = 0;
    for (std::size_t i = 1; i < branching; ++i) {
      cumulative += histogram[i - 1];
      const auto& corr = bundle.padding_corrs[i - 1];
      // Only P0 contributes the public constant to these arithmetic shares.
      const auto constant = party == 0 ? static_cast<std::uint32_t>(i * child_writes) : 0U;
      const auto offset_share = (constant - cumulative - corr.addr_share) & address_mask;
      const auto offset = share::open_additive(offset_share, static_cast<int>(padding_depth));
      const word output_mask = share::open(corr.key.mask_share, static_cast<int>(prefix_depth));
      const word correction = output_mask ^ word(static_cast<std::uint64_t>((i - 1) ^ i));
      dpf::full_add_shift_mask_into(corr.key, static_cast<int>(offset), correction, dummies);
    }
    word cumulative_share;
    for (auto& dummy : dummies) {
      cumulative_share ^= dummy;
      dummy = cumulative_share.masked(static_cast<int>(prefix_depth));
    }
  }

  // Shuffle address/value shares together; dummy low address bits and values are zero.
  std::vector<word> records;
  records.reserve(2 * branching * child_writes);
  for (const auto& write : writes) {
    records.push_back(word(static_cast<std::uint64_t>(write.addr_share)));
    records.push_back(write.val_share);
  }
  const auto low_bits = address_bits - prefix_depth;
  for (const auto& dummy : dummies) {
    records.push_back(word(dummy.lo << low_bits));
    records.push_back(word{});
  }
  const std::vector<int> layout {static_cast<int>(address_bits), s.prep.cfg.value_bits};
  if (party == 0) {
    records = dealer_shuffle::shuffle_p0(std::get<dealer_shuffle::p0_state>(bundle.shuffle), records, layout);
  } else {
    records = dealer_shuffle::shuffle_p1(std::get<dealer_shuffle::p1_state>(bundle.shuffle), records, layout);
  }

  // Reveal only shuffled child IDs; low addresses and values remain shared.
  std::vector<int> destinations(records.size() / 2);
  std::vector<std::size_t> child_counts(branching);
  for (std::size_t slot = 0; slot < destinations.size(); ++slot) {
    const int child_share = static_cast<int>(records[2 * slot].lo >> low_bits);
    destinations[slot] = share::open(child_share, static_cast<int>(prefix_depth));
    ++child_counts[destinations[slot]];
  }
  // Check every destination before writing anything to children.
  for (const auto count : child_counts) {
    if (count != child_writes) {
      throw std::runtime_error("SAM eviction child counts do not match padded write count");
    }
  }
  const auto child_level = level + 1;
  const auto low_mask = word::low_mask(static_cast<int>(low_bits));
  for (std::size_t slot = 0; slot < destinations.size(); ++slot) {
    const auto child_node = node * branching + static_cast<std::size_t>(destinations[slot]);
    const int addr_share = static_cast<int>(records[2 * slot].lo & low_mask);
    const word val_share = records[2 * slot + 1];
    if (child_level < s.reactive_states.size()) {
      auto& child = s.reactive_states[child_level][child_node].state;
      reactive::write(child, addr_share, val_share);
      if (child.writes.size() == s.prep.cfg.capacity[child_level]) {
        evict(s, child_level, child_node);
      }
    } else {
      full_eval::write(s.full_eval_states[child_node], addr_share, val_share);
    }
  }
  current.state.writes.clear();
}

word read_opened(state& s, int addr) {
  dpf::detail::validate_address(addr, logical_capacity(s));
  const int n = s.prep.cfg.storage_size;
  const int c = s.prep.cfg.c;
  const int level_bits = n / c;
  word value;
  for (int level = 0; level < c; ++level) {
    const int address_bits = n - level * level_bits;
    // High bits select the node; low bits address memory within that node.
    const int node_index = addr >> address_bits;
    const int node_addr = addr & static_cast<int>((std::uint32_t{1} << address_bits) - 1);
    if (level < c - 1) {
      value ^= reactive::read_opened(s.reactive_states[level][node_index].state, node_addr);
    } else {
      value ^= full_eval::read_opened(s.full_eval_states[node_index], node_addr);
    }
  }
  return value.masked(s.prep.cfg.value_bits);
}

word read(state& s, int addr_share) {
  dpf::detail::validate_address(addr_share, logical_capacity(s));
  const auto addr = share::open(addr_share, logical_addr_bits(s));
  return read_opened(s, addr);
}

} // namespace sam
