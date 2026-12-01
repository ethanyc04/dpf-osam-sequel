#ifndef DPF_H__
#define DPF_H__

#include "types.h"
#include "util.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>
#include <span>

namespace dpf {

using ::word;
using histogram_word = std::uint32_t;

namespace detail {

inline constexpr std::size_t node_expansion_prf_calls = 2;

inline std::size_t ceil_div(std::size_t numerator, std::size_t denominator) {
  return (numerator + denominator - 1) / denominator;
}

inline word dpf_domain_separator(int domain) {
  word out;
  out[0] = (domain & 1) != 0;
  out[word_bits / 2] = (domain & 2) != 0;
  out[word_bits - 1] = true;
  return out;
}

inline const word dpf_domain_separator_0 = dpf_domain_separator(0);
inline const word dpf_domain_separator_1 = dpf_domain_separator(1);
inline const word dpf_domain_separator_2 = dpf_domain_separator(2);
inline const word dpf_domain_separator_3 = dpf_domain_separator(3);

inline const word& dpf_domain_separator_cached(int domain) {
  switch (domain) {
    case 0: return dpf_domain_separator_0;
    case 1: return dpf_domain_separator_1;
    case 2: return dpf_domain_separator_2;
    case 3: return dpf_domain_separator_3;
    default: throw std::invalid_argument("DPF domain separator out of range");
  }
}

inline const prf& fixed_dpf_prf() {
  static const prf f(dpf_domain_separator_cached(3));
  return f;
}

inline histogram_word prefix_value_uncounted(word seed) {
  const word input = seed ^ dpf_domain_separator_cached(2);
  const word output = fixed_dpf_prf().eval(input) ^ input;
  return static_cast<histogram_word>(output.lo);
}

inline histogram_word prefix_value(word seed) {
  prf::add_calls();
  return prefix_value_uncounted(seed);
}

inline std::array<word, 2> expand_node_uncorrected_uncounted(word seed) {
  const bool bit = seed[0];
  const word input0 = seed ^ dpf_domain_separator_cached(0);
  const word input1 = seed ^ dpf_domain_separator_cached(1);
  auto next = fixed_dpf_prf().eval_pair(input0, input1);
  next[0] ^= input0;
  next[1] ^= input1;
  next[1][0] = next[0][0] ^ bit;
  return next;
}

inline std::array<word, 2> expand_node_uncorrected(word seed) {
  prf::add_calls(node_expansion_prf_calls);
  return expand_node_uncorrected_uncounted(seed);
}

inline std::array<word, 2> expand_node(
    word seed,
    word correction,
    bool has_correction) {
  auto next = expand_node_uncorrected(seed);
  if (has_correction && seed[0]) {
    next[0] ^= correction;
    next[1] ^= correction;
  }
  return next;
}

inline int bit_at(int value, int shift) {
  return (static_cast<std::uint32_t>(value) >> shift) & 1U;
}

inline int direction_at_level(int addr, std::size_t level, std::size_t lgn) {
  return bit_at(addr, static_cast<int>(lgn - level - 1));
}

word root_seed_share(prg& g, bool root_bit);

// Validate the depth before constructing a domain size or shifting an address.
std::uint64_t domain_size(std::size_t lgn);
void validate_address(int addr, std::uint64_t domain);
std::size_t worker_threads();

// Expansion helpers that accumulate PRF calls locally for batched accounting.
std::array<word, 2> expand_seed_uncorrected(word seed, std::size_t& prf_calls);
std::array<word, 2> expand_seed(
    word seed, word correction, bool has_correction, std::size_t& prf_calls);

} // namespace detail

struct key {
  std::vector<word> words;
  word mask_share; // Share of the DPF's random output value, used for derandomization.
  // Optional arithmetic prefix output for histogram generation; separate from the full-domain tree words.
  std::size_t prefix_depth = 0; // Zero disables prefix output.
  histogram_word prefix_correction = 0; // Common to both parties, modulo 2^32.

  key() = default;
  explicit key(std::size_t n) : words(n) { } // Size n yields DPF with domain size 2^(n-1)

  bool has_prefix() const { return prefix_depth != 0; }
  std::size_t size() const { return words.size(); }
  word* data() { return words.data(); }
  const word* data() const { return words.data(); }
  word& operator[](std::size_t i) { return words[i]; }
  const word& operator[](std::size_t i) const { return words[i]; }
};

// Optional arithmetic prefix output: zero disables it; otherwise depth <= lgn.
std::array<key, 2> generate_dealer(
    std::size_t lgn, int addr, std::size_t prefix_depth = 0);

// Uses up to SAM_THREADS workers; repeated addresses get fresh key pairs.
// Optional prefix_depth has the same semantics as scalar generation.
std::array<std::vector<key>, 2> generate_dealer_batch(
    std::size_t lgn, const std::vector<int>& addresses, std::size_t prefix_depth = 0);

word eval(const key&, int addr);

// Add arithmetic prefix shares modulo 2^32 into an existing buffer. addr_diff
// is a public full-domain XOR address offset; its high prefix_depth bits select
// the histogram shift, matching full_shift_mask_into's address-offset convention.
// Requires enabled prefix metadata and exactly 2^prefix_depth buckets. No
// communication or full-domain payload correction is performed.
void full_prefix_shift_into(
    const key& k, int addr_diff, std::span<histogram_word> histogram);

// XOR the shifted, value-corrected output into an exactly domain-sized buffer.
void full_shift_mask_into(
    const key& k,
    int pos_diff,
    word val_diff,
    std::span<word>);

// XOR value-corrected outputs into buf after an ADDITIVE shift modulo 2^depth.
// buf may contain only a prefix of the domain; all other positions are omitted.
// For D padding slots, choose depth = bit_width(D), so position D is representable
// but excluded from a D-element buffer. addr_diff = target - random_address.
void full_add_shift_mask_into(
    const key& k, int addr_diff, word val_diff, std::span<word> buf);

using shift_mask_visitor = void (*)(std::size_t, word, void*);

// Visits the shifted DPF output directly instead of materializing the whole
// vector. With SAM_THREADS > 1, calls can arrive concurrently at disjoint
// indices, so the visitor must not resize shared storage.
// Visitors must not throw exceptions or reenter the parallel evaluator.
void full_shift_mask_visit(
    const key&,
    int pos_diff,
    word val_diff,
    shift_mask_visitor,
    void*);

} // namespace dpf

namespace dpf_corr {

// One party's preprocessing for a random-address, random-valued DPF.
struct correlation {
  int addr_share = 0; // The two shares XOR to the DPF's random address.
  dpf::key key;
};

// Address shares add modulo 2^lgn; output mask shares still combine by XOR.
struct additive_correlation {
  std::uint32_t addr_share = 0;
  dpf::key key;
};

// Offline dealer, with the same supported depth range as preprocess_dealer.
// Use full_add_shift_mask_into with an offset opened by modular addition.
std::array<additive_correlation, 2> preprocess_dealer_additive(std::size_t lgn);

// Offline dealer: return P1's and P2's correlations for a domain of size 2^lgn.
// Supports 0 <= lgn <= numeric_limits<int>::digits; otherwise throws invalid_argument.
// Zero disables arithmetic prefix output; otherwise require prefix_depth <= lgn.
std::array<correlation, 2> preprocess_dealer(
    std::size_t lgn, std::size_t prefix_depth = 0);

} // namespace dpf_corr

#endif
