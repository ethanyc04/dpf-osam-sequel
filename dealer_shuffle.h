#ifndef DEALER_SHUFFLE_H
#define DEALER_SHUFFLE_H

#include "util.h"
#include "backend.h"
#include "share.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace dealer_shuffle {

using ::word;

namespace {

inline std::size_t validate_slot_widths(const std::vector<int>& slot_widths) {
  if (slot_widths.empty()) {
    throw std::invalid_argument("Shuffle slot layout must not be empty");
  }
  std::size_t bits = 0;
  for (int width : slot_widths) {
    if (width < 0 || width > word_bits) {
      throw std::invalid_argument("Shuffle word width must be between 0 and 128");
    }
    if (static_cast<std::size_t>(width) > std::numeric_limits<std::size_t>::max() - bits) {
      throw std::length_error("Shuffle slot bit count overflow");
    }
    bits += static_cast<std::size_t>(width);
  }
  return bits;
}

// Total byte count for all slots
inline std::size_t packed_slot_bytes(std::size_t count, std::size_t bits) {
  if (bits != 0 && count > std::numeric_limits<std::size_t>::max() / bits) {
    throw std::length_error("Shuffle packed bit count overflow");
  }
  const std::size_t total = count * bits;
  return total / 8 + (total % 8 != 0);
}

// Fisher-Yates
inline std::vector<int> sample_permutation(std::size_t n, prg& g) {
  std::vector<int> pi(n);
  std::iota(pi.begin(), pi.end(), 0);
  for (int remaining = static_cast<int>(n); remaining > 1; --remaining) {
    std::swap(pi[remaining - 1], pi[g.draw_int(remaining)]);
  }
  return pi;
}

} // namespace

// data is flat; every words_per_slot consecutive words form one slot.
inline std::vector<word> permute(
    const std::vector<int>& pi,
    const std::vector<word>& data,
    std::size_t words_per_slot) {
  if (words_per_slot == 0) {
    throw std::invalid_argument("Words per slot must be positive");
  }
  if (data.size() % words_per_slot != 0 ||
      data.size() / words_per_slot != pi.size()) {
    throw std::invalid_argument("Permutation size must match data slot count");
  }
  std::vector<word> out(data.size());
  std::vector<bool> seen(pi.size(), false);
  for (std::size_t i = 0; i < pi.size(); ++i) {
    if (pi[i] < 0 || static_cast<std::size_t>(pi[i]) >= pi.size()) {
      throw std::invalid_argument("Permutation index out of range");
    }
    const auto destination = static_cast<std::size_t>(pi[i]);
    if (seen[destination]) {
      throw std::invalid_argument("Permutation contains duplicate index");
    }
    seen[destination] = true;
    for (std::size_t k = 0; k < words_per_slot; ++k) {
      out[destination * words_per_slot + k] = data[i * words_per_slot + k];
    }
  }
  return out;
}

struct p0_state {
  word seed;
  std::vector<int> pi0;
  std::vector<word> s;
  std::vector<word> r2;
};

struct p1_state {
  word seed;
  std::vector<int> pi1;
  std::vector<word> r;
  std::vector<word> t;
};

std::pair<p0_state, p1_state> preprocess_dealer(
    std::size_t slot_count, const std::vector<int>& slot_widths);

inline void prepare_p0(p0_state& state, std::size_t slot_count, const std::vector<int>& slot_widths) {
  const auto slot_bits = validate_slot_widths(slot_widths);
  (void)packed_slot_bytes(slot_count, slot_bits);
  if (slot_count > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("Shuffle slot count exceeds supported permutation range");
  }
  const std::size_t words_per_slot = slot_widths.size();
  if (slot_count > state.s.max_size() / words_per_slot) {
    throw std::length_error("Shuffle mask size exceeds supported vector size");
  }
  state.s.resize(slot_count * words_per_slot);

  prg g(state.seed);
  state.pi0 = sample_permutation(slot_count, g);
  for (std::size_t slot = 0; slot < slot_count; ++slot) {
    const std::size_t begin = slot * words_per_slot;
    for (std::size_t k = 0; k < words_per_slot; ++k) {
      state.s[begin + k] = g().masked(slot_widths[k]);
    }
  }
}

inline void prepare_p1(p1_state& state, std::size_t slot_count, const std::vector<int>& slot_widths) {
  const auto slot_bits = validate_slot_widths(slot_widths);
  (void)packed_slot_bytes(slot_count, slot_bits);
  if (slot_count > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("Shuffle slot count exceeds supported permutation range");
  }
  const std::size_t words_per_slot = slot_widths.size();
  if (slot_count > state.r.max_size() / words_per_slot) {
    throw std::length_error("Shuffle mask size exceeds supported vector size");
  }
  state.r.resize(slot_count * words_per_slot);
  state.t.resize(slot_count * words_per_slot);

  prg g(state.seed);
  state.pi1 = sample_permutation(slot_count, g);
  for (std::size_t slot = 0; slot < slot_count; ++slot) {
    const std::size_t begin = slot * words_per_slot;
    for (std::size_t k = 0; k < words_per_slot; ++k) {
      state.r[begin + k] = g().masked(slot_widths[k]);
      state.t[begin + k] = g().masked(slot_widths[k]);
    }
  }
}

inline std::vector<word> shuffle_p0(
    const p0_state& state, const std::vector<word>& input_share, const std::vector<int>& slot_widths) {
  const auto slot_bits = validate_slot_widths(slot_widths);
  if (party_id() != 0) {
    throw std::invalid_argument("shuffle_p0 requires party 0");
  }
  const std::size_t words = slot_widths.size();
  if (input_share.size() % words != 0 || input_share.size() / words != state.pi0.size()) {
    throw std::invalid_argument("Permutation size must match data slot count");
  }
  if (state.s.size() != input_share.size() || state.r2.size() != input_share.size()) {
    throw std::invalid_argument("P0 shuffle masks must match input size");
  }
  const auto nbytes = packed_slot_bytes(state.pi0.size(), slot_bits);
  if (nbytes == 0) return std::vector<word>(input_share.size());
  std::vector<word> message(input_share.size());
  std::vector<word> output = state.r2;
  std::vector<int> widths(input_share.size());
  for (std::size_t i = 0; i < widths.size(); ++i) {
    widths[i] = slot_widths[i % words];
  }
  const auto received = share::unpack_words(recv_bytes(1, nbytes), widths);
  for (std::size_t slot = 0; slot < state.pi0.size(); ++slot) {
    const auto destination = static_cast<std::size_t>(state.pi0[slot]);
    for (std::size_t k = 0; k < words; ++k) {
      message[destination * words + k] = input_share[slot * words + k] ^ received[slot * words + k];
    }
  }
  for (std::size_t i = 0; i < message.size(); ++i) {
    message[i] = (message[i] ^ state.s[i]).masked(widths[i]);
    output[i] = output[i].masked(widths[i]);
  }
  send_bytes(1, share::pack_words(message, widths));
  return output;
}

inline std::vector<word> shuffle_p1(
    const p1_state& state, const std::vector<word>& input_share, const std::vector<int>& slot_widths) {
  const auto slot_bits = validate_slot_widths(slot_widths);
  if (party_id() != 1) {
    throw std::invalid_argument("shuffle_p1 requires party 1");
  }
  const std::size_t words = slot_widths.size();
  if (input_share.size() % words != 0 || input_share.size() / words != state.pi1.size()) {
    throw std::invalid_argument("Permutation size must match data slot count");
  }
  if (state.r.size() != input_share.size() || state.t.size() != input_share.size()) {
    throw std::invalid_argument("P1 shuffle masks must match input size");
  }
  const auto nbytes = packed_slot_bytes(state.pi1.size(), slot_bits);
  if (nbytes == 0) return std::vector<word>(input_share.size());
  std::vector<word> output(input_share.size());
  std::vector<word> message(input_share.size());
  std::vector<int> widths(input_share.size());
  for (std::size_t i = 0; i < widths.size(); ++i) {
    widths[i] = slot_widths[i % words];
  }
  for (std::size_t i = 0; i < input_share.size(); ++i) {
    message[i] = input_share[i] ^ state.r[i];
  }
  const auto packed = share::pack_words(message, widths);
  send_bytes(0, packed);
  const auto received = share::unpack_words(recv_bytes(0, nbytes), widths);
  for (std::size_t slot = 0; slot < state.pi1.size(); ++slot) {
    const auto destination = static_cast<std::size_t>(state.pi1[slot]);
    for (std::size_t k = 0; k < words; ++k) {
      const word value = (received[slot * words + k] ^ state.t[destination * words + k]).masked(slot_widths[k]);
      output[destination * words + k] = value;
    }
  }
  return output;
}

} // namespace dealer_shuffle

#endif
