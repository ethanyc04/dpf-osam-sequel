#include "share.h"
#include "backend.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace share {

namespace {

std::size_t packed_byte_count(const std::vector<int>& widths) {
  std::size_t bits = 0;
  for (int width : widths) {
    if (width < 0 || width > word_bits) {
      throw std::invalid_argument("Invalid word packing width");
    }
    if (static_cast<std::size_t>(width) > std::numeric_limits<std::size_t>::max() - bits) {
      throw std::length_error("Packed bit count overflow");
    }
    bits += static_cast<std::size_t>(width);
  }
  return bits / 8 + (bits % 8 != 0);
}

void write_low_bits(std::vector<std::uint8_t>& out, std::size_t& cursor,
                    std::uint64_t value, int width) {
  while (width > 0) {
    const int offset = static_cast<int>(cursor % 8);
    const int chunk = std::min(width, 8 - offset);
    out[cursor / 8] |= static_cast<std::uint8_t>((value & word::low_mask(chunk)) << offset);
    value >>= chunk;
    cursor += static_cast<std::size_t>(chunk);
    width -= chunk;
  }
}

std::uint64_t read_low_bits(const std::vector<std::uint8_t>& bytes,
                            std::size_t& cursor, int width) {
  std::uint64_t value = 0;
  int written = 0;
  while (written < width) {
    const int offset = static_cast<int>(cursor % 8);
    const int chunk = std::min(width - written, 8 - offset);
    const auto bits = static_cast<std::uint64_t>(bytes[cursor / 8] >> offset) & word::low_mask(chunk);
    value |= bits << written;
    written += chunk;
    cursor += static_cast<std::size_t>(chunk);
  }
  return value;
}

std::vector<std::uint8_t> exchange_shares(const std::vector<std::uint8_t>& own) {
  const int own_party = party_id();
  const int peer = 1 - own_party;
  if (own_party == 0) {
    auto other = recv_bytes(peer, own.size());
    send_bytes(peer, own);
    return other;
  }
  send_bytes(peer, own);
  return recv_bytes(peer, own.size());
}

} // namespace

std::vector<std::uint8_t> pack_words(
    const std::vector<word>& values, const std::vector<int>& widths) {
  if (values.size() != widths.size()) {
    throw std::invalid_argument("Word value/bit-width count mismatch");
  }
  std::vector<std::uint8_t> bytes(packed_byte_count(widths));
  std::size_t cursor = 0;
  for (std::size_t i = 0; i < values.size(); ++i) {
    const int low_bits = std::min(widths[i], u64_bits);
    write_low_bits(bytes, cursor, values[i].lo, low_bits);
    write_low_bits(bytes, cursor, values[i].hi, widths[i] - low_bits);
  }
  return bytes;
}

std::vector<word> unpack_words(
    const std::vector<std::uint8_t>& bytes, const std::vector<int>& widths) {
  if (bytes.size() != packed_byte_count(widths)) {
    throw std::invalid_argument("Packed byte count does not match bit widths");
  }
  std::vector<word> values(widths.size());
  std::size_t cursor = 0;
  for (std::size_t i = 0; i < widths.size(); ++i) {
    const int low_bits = std::min(widths[i], u64_bits);
    const auto low = read_low_bits(bytes, cursor, low_bits);
    const auto high = read_low_bits(bytes, cursor, widths[i] - low_bits);
    values[i] = word::from_u64s(low, high);
  }
  return values;
}

int open(int x, int nbits) {
  if (nbits < 0 || nbits > u32_bits) {
    throw std::invalid_argument("Invalid int open width");
  }
  if (nbits == 0) return 0;
  const word opened = open(word(static_cast<std::uint32_t>(x)), nbits);
  return static_cast<int>(static_cast<std::uint32_t>(opened.lo));
}

word open(word x, int nbits) {
  if (nbits < 0 || nbits > word_bits) {
    throw std::invalid_argument("Invalid word open width");
  }
  if (nbits == 0) return {};
  const std::vector<int> widths {nbits};
  auto own = pack_words({x}, widths);
  const auto other = exchange_shares(own);
  for (std::size_t i = 0; i < own.size(); ++i) own[i] ^= other[i];
  return unpack_words(own, widths)[0];
}

std::uint32_t open_additive(std::uint32_t value, int nbits) {
  if (nbits < 0 || nbits > u32_bits) {
    throw std::invalid_argument("Invalid additive open width");
  }
  if (nbits == 0) return 0;
  const std::vector<int> widths {nbits};
  const auto other = exchange_shares(pack_words({word(value)}, widths));
  const auto peer_share = static_cast<std::uint32_t>(unpack_words(other, widths)[0].lo);
  return (value + peer_share) & static_cast<std::uint32_t>(word::low_mask(nbits));
}

} // namespace share
