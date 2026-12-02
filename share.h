#ifndef SHARE_H
#define SHARE_H

#include "types.h"

#include <cstdint>
#include <vector>

namespace share {

// Pack each value's low widths[i] bits, least-significant bit first, with no
// padding between values. Widths are 0..128; unused final-byte bits are zero.
std::vector<std::uint8_t> pack_words(
    const std::vector<word>& values, const std::vector<int>& widths);
// Requires the exact packed byte count; ignores unused final-byte padding bits.
std::vector<word> unpack_words(
    const std::vector<std::uint8_t>& bytes, const std::vector<int>& widths);

// Open one XOR-shared value to both parties. Parties must call in matching order.
int open(int, int nbits = u32_bits);
word open(word, int nbits = word_bits);

// Open arithmetic shares by addition modulo 2^nbits. Widths are 0..32;
// width zero returns zero without communication. Parties call in matching order.
std::uint32_t open_additive(std::uint32_t value, int nbits = u32_bits);

} // namespace share

#endif
