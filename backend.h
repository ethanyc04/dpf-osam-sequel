#ifndef BACKEND_H
#define BACKEND_H

#include "types.h"

#include <cstddef>
#include <cstdint>
#include <vector>

// Each online party runs in its own thread and explicitly selects ID 0 or 1.
void set_party_id(int);
int party_id();
const char* backend_name();
void send_addr(int x);
int recv_addr();
void send_word(int dst_party, word x);
word recv_word(int src_party);

// One call sends one message, including empty messages.
void send_bytes(int dst_party, const std::vector<std::uint8_t>& values);
// Consumes one message; throws runtime_error if its length differs from nbytes.
std::vector<std::uint8_t> recv_bytes(int src_party, std::size_t nbytes);

#endif
