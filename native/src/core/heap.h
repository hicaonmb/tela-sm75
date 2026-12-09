#pragma once

#include "core/ring.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace h3 {

enum class HostPin : std::uint8_t { tail, unpinned };

class Heap {
 public:
  static constexpr std::size_t k_no_tail = std::numeric_limits<std::size_t>::max();

  Heap() = default;
  ~Heap() noexcept;
  Heap(const Heap&) = delete;
  Heap& operator=(const Heap&) = delete;

  void* alloc(std::size_t bytes, std::size_t align = 256);
  void* alloc_unmapped(std::size_t bytes, std::size_t align = 256);
  void reserve_host(std::size_t bytes, std::size_t pin_from_bytes = k_no_tail);
  void pin_host_tail(std::size_t from_bytes);
  void unpin_host() noexcept;
  void align_granularity();
  void reset();
  void set_resident(std::size_t keep_bytes, cudaStream_t stream, HostPin pin = HostPin::tail);
  void park(cudaStream_t stream, HostPin pin = HostPin::tail);
  void restore(cudaStream_t stream);
  std::size_t used() const { return used_; }
  std::size_t mapped() const { return mapped_; }
  std::size_t granularity() const { return granularity_; }
  std::uintptr_t base_address() const { return base_; }
  const std::byte* host_at(std::size_t offset) const;
  std::byte* host_mut_at(std::size_t offset);
  bool is_parked() const { return is_parked_; }
  bool has_host() const noexcept { return host_ != nullptr; }
  bool host_is_pinned() const noexcept { return host_ && host_->is_pinned(); }
  std::size_t host_pinned_bytes() const noexcept { return host_ ? host_->pinned_bytes() : 0; }
  std::size_t host_pinned_offset() const noexcept { return host_ ? host_->pinned_offset() : 0; }

 private:
  void ensure_reserved();
  void ensure_host(std::size_t bytes, std::size_t pin_from_bytes = k_no_tail);
  void apply_pin_tail(std::size_t from_bytes, std::size_t end);

  std::uintptr_t base_ = 0;
  std::size_t reserved_ = 0, mapped_ = 0, virtual_mapped_ = 0, used_ = 0, granularity_ = 0;
  std::size_t tail_start_ = k_no_tail;
  std::size_t host_reserved_ = 0;
  std::size_t host_pin_from_ = k_no_tail;
  std::size_t host_pin_end_ = 0;
  std::size_t host_pin_failed_span_ = k_no_tail;
  int device_ = 0;
  std::vector<unsigned long long> handles_;
  std::vector<std::size_t> sizes_;
  std::unique_ptr<Pinned> host_;
  bool is_parked_ = false;
  bool host_valid_ = false;
  std::size_t host_snap_begin_ = 0;  // host_valid_ mirrors [host_snap_begin_, used_); below it the host is stale
  bool host_defer_pin_ = false;
};

}
