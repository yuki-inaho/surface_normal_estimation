#pragma once

#include <nanobind/ndarray.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace depth_normals::binding {

template <typename T, std::size_t Dimensions>
using Array = nanobind::ndarray<T, nanobind::ndim<Dimensions>, nanobind::c_contig,
                               nanobind::device::cpu>;

inline std::size_t checked_product(std::size_t a, std::size_t b, const char* name) {
    constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    if (a != 0 && b > limit / a) {
        throw std::invalid_argument(std::string(name) + " size exceeds addressable storage");
    }
    return a * b;
}

struct MemoryRange {
    std::uintptr_t first;
    std::uintptr_t last;
};

inline MemoryRange memory_range(const void* pointer, std::size_t count, std::size_t item_size) {
    const auto bytes = checked_product(count, item_size, "array byte");
    const auto first = reinterpret_cast<std::uintptr_t>(pointer);
    if (bytes > std::numeric_limits<std::uintptr_t>::max() - first) {
        throw std::invalid_argument("array address range overflows");
    }
    return {first, first + bytes};
}

inline bool overlaps(MemoryRange a, MemoryRange b) {
    return a.first < b.last && b.first < a.last && a.first != a.last && b.first != b.last;
}

template <class T>
void validate_normal_arrays(Array<const T, 2> depth, Array<double, 3> normals,
                            Array<std::uint8_t, 2> status) {
    const auto h = depth.shape(0);
    const auto w = depth.shape(1);
    if (!h || !w || h >= std::numeric_limits<int>::max() || w >= std::numeric_limits<int>::max() ||
        normals.shape(0) != h || normals.shape(1) != w || normals.shape(2) != 3 ||
        status.shape(0) != h || status.shape(1) != w) {
        throw std::invalid_argument("depth, normals and status must have matching image shapes");
    }
    const auto pixels = checked_product(h, w, "image");
    const auto count = checked_product(pixels, 3, "normals");
    auto input = memory_range(depth.data(), pixels, sizeof(T));
    auto vector = memory_range(normals.data(), count, sizeof(double));
    auto flags = memory_range(status.data(), pixels, sizeof(std::uint8_t));
    if (overlaps(input, vector) || overlaps(input, flags) || overlaps(vector, flags)) {
        throw std::invalid_argument("output arrays must not overlap input or each other");
    }
}

}  // namespace depth_normals::binding
