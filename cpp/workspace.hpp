#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>

namespace patchnormals {

// Each kernel writes the elements it uses before reading them. Growing the
// buffers without value-initialization avoids a serial clear before OpenMP.
template <class T>
class FrameBuffer {
public:
    T* acquire(std::size_t size) {
        if (size > capacity_) {
            data_.reset(new T[size]);
            capacity_ = size;
        }
        return data_.get();
    }

private:
    std::unique_ptr<T[]> data_;
    std::size_t capacity_ = 0;
};

struct Workspace {
    std::mutex mutex;
    FrameBuffer<std::uint8_t> valid;
    FrameBuffer<double> inverse_depth;
    FrameBuffer<double> targets;
};

}  // namespace patchnormals
