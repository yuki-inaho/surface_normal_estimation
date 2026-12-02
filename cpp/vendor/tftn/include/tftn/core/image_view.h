#ifndef TFTN_CORE_IMAGE_VIEW_H_
#define TFTN_CORE_IMAGE_VIEW_H_

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace tftn {
namespace core {

/**
 * @brief Lightweight non-owning two-dimensional image view.
 *
 * The stride is expressed in elements rather than bytes. The view does not
 * allocate, copy, or free memory and is therefore suitable for integrating
 * 3F2N with OpenCV, CUDA host buffers, ROS messages, or application-owned
 * arrays without introducing an additional container dependency.
 */
template <typename T>
class ImageView {
 public:
  using value_type = T;
  using element_type = typename std::remove_const<T>::type;

  constexpr ImageView() noexcept = default;

  ImageView(T* data,
            std::size_t width,
            std::size_t height,
            std::size_t stride_elements = 0)
      : data_(data),
        width_(width),
        height_(height),
        stride_(stride_elements == 0 ? width : stride_elements) {
    if ((width_ != 0 || height_ != 0) && data_ == nullptr) {
      throw std::invalid_argument("ImageView data must not be null");
    }
    if (height_ != 0 && stride_ < width_) {
      throw std::invalid_argument("ImageView stride must be at least width");
    }
    if (width_ != 0 && height_ != 0) {
      const std::size_t maximum_index =
          std::numeric_limits<std::size_t>::max();
      if (height_ - 1U >
          (maximum_index - (width_ - 1U)) / stride_) {
        throw std::invalid_argument("ImageView extent overflows size_t");
      }
    }
  }

  template <typename U,
            typename std::enable_if<
                std::is_convertible<U*, T*>::value,
                int>::type = 0>
  ImageView(const ImageView<U>& other) noexcept
      : data_(other.data()),
        width_(other.width()),
        height_(other.height()),
        stride_(other.stride()) {}

  [[nodiscard]] constexpr T* data() const noexcept { return data_; }
  [[nodiscard]] constexpr std::size_t width() const noexcept { return width_; }
  [[nodiscard]] constexpr std::size_t height() const noexcept { return height_; }
  [[nodiscard]] constexpr std::size_t stride() const noexcept { return stride_; }
  [[nodiscard]] constexpr bool empty() const noexcept {
    return data_ == nullptr || width_ == 0 || height_ == 0;
  }

  [[nodiscard]] T* row(std::size_t y) const noexcept {
    return data_ + y * stride_;
  }

  [[nodiscard]] T& operator()(std::size_t y, std::size_t x) const noexcept {
    return row(y)[x];
  }

 private:
  T* data_ = nullptr;
  std::size_t width_ = 0;
  std::size_t height_ = 0;
  std::size_t stride_ = 0;
};

}  // namespace core
}  // namespace tftn

#endif  // TFTN_CORE_IMAGE_VIEW_H_
