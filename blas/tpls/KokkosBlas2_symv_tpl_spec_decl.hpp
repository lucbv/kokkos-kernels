// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOSBLAS2_SYMV_TPL_SPEC_DECL_HPP_
#define KOKKOSBLAS2_SYMV_TPL_SPEC_DECL_HPP_

#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <KokkosKernels_ArithTraits.hpp>

namespace KokkosBlas {
namespace Impl {

// Column-major TPLs see a LayoutRight matrix as its transpose, so the triangle
// that the user stored as upper is lower for the TPL, and vice versa.
template <class Layout>
char symvColumnMajorUplo(const char uplo[]) {
  const bool isUpper = (uplo[0] == 'U') || (uplo[0] == 'u');
  return (isUpper == std::is_same_v<Layout, Kokkos::LayoutLeft>) ? 'U' : 'L';
}

// Distance between two consecutive columns (LayoutLeft) or rows (LayoutRight).
template <class AViewType>
auto symvLeadingDimension(const AViewType& A) {
  return std::is_same_v<typename AViewType::array_layout, Kokkos::LayoutRight> ? A.stride(0) : A.stride(1);
}

}  // namespace Impl
}  // namespace KokkosBlas

#ifdef KOKKOSKERNELS_ENABLE_TPL_BLAS
#include "KokkosBlas_Host_tpl.hpp"

namespace KokkosBlas {
namespace Impl {

  template <class AViewType, class XViewType, class YViewType, bool Hermitian>
void blasSymvWrapper(const char uplo[], typename AViewType::const_value_type& alpha, const AViewType& A,
                     const XViewType& x, typename YViewType::const_value_type& beta, const YViewType& y) {
  using Scalar = typename AViewType::non_const_value_type;

  Kokkos::Profiling::ScopedRegion region("KokkosBlas::symv[TPL_BLAS," + KokkosKernels::ArithTraits<Scalar>::name() +
                                         "]");
  const char blasUplo  = symvColumnMajorUplo<typename AViewType::array_layout>(uplo);
  const KK_INT N       = static_cast<KK_INT>(A.extent(0));
  const KK_INT LDA     = static_cast<KK_INT>(symvLeadingDimension(A));
  constexpr KK_INT one = 1;

  if constexpr (KokkosKernels::ArithTraits<Scalar>::is_complex) {
    using StdScalar = std::complex<typename KokkosKernels::ArithTraits<Scalar>::mag_type>;
    const StdScalar alpha_val(alpha), beta_val(beta);
    if constexpr (Hermitian) {
      HostBlas<StdScalar>::hemv(blasUplo, N, alpha_val, reinterpret_cast<const StdScalar*>(A.data()), LDA,
                                reinterpret_cast<const StdScalar*>(x.data()), one, beta_val,
                                reinterpret_cast<StdScalar*>(y.data()), one);
    } else {
#if defined(KOKKOSBLAS_IMPL_HOST_COMPLEX_SYMV)
      HostBlas<StdScalar>::symv(blasUplo, N, alpha_val, reinterpret_cast<const StdScalar*>(A.data()), LDA,
                                reinterpret_cast<const StdScalar*>(x.data()), one, beta_val,
                                reinterpret_cast<StdScalar*>(y.data()), one);
#endif
    }
  } else {
    HostBlas<Scalar>::symv(blasUplo, N, alpha, A.data(), LDA, x.data(), one, beta, y.data(), one);
  }
}

#define KOKKOSBLAS2_SYMV_BLAS(SCALAR, LAYOUT)                                                                       \
  template <typename ExecSpace, bool Hermitian, bool ETI_SPEC_AVAIL>			                            \
    requires(std::is_same_v<typename ExecSpace::memory_space, Kokkos::HostSpace>)                                   \
  struct SYMV<ExecSpace, Kokkos::View<const SCALAR**, LAYOUT, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
              Kokkos::View<const SCALAR*, LAYOUT, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,             \
              Kokkos::View<SCALAR*, LAYOUT, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, Hermitian, true,  \
              ETI_SPEC_AVAIL> {                                                                                     \
    using AViewType = Kokkos::View<const SCALAR**, LAYOUT, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;    \
    using XViewType = Kokkos::View<const SCALAR*, LAYOUT, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;     \
    using YViewType = Kokkos::View<SCALAR*, LAYOUT, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;           \
                                                                                                                    \
    static void symv(const ExecSpace& /* space */, const char uplo[], typename AViewType::const_value_type& alpha,  \
                     const AViewType& A, const XViewType& x, typename YViewType::const_value_type& beta,            \
                     const YViewType& y) {                                                                          \
      blasSymvWrapper<AViewType, XViewType, YViewType, Hermitian>(uplo, alpha, A, x, beta, y);                      \
    }                                                                                                               \
  };

KOKKOSBLAS2_SYMV_BLAS(float, Kokkos::LayoutLeft)
KOKKOSBLAS2_SYMV_BLAS(float, Kokkos::LayoutRight)
KOKKOSBLAS2_SYMV_BLAS(double, Kokkos::LayoutLeft)
KOKKOSBLAS2_SYMV_BLAS(double, Kokkos::LayoutRight)
KOKKOSBLAS2_SYMV_BLAS(Kokkos::complex<float>, Kokkos::LayoutLeft)
KOKKOSBLAS2_SYMV_BLAS(Kokkos::complex<float>, Kokkos::LayoutRight)
KOKKOSBLAS2_SYMV_BLAS(Kokkos::complex<double>, Kokkos::LayoutLeft)
KOKKOSBLAS2_SYMV_BLAS(Kokkos::complex<double>, Kokkos::LayoutRight)

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // KOKKOSKERNELS_ENABLE_TPL_BLAS

// cuBLAS
#ifdef KOKKOSKERNELS_ENABLE_TPL_CUBLAS
#include <KokkosBlas_tpl_spec.hpp>

namespace KokkosBlas {
namespace Impl {

template <class AViewType, class XViewType, class YViewType>
void cublasSymvWrapper(const Kokkos::Cuda& space, const char uplo[], typename AViewType::const_value_type& alpha,
                       const AViewType& A, const XViewType& x, typename YViewType::const_value_type& beta,
                       const YViewType& y) {
  using Scalar = typename AViewType::non_const_value_type;

  Kokkos::Profiling::ScopedRegion region("KokkosBlas::symv[TPL_CUBLAS," + KokkosKernels::ArithTraits<Scalar>::name() +
                                         "]");
  const cublasFillMode_t fill = fill_mode_kk_to_cublas(symvColumnMajorUplo<typename AViewType::array_layout>(uplo));
  const int N                 = static_cast<int>(A.extent(0));
  const int LDA               = static_cast<int>(symvLeadingDimension(A));
  constexpr int one           = 1;

  KokkosBlas::Impl::CudaBlasSingleton& s = KokkosBlas::Impl::CudaBlasSingleton::singleton(space.cuda_device());
  KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSetStream(s.handle, space.cuda_stream()));
  if constexpr (std::is_same_v<Scalar, float>) {
    KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(
        cublasSsymv(s.handle, fill, N, &alpha, A.data(), LDA, x.data(), one, &beta, y.data(), one));
  } else if constexpr (std::is_same_v<Scalar, double>) {
    KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(
        cublasDsymv(s.handle, fill, N, &alpha, A.data(), LDA, x.data(), one, &beta, y.data(), one));
  } else if constexpr (std::is_same_v<Scalar, Kokkos::complex<float> >) {
    KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(
        cublasCsymv(s.handle, fill, N, reinterpret_cast<const cuComplex*>(&alpha),
                    reinterpret_cast<const cuComplex*>(A.data()), LDA, reinterpret_cast<const cuComplex*>(x.data()),
                    one, reinterpret_cast<const cuComplex*>(&beta), reinterpret_cast<cuComplex*>(y.data()), one));
  } else {
    static_assert(std::is_same_v<Scalar, Kokkos::complex<double> >);
    KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasZsymv(
        s.handle, fill, N, reinterpret_cast<const cuDoubleComplex*>(&alpha),
        reinterpret_cast<const cuDoubleComplex*>(A.data()), LDA, reinterpret_cast<const cuDoubleComplex*>(x.data()),
        one, reinterpret_cast<const cuDoubleComplex*>(&beta), reinterpret_cast<cuDoubleComplex*>(y.data()), one));
  }
  KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSetStream(s.handle, NULL));
}

#define KOKKOSBLAS2_SYMV_CUBLAS(SCALAR, LAYOUT)                                                                      \
  template <bool ETI_SPEC_AVAIL>                                                                                     \
  struct SYMV<                                                                                                       \
      Kokkos::Cuda, Kokkos::View<const SCALAR**, LAYOUT, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,    \
      Kokkos::View<const SCALAR*, LAYOUT, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,                   \
      Kokkos::View<SCALAR*, LAYOUT, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true, ETI_SPEC_AVAIL> { \
    using AViewType = Kokkos::View<const SCALAR**, LAYOUT, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;  \
    using XViewType = Kokkos::View<const SCALAR*, LAYOUT, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;   \
    using YViewType = Kokkos::View<SCALAR*, LAYOUT, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;         \
                                                                                                                     \
    static void symv(const Kokkos::Cuda& space, const char uplo[], typename AViewType::const_value_type& alpha,      \
                     const AViewType& A, const XViewType& x, typename YViewType::const_value_type& beta,             \
                     const YViewType& y) {                                                                           \
      cublasSymvWrapper(space, uplo, alpha, A, x, beta, y);                                                          \
    }                                                                                                                \
  };

KOKKOSBLAS2_SYMV_CUBLAS(float, Kokkos::LayoutLeft)
KOKKOSBLAS2_SYMV_CUBLAS(float, Kokkos::LayoutRight)
KOKKOSBLAS2_SYMV_CUBLAS(double, Kokkos::LayoutLeft)
KOKKOSBLAS2_SYMV_CUBLAS(double, Kokkos::LayoutRight)
KOKKOSBLAS2_SYMV_CUBLAS(Kokkos::complex<float>, Kokkos::LayoutLeft)
KOKKOSBLAS2_SYMV_CUBLAS(Kokkos::complex<float>, Kokkos::LayoutRight)
KOKKOSBLAS2_SYMV_CUBLAS(Kokkos::complex<double>, Kokkos::LayoutLeft)
KOKKOSBLAS2_SYMV_CUBLAS(Kokkos::complex<double>, Kokkos::LayoutRight)

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // KOKKOSKERNELS_ENABLE_TPL_CUBLAS

// rocBLAS
#ifdef KOKKOSKERNELS_ENABLE_TPL_ROCBLAS
#include <KokkosBlas_tpl_spec.hpp>

namespace KokkosBlas {
namespace Impl {

template <class AViewType, class XViewType, class YViewType>
void rocblasSymvWrapper(const Kokkos::HIP& space, const char uplo[], typename AViewType::const_value_type& alpha,
                        const AViewType& A, const XViewType& x, typename YViewType::const_value_type& beta,
                        const YViewType& y) {
  using Scalar = typename AViewType::non_const_value_type;

  Kokkos::Profiling::ScopedRegion region("KokkosBlas::symv[TPL_ROCBLAS," + KokkosKernels::ArithTraits<Scalar>::name() +
                                         "]");
  const rocblas_fill fill   = fill_mode_kk_to_rocblas(symvColumnMajorUplo<typename AViewType::array_layout>(uplo));
  const rocblas_int N       = static_cast<rocblas_int>(A.extent(0));
  const rocblas_int LDA     = static_cast<rocblas_int>(symvLeadingDimension(A));
  constexpr rocblas_int one = 1;

  KokkosBlas::Impl::RocBlasSingleton& s = KokkosBlas::Impl::RocBlasSingleton::singleton();
  KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_set_stream(s.handle, space.hip_stream()));
  if constexpr (std::is_same_v<Scalar, float>) {
    KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(
        rocblas_ssymv(s.handle, fill, N, &alpha, A.data(), LDA, x.data(), one, &beta, y.data(), one));
  } else if constexpr (std::is_same_v<Scalar, double>) {
    KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(
        rocblas_dsymv(s.handle, fill, N, &alpha, A.data(), LDA, x.data(), one, &beta, y.data(), one));
  } else if constexpr (std::is_same_v<Scalar, Kokkos::complex<float> >) {
    KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_csymv(s.handle, fill, N,
                                                    reinterpret_cast<const rocblas_float_complex*>(&alpha),
                                                    reinterpret_cast<const rocblas_float_complex*>(A.data()), LDA,
                                                    reinterpret_cast<const rocblas_float_complex*>(x.data()), one,
                                                    reinterpret_cast<const rocblas_float_complex*>(&beta),
                                                    reinterpret_cast<rocblas_float_complex*>(y.data()), one));
  } else {
    static_assert(std::is_same_v<Scalar, Kokkos::complex<double> >);
    KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_zsymv(s.handle, fill, N,
                                                    reinterpret_cast<const rocblas_double_complex*>(&alpha),
                                                    reinterpret_cast<const rocblas_double_complex*>(A.data()), LDA,
                                                    reinterpret_cast<const rocblas_double_complex*>(x.data()), one,
                                                    reinterpret_cast<const rocblas_double_complex*>(&beta),
                                                    reinterpret_cast<rocblas_double_complex*>(y.data()), one));
  }
  KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_set_stream(s.handle, NULL));
}

#define KOKKOSBLAS2_SYMV_ROCBLAS(SCALAR, LAYOUT)                                                                    \
  template <bool ETI_SPEC_AVAIL>                                                                                    \
  struct SYMV<                                                                                                      \
      Kokkos::HIP, Kokkos::View<const SCALAR**, LAYOUT, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,     \
      Kokkos::View<const SCALAR*, LAYOUT, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,                   \
      Kokkos::View<SCALAR*, LAYOUT, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true, ETI_SPEC_AVAIL> { \
    using AViewType = Kokkos::View<const SCALAR**, LAYOUT, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;  \
    using XViewType = Kokkos::View<const SCALAR*, LAYOUT, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;   \
    using YViewType = Kokkos::View<SCALAR*, LAYOUT, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;         \
                                                                                                                    \
    static void symv(const Kokkos::HIP& space, const char uplo[], typename AViewType::const_value_type& alpha,      \
                     const AViewType& A, const XViewType& x, typename YViewType::const_value_type& beta,            \
                     const YViewType& y) {                                                                          \
      rocblasSymvWrapper(space, uplo, alpha, A, x, beta, y);                                                        \
    }                                                                                                               \
  };

KOKKOSBLAS2_SYMV_ROCBLAS(float, Kokkos::LayoutLeft)
KOKKOSBLAS2_SYMV_ROCBLAS(float, Kokkos::LayoutRight)
KOKKOSBLAS2_SYMV_ROCBLAS(double, Kokkos::LayoutLeft)
KOKKOSBLAS2_SYMV_ROCBLAS(double, Kokkos::LayoutRight)
KOKKOSBLAS2_SYMV_ROCBLAS(Kokkos::complex<float>, Kokkos::LayoutLeft)
KOKKOSBLAS2_SYMV_ROCBLAS(Kokkos::complex<float>, Kokkos::LayoutRight)
KOKKOSBLAS2_SYMV_ROCBLAS(Kokkos::complex<double>, Kokkos::LayoutLeft)
KOKKOSBLAS2_SYMV_ROCBLAS(Kokkos::complex<double>, Kokkos::LayoutRight)

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // KOKKOSKERNELS_ENABLE_TPL_ROCBLAS

// oneMKL
#if defined(KOKKOSKERNELS_ENABLE_TPL_MKL) && defined(KOKKOS_ENABLE_SYCL)
#include <mkl.h>
#include <oneapi/mkl/blas.hpp>
#include <KokkosBlas_tpl_spec.hpp>

namespace KokkosBlas {
namespace Impl {

template <class AViewType, class XViewType, class YViewType>
void onemklSymvWrapper(const Kokkos::SYCL& space, const char uplo[], typename AViewType::const_value_type& alpha,
                       const AViewType& A, const XViewType& x, typename YViewType::const_value_type& beta,
                       const YViewType& y) {
  using Scalar = typename AViewType::non_const_value_type;

  Kokkos::Profiling::ScopedRegion region("KokkosBlas::symv[TPL_ONEMKL," + KokkosKernels::ArithTraits<Scalar>::name() +
                                         "]");
  // Same precaution as in gemv: do not rely on oneMKL to ignore y when beta is zero
  if (beta == KokkosKernels::ArithTraits<Scalar>::zero()) {
    Kokkos::deep_copy(space, y, KokkosKernels::ArithTraits<Scalar>::zero());
  }

  // oneMKL has a row-major interface, so uplo never needs to be flipped
  const oneapi::mkl::uplo fill = fill_mode_kk_to_onemkl(uplo[0]);
  const std::int64_t N         = A.extent(0);
  const std::int64_t LDA       = symvLeadingDimension(A);
  // Kokkos::complex is mapped to std::complex
  using StdScalar = typename kokkos_to_std_type_map<Scalar, KokkosKernels::ArithTraits<Scalar>::is_complex>::type;
  const StdScalar alpha_val(alpha), beta_val(beta);
  const StdScalar* a = reinterpret_cast<const StdScalar*>(A.data());
  const StdScalar* b = reinterpret_cast<const StdScalar*>(x.data());
  StdScalar* c       = reinterpret_cast<StdScalar*>(y.data());
  if constexpr (std::is_same_v<typename AViewType::array_layout, Kokkos::LayoutRight>) {
    oneapi::mkl::blas::row_major::symv(space.sycl_queue(), fill, N, alpha_val, a, LDA, b, 1, beta_val, c, 1);
  } else {
    oneapi::mkl::blas::column_major::symv(space.sycl_queue(), fill, N, alpha_val, a, LDA, b, 1, beta_val, c, 1);
  }
}

#define KOKKOSBLAS2_SYMV_ONEMKL(SCALAR, LAYOUT)                                                                      \
  template <bool ETI_SPEC_AVAIL>                                                                                     \
  struct SYMV<                                                                                                       \
      Kokkos::SYCL, Kokkos::View<const SCALAR**, LAYOUT, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,    \
      Kokkos::View<const SCALAR*, LAYOUT, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,                   \
      Kokkos::View<SCALAR*, LAYOUT, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true, ETI_SPEC_AVAIL> { \
    using AViewType = Kokkos::View<const SCALAR**, LAYOUT, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;  \
    using XViewType = Kokkos::View<const SCALAR*, LAYOUT, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;   \
    using YViewType = Kokkos::View<SCALAR*, LAYOUT, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;         \
                                                                                                                     \
    static void symv(const Kokkos::SYCL& space, const char uplo[], typename AViewType::const_value_type& alpha,      \
                     const AViewType& A, const XViewType& x, typename YViewType::const_value_type& beta,             \
                     const YViewType& y) {                                                                           \
      onemklSymvWrapper(space, uplo, alpha, A, x, beta, y);                                                          \
    }                                                                                                                \
  };

KOKKOSBLAS2_SYMV_ONEMKL(float, Kokkos::LayoutLeft)
KOKKOSBLAS2_SYMV_ONEMKL(float, Kokkos::LayoutRight)
KOKKOSBLAS2_SYMV_ONEMKL(double, Kokkos::LayoutLeft)
KOKKOSBLAS2_SYMV_ONEMKL(double, Kokkos::LayoutRight)
KOKKOSBLAS2_SYMV_ONEMKL(Kokkos::complex<float>, Kokkos::LayoutLeft)
KOKKOSBLAS2_SYMV_ONEMKL(Kokkos::complex<float>, Kokkos::LayoutRight)
KOKKOSBLAS2_SYMV_ONEMKL(Kokkos::complex<double>, Kokkos::LayoutLeft)
KOKKOSBLAS2_SYMV_ONEMKL(Kokkos::complex<double>, Kokkos::LayoutRight)

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // KOKKOSKERNELS_ENABLE_TPL_MKL && KOKKOS_ENABLE_SYCL

#endif  // KOKKOSBLAS2_SYMV_TPL_SPEC_DECL_HPP_
