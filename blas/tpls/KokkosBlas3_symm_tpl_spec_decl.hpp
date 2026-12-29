// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOSBLAS3_SYMM_TPL_SPEC_DECL_HPP
#define KOKKOSBLAS3_SYMM_TPL_SPEC_DECL_HPP

#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <KokkosKernels_ArithTraits.hpp>

namespace KokkosBlas {
namespace Impl {

// Parameters of a column-major SYMM. Column-major TPLs see LayoutRight matrices
// as their transpose, so they compute C^T = beta*C^T + alpha*B^T*A for a product
// from the left: the side, the triangle and the extents are all swapped.
template <class IntType>
struct SymmColumnMajorParams {
  template <class AViewType, class BViewType, class CViewType>
  SymmColumnMajorParams(const char kkSide[], const char kkUplo[], const AViewType& A, const BViewType& B,
                        const CViewType& C) {
    constexpr bool isLayoutLeft = std::is_same_v<typename AViewType::array_layout, Kokkos::LayoutLeft>;
    static_assert(isLayoutLeft || std::is_same_v<typename AViewType::array_layout, Kokkos::LayoutRight>);
    const bool isLeft  = (kkSide[0] == 'L') || (kkSide[0] == 'l');
    const bool isUpper = (kkUplo[0] == 'U') || (kkUplo[0] == 'u');

    side = (isLeft == isLayoutLeft) ? 'L' : 'R';
    uplo = (isUpper == isLayoutLeft) ? 'U' : 'L';
    m    = static_cast<IntType>(C.extent(isLayoutLeft ? 0 : 1));
    n    = static_cast<IntType>(C.extent(isLayoutLeft ? 1 : 0));
    // Distance between two consecutive columns (LayoutLeft) or rows (LayoutRight)
    lda = static_cast<IntType>(A.stride(isLayoutLeft ? 1 : 0));
    ldb = static_cast<IntType>(B.stride(isLayoutLeft ? 1 : 0));
    ldc = static_cast<IntType>(C.stride(isLayoutLeft ? 1 : 0));
  }

  char side, uplo;
  IntType m, n, lda, ldb, ldc;
};

}  // namespace Impl
}  // namespace KokkosBlas

#if defined(KOKKOSKERNELS_ENABLE_TPL_BLAS)
#include "KokkosBlas_Host_tpl.hpp"

namespace KokkosBlas {
namespace Impl {

template <class AViewType, class BViewType, class CViewType>
void blasSymmWrapper(const char side[], const char uplo[], typename AViewType::const_value_type& alpha,
                     const AViewType& A, const BViewType& B, typename CViewType::const_value_type& beta,
                     const CViewType& C) {
  using Scalar = typename AViewType::non_const_value_type;

  Kokkos::Profiling::ScopedRegion region("KokkosBlas::symm[TPL_BLAS," + KokkosKernels::ArithTraits<Scalar>::name() +
                                         "]");
  const SymmColumnMajorParams<KK_INT> p(side, uplo, A, B, C);

  if constexpr (KokkosKernels::ArithTraits<Scalar>::is_complex) {
    using StdScalar = std::complex<typename KokkosKernels::ArithTraits<Scalar>::mag_type>;
    const StdScalar alpha_val(alpha), beta_val(beta);
    HostBlas<StdScalar>::symm(p.side, p.uplo, p.m, p.n, alpha_val, reinterpret_cast<const StdScalar*>(A.data()), p.lda,
                              reinterpret_cast<const StdScalar*>(B.data()), p.ldb, beta_val,
                              reinterpret_cast<StdScalar*>(C.data()), p.ldc);
  } else {
    HostBlas<Scalar>::symm(p.side, p.uplo, p.m, p.n, alpha, A.data(), p.lda, B.data(), p.ldb, beta, C.data(), p.ldc);
  }
}

#define KOKKOSBLAS3_SYMM_BLAS(SCALAR, LAYOUT)                                                                       \
  template <typename ExecSpace, bool ETI_SPEC_AVAIL>                                                                \
    requires(std::is_same_v<typename ExecSpace::memory_space, Kokkos::HostSpace>)                                   \
  struct SYMM<ExecSpace, Kokkos::View<const SCALAR**, LAYOUT, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
              Kokkos::View<const SCALAR**, LAYOUT, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,            \
              Kokkos::View<SCALAR**, LAYOUT, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true,            \
              ETI_SPEC_AVAIL> {                                                                                     \
    using AViewType = Kokkos::View<const SCALAR**, LAYOUT, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;    \
    using BViewType = Kokkos::View<const SCALAR**, LAYOUT, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;    \
    using CViewType = Kokkos::View<SCALAR**, LAYOUT, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;          \
                                                                                                                    \
    static void symm(const ExecSpace& /* space */, const char side[], const char uplo[],                            \
                     typename AViewType::const_value_type& alpha, const AViewType& A, const BViewType& B,           \
                     typename CViewType::const_value_type& beta, const CViewType& C) {                              \
      blasSymmWrapper(side, uplo, alpha, A, B, beta, C);                                                            \
    }                                                                                                               \
  };

KOKKOSBLAS3_SYMM_BLAS(float, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYMM_BLAS(float, Kokkos::LayoutRight)
KOKKOSBLAS3_SYMM_BLAS(double, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYMM_BLAS(double, Kokkos::LayoutRight)
KOKKOSBLAS3_SYMM_BLAS(Kokkos::complex<float>, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYMM_BLAS(Kokkos::complex<float>, Kokkos::LayoutRight)
KOKKOSBLAS3_SYMM_BLAS(Kokkos::complex<double>, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYMM_BLAS(Kokkos::complex<double>, Kokkos::LayoutRight)

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // KOKKOSKERNELS_ENABLE_TPL_BLAS

// cuBLAS
#if defined(KOKKOSKERNELS_ENABLE_TPL_CUBLAS)
#include <KokkosBlas_tpl_spec.hpp>

namespace KokkosBlas {
namespace Impl {

template <class AViewType, class BViewType, class CViewType>
void cublasSymmWrapper(const Kokkos::Cuda& space, const char side[], const char uplo[],
                       typename AViewType::const_value_type& alpha, const AViewType& A, const BViewType& B,
                       typename CViewType::const_value_type& beta, const CViewType& C) {
  using Scalar = typename AViewType::non_const_value_type;

  Kokkos::Profiling::ScopedRegion region("KokkosBlas::symm[TPL_CUBLAS," + KokkosKernels::ArithTraits<Scalar>::name() +
                                         "]");
  const SymmColumnMajorParams<int> p(side, uplo, A, B, C);
  const cublasSideMode_t tplSide = side_mode_kk_to_cublas(&p.side);
  const cublasFillMode_t fill    = fill_mode_kk_to_cublas(p.uplo);

  KokkosBlas::Impl::CudaBlasSingleton& s = KokkosBlas::Impl::CudaBlasSingleton::singleton(space.cuda_device());
  KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSetStream(s.handle, space.cuda_stream()));
  if constexpr (std::is_same_v<Scalar, float>) {
    KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSsymm(s.handle, tplSide, fill, p.m, p.n, &alpha, A.data(), p.lda, B.data(),
                                                 p.ldb, &beta, C.data(), p.ldc));
  } else if constexpr (std::is_same_v<Scalar, double>) {
    KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasDsymm(s.handle, tplSide, fill, p.m, p.n, &alpha, A.data(), p.lda, B.data(),
                                                 p.ldb, &beta, C.data(), p.ldc));
  } else if constexpr (std::is_same_v<Scalar, Kokkos::complex<float> >) {
    KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(
        cublasCsymm(s.handle, tplSide, fill, p.m, p.n, reinterpret_cast<const cuComplex*>(&alpha),
                    reinterpret_cast<const cuComplex*>(A.data()), p.lda, reinterpret_cast<const cuComplex*>(B.data()),
                    p.ldb, reinterpret_cast<const cuComplex*>(&beta), reinterpret_cast<cuComplex*>(C.data()), p.ldc));
  } else {
    static_assert(std::is_same_v<Scalar, Kokkos::complex<double> >);
    KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasZsymm(
        s.handle, tplSide, fill, p.m, p.n, reinterpret_cast<const cuDoubleComplex*>(&alpha),
        reinterpret_cast<const cuDoubleComplex*>(A.data()), p.lda, reinterpret_cast<const cuDoubleComplex*>(B.data()),
        p.ldb, reinterpret_cast<const cuDoubleComplex*>(&beta), reinterpret_cast<cuDoubleComplex*>(C.data()), p.ldc));
  }
  KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSetStream(s.handle, NULL));
}

#define KOKKOSBLAS3_SYMM_CUBLAS(SCALAR, LAYOUT)                                                                       \
  template <bool ETI_SPEC_AVAIL>                                                                                      \
  struct SYMM<                                                                                                        \
      Kokkos::Cuda, Kokkos::View<const SCALAR**, LAYOUT, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,     \
      Kokkos::View<const SCALAR**, LAYOUT, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,                   \
      Kokkos::View<SCALAR**, LAYOUT, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true, ETI_SPEC_AVAIL> { \
    using AViewType = Kokkos::View<const SCALAR**, LAYOUT, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;   \
    using BViewType = Kokkos::View<const SCALAR**, LAYOUT, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;   \
    using CViewType = Kokkos::View<SCALAR**, LAYOUT, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;         \
                                                                                                                      \
    static void symm(const Kokkos::Cuda& space, const char side[], const char uplo[],                                 \
                     typename AViewType::const_value_type& alpha, const AViewType& A, const BViewType& B,             \
                     typename CViewType::const_value_type& beta, const CViewType& C) {                                \
      cublasSymmWrapper(space, side, uplo, alpha, A, B, beta, C);                                                     \
    }                                                                                                                 \
  };

KOKKOSBLAS3_SYMM_CUBLAS(float, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYMM_CUBLAS(float, Kokkos::LayoutRight)
KOKKOSBLAS3_SYMM_CUBLAS(double, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYMM_CUBLAS(double, Kokkos::LayoutRight)
KOKKOSBLAS3_SYMM_CUBLAS(Kokkos::complex<float>, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYMM_CUBLAS(Kokkos::complex<float>, Kokkos::LayoutRight)
KOKKOSBLAS3_SYMM_CUBLAS(Kokkos::complex<double>, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYMM_CUBLAS(Kokkos::complex<double>, Kokkos::LayoutRight)

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // KOKKOSKERNELS_ENABLE_TPL_CUBLAS

// rocBLAS
#if defined(KOKKOSKERNELS_ENABLE_TPL_ROCBLAS)
#include <KokkosBlas_tpl_spec.hpp>

namespace KokkosBlas {
namespace Impl {

template <class AViewType, class BViewType, class CViewType>
void rocblasSymmWrapper(const Kokkos::HIP& space, const char side[], const char uplo[],
                        typename AViewType::const_value_type& alpha, const AViewType& A, const BViewType& B,
                        typename CViewType::const_value_type& beta, const CViewType& C) {
  using Scalar = typename AViewType::non_const_value_type;

  Kokkos::Profiling::ScopedRegion region("KokkosBlas::symm[TPL_ROCBLAS," + KokkosKernels::ArithTraits<Scalar>::name() +
                                         "]");
  const SymmColumnMajorParams<rocblas_int> p(side, uplo, A, B, C);
  const rocblas_side tplSide = side_mode_kk_to_rocblas(&p.side);
  const rocblas_fill fill    = fill_mode_kk_to_rocblas(p.uplo);

  KokkosBlas::Impl::RocBlasSingleton& s = KokkosBlas::Impl::RocBlasSingleton::singleton();
  KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_set_stream(s.handle, space.hip_stream()));
  if constexpr (std::is_same_v<Scalar, float>) {
    KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_ssymm(s.handle, tplSide, fill, p.m, p.n, &alpha, A.data(), p.lda,
                                                    B.data(), p.ldb, &beta, C.data(), p.ldc));
  } else if constexpr (std::is_same_v<Scalar, double>) {
    KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_dsymm(s.handle, tplSide, fill, p.m, p.n, &alpha, A.data(), p.lda,
                                                    B.data(), p.ldb, &beta, C.data(), p.ldc));
  } else if constexpr (std::is_same_v<Scalar, Kokkos::complex<float> >) {
    KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_csymm(s.handle, tplSide, fill, p.m, p.n,
                                                    reinterpret_cast<const rocblas_float_complex*>(&alpha),
                                                    reinterpret_cast<const rocblas_float_complex*>(A.data()), p.lda,
                                                    reinterpret_cast<const rocblas_float_complex*>(B.data()), p.ldb,
                                                    reinterpret_cast<const rocblas_float_complex*>(&beta),
                                                    reinterpret_cast<rocblas_float_complex*>(C.data()), p.ldc));
  } else {
    static_assert(std::is_same_v<Scalar, Kokkos::complex<double> >);
    KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_zsymm(s.handle, tplSide, fill, p.m, p.n,
                                                    reinterpret_cast<const rocblas_double_complex*>(&alpha),
                                                    reinterpret_cast<const rocblas_double_complex*>(A.data()), p.lda,
                                                    reinterpret_cast<const rocblas_double_complex*>(B.data()), p.ldb,
                                                    reinterpret_cast<const rocblas_double_complex*>(&beta),
                                                    reinterpret_cast<rocblas_double_complex*>(C.data()), p.ldc));
  }
  KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_set_stream(s.handle, NULL));
}

#define KOKKOSBLAS3_SYMM_ROCBLAS(SCALAR, LAYOUT)                                                                     \
  template <bool ETI_SPEC_AVAIL>                                                                                     \
  struct SYMM<                                                                                                       \
      Kokkos::HIP, Kokkos::View<const SCALAR**, LAYOUT, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,      \
      Kokkos::View<const SCALAR**, LAYOUT, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,                   \
      Kokkos::View<SCALAR**, LAYOUT, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true, ETI_SPEC_AVAIL> { \
    using AViewType = Kokkos::View<const SCALAR**, LAYOUT, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;   \
    using BViewType = Kokkos::View<const SCALAR**, LAYOUT, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;   \
    using CViewType = Kokkos::View<SCALAR**, LAYOUT, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;         \
                                                                                                                     \
    static void symm(const Kokkos::HIP& space, const char side[], const char uplo[],                                 \
                     typename AViewType::const_value_type& alpha, const AViewType& A, const BViewType& B,            \
                     typename CViewType::const_value_type& beta, const CViewType& C) {                               \
      rocblasSymmWrapper(space, side, uplo, alpha, A, B, beta, C);                                                   \
    }                                                                                                                \
  };

KOKKOSBLAS3_SYMM_ROCBLAS(float, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYMM_ROCBLAS(float, Kokkos::LayoutRight)
KOKKOSBLAS3_SYMM_ROCBLAS(double, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYMM_ROCBLAS(double, Kokkos::LayoutRight)
KOKKOSBLAS3_SYMM_ROCBLAS(Kokkos::complex<float>, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYMM_ROCBLAS(Kokkos::complex<float>, Kokkos::LayoutRight)
KOKKOSBLAS3_SYMM_ROCBLAS(Kokkos::complex<double>, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYMM_ROCBLAS(Kokkos::complex<double>, Kokkos::LayoutRight)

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

template <class AViewType, class BViewType, class CViewType>
void onemklSymmWrapper(const Kokkos::SYCL& space, const char side[], const char uplo[],
                       typename AViewType::const_value_type& alpha, const AViewType& A, const BViewType& B,
                       typename CViewType::const_value_type& beta, const CViewType& C) {
  using Scalar = typename AViewType::non_const_value_type;

  Kokkos::Profiling::ScopedRegion region("KokkosBlas::symm[TPL_ONEMKL," + KokkosKernels::ArithTraits<Scalar>::name() +
                                         "]");
  // Same precaution as in gemv: do not rely on oneMKL to ignore C when beta is zero
  if (beta == KokkosKernels::ArithTraits<Scalar>::zero()) {
    Kokkos::deep_copy(space, C, KokkosKernels::ArithTraits<Scalar>::zero());
  }

  const SymmColumnMajorParams<std::int64_t> p(side, uplo, A, B, C);
  const oneapi::mkl::side tplSide = side_mode_kk_to_onemkl(p.side);
  const oneapi::mkl::uplo fill    = fill_mode_kk_to_onemkl(p.uplo);
  // Kokkos::complex is mapped to std::complex
  using StdScalar = typename kokkos_to_std_type_map<Scalar, KokkosKernels::ArithTraits<Scalar>::is_complex>::type;
  const StdScalar alpha_val(alpha), beta_val(beta);
  oneapi::mkl::blas::column_major::symm(
      space.sycl_queue(), tplSide, fill, p.m, p.n, alpha_val, reinterpret_cast<const StdScalar*>(A.data()), p.lda,
      reinterpret_cast<const StdScalar*>(B.data()), p.ldb, beta_val, reinterpret_cast<StdScalar*>(C.data()), p.ldc);
}

#define KOKKOSBLAS3_SYMM_ONEMKL(SCALAR, LAYOUT)                                                                       \
  template <bool ETI_SPEC_AVAIL>                                                                                      \
  struct SYMM<                                                                                                        \
      Kokkos::SYCL, Kokkos::View<const SCALAR**, LAYOUT, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,     \
      Kokkos::View<const SCALAR**, LAYOUT, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,                   \
      Kokkos::View<SCALAR**, LAYOUT, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true, ETI_SPEC_AVAIL> { \
    using AViewType = Kokkos::View<const SCALAR**, LAYOUT, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;   \
    using BViewType = Kokkos::View<const SCALAR**, LAYOUT, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;   \
    using CViewType = Kokkos::View<SCALAR**, LAYOUT, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;         \
                                                                                                                      \
    static void symm(const Kokkos::SYCL& space, const char side[], const char uplo[],                                 \
                     typename AViewType::const_value_type& alpha, const AViewType& A, const BViewType& B,             \
                     typename CViewType::const_value_type& beta, const CViewType& C) {                                \
      onemklSymmWrapper(space, side, uplo, alpha, A, B, beta, C);                                                     \
    }                                                                                                                 \
  };

KOKKOSBLAS3_SYMM_ONEMKL(float, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYMM_ONEMKL(float, Kokkos::LayoutRight)
KOKKOSBLAS3_SYMM_ONEMKL(double, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYMM_ONEMKL(double, Kokkos::LayoutRight)
KOKKOSBLAS3_SYMM_ONEMKL(Kokkos::complex<float>, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYMM_ONEMKL(Kokkos::complex<float>, Kokkos::LayoutRight)
KOKKOSBLAS3_SYMM_ONEMKL(Kokkos::complex<double>, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYMM_ONEMKL(Kokkos::complex<double>, Kokkos::LayoutRight)

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // KOKKOSKERNELS_ENABLE_TPL_MKL && KOKKOS_ENABLE_SYCL

#endif  // KOKKOSBLAS3_SYMM_TPL_SPEC_DECL_HPP
