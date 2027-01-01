// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOSBLAS3_SYRK_TPL_SPEC_DECL_HPP
#define KOKKOSBLAS3_SYRK_TPL_SPEC_DECL_HPP

#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <KokkosKernels_ArithTraits.hpp>

namespace KokkosBlas {
namespace Impl {

// Parameters of a column-major SYRK. Column-major TPLs see LayoutRight matrices
// as their transpose, so A*A^T becomes A^T*A and the other way around, and the
// two triangles of C are swapped.
template <class IntType>
struct SyrkColumnMajorParams {
  template <class AViewType, class CViewType>
  SyrkColumnMajorParams(const char kkUplo[], const char kkTrans[], const AViewType& A, const CViewType& C) {
    constexpr bool isLayoutLeft = std::is_same_v<typename AViewType::array_layout, Kokkos::LayoutLeft>;
    static_assert(isLayoutLeft || std::is_same_v<typename AViewType::array_layout, Kokkos::LayoutRight>);
    const bool isUpper   = (kkUplo[0] == 'U') || (kkUplo[0] == 'u');
    const bool isNoTrans = (kkTrans[0] == 'N') || (kkTrans[0] == 'n');

    uplo  = (isUpper == isLayoutLeft) ? 'U' : 'L';
    trans = (isNoTrans == isLayoutLeft) ? 'N' : 'T';
    n     = static_cast<IntType>(C.extent(0));
    k     = static_cast<IntType>(A.extent(isNoTrans ? 1 : 0));
    // Distance between two consecutive columns (LayoutLeft) or rows (LayoutRight)
    lda = static_cast<IntType>(A.stride(isLayoutLeft ? 1 : 0));
    ldc = static_cast<IntType>(C.stride(isLayoutLeft ? 1 : 0));
  }

  char uplo, trans;
  IntType n, k, lda, ldc;
};

}  // namespace Impl
}  // namespace KokkosBlas

#if defined(KOKKOSKERNELS_ENABLE_TPL_BLAS)
#include "KokkosBlas_Host_tpl.hpp"

namespace KokkosBlas {
namespace Impl {

template <class AViewType, class CViewType>
void blasSyrkWrapper(const char uplo[], const char trans[], typename AViewType::const_value_type& alpha,
                     const AViewType& A, typename CViewType::const_value_type& beta, const CViewType& C) {
  using Scalar = typename AViewType::non_const_value_type;

  Kokkos::Profiling::ScopedRegion region("KokkosBlas::syrk[TPL_BLAS," + KokkosKernels::ArithTraits<Scalar>::name() +
                                         "]");
  const SyrkColumnMajorParams<KK_INT> p(uplo, trans, A, C);

  if constexpr (KokkosKernels::ArithTraits<Scalar>::is_complex) {
    using StdScalar = std::complex<typename KokkosKernels::ArithTraits<Scalar>::mag_type>;
    const StdScalar alpha_val(alpha), beta_val(beta);
    HostBlas<StdScalar>::syrk(p.uplo, p.trans, p.n, p.k, alpha_val, reinterpret_cast<const StdScalar*>(A.data()), p.lda,
                              beta_val, reinterpret_cast<StdScalar*>(C.data()), p.ldc);
  } else {
    HostBlas<Scalar>::syrk(p.uplo, p.trans, p.n, p.k, alpha, A.data(), p.lda, beta, C.data(), p.ldc);
  }
}

#define KOKKOSBLAS3_SYRK_BLAS(SCALAR, LAYOUT)                                                                       \
  template <typename ExecSpace, bool ETI_SPEC_AVAIL>                                                                \
    requires(std::is_same_v<typename ExecSpace::memory_space, Kokkos::HostSpace>)                                   \
  struct SYRK<ExecSpace, Kokkos::View<const SCALAR**, LAYOUT, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
              Kokkos::View<SCALAR**, LAYOUT, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true,            \
              ETI_SPEC_AVAIL> {                                                                                     \
    using AViewType = Kokkos::View<const SCALAR**, LAYOUT, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;    \
    using CViewType = Kokkos::View<SCALAR**, LAYOUT, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;          \
                                                                                                                    \
    static void syrk(const ExecSpace& /* space */, const char uplo[], const char trans[],                           \
                     typename AViewType::const_value_type& alpha, const AViewType& A,                               \
                     typename CViewType::const_value_type& beta, const CViewType& C) {                              \
      blasSyrkWrapper(uplo, trans, alpha, A, beta, C);                                                              \
    }                                                                                                               \
  };

KOKKOSBLAS3_SYRK_BLAS(float, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYRK_BLAS(float, Kokkos::LayoutRight)
KOKKOSBLAS3_SYRK_BLAS(double, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYRK_BLAS(double, Kokkos::LayoutRight)
KOKKOSBLAS3_SYRK_BLAS(Kokkos::complex<float>, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYRK_BLAS(Kokkos::complex<float>, Kokkos::LayoutRight)
KOKKOSBLAS3_SYRK_BLAS(Kokkos::complex<double>, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYRK_BLAS(Kokkos::complex<double>, Kokkos::LayoutRight)

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // KOKKOSKERNELS_ENABLE_TPL_BLAS

// cuBLAS
#if defined(KOKKOSKERNELS_ENABLE_TPL_CUBLAS)
#include <KokkosBlas_tpl_spec.hpp>

namespace KokkosBlas {
namespace Impl {

template <class AViewType, class CViewType>
void cublasSyrkWrapper(const Kokkos::Cuda& space, const char uplo[], const char trans[],
                       typename AViewType::const_value_type& alpha, const AViewType& A,
                       typename CViewType::const_value_type& beta, const CViewType& C) {
  using Scalar = typename AViewType::non_const_value_type;

  Kokkos::Profiling::ScopedRegion region("KokkosBlas::syrk[TPL_CUBLAS," + KokkosKernels::ArithTraits<Scalar>::name() +
                                         "]");
  const SyrkColumnMajorParams<int> p(uplo, trans, A, C);
  const cublasFillMode_t fill      = fill_mode_kk_to_cublas(p.uplo);
  const cublasOperation_t tplTrans = trans_mode_kk_to_cublas(&p.trans);

  KokkosBlas::Impl::CudaBlasSingleton& s = KokkosBlas::Impl::CudaBlasSingleton::singleton(space.cuda_device());
  KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSetStream(s.handle, space.cuda_stream()));
  if constexpr (std::is_same_v<Scalar, float>) {
    KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(
        cublasSsyrk(s.handle, fill, tplTrans, p.n, p.k, &alpha, A.data(), p.lda, &beta, C.data(), p.ldc));
  } else if constexpr (std::is_same_v<Scalar, double>) {
    KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(
        cublasDsyrk(s.handle, fill, tplTrans, p.n, p.k, &alpha, A.data(), p.lda, &beta, C.data(), p.ldc));
  } else if constexpr (std::is_same_v<Scalar, Kokkos::complex<float> >) {
    KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(
        cublasCsyrk(s.handle, fill, tplTrans, p.n, p.k, reinterpret_cast<const cuComplex*>(&alpha),
                    reinterpret_cast<const cuComplex*>(A.data()), p.lda, reinterpret_cast<const cuComplex*>(&beta),
                    reinterpret_cast<cuComplex*>(C.data()), p.ldc));
  } else {
    static_assert(std::is_same_v<Scalar, Kokkos::complex<double> >);
    KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasZsyrk(
        s.handle, fill, tplTrans, p.n, p.k, reinterpret_cast<const cuDoubleComplex*>(&alpha),
        reinterpret_cast<const cuDoubleComplex*>(A.data()), p.lda, reinterpret_cast<const cuDoubleComplex*>(&beta),
        reinterpret_cast<cuDoubleComplex*>(C.data()), p.ldc));
  }
  KOKKOSBLAS_IMPL_CUBLAS_SAFE_CALL(cublasSetStream(s.handle, NULL));
}

#define KOKKOSBLAS3_SYRK_CUBLAS(SCALAR, LAYOUT)                                                                       \
  template <bool ETI_SPEC_AVAIL>                                                                                      \
  struct SYRK<                                                                                                        \
      Kokkos::Cuda, Kokkos::View<const SCALAR**, LAYOUT, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,     \
      Kokkos::View<SCALAR**, LAYOUT, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true, ETI_SPEC_AVAIL> { \
    using AViewType = Kokkos::View<const SCALAR**, LAYOUT, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;   \
    using CViewType = Kokkos::View<SCALAR**, LAYOUT, Kokkos::Cuda, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;         \
                                                                                                                      \
    static void syrk(const Kokkos::Cuda& space, const char uplo[], const char trans[],                                \
                     typename AViewType::const_value_type& alpha, const AViewType& A,                                 \
                     typename CViewType::const_value_type& beta, const CViewType& C) {                                \
      cublasSyrkWrapper(space, uplo, trans, alpha, A, beta, C);                                                       \
    }                                                                                                                 \
  };

KOKKOSBLAS3_SYRK_CUBLAS(float, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYRK_CUBLAS(float, Kokkos::LayoutRight)
KOKKOSBLAS3_SYRK_CUBLAS(double, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYRK_CUBLAS(double, Kokkos::LayoutRight)
KOKKOSBLAS3_SYRK_CUBLAS(Kokkos::complex<float>, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYRK_CUBLAS(Kokkos::complex<float>, Kokkos::LayoutRight)
KOKKOSBLAS3_SYRK_CUBLAS(Kokkos::complex<double>, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYRK_CUBLAS(Kokkos::complex<double>, Kokkos::LayoutRight)

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // KOKKOSKERNELS_ENABLE_TPL_CUBLAS

// rocBLAS
#if defined(KOKKOSKERNELS_ENABLE_TPL_ROCBLAS)
#include <KokkosBlas_tpl_spec.hpp>

namespace KokkosBlas {
namespace Impl {

template <class AViewType, class CViewType>
void rocblasSyrkWrapper(const Kokkos::HIP& space, const char uplo[], const char trans[],
                        typename AViewType::const_value_type& alpha, const AViewType& A,
                        typename CViewType::const_value_type& beta, const CViewType& C) {
  using Scalar = typename AViewType::non_const_value_type;

  Kokkos::Profiling::ScopedRegion region("KokkosBlas::syrk[TPL_ROCBLAS," + KokkosKernels::ArithTraits<Scalar>::name() +
                                         "]");
  const SyrkColumnMajorParams<rocblas_int> p(uplo, trans, A, C);
  const rocblas_fill fill          = fill_mode_kk_to_rocblas(p.uplo);
  const rocblas_operation tplTrans = trans_mode_kk_to_rocblas(&p.trans);

  KokkosBlas::Impl::RocBlasSingleton& s = KokkosBlas::Impl::RocBlasSingleton::singleton();
  KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_set_stream(s.handle, space.hip_stream()));
  if constexpr (std::is_same_v<Scalar, float>) {
    KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(
        rocblas_ssyrk(s.handle, fill, tplTrans, p.n, p.k, &alpha, A.data(), p.lda, &beta, C.data(), p.ldc));
  } else if constexpr (std::is_same_v<Scalar, double>) {
    KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(
        rocblas_dsyrk(s.handle, fill, tplTrans, p.n, p.k, &alpha, A.data(), p.lda, &beta, C.data(), p.ldc));
  } else if constexpr (std::is_same_v<Scalar, Kokkos::complex<float> >) {
    KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_csyrk(s.handle, fill, tplTrans, p.n, p.k,
                                                    reinterpret_cast<const rocblas_float_complex*>(&alpha),
                                                    reinterpret_cast<const rocblas_float_complex*>(A.data()), p.lda,
                                                    reinterpret_cast<const rocblas_float_complex*>(&beta),
                                                    reinterpret_cast<rocblas_float_complex*>(C.data()), p.ldc));
  } else {
    static_assert(std::is_same_v<Scalar, Kokkos::complex<double> >);
    KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_zsyrk(s.handle, fill, tplTrans, p.n, p.k,
                                                    reinterpret_cast<const rocblas_double_complex*>(&alpha),
                                                    reinterpret_cast<const rocblas_double_complex*>(A.data()), p.lda,
                                                    reinterpret_cast<const rocblas_double_complex*>(&beta),
                                                    reinterpret_cast<rocblas_double_complex*>(C.data()), p.ldc));
  }
  KOKKOSBLAS_IMPL_ROCBLAS_SAFE_CALL(rocblas_set_stream(s.handle, NULL));
}

#define KOKKOSBLAS3_SYRK_ROCBLAS(SCALAR, LAYOUT)                                                                     \
  template <bool ETI_SPEC_AVAIL>                                                                                     \
  struct SYRK<                                                                                                       \
      Kokkos::HIP, Kokkos::View<const SCALAR**, LAYOUT, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,      \
      Kokkos::View<SCALAR**, LAYOUT, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true, ETI_SPEC_AVAIL> { \
    using AViewType = Kokkos::View<const SCALAR**, LAYOUT, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;   \
    using CViewType = Kokkos::View<SCALAR**, LAYOUT, Kokkos::HIP, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;         \
                                                                                                                     \
    static void syrk(const Kokkos::HIP& space, const char uplo[], const char trans[],                                \
                     typename AViewType::const_value_type& alpha, const AViewType& A,                                \
                     typename CViewType::const_value_type& beta, const CViewType& C) {                               \
      rocblasSyrkWrapper(space, uplo, trans, alpha, A, beta, C);                                                     \
    }                                                                                                                \
  };

KOKKOSBLAS3_SYRK_ROCBLAS(float, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYRK_ROCBLAS(float, Kokkos::LayoutRight)
KOKKOSBLAS3_SYRK_ROCBLAS(double, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYRK_ROCBLAS(double, Kokkos::LayoutRight)
KOKKOSBLAS3_SYRK_ROCBLAS(Kokkos::complex<float>, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYRK_ROCBLAS(Kokkos::complex<float>, Kokkos::LayoutRight)
KOKKOSBLAS3_SYRK_ROCBLAS(Kokkos::complex<double>, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYRK_ROCBLAS(Kokkos::complex<double>, Kokkos::LayoutRight)

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // KOKKOSKERNELS_ENABLE_TPL_ROCBLAS

// oneMKL
#if defined(KOKKOSKERNELS_ENABLE_TPL_MKL) && defined(KOKKOS_ENABLE_SYCL)
#include <mkl.h>
#include <oneapi/mkl/blas.hpp>
#include <KokkosBlas_tpl_spec.hpp>
#include <KokkosBlas3_syrk_scale_impl.hpp>

namespace KokkosBlas {
namespace Impl {

template <class AViewType, class CViewType>
void onemklSyrkWrapper(const Kokkos::SYCL& space, const char uplo[], const char trans[],
                       typename AViewType::const_value_type& alpha, const AViewType& A,
                       typename CViewType::const_value_type& beta, const CViewType& C) {
  using Scalar = typename AViewType::non_const_value_type;

  Kokkos::Profiling::ScopedRegion region("KokkosBlas::syrk[TPL_ONEMKL," + KokkosKernels::ArithTraits<Scalar>::name() +
                                         "]");
  // Same precaution as in gemv: do not rely on oneMKL to ignore C when beta is zero
  if (beta == KokkosKernels::ArithTraits<Scalar>::zero()) {
    syrkScaleTriangle(space, uplo, beta, C);
  }

  const SyrkColumnMajorParams<std::int64_t> p(uplo, trans, A, C);
  const oneapi::mkl::uplo fill          = fill_mode_kk_to_onemkl(p.uplo);
  const oneapi::mkl::transpose tplTrans = mode_kk_to_onemkl(p.trans);
  // Kokkos::complex is mapped to std::complex
  using StdScalar = typename kokkos_to_std_type_map<Scalar, KokkosKernels::ArithTraits<Scalar>::is_complex>::type;
  const StdScalar alpha_val(alpha), beta_val(beta);
  oneapi::mkl::blas::column_major::syrk(space.sycl_queue(), fill, tplTrans, p.n, p.k, alpha_val,
                                        reinterpret_cast<const StdScalar*>(A.data()), p.lda, beta_val,
                                        reinterpret_cast<StdScalar*>(C.data()), p.ldc);
}

#define KOKKOSBLAS3_SYRK_ONEMKL(SCALAR, LAYOUT)                                                                       \
  template <bool ETI_SPEC_AVAIL>                                                                                      \
  struct SYRK<                                                                                                        \
      Kokkos::SYCL, Kokkos::View<const SCALAR**, LAYOUT, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,     \
      Kokkos::View<SCALAR**, LAYOUT, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true, ETI_SPEC_AVAIL> { \
    using AViewType = Kokkos::View<const SCALAR**, LAYOUT, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;   \
    using CViewType = Kokkos::View<SCALAR**, LAYOUT, Kokkos::SYCL, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;         \
                                                                                                                      \
    static void syrk(const Kokkos::SYCL& space, const char uplo[], const char trans[],                                \
                     typename AViewType::const_value_type& alpha, const AViewType& A,                                 \
                     typename CViewType::const_value_type& beta, const CViewType& C) {                                \
      onemklSyrkWrapper(space, uplo, trans, alpha, A, beta, C);                                                       \
    }                                                                                                                 \
  };

KOKKOSBLAS3_SYRK_ONEMKL(float, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYRK_ONEMKL(float, Kokkos::LayoutRight)
KOKKOSBLAS3_SYRK_ONEMKL(double, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYRK_ONEMKL(double, Kokkos::LayoutRight)
KOKKOSBLAS3_SYRK_ONEMKL(Kokkos::complex<float>, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYRK_ONEMKL(Kokkos::complex<float>, Kokkos::LayoutRight)
KOKKOSBLAS3_SYRK_ONEMKL(Kokkos::complex<double>, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYRK_ONEMKL(Kokkos::complex<double>, Kokkos::LayoutRight)

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // KOKKOSKERNELS_ENABLE_TPL_MKL && KOKKOS_ENABLE_SYCL

#endif  // KOKKOSBLAS3_SYRK_TPL_SPEC_DECL_HPP
