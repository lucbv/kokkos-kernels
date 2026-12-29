// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOSBLAS3_SYMM_TPL_SPEC_DECL_HPP
#define KOKKOSBLAS3_SYMM_TPL_SPEC_DECL_HPP

#include <Kokkos_Profiling_ScopedRegion.hpp>
#include <KokkosKernels_ArithTraits.hpp>

#if defined(KOKKOSKERNELS_ENABLE_TPL_BLAS)
#include <KokkosBlas_Host_tpl.hpp>

namespace KokkosBlas {
namespace Impl {

// Column-major TPLs see a LayoutRight matrix as its transpose, so the triangle
// that the user stored as upper is lower for the TPL, and vice versa.
template <class Layout>
char symmColumnMajorUplo(const char uplo[]) {
  const bool isUpper = (uplo[0] == 'U') || (uplo[0] == 'u');
  return (isUpper == std::is_same_v<Layout, Kokkos::LayoutLeft>) ? 'U' : 'L';
}

// Distance between two consecutive columns (LayoutLeft) or rows (LayoutRight).
template <class AViewType>
auto symmLeadingDimension(const AViewType& A) {
  return std::is_same_v<typename AViewType::array_layout, Kokkos::LayoutRight> ? A.stride(0) : A.stride(1);
}

template <class AViewType, class BViewType, class CViewType>
void blasSymmWrapper(const char side[], const char uplo[],
		     typename AViewType::const_value_type& alpha, const AViewType& A,
		     const BViewType& B,
                     typename CViewType::const_value_type& beta, const CViewType& C) {
  using Scalar = typename AViewType::non_const_value_type;

  Kokkos::Profiling::ScopedRegion region("KokkosBlas::symm[TPL_BLAS," + KokkosKernels::ArithTraits<Scalar>::name() +
                                         "]");
  const char blasUplo  = symmColumnMajorUplo<typename AViewType::array_layout>(uplo);
  const KK_INT N       = static_cast<KK_INT>(A.extent(0));
  const KK_INT LDA     = static_cast<KK_INT>(symmLeadingDimension(A));
  constexpr KK_INT one = 1;

  if constexpr (KokkosKernels::ArithTraits<Scalar>::is_complex) {
    using StdScalar = std::complex<typename KokkosKernels::ArithTraits<Scalar>::mag_type>;
    const StdScalar alpha_val(alpha), beta_val(beta);
    HostBlas<StdScalar>::symm(side, blasUplo, N, alpha_val, reinterpret_cast<const StdScalar*>(A.data()), LDA,
                              reinterpret_cast<const StdScalar*>(B.data()), one, beta_val,
                              reinterpret_cast<StdScalar*>(C.data()), one);
  } else {
    HostBlas<Scalar>::symm(side, blasUplo, N, alpha, A.data(), LDA, B.data(), one, beta, C.data(), one);
  }
}

#define KOKKOSBLAS3_SYMM_BLAS(SCALAR, LAYOUT)                                                                       \
  template <typename ExecSpace, bool ETI_SPEC_AVAIL>                                                                \
    requires(std::is_same_v<typename ExecSpace::memory_space, Kokkos::HostSpace>)                                   \
  struct SYMM<ExecSpace, Kokkos::View<const SCALAR**, LAYOUT, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
              Kokkos::View<const SCALAR**, LAYOUT, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,             \
              Kokkos::View<SCALAR**, LAYOUT, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, true,             \
              ETI_SPEC_AVAIL> {                                                                                     \
    using AViewType = Kokkos::View<const SCALAR**, LAYOUT, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;    \
    using BViewType = Kokkos::View<const SCALAR**, LAYOUT, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;     \
    using CViewType = Kokkos::View<SCALAR**, LAYOUT, ExecSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged> >;           \
                                                                                                                    \
    static void symm(const ExecSpace& /* space */, const char side[], const char uplo[], typename AViewType::const_value_type& alpha, \
                     const AViewType& A, const BViewType& B, typename CViewType::const_value_type& beta,            \
                     const CViewType& C) {                                                                          \
      blasSymmWrapper(side, uplo, alpha, A, B, beta, C);			\
    }                                                                                                               \
  };

KOKKOSBLAS3_SYMM_BLAS(float, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYMM_BLAS(float, Kokkos::LayoutRight)
KOKKOSBLAS3_SYMM_BLAS(double, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYMM_BLAS(double, Kokkos::LayoutRight)
#if defined(KOKKOSBLAS_IMPL_HOST_COMPLEX_SYMM)
KOKKOSBLAS3_SYMM_BLAS(Kokkos::complex<float>, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYMM_BLAS(Kokkos::complex<float>, Kokkos::LayoutRight)
KOKKOSBLAS3_SYMM_BLAS(Kokkos::complex<double>, Kokkos::LayoutLeft)
KOKKOSBLAS3_SYMM_BLAS(Kokkos::complex<double>, Kokkos::LayoutRight)
#endif

}  // namespace Impl
}  // namespace KokkosBlas
#endif  // KOKKOSKERNELS_ENABLE_TPL_BLAS

#endif  // KOKKOSBLAS3_SYMM_TPL_SPEC_DECL_HPP
