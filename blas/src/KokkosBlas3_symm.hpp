// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOSBLAS3_SYMM_HPP
#define KOKKOSBLAS3_SYMM_HPP

/// \file KokkosBlas3_symm.hpp
/// \brief BLAS 3 Symmetric Matrix-Matrix multiplication kernel.

#include <KokkosBlas1_scal.hpp>
#include <KokkosBlas3_symm_spec.hpp>
#include <KokkosKernels_ArithTraits.hpp>
#include <KokkosKernels_helpers.hpp>
#include <KokkosKernels_Error.hpp>
#include <sstream>
#include <type_traits>

namespace KokkosBlas {

/// \brief Dense symmetric matrix-matrix multiply: C = beta*C + alpha*A*B or C = beta*C + alpha*B*A.
///
/// Only the triangle of A selected by uplo is referenced, the other one is
/// deduced by symmetry. For complex scalars A is symmetric, not Hermitian: no
/// entry is conjugated. Matrices C and B are non-symmetric of size m by n.
///
/// \tparam ExecutionSpace Kokkos execution space where the kernel runs
/// \tparam AViewType Input symmetric matrix, as a rank 2 Kokkos::View
/// \tparam BViewType Input matrix, as a rank 2 Kokkos::View
/// \tparam CViewType Output matrix, as a nonconst rank 2 Kokkos::View
///
/// \param space [in] execution space instance on which to run the
///   kernel. This may contain information about which stream to
///   run on.
/// \param side [in] "L" or "l" if A is applied on the left side of B: A*B, "R"
///   or "r" if A is applied on the right side of B: B*A. All characters after
///   the first are ignored.
/// \param uplo [in] "U" or "u" if the upper triangle of A is stored, "L" or
///   "l" if the lower triangle of A is stored, regardless of the layout of A.
///   All characters after the first are ignored.
/// \param alpha [in] Input coefficient of A*B or B*A
/// \param A [in] Input symmetric matrix, as a rank 2 Kokkos::View. Its size is
///   m by m if A is applied on the left side of B, n by n otherwise.
/// \param B [in] Input matrix, as a rank 2 Kokkos::View
/// \param beta [in] Input coefficient of C
/// \param C [in/out] Output matrix, as a nonconst rank 2 Kokkos::View
template <class ExecutionSpace, class AViewType, class BViewType, class CViewType>
void symm(const ExecutionSpace& space, const char side[], const char uplo[],
          typename AViewType::const_value_type& alpha, const AViewType& A, const BViewType& B,
          typename CViewType::const_value_type& beta, const CViewType& C) {
  static_assert(Kokkos::is_execution_space_v<ExecutionSpace>,
                "KokkosBlas::symm: ExecutionSpace must be a valid Kokkos execution space");
  static_assert(Kokkos::is_view_v<AViewType>, "KokkosBlas::symm: AViewType must be a Kokkos::View.");
  static_assert(Kokkos::is_view_v<BViewType>, "KokkosBlas::symm: BViewType must be a Kokkos::View.");
  static_assert(Kokkos::is_view_v<CViewType>, "KokkosBlas::symm: CViewType must be a Kokkos::View.");
  static_assert(static_cast<int>(AViewType::rank()) == 2, "KokkosBlas::symm: AViewType must have rank 2.");
  static_assert(static_cast<int>(BViewType::rank()) == 2, "KokkosBlas::symm: BViewType must have rank 2.");
  static_assert(static_cast<int>(CViewType::rank()) == 2, "KokkosBlas::symm: CViewType must have rank 2.");
  static_assert(!std::is_const_v<typename CViewType::value_type>,
                "KokkosBlas::symm: CViewType must have non-const values.");
  static_assert(Kokkos::SpaceAccessibility<ExecutionSpace, typename AViewType::memory_space>::accessible,
                "KokkosBlas::symm: AViewType must be accessible from ExecutionSpace");
  static_assert(Kokkos::SpaceAccessibility<ExecutionSpace, typename BViewType::memory_space>::accessible,
                "KokkosBlas::symm: BViewType must be accessible from ExecutionSpace");
  static_assert(Kokkos::SpaceAccessibility<ExecutionSpace, typename CViewType::memory_space>::accessible,
                "KokkosBlas::symm: CViewType must be accessible from ExecutionSpace");

  if (side[0] != 'L' && side[0] != 'l' && side[0] != 'R' && side[0] != 'r') {
    std::ostringstream os;
    os << "KokkosBlas::symm: side[0] = '" << side[0] << "'. Valid values are 'L', 'l', 'R' and 'r'.";
    KokkosKernels::Impl::throw_runtime_exception(os.str());
  }

  if (uplo[0] != 'U' && uplo[0] != 'u' && uplo[0] != 'L' && uplo[0] != 'l') {
    std::ostringstream os;
    os << "KokkosBlas::symm: uplo[0] = '" << uplo[0] << "'. Valid values are 'U', 'u', 'L' and 'l'.";
    KokkosKernels::Impl::throw_runtime_exception(os.str());
  }

  // Check compatibility of dimensions at run time.
  if (A.extent(0) != A.extent(1)) {
    std::ostringstream os;
    os << "KokkosBlas::symm: A is symmetric, A.extent(0) and A.extent(1) should be equal, however their respective "
       << "values are: " << A.extent(0) << " and " << A.extent(1);
    KokkosKernels::Impl::throw_runtime_exception(os.str());
  }

  if ((B.extent(0) != C.extent(0)) || (B.extent(1) != C.extent(1))) {
    std::ostringstream os;
    os << "KokkosBlas::symm: B.extent(0), C.extent(0) and B.extent(1), C.extent(1) should be equal, however their "
       << "respective values are: " << B.extent(0) << ", " << C.extent(0) << " and " << B.extent(1) << ", "
       << C.extent(1);
    KokkosKernels::Impl::throw_runtime_exception(os.str());
  }

  const bool isLeft = (side[0] == 'L') || (side[0] == 'l');
  if (A.extent(0) != B.extent(isLeft ? 0 : 1)) {
    std::ostringstream os;
    os << "KokkosBlas::symm: side[0] = '" << side[0] << "', A.extent(0) and B.extent(" << (isLeft ? 0 : 1)
       << ") should be equal, however their respective values are: " << A.extent(0) << " and "
       << B.extent(isLeft ? 0 : 1);
    KokkosKernels::Impl::throw_runtime_exception(os.str());
  }

  // Return if C matrix is degenerated
  if ((C.extent(0) == 0) || (C.extent(1) == 0)) {
    return;
  }

  // A and B are not referenced when alpha is zero: C = beta*C
  if (alpha == KokkosKernels::ArithTraits<typename AViewType::non_const_value_type>::zero()) {
    using KAT_C = KokkosKernels::ArithTraits<typename CViewType::non_const_value_type>;
    if (beta == KAT_C::zero()) {
      // Some TPLs propagate NaN and Inf in scal when beta is zero, but C may not be initialized
      Kokkos::deep_copy(space, C, KAT_C::zero());
    } else {
      KokkosBlas::scal(space, C, beta, C);
    }
    return;
  }

  // Unify the view types to reduce the number of instantiations required
  using AVT = Kokkos::View<typename AViewType::const_value_type**, typename AViewType::array_layout, ExecutionSpace,
                           Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using BVT = Kokkos::View<typename BViewType::const_value_type**, typename BViewType::array_layout, ExecutionSpace,
                           Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using CVT = Kokkos::View<typename CViewType::non_const_value_type**, typename CViewType::array_layout, ExecutionSpace,
                           Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  AVT A_internal = KokkosKernels::Impl::unificationCast<AVT>(A);
  BVT B_internal = KokkosKernels::Impl::unificationCast<BVT>(B);
  CVT C_internal = KokkosKernels::Impl::unificationCast<CVT>(C);
  Impl::SYMM<ExecutionSpace, AVT, BVT, CVT>::symm(space, side, uplo, alpha, A_internal, B_internal, beta, C_internal);
}

/// \brief Dense symmetric matrix-matrix multiply: C = beta*C + alpha*A*B or C = beta*C + alpha*B*A.
///
/// Only the triangle of A selected by uplo is referenced, the other one is
/// deduced by symmetry. For complex scalars A is symmetric, not Hermitian: no
/// entry is conjugated. Matrices C and B are non-symmetric of size m by n.
///
/// \tparam AViewType Input symmetric matrix, as a rank 2 Kokkos::View
/// \tparam BViewType Input matrix, as a rank 2 Kokkos::View
/// \tparam CViewType Output matrix, as a nonconst rank 2 Kokkos::View
///
/// \param side [in] "L" or "l" if A is applied on the left side of B: A*B, "R"
///   or "r" if A is applied on the right side of B: B*A. All characters after
///   the first are ignored.
/// \param uplo [in] "U" or "u" if the upper triangle of A is stored, "L" or
///   "l" if the lower triangle of A is stored, regardless of the layout of A.
///   All characters after the first are ignored.
/// \param alpha [in] Input coefficient of A*B or B*A
/// \param A [in] Input symmetric matrix, as a rank 2 Kokkos::View. Its size is
///   m by m if A is applied on the left side of B, n by n otherwise.
/// \param B [in] Input matrix, as a rank 2 Kokkos::View
/// \param beta [in] Input coefficient of C
/// \param C [in/out] Output matrix, as a nonconst rank 2 Kokkos::View
template <class AViewType, class BViewType, class CViewType>
void symm(const char side[], const char uplo[], typename AViewType::const_value_type& alpha, const AViewType& A,
          const BViewType& B, typename CViewType::const_value_type& beta, const CViewType& C) {
  symm(typename AViewType::execution_space{}, side, uplo, alpha, A, B, beta, C);
}

}  // namespace KokkosBlas

#endif  // KOKKOSBLAS3_SYMM_HPP
