// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#ifndef KOKKOSBLAS3_SYRK_HPP
#define KOKKOSBLAS3_SYRK_HPP

/// \file KokkosBlas3_syrk.hpp
/// \brief BLAS 3 Symmetric rank-k update kernel.

#include <KokkosBlas3_syrk_scale_impl.hpp>
#include <KokkosBlas3_syrk_spec.hpp>
#include <KokkosKernels_ArithTraits.hpp>
#include <KokkosKernels_helpers.hpp>
#include <KokkosKernels_Error.hpp>
#include <sstream>
#include <type_traits>

namespace KokkosBlas {

/// \brief Symmetric rank-k update: C = beta*C + alpha*A*A^T or C = beta*C + alpha*A^T*A.
///
/// Only the triangle of C selected by uplo is referenced and updated, the other
/// one is left untouched. For complex scalars C is symmetric, not Hermitian: no
/// entry is conjugated.
///
/// \tparam ExecutionSpace Kokkos execution space where the kernel runs
/// \tparam AViewType Input matrix, as a rank 2 Kokkos::View
/// \tparam CViewType Output symmetric matrix, as a nonconst rank 2 Kokkos::View
///
/// \param space [in] execution space instance on which to run the
///   kernel. This may contain information about which stream to
///   run on.
/// \param uplo [in] "U" or "u" to update the upper triangle of C, "L" or "l" to
///   update the lower triangle of C, regardless of the layout of C. All
///   characters after the first are ignored.
/// \param trans [in] "N" or "n" to compute A*A^T, "T" or "t" to compute A^T*A.
///   "C" and "c" are the same as "T" for real scalars and are not valid for
///   complex scalars. All characters after the first are ignored.
/// \param alpha [in] Input coefficient of A*A^T or A^T*A
/// \param A [in] Input matrix, as a rank 2 Kokkos::View. Its size is n by k if
///   trans is "N", k by n otherwise.
/// \param beta [in] Input coefficient of C
/// \param C [in/out] Output symmetric matrix of size n by n, as a nonconst rank 2 Kokkos::View
template <class ExecutionSpace, class AViewType, class CViewType>
void syrk(const ExecutionSpace& space, const char uplo[], const char trans[],
          typename AViewType::const_value_type& alpha, const AViewType& A, typename CViewType::const_value_type& beta,
          const CViewType& C) {
  static_assert(Kokkos::is_execution_space_v<ExecutionSpace>,
                "KokkosBlas::syrk: ExecutionSpace must be a valid Kokkos execution space.");
  static_assert(Kokkos::is_view_v<AViewType>, "KokkosBlas::syrk: AViewType must be a Kokkos::View.");
  static_assert(Kokkos::is_view_v<CViewType>, "KokkosBlas::syrk: CViewType must be a Kokkos::View.");
  static_assert(static_cast<int>(AViewType::rank()) == 2, "KokkosBlas::syrk: AViewType must have rank 2.");
  static_assert(static_cast<int>(CViewType::rank()) == 2, "KokkosBlas::syrk: CViewType must have rank 2.");
  static_assert(!std::is_const_v<typename CViewType::value_type>,
                "KokkosBlas::syrk: CViewType must have non-const values.");
  static_assert(Kokkos::SpaceAccessibility<ExecutionSpace, typename AViewType::memory_space>::accessible,
                "KokkosBlas::syrk: AViewType must be accessible from ExecutionSpace.");
  static_assert(Kokkos::SpaceAccessibility<ExecutionSpace, typename CViewType::memory_space>::accessible,
                "KokkosBlas::syrk: CViewType must be accessible from ExecutionSpace.");

  using KAT_A = KokkosKernels::ArithTraits<typename AViewType::non_const_value_type>;
  using KAT_C = KokkosKernels::ArithTraits<typename CViewType::non_const_value_type>;

  if (uplo[0] != 'U' && uplo[0] != 'u' && uplo[0] != 'L' && uplo[0] != 'l') {
    std::ostringstream os;
    os << "KokkosBlas::syrk: uplo[0] = '" << uplo[0] << "'. Valid values are 'U', 'u', 'L' and 'l'.";
    KokkosKernels::Impl::throw_runtime_exception(os.str());
  }

  const bool isNoTrans   = (trans[0] == 'N') || (trans[0] == 'n');
  const bool isTrans     = (trans[0] == 'T') || (trans[0] == 't');
  const bool isConjTrans = (trans[0] == 'C') || (trans[0] == 'c');
  if (!isNoTrans && !isTrans && !(isConjTrans && !KAT_A::is_complex)) {
    std::ostringstream os;
    os << "KokkosBlas::syrk: trans[0] = '" << trans[0] << "'. Valid values are 'N', 'n', 'T' and 't', as well as 'C' "
       << "and 'c' for real scalars only.";
    KokkosKernels::Impl::throw_runtime_exception(os.str());
  }

  // Check compatibility of dimensions at run time.
  if (C.extent(0) != C.extent(1)) {
    std::ostringstream os;
    os << "KokkosBlas::syrk: C is symmetric, C.extent(0) and C.extent(1) should be equal, however their respective "
       << "values are: " << C.extent(0) << " and " << C.extent(1);
    KokkosKernels::Impl::throw_runtime_exception(os.str());
  }

  const int dimN = isNoTrans ? 0 : 1;
  if (A.extent(dimN) != C.extent(0)) {
    std::ostringstream os;
    os << "KokkosBlas::syrk: trans[0] = '" << trans[0] << "', A.extent(" << dimN
       << ") and C.extent(0) should be equal, however their respective values are: " << A.extent(dimN) << " and "
       << C.extent(0);
    KokkosKernels::Impl::throw_runtime_exception(os.str());
  }

  // Return if C matrix is degenerated
  if (C.extent(0) == 0) {
    return;
  }

  // Unify the view types to reduce the number of instantiations required
  using AVT = Kokkos::View<typename AViewType::const_value_type**, typename AViewType::array_layout, ExecutionSpace,
                           Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  using CVT = Kokkos::View<typename CViewType::non_const_value_type**, typename CViewType::array_layout, ExecutionSpace,
                           Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
  CVT C_internal = KokkosKernels::Impl::unificationCast<CVT>(C);

  // A is not referenced when alpha is zero: C = beta*C. KokkosBlas::scal would
  // also modify the triangle of C that is not referenced.
  if (alpha == KAT_A::zero() || A.extent(1 - dimN) == 0) {
    if (beta != KAT_C::one()) {
      Impl::syrkScaleTriangle(space, uplo, beta, C_internal);
    }
    return;
  }

  AVT A_internal = KokkosKernels::Impl::unificationCast<AVT>(A);
  Impl::SYRK<ExecutionSpace, AVT, CVT>::syrk(space, uplo, trans, alpha, A_internal, beta, C_internal);
}

/// \brief Symmetric rank-k update: C = beta*C + alpha*A*A^T or C = beta*C + alpha*A^T*A.
///
/// Only the triangle of C selected by uplo is referenced and updated, the other
/// one is left untouched. For complex scalars C is symmetric, not Hermitian: no
/// entry is conjugated.
///
/// \tparam AViewType Input matrix, as a rank 2 Kokkos::View
/// \tparam CViewType Output symmetric matrix, as a nonconst rank 2 Kokkos::View
///
/// \param uplo [in] "U" or "u" to update the upper triangle of C, "L" or "l" to
///   update the lower triangle of C, regardless of the layout of C. All
///   characters after the first are ignored.
/// \param trans [in] "N" or "n" to compute A*A^T, "T" or "t" to compute A^T*A.
///   "C" and "c" are the same as "T" for real scalars and are not valid for
///   complex scalars. All characters after the first are ignored.
/// \param alpha [in] Input coefficient of A*A^T or A^T*A
/// \param A [in] Input matrix, as a rank 2 Kokkos::View. Its size is n by k if
///   trans is "N", k by n otherwise.
/// \param beta [in] Input coefficient of C
/// \param C [in/out] Output symmetric matrix of size n by n, as a nonconst rank 2 Kokkos::View
template <class AViewType, class CViewType>
void syrk(const char uplo[], const char trans[], typename AViewType::const_value_type& alpha, const AViewType& A,
          typename CViewType::const_value_type& beta, const CViewType& C) {
  syrk(typename AViewType::execution_space{}, uplo, trans, alpha, A, beta, C);
}

}  // namespace KokkosBlas

#endif  // KOKKOSBLAS3_SYRK_HPP
