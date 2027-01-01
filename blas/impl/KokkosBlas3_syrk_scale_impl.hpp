// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef KOKKOSBLAS3_SYRK_SCALE_IMPL_HPP
#define KOKKOSBLAS3_SYRK_SCALE_IMPL_HPP

#include <type_traits>

#include <Kokkos_Core.hpp>
#include <KokkosKernels_ArithTraits.hpp>

namespace KokkosBlas {
namespace Impl {

// Scale the triangle of C selected by isUpper, KokkosBlas::scal cannot be used
// since the other triangle of C must not be modified. C is set to zero without
// being read when beta is zero.
template <class ExecutionSpace, class CViewType, bool isUpper>
struct SyrkScaleTriangle {
  using BetaCoeffType = typename CViewType::non_const_value_type;
  using KAT           = KokkosKernels::ArithTraits<BetaCoeffType>;
  using member_type   = typename Kokkos::TeamPolicy<ExecutionSpace>::member_type;

  SyrkScaleTriangle(const BetaCoeffType& beta, const CViewType& C) : m_beta(beta), m_C(C) {}

  // The teams work on columns for LayoutLeft and on rows otherwise
  KOKKOS_INLINE_FUNCTION void operator()(const member_type& team) const {
    constexpr bool byColumn = std::is_same_v<typename CViewType::array_layout, Kokkos::LayoutLeft>;
    constexpr bool upToDiag = (isUpper == byColumn);
    const int N             = m_C.extent_int(0);
    const int outer         = team.league_rank();
    const int begin         = upToDiag ? 0 : outer;
    const int end           = upToDiag ? outer + 1 : N;
    Kokkos::parallel_for(Kokkos::TeamVectorRange(team, begin, end), [&](const int inner) {
      auto& C_ij = byColumn ? m_C(inner, outer) : m_C(outer, inner);
      C_ij       = (m_beta == KAT::zero()) ? KAT::zero() : BetaCoeffType(m_beta * C_ij);
    });
  }

 private:
  BetaCoeffType m_beta;
  CViewType m_C;
};

template <class ExecutionSpace, class CViewType>
void syrkScaleTriangle(const ExecutionSpace& space, const char uplo[], typename CViewType::const_value_type& beta,
                       const CViewType& C) {
  Kokkos::TeamPolicy<ExecutionSpace> policy(space, C.extent_int(0), Kokkos::AUTO);
  if ((uplo[0] == 'U') || (uplo[0] == 'u')) {
    Kokkos::parallel_for("KokkosBlas::syrk[scale U]", policy,
                         SyrkScaleTriangle<ExecutionSpace, CViewType, true>(beta, C));
  } else {
    Kokkos::parallel_for("KokkosBlas::syrk[scale L]", policy,
                         SyrkScaleTriangle<ExecutionSpace, CViewType, false>(beta, C));
  }
}

}  // namespace Impl
}  // namespace KokkosBlas

#endif  // KOKKOSBLAS3_SYRK_SCALE_IMPL_HPP
