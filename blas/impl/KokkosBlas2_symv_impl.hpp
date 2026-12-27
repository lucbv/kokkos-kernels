// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef KOKKOSBLAS2_SYMV_IMPL_HPP_
#define KOKKOSBLAS2_SYMV_IMPL_HPP_

#include "KokkosKernels_config.h"
#include "Kokkos_Core.hpp"
#include "KokkosKernels_ExecSpaceUtils.hpp"
#include "KokkosKernels_ArithTraits.hpp"

namespace KokkosBlas {
namespace Impl {

// Tags selecting which triangle of A is referenced
struct SymvUpperTag {};
struct SymvLowerTag {};

// Type used to accumulate the entries of y, half precision is promoted to float
template <class YViewType>
using symv_accum_t =
    std::conditional_t<std::is_same_v<typename YViewType::non_const_value_type, Kokkos::Experimental::half_t> ||
                           std::is_same_v<typename YViewType::non_const_value_type, Kokkos::Experimental::bhalf_t>,
                       float, typename YViewType::non_const_value_type>;

// Functor for a single-level parallel_for version of SYMV.
// The functor parallelizes over rows of the symmetric matrix A. The part of
// row i that is outside of the referenced triangle is read from column i.
template <class AViewType, class XViewType, class YViewType,
          int alphaPreset,  // 0 or 1 are specific values; -1 means general
          int betaPreset,   // 0 or 1 are specific values; -1 means general
          class IndexType>
struct SingleLevelSYMV {
  using AlphaCoeffType = typename AViewType::non_const_value_type;
  using BetaCoeffType  = typename YViewType::non_const_value_type;
  using AccumScalar    = symv_accum_t<YViewType>;

  static_assert(alphaPreset == 0 || alphaPreset == 1 || alphaPreset == -1,
                "Invalid alphaPreset value; valid values are 0, 1, and -1.");
  static_assert(betaPreset == 0 || betaPreset == 1 || betaPreset == -1,
                "Invalid betaPreset value; valid values are 0, 1, and -1.");

  SingleLevelSYMV(const AlphaCoeffType& alpha, const AViewType& A, const XViewType& x, const BetaCoeffType& beta,
                  const YViewType& y)
      : alpha_(alpha), A_(A), x_(x), beta_(beta), y_(y) {}

  KOKKOS_INLINE_FUNCTION AccumScalar scaledY(const IndexType i) const {
    if constexpr (betaPreset == 0) {
      return KokkosKernels::ArithTraits<AccumScalar>::zero();
    } else if constexpr (betaPreset == 1) {
      return AccumScalar(y_(i));
    } else {
      return beta_ * AccumScalar(y_(i));
    }
  }

  KOKKOS_INLINE_FUNCTION AccumScalar scaledA(const IndexType i, const IndexType j) const {
    if constexpr (alphaPreset == 1) {
      return AccumScalar(A_(i, j));
    } else {
      return alpha_ * AccumScalar(A_(i, j));
    }
  }

  KOKKOS_INLINE_FUNCTION void operator()(const SymvUpperTag, const IndexType i) const {
    AccumScalar y_i = scaledY(i);
    if constexpr (alphaPreset != 0) {
      const IndexType N = A_.extent(0);
      for (IndexType j = 0; j < i; ++j) {
        y_i += scaledA(j, i) * x_(j);
      }
      for (IndexType j = i; j < N; ++j) {
        y_i += scaledA(i, j) * x_(j);
      }
    }
    y_(i) = y_i;
  }

  KOKKOS_INLINE_FUNCTION void operator()(const SymvLowerTag, const IndexType i) const {
    AccumScalar y_i = scaledY(i);
    if constexpr (alphaPreset != 0) {
      const IndexType N = A_.extent(0);
      for (IndexType j = 0; j <= i; ++j) {
        y_i += scaledA(i, j) * x_(j);
      }
      for (IndexType j = i + 1; j < N; ++j) {
        y_i += scaledA(j, i) * x_(j);
      }
    }
    y_(i) = y_i;
  }

 private:
  AlphaCoeffType alpha_;
  typename AViewType::const_type A_;
  typename XViewType::const_type x_;
  BetaCoeffType beta_;
  YViewType y_;
};

// Launch the single-level functor for the given alpha and beta presets.
template <class UploTag, int alphaPreset, int betaPreset, class IndexType, class ExecutionSpace, class AViewType,
          class XViewType, class YViewType>
void launchSingleLevelSymv(const ExecutionSpace& space, typename AViewType::const_value_type& alpha, const AViewType& A,
                           const XViewType& x, typename YViewType::const_value_type& beta, const YViewType& y) {
  using functor_type = SingleLevelSYMV<AViewType, XViewType, YViewType, alphaPreset, betaPreset, IndexType>;
  Kokkos::parallel_for("KokkosBlas::symv[SingleLevel]",
                       Kokkos::RangePolicy<UploTag, ExecutionSpace, IndexType>(space, 0, A.extent(0)),
                       functor_type(alpha, A, x, beta, y));
}

// Single-level parallel version of SYMV, alpha is not zero.
template <class UploTag, class IndexType, class ExecutionSpace, class AViewType, class XViewType, class YViewType>
void singleLevelSymv(const ExecutionSpace& space, typename AViewType::const_value_type& alpha, const AViewType& A,
                     const XViewType& x, typename YViewType::const_value_type& beta, const YViewType& y) {
  using KAT_A = KokkosKernels::ArithTraits<typename AViewType::non_const_value_type>;
  using KAT_Y = KokkosKernels::ArithTraits<typename YViewType::non_const_value_type>;

  if (alpha == KAT_A::one()) {
    if (beta == KAT_Y::zero()) {
      launchSingleLevelSymv<UploTag, 1, 0, IndexType>(space, alpha, A, x, beta, y);
    } else if (beta == KAT_Y::one()) {
      launchSingleLevelSymv<UploTag, 1, 1, IndexType>(space, alpha, A, x, beta, y);
    } else {
      launchSingleLevelSymv<UploTag, 1, -1, IndexType>(space, alpha, A, x, beta, y);
    }
  } else {
    if (beta == KAT_Y::zero()) {
      launchSingleLevelSymv<UploTag, -1, 0, IndexType>(space, alpha, A, x, beta, y);
    } else if (beta == KAT_Y::one()) {
      launchSingleLevelSymv<UploTag, -1, 1, IndexType>(space, alpha, A, x, beta, y);
    } else {
      launchSingleLevelSymv<UploTag, -1, -1, IndexType>(space, alpha, A, x, beta, y);
    }
  }
}

// Functor for a two-level version of SYMV designed for GPUs: one team per row
// of A and a parallel_reduce over the columns.
template <class ExecutionSpace, class AViewType, class XViewType, class YViewType, class IndexType>
struct TwoLevelSYMV {
  using AlphaCoeffType = typename AViewType::non_const_value_type;
  using BetaCoeffType  = typename YViewType::non_const_value_type;
  using y_value_type   = typename YViewType::non_const_value_type;
  using AccumScalar    = symv_accum_t<YViewType>;
  using member_type    = typename Kokkos::TeamPolicy<ExecutionSpace>::member_type;

  TwoLevelSYMV(const AlphaCoeffType& alpha, const AViewType& A, const XViewType& x, const BetaCoeffType& beta,
               const YViewType& y)
      : alpha_(alpha), A_(A), x_(x), beta_(beta), y_(y) {}

  KOKKOS_INLINE_FUNCTION void operator()(const SymvUpperTag, const member_type& team) const { apply<true>(team); }

  KOKKOS_INLINE_FUNCTION void operator()(const SymvLowerTag, const member_type& team) const { apply<false>(team); }

 private:
  template <bool isUpper>
  KOKKOS_INLINE_FUNCTION void apply(const member_type& team) const {
    const IndexType N = A_.extent(0);
    const IndexType i = team.league_rank();

    AccumScalar val = KokkosKernels::ArithTraits<AccumScalar>::zero();
    Kokkos::parallel_reduce(
        Kokkos::TeamThreadRange(team, N),
        [&](const IndexType j, AccumScalar& update) {
          // (i, j) is in the referenced triangle, otherwise use (j, i)
          const bool stored = isUpper ? (i <= j) : (j <= i);
          update += AccumScalar(stored ? A_(i, j) : A_(j, i)) * x_(j);
        },
        val);

    Kokkos::single(Kokkos::PerTeam(team), [&]() {
      if (beta_ == KokkosKernels::ArithTraits<BetaCoeffType>::zero()) {
        y_(i) = y_value_type(alpha_ * val);
      } else {
        y_(i) = y_value_type(beta_ * AccumScalar(y_(i)) + alpha_ * val);
      }
    });
  }

  AlphaCoeffType alpha_;
  typename AViewType::const_type A_;
  typename XViewType::const_type x_;
  BetaCoeffType beta_;
  YViewType y_;
};

// Two-level parallel version of SYMV, alpha is not zero.
template <class UploTag, class IndexType, class ExecutionSpace, class AViewType, class XViewType, class YViewType>
void twoLevelSymv(const ExecutionSpace& space, typename AViewType::const_value_type& alpha, const AViewType& A,
                  const XViewType& x, typename YViewType::const_value_type& beta, const YViewType& y) {
  using functor_type = TwoLevelSYMV<ExecutionSpace, AViewType, XViewType, YViewType, IndexType>;
  Kokkos::parallel_for("KokkosBlas::symv[TwoLevel]",
                       Kokkos::TeamPolicy<ExecutionSpace, UploTag>(space, A.extent(0), Kokkos::AUTO),
                       functor_type(alpha, A, x, beta, y));
}

// Use the single-level (Range) or two-level (Team) implementation, depending
// on whether the execution space is a CPU or a GPU.
template <class IndexType, class ExecutionSpace, class AViewType, class XViewType, class YViewType>
void generalSymvImpl(const ExecutionSpace& space, const char uplo[], typename AViewType::const_value_type& alpha,
                     const AViewType& A, const XViewType& x, typename YViewType::const_value_type& beta,
                     const YViewType& y) {
  using KAT_A = KokkosKernels::ArithTraits<typename AViewType::non_const_value_type>;
  using KAT_Y = KokkosKernels::ArithTraits<typename YViewType::non_const_value_type>;

  // When alpha is zero, A and x are not referenced: y := beta*y
  if (alpha == KAT_A::zero()) {
    if (beta == KAT_Y::zero()) {
      Kokkos::deep_copy(space, y, KAT_Y::zero());
    } else if (beta != KAT_Y::one()) {
      launchSingleLevelSymv<SymvUpperTag, 0, -1, IndexType>(space, alpha, A, x, beta, y);
    }
    return;
  }

  const bool isUpper = (uplo[0] == 'U') || (uplo[0] == 'u');
  if constexpr (KokkosKernels::Impl::is_gpu_exec_space_v<ExecutionSpace>) {
    if (isUpper) {
      twoLevelSymv<SymvUpperTag, IndexType>(space, alpha, A, x, beta, y);
    } else {
      twoLevelSymv<SymvLowerTag, IndexType>(space, alpha, A, x, beta, y);
    }
  } else {
    if (isUpper) {
      singleLevelSymv<SymvUpperTag, IndexType>(space, alpha, A, x, beta, y);
    } else {
      singleLevelSymv<SymvLowerTag, IndexType>(space, alpha, A, x, beta, y);
    }
  }
}

}  // namespace Impl
}  // namespace KokkosBlas

#endif  // KOKKOSBLAS2_SYMV_IMPL_HPP_
