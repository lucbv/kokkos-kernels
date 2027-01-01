// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef KOKKOSBLAS3_SYRK_IMPL_HPP
#define KOKKOSBLAS3_SYRK_IMPL_HPP

#include "KokkosKernels_config.h"
#include "Kokkos_Core.hpp"
#include "KokkosKernels_ExecSpaceUtils.hpp"
#include "KokkosKernels_ArithTraits.hpp"
#include "KokkosBlas3_gemm_impl.hpp"

namespace KokkosBlas {
namespace Impl {

// Type used to accumulate the entries of C, half precision is promoted to float
template <class CViewType>
using syrk_accum_t =
    std::conditional_t<std::is_same_v<typename CViewType::non_const_value_type, Kokkos::Experimental::half_t> ||
                           std::is_same_v<typename CViewType::non_const_value_type, Kokkos::Experimental::bhalf_t>,
                       float, typename CViewType::non_const_value_type>;

// Blocked version of SYRK that follows the native implementation of GEMM: each
// team computes one block of C in scratch memory. Blocks that are outside of
// the triangle selected by isUpper are skipped and only the entries that belong
// to the triangle are written back to C.
template <class ExecutionSpace, class AViewType, class CViewType, bool isUpper, bool isTrans>
struct BlockedSYRK {
  using AlphaCoeffType = typename AViewType::non_const_value_type;
  using BetaCoeffType  = typename CViewType::non_const_value_type;
  using AccumScalar    = syrk_accum_t<CViewType>;
  using scratch_space  = typename ExecutionSpace::scratch_memory_space;

  // Same block sizes as GEMM: the blocks of C have size blockRows by blockCols
  // and blockInner is the largest value for which the scratch views fit in
  // level 0, if there is one.
  static constexpr int blockRows              = 24;
  static constexpr int blockCols              = 64;
  static constexpr size_t maxLevelZeroScratch = 24000;

  static constexpr size_t scratchBytes(const int inner) {
    return sizeof(AlphaCoeffType) * inner * (blockRows + blockCols) + sizeof(AccumScalar) * blockRows * blockCols;
  }

  static constexpr int blockInner = scratchBytes(16) < maxLevelZeroScratch  ? 16
                                    : scratchBytes(8) < maxLevelZeroScratch ? 8
                                    : scratchBytes(4) < maxLevelZeroScratch ? 4
                                                                            : 16;

  using LhsScratchType = Kokkos::View<AlphaCoeffType[blockRows][blockInner], Kokkos::LayoutLeft, scratch_space>;
  using RhsScratchType = Kokkos::View<AlphaCoeffType[blockInner][blockCols], Kokkos::LayoutRight, scratch_space>;
  using CScratchType   = Kokkos::View<AccumScalar[blockRows][blockCols], Kokkos::LayoutRight, scratch_space>;

  BlockedSYRK(const AlphaCoeffType& alpha, const AViewType& A, const BetaCoeffType& beta, const CViewType& C)
      : m_alpha(alpha),
        m_A(A),
        m_beta(beta),
        m_C(C),
        m_numBlockRows((C.extent_int(0) + blockRows - 1) / blockRows),
        m_numBlockCols((C.extent_int(1) + blockCols - 1) / blockCols),
        m_scratchLevel(0) {}

  void run(const ExecutionSpace& space) {
    const int scratchSize = LhsScratchType::shmem_size() + RhsScratchType::shmem_size() + CScratchType::shmem_size();
    m_scratchLevel        = static_cast<size_t>(scratchSize) < maxLevelZeroScratch ? 0 : 1;

    const int teamSize = KokkosKernels::Impl::is_gpu_exec_space_v<ExecutionSpace> ? blockRows : 1;
    const int vectorLength =
        Kokkos::min(blockCols / 4, static_cast<int>(KokkosKernels::Impl::kk_get_max_vector_size<ExecutionSpace>()));

#if defined(KOKKOS_ENABLE_HIP)
    // See GEMMImpl::run, HIP cannot use LaunchBounds<384, 2>
    using LaunchBounds = Kokkos::LaunchBounds<384, 0>;
#else
    using LaunchBounds = Kokkos::LaunchBounds<384, 2>;
#endif
    // About half of the blocks are skipped, a dynamic schedule balances the work on CPUs
    Kokkos::TeamPolicy<ExecutionSpace, LaunchBounds, Kokkos::Schedule<Kokkos::Dynamic>> policy(
        space, m_numBlockRows * m_numBlockCols, teamSize, vectorLength);
    policy.set_scratch_size(m_scratchLevel, Kokkos::PerTeam(scratchSize));
    Kokkos::parallel_for(label(), policy, *this);
  }

  // The member type depends on the schedule of the policy
  template <class TeamMember>
  KOKKOS_INLINE_FUNCTION void operator()(const TeamMember& team) const {
    // This team is responsible for computing a single block of C
    const int offset_i = (team.league_rank() / m_numBlockCols) * blockRows;
    const int offset_j = (team.league_rank() % m_numBlockCols) * blockCols;

    // Entries (i, j) of the block satisfy offset_i <= i < end_i and offset_j <= j < end_j
    const int N          = m_C.extent_int(0);
    const int end_i      = Kokkos::min(offset_i + blockRows, N);
    const int end_j      = Kokkos::min(offset_j + blockCols, N);
    const bool isOutside = isUpper ? (end_j <= offset_i) : (end_i <= offset_j);
    if (isOutside) return;

    LhsScratchType lhs_scr(team.team_scratch(m_scratchLevel));
    RhsScratchType rhs_scr(team.team_scratch(m_scratchLevel));
    CScratchType C_scr(team.team_scratch(m_scratchLevel));
    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, blockRows), [&](const int i) {
      Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, blockCols),
                           [&](const int j) { C_scr(i, j) = KokkosKernels::ArithTraits<AccumScalar>::zero(); });
    });
    team.team_barrier();

    // Move along the inner dimension in blocks: lhs is a block of op(A) and rhs a block of op(A)^T
    const int length = m_A.extent_int(isTrans ? 0 : 1);
    for (int k = 0; k < length; k += blockInner) {
      copyA<blockRows, blockInner, isTrans>(team, lhs_scr, offset_i, k);
      copyA<blockInner, blockCols, !isTrans>(team, rhs_scr, k, offset_j);
      team.team_barrier();

      impl_team_gemm_block(team, C_scr, lhs_scr, rhs_scr);
      team.team_barrier();
    }

    // Write back the block from scratch to C
    const bool isInside = isUpper ? (end_i - 1 <= offset_j) : (end_j - 1 <= offset_i);
    if (isInside) {
      impl_update_matrix_block<TeamMember, CViewType, CScratchType, typename CViewType::array_layout, blockRows,
                               blockCols>::update(team, m_beta, m_C, m_alpha, C_scr, offset_i, offset_j);
    } else {
      updateDiagonalBlock(team, C_scr, offset_i, offset_j, end_i, end_j);
    }
  }

 private:
  static constexpr const char* label() {
    if constexpr (isUpper) {
      return isTrans ? "KokkosBlas::syrk[UT]" : "KokkosBlas::syrk[UN]";
    } else {
      return isTrans ? "KokkosBlas::syrk[LT]" : "KokkosBlas::syrk[LN]";
    }
  }

  template <int blockDim_i, int blockDim_j, bool transpose, class TeamMember, class ScratchType>
  KOKKOS_INLINE_FUNCTION void copyA(const TeamMember& team, const ScratchType& A_scr, const int offset_i,
                                    const int offset_j) const {
    using CopyLayout = typename impl_gemm_choose_copy_layout<ExecutionSpace, typename AViewType::array_layout,
                                                             typename ScratchType::array_layout>::type;
    impl_deep_copy_matrix_block<TeamMember, ScratchType, AViewType, CopyLayout, blockDim_i, blockDim_j,
                                transpose ? 1 : 0>::copy(team, A_scr, m_A, offset_i, offset_j);
  }

  // Update a block that is crossed by the diagonal, only the entries in the triangle are accessed
  template <class TeamMember>
  KOKKOS_INLINE_FUNCTION void updateDiagonalBlock(const TeamMember& team, const CScratchType& C_scr, const int offset_i,
                                                  const int offset_j, const int end_i, const int end_j) const {
    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, offset_i, end_i), [&](const int i) {
      const int begin = isUpper ? Kokkos::max(i, offset_j) : offset_j;
      const int end   = isUpper ? end_j : Kokkos::min(i + 1, end_j);
      if (m_beta == KokkosKernels::ArithTraits<BetaCoeffType>::zero()) {
        Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, begin, end),
                             [&](const int j) { m_C(i, j) = m_alpha * C_scr(i - offset_i, j - offset_j); });
      } else {
        Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, begin, end), [&](const int j) {
          m_C(i, j) = m_beta * m_C(i, j) + m_alpha * C_scr(i - offset_i, j - offset_j);
        });
      }
    });
  }

  AlphaCoeffType m_alpha;
  AViewType m_A;
  BetaCoeffType m_beta;
  CViewType m_C;
  const int m_numBlockRows;
  const int m_numBlockCols;
  int m_scratchLevel;
};

// Select the blocked functor for the given uplo and trans. The cases where
// alpha is zero or A is empty are handled by KokkosBlas::syrk.
template <class ExecutionSpace, class AViewType, class CViewType>
void generalSyrkImpl(const ExecutionSpace& space, const char uplo[], const char trans[],
                     typename AViewType::const_value_type& alpha, const AViewType& A,
                     typename CViewType::const_value_type& beta, const CViewType& C) {
  const bool isUpper = (uplo[0] == 'U') || (uplo[0] == 'u');
  const bool isTrans = (trans[0] != 'N') && (trans[0] != 'n');
  if (isUpper) {
    if (isTrans) {
      BlockedSYRK<ExecutionSpace, AViewType, CViewType, true, true>(alpha, A, beta, C).run(space);
    } else {
      BlockedSYRK<ExecutionSpace, AViewType, CViewType, true, false>(alpha, A, beta, C).run(space);
    }
  } else {
    if (isTrans) {
      BlockedSYRK<ExecutionSpace, AViewType, CViewType, false, true>(alpha, A, beta, C).run(space);
    } else {
      BlockedSYRK<ExecutionSpace, AViewType, CViewType, false, false>(alpha, A, beta, C).run(space);
    }
  }
}

}  // namespace Impl
}  // namespace KokkosBlas

#endif  // KOKKOSBLAS3_SYRK_IMPL_HPP
