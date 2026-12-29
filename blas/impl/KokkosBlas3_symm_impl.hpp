// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef KOKKOSBLAS3_SYMM_IMPL_HPP
#define KOKKOSBLAS3_SYMM_IMPL_HPP

#include "KokkosKernels_config.h"
#include "Kokkos_Core.hpp"
#include "KokkosKernels_ExecSpaceUtils.hpp"
#include "KokkosKernels_ArithTraits.hpp"
#include "KokkosBlas3_gemm_impl.hpp"

namespace KokkosBlas {
namespace Impl {

// Type used to accumulate the entries of C, half precision is promoted to float
template <class CViewType>
using symm_accum_t =
    std::conditional_t<std::is_same_v<typename CViewType::non_const_value_type, Kokkos::Experimental::half_t> ||
                           std::is_same_v<typename CViewType::non_const_value_type, Kokkos::Experimental::bhalf_t>,
                       float, typename CViewType::non_const_value_type>;

// Copy the block of the symmetric matrix A that starts at (offset_i, offset_j)
// into scratch, only reading the triangle of A selected by isUpper. Entries of
// the block that are outside of A are set to zero.
template <bool isUpper, int blockDim_i, int blockDim_j, class ExecutionSpace, class TeamHandle, class ViewTypeScratch,
          class AViewType>
KOKKOS_INLINE_FUNCTION void symmCopyBlock(const TeamHandle& team, const ViewTypeScratch& A_scr, const AViewType& A,
                                          const int offset_i, const int offset_j) {
  using CopyLayout = typename impl_gemm_choose_copy_layout<ExecutionSpace, typename AViewType::array_layout,
                                                           typename ViewTypeScratch::array_layout>::type;
  using CopyStored =
      impl_deep_copy_matrix_block<TeamHandle, ViewTypeScratch, AViewType, CopyLayout, blockDim_i, blockDim_j, 0>;
  using CopyTransposed =
      impl_deep_copy_matrix_block<TeamHandle, ViewTypeScratch, AViewType, CopyLayout, blockDim_i, blockDim_j, 1>;

  const bool aboveDiagonal = offset_i + blockDim_i <= offset_j;
  const bool belowDiagonal = offset_j + blockDim_j <= offset_i;
  if (isUpper ? aboveDiagonal : belowDiagonal) {
    CopyStored::copy(team, A_scr, A, offset_i, offset_j);
  } else if (isUpper ? belowDiagonal : aboveDiagonal) {
    CopyTransposed::copy(team, A_scr, A, offset_i, offset_j);
  } else {
    // The block contains diagonal entries, choose the triangle entry by entry
    const int N = A.extent_int(0);
    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, blockDim_i), [&](const int i) {
      const int idx_i = offset_i + i;
      Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, blockDim_j), [&](const int j) {
        const int idx_j = offset_j + j;
        if (idx_i < N && idx_j < N) {
          const bool stored = isUpper ? (idx_i <= idx_j) : (idx_j <= idx_i);
          A_scr(i, j)       = stored ? A(idx_i, idx_j) : A(idx_j, idx_i);
        } else {
          A_scr(i, j) = KokkosKernels::ArithTraits<typename AViewType::non_const_value_type>::zero();
        }
      });
    });
  }
}

// Blocked version of SYMM that follows the native implementation of GEMM: each
// team computes one block of C in scratch memory. The two operands are A and B
// when isLeft is true, B and A otherwise.
template <class ExecutionSpace, class AViewType, class BViewType, class CViewType, bool isLeft, bool isUpper>
struct BlockedSYMM {
  using AlphaCoeffType = typename AViewType::non_const_value_type;
  using BetaCoeffType  = typename CViewType::non_const_value_type;
  using AccumScalar    = symm_accum_t<CViewType>;
  using LhsScalar =
      std::conditional_t<isLeft, typename AViewType::non_const_value_type, typename BViewType::non_const_value_type>;
  using RhsScalar =
      std::conditional_t<isLeft, typename BViewType::non_const_value_type, typename AViewType::non_const_value_type>;
  using member_type   = typename Kokkos::TeamPolicy<ExecutionSpace>::member_type;
  using scratch_space = typename ExecutionSpace::scratch_memory_space;

  // Same block sizes as GEMM: the blocks of C have size blockRows by blockCols
  // and blockInner is the largest value for which the scratch views fit in
  // level 0, if there is one.
  static constexpr int blockRows              = 24;
  static constexpr int blockCols              = 64;
  static constexpr size_t maxLevelZeroScratch = 24000;

  static constexpr size_t scratchBytes(const int inner) {
    return sizeof(LhsScalar) * blockRows * inner + sizeof(RhsScalar) * inner * blockCols +
           sizeof(AccumScalar) * blockRows * blockCols;
  }

  static constexpr int blockInner = scratchBytes(16) < maxLevelZeroScratch  ? 16
                                    : scratchBytes(8) < maxLevelZeroScratch ? 8
                                    : scratchBytes(4) < maxLevelZeroScratch ? 4
                                                                            : 16;

  using LhsScratchType = Kokkos::View<LhsScalar[blockRows][blockInner], Kokkos::LayoutLeft, scratch_space>;
  using RhsScratchType = Kokkos::View<RhsScalar[blockInner][blockCols], Kokkos::LayoutRight, scratch_space>;
  using CScratchType   = Kokkos::View<AccumScalar[blockRows][blockCols], Kokkos::LayoutRight, scratch_space>;

  BlockedSYMM(const AlphaCoeffType& alpha, const AViewType& A, const BViewType& B, const BetaCoeffType& beta,
              const CViewType& C)
      : m_alpha(alpha),
        m_A(A),
        m_B(B),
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
    Kokkos::TeamPolicy<ExecutionSpace, LaunchBounds> policy(space, m_numBlockRows * m_numBlockCols, teamSize,
                                                            vectorLength);
    policy.set_scratch_size(m_scratchLevel, Kokkos::PerTeam(scratchSize));
    Kokkos::parallel_for(label(), policy, *this);
  }

  KOKKOS_INLINE_FUNCTION void operator()(const member_type& team) const {
    // This team is responsible for computing a single block of C
    const int offset_i = (team.league_rank() / m_numBlockCols) * blockRows;
    const int offset_j = (team.league_rank() % m_numBlockCols) * blockCols;

    LhsScratchType lhs_scr(team.team_scratch(m_scratchLevel));
    RhsScratchType rhs_scr(team.team_scratch(m_scratchLevel));
    CScratchType C_scr(team.team_scratch(m_scratchLevel));
    Kokkos::parallel_for(Kokkos::TeamThreadRange(team, blockRows), [&](const int i) {
      Kokkos::parallel_for(Kokkos::ThreadVectorRange(team, blockCols),
                           [&](const int j) { C_scr(i, j) = KokkosKernels::ArithTraits<AccumScalar>::zero(); });
    });
    team.team_barrier();

    // Move along the inner dimension in blocks
    const int length = m_A.extent_int(0);
    for (int k = 0; k < length; k += blockInner) {
      if constexpr (isLeft) {
        symmCopyBlock<isUpper, blockRows, blockInner, ExecutionSpace>(team, lhs_scr, m_A, offset_i, k);
        copyB<blockInner, blockCols>(team, rhs_scr, k, offset_j);
      } else {
        copyB<blockRows, blockInner>(team, lhs_scr, offset_i, k);
        symmCopyBlock<isUpper, blockInner, blockCols, ExecutionSpace>(team, rhs_scr, m_A, k, offset_j);
      }
      team.team_barrier();

      impl_team_gemm_block(team, C_scr, lhs_scr, rhs_scr);
      team.team_barrier();
    }

    // Write back the block from scratch to C
    impl_update_matrix_block<member_type, CViewType, CScratchType, typename CViewType::array_layout, blockRows,
                             blockCols>::update(team, m_beta, m_C, m_alpha, C_scr, offset_i, offset_j);
  }

 private:
  static constexpr const char* label() {
    if constexpr (isLeft) {
      return isUpper ? "KokkosBlas::symm[LU]" : "KokkosBlas::symm[LL]";
    } else {
      return isUpper ? "KokkosBlas::symm[RU]" : "KokkosBlas::symm[RL]";
    }
  }

  template <int blockDim_i, int blockDim_j, class ScratchType>
  KOKKOS_INLINE_FUNCTION void copyB(const member_type& team, const ScratchType& B_scr, const int offset_i,
                                    const int offset_j) const {
    using CopyLayout = typename impl_gemm_choose_copy_layout<ExecutionSpace, typename BViewType::array_layout,
                                                             typename ScratchType::array_layout>::type;
    impl_deep_copy_matrix_block<member_type, ScratchType, BViewType, CopyLayout, blockDim_i, blockDim_j, 0>::copy(
        team, B_scr, m_B, offset_i, offset_j);
  }

  AlphaCoeffType m_alpha;
  AViewType m_A;
  BViewType m_B;
  BetaCoeffType m_beta;
  CViewType m_C;
  const int m_numBlockRows;
  const int m_numBlockCols;
  int m_scratchLevel;
};

// Select the blocked functor for the given side and uplo. The case where alpha
// is zero is handled by KokkosBlas::symm.
template <class ExecutionSpace, class AViewType, class BViewType, class CViewType>
void generalSymmImpl(const ExecutionSpace& space, const char side[], const char uplo[],
                     typename AViewType::const_value_type& alpha, const AViewType& A, const BViewType& B,
                     typename CViewType::const_value_type& beta, const CViewType& C) {
  const bool isLeft  = (side[0] == 'L') || (side[0] == 'l');
  const bool isUpper = (uplo[0] == 'U') || (uplo[0] == 'u');
  if (isLeft) {
    if (isUpper) {
      BlockedSYMM<ExecutionSpace, AViewType, BViewType, CViewType, true, true>(alpha, A, B, beta, C).run(space);
    } else {
      BlockedSYMM<ExecutionSpace, AViewType, BViewType, CViewType, true, false>(alpha, A, B, beta, C).run(space);
    }
  } else {
    if (isUpper) {
      BlockedSYMM<ExecutionSpace, AViewType, BViewType, CViewType, false, true>(alpha, A, B, beta, C).run(space);
    } else {
      BlockedSYMM<ExecutionSpace, AViewType, BViewType, CViewType, false, false>(alpha, A, B, beta, C).run(space);
    }
  }
}

}  // namespace Impl
}  // namespace KokkosBlas

#endif  // KOKKOSBLAS3_SYMM_IMPL_HPP
