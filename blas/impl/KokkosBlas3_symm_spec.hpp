// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef KOKKOSBLAS3_SYMM_SPEC_HPP
#define KOKKOSBLAS3_SYMM_SPEC_HPP

#include "KokkosKernels_config.h"
#include "Kokkos_Core.hpp"
#include <Kokkos_Profiling_ScopedRegion.hpp>

#if !defined(KOKKOSKERNELS_ETI_ONLY) || KOKKOSKERNELS_IMPL_COMPILE_LIBRARY
#include "KokkosBlas3_symm_impl.hpp"
#endif

namespace KokkosBlas {
namespace Impl {
// Specialization struct which defines whether a specialization exists
template <class ExecutionSpace, class AViewType, class BViewType, class CViewType>
struct symm_eti_spec_avail {
  enum : bool { value = false };
};
}  // namespace Impl
}  // namespace KokkosBlas

//
// Macro for declaration of full specialization availability
// KokkosBlas::Impl::SYMM.  This is NOT for users!!!  All
// the declarations of full specializations go in this header file.
// We may spread out definitions (see _INST macro below) across one or
// more .cpp files.
//
#define KOKKOSBLAS3_SYMM_ETI_SPEC_AVAIL(SCALAR, LAYOUT, EXEC_SPACE)                                           \
  template <>                                                                                                 \
  struct symm_eti_spec_avail<                                                                                 \
      EXEC_SPACE, Kokkos::View<const SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
      Kokkos::View<const SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,             \
      Kokkos::View<SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> > > {                \
    enum : bool { value = true };                                                                             \
  };

// Include the actual specialization declarations
#include <KokkosBlas3_symm_tpl_spec_avail.hpp>
#include <generated_specializations_hpp/KokkosBlas3_symm_eti_spec_avail.hpp>

namespace KokkosBlas {
namespace Impl {

//
// symm
//

// Implementation of KokkosBlas::symm.
template <class ExecutionSpace, class AViewType, class BViewType, class CViewType,
          bool tpl_spec_avail = symm_tpl_spec_avail<ExecutionSpace, AViewType, BViewType, CViewType>::value,
          bool eti_spec_avail = symm_eti_spec_avail<ExecutionSpace, AViewType, BViewType, CViewType>::value>
struct SYMM {
  static void symm(const ExecutionSpace& space, const char side[], const char uplo[],
                   typename AViewType::const_value_type& alpha, const AViewType& A, const BViewType& B,
                   typename CViewType::const_value_type& beta, const CViewType& C);
};

#if !defined(KOKKOSKERNELS_ETI_ONLY) || KOKKOSKERNELS_IMPL_COMPILE_LIBRARY
template <class ExecutionSpace, class AViewType, class BViewType, class CViewType>
struct SYMM<ExecutionSpace, AViewType, BViewType, CViewType, false, KOKKOSKERNELS_IMPL_COMPILE_LIBRARY> {
  static void symm(const ExecutionSpace& space, const char side[], const char uplo[],
                   typename AViewType::const_value_type& alpha, const AViewType& A, const BViewType& B,
                   typename CViewType::const_value_type& beta, const CViewType& C) {
    Kokkos::Profiling::ScopedRegion region(KOKKOSKERNELS_IMPL_COMPILE_LIBRARY ? "KokkosBlas::symm[ETI]"
                                                                              : "KokkosBlas::symm[noETI]");
    generalSymmImpl(space, side, uplo, alpha, A, B, beta, C);
  }
};
#endif

}  // namespace Impl
}  // namespace KokkosBlas

//
// Macro for declaration of full specialization of
// KokkosBlas::Impl::SYMM.  This is NOT for users!!!
// All the declarations of full specializations go in this header
// file. We may spread out definitions across one or more .cpp files.
//

#define KOKKOSBLAS3_SYMM_ETI_SPEC_DECL(SCALAR, LAYOUT, EXEC_SPACE)                                            \
  extern template struct SYMM<                                                                                \
      EXEC_SPACE, Kokkos::View<const SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
      Kokkos::View<const SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,             \
      Kokkos::View<SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, false, true>;

#define KOKKOSBLAS3_SYMM_ETI_SPEC_INST(SCALAR, LAYOUT, EXEC_SPACE)                                            \
  template struct SYMM<                                                                                       \
      EXEC_SPACE, Kokkos::View<const SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
      Kokkos::View<const SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,             \
      Kokkos::View<SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, false, true>;

#include <KokkosBlas3_symm_tpl_spec_decl.hpp>
#include <generated_specializations_hpp/KokkosBlas3_symm_eti_spec_decl.hpp>

#endif  // KOKKOSBLAS3_SYMM_SPEC_HPP
