// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef KOKKOSBLAS3_SYRK_SPEC_HPP
#define KOKKOSBLAS3_SYRK_SPEC_HPP

#include "KokkosKernels_config.h"
#include "Kokkos_Core.hpp"
#include <Kokkos_Profiling_ScopedRegion.hpp>

#if !defined(KOKKOSKERNELS_ETI_ONLY) || KOKKOSKERNELS_IMPL_COMPILE_LIBRARY
#include "KokkosBlas3_syrk_impl.hpp"
#endif

namespace KokkosBlas {
namespace Impl {
// Specialization struct which defines whether a specialization exists
template <class ExecutionSpace, class AViewType, class CViewType>
struct syrk_eti_spec_avail {
  enum : bool { value = false };
};
}  // namespace Impl
}  // namespace KokkosBlas

//
// Macro for declaration of full specialization availability
// KokkosBlas::Impl::SYRK.  This is NOT for users!!!  All
// the declarations of full specializations go in this header file.
// We may spread out definitions (see _INST macro below) across one or
// more .cpp files.
//
#define KOKKOSBLAS3_SYRK_ETI_SPEC_AVAIL(SCALAR, LAYOUT, EXEC_SPACE)                                           \
  template <>                                                                                                 \
  struct syrk_eti_spec_avail<                                                                                 \
      EXEC_SPACE, Kokkos::View<const SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
      Kokkos::View<SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> > > {                \
    enum : bool { value = true };                                                                             \
  };

// Include the actual specialization declarations
#include <KokkosBlas3_syrk_tpl_spec_avail.hpp>
#include <generated_specializations_hpp/KokkosBlas3_syrk_eti_spec_avail.hpp>

namespace KokkosBlas {
namespace Impl {

//
// syrk
//

// Implementation of KokkosBlas::syrk.
template <class ExecutionSpace, class AViewType, class CViewType,
          bool tpl_spec_avail = syrk_tpl_spec_avail<ExecutionSpace, AViewType, CViewType>::value,
          bool eti_spec_avail = syrk_eti_spec_avail<ExecutionSpace, AViewType, CViewType>::value>
struct SYRK {
  static void syrk(const ExecutionSpace& space, const char uplo[], const char trans[],
                   typename AViewType::const_value_type& alpha, const AViewType& A,
                   typename CViewType::const_value_type& beta, const CViewType& C);
};

#if !defined(KOKKOSKERNELS_ETI_ONLY) || KOKKOSKERNELS_IMPL_COMPILE_LIBRARY
template <class ExecutionSpace, class AViewType, class CViewType>
struct SYRK<ExecutionSpace, AViewType, CViewType, false, KOKKOSKERNELS_IMPL_COMPILE_LIBRARY> {
  static void syrk(const ExecutionSpace& space, const char uplo[], const char trans[],
                   typename AViewType::const_value_type& alpha, const AViewType& A,
                   typename CViewType::const_value_type& beta, const CViewType& C) {
    Kokkos::Profiling::ScopedRegion region(KOKKOSKERNELS_IMPL_COMPILE_LIBRARY ? "KokkosBlas::syrk[ETI]"
                                                                              : "KokkosBlas::syrk[noETI]");
    generalSyrkImpl(space, uplo, trans, alpha, A, beta, C);
  }
};
#endif

}  // namespace Impl
}  // namespace KokkosBlas

//
// Macro for declaration of full specialization of
// KokkosBlas::Impl::SYRK.  This is NOT for users!!!
// All the declarations of full specializations go in this header
// file. We may spread out definitions across one or more .cpp files.
//

#define KOKKOSBLAS3_SYRK_ETI_SPEC_DECL(SCALAR, LAYOUT, EXEC_SPACE)                                            \
  extern template struct SYRK<                                                                                \
      EXEC_SPACE, Kokkos::View<const SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
      Kokkos::View<SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, false, true>;

#define KOKKOSBLAS3_SYRK_ETI_SPEC_INST(SCALAR, LAYOUT, EXEC_SPACE)                                            \
  template struct SYRK<                                                                                       \
      EXEC_SPACE, Kokkos::View<const SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
      Kokkos::View<SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, false, true>;

#include <KokkosBlas3_syrk_tpl_spec_decl.hpp>
#include <generated_specializations_hpp/KokkosBlas3_syrk_eti_spec_decl.hpp>

#endif  // KOKKOSBLAS3_SYRK_SPEC_HPP
