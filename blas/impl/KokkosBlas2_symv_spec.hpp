// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef KOKKOSBLAS2_SYMV_SPEC_HPP_
#define KOKKOSBLAS2_SYMV_SPEC_HPP_

#include "KokkosKernels_config.h"
#include "Kokkos_Core.hpp"
#include "KokkosKernels_InnerProductSpaceTraits.hpp"

#include <climits>
#include <cstdint>

#if !defined(KOKKOSKERNELS_ETI_ONLY) || KOKKOSKERNELS_IMPL_COMPILE_LIBRARY
#include <KokkosBlas2_symv_impl.hpp>
#endif

namespace KokkosBlas {
namespace Impl {
// Specialization struct which defines whether a specialization exists
template <class ExecutionSpace, class XMV, class YMV, class ZMV>
struct symv_eti_spec_avail {
  enum : bool { value = false };
};
}  // namespace Impl
}  // namespace KokkosBlas

//
// Macro for declaration of full specialization availability
// KokkosBlas::Impl::SYMV.  This is NOT for users!!!  All
// the declarations of full specializations go in this header file.
// We may spread out definitions (see _INST macro below) across one or
// more .cpp files.
//
#define KOKKOSBLAS2_SYMV_ETI_SPEC_AVAIL(SCALAR, LAYOUT, EXEC_SPACE)                                           \
  template <>                                                                                                 \
  struct symv_eti_spec_avail<                                                                                 \
      EXEC_SPACE, Kokkos::View<const SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
      Kokkos::View<const SCALAR*, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,              \
      Kokkos::View<SCALAR*, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> > > {                 \
    enum : bool { value = true };                                                                             \
  };

// Include the actual specialization declarations
#include <KokkosBlas2_symv_tpl_spec_avail.hpp>
#include <generated_specializations_hpp/KokkosBlas2_symv_eti_spec_avail.hpp>

namespace KokkosBlas {
namespace Impl {

//
// symv
//

// Implementation of KokkosBlas::symv.
template <class ExecutionSpace, class AViewType, class XViewType, class YViewType,
          bool tpl_spec_avail = symv_tpl_spec_avail<ExecutionSpace, AViewType, XViewType, YViewType>::value,
          bool eti_spec_avail = symv_eti_spec_avail<ExecutionSpace, AViewType, XViewType, YViewType>::value>
struct SYMV {
  static void symv(const ExecutionSpace& space, const char uplo[], typename AViewType::const_value_type& alpha,
                   const AViewType& A, const XViewType& x, typename YViewType::const_value_type& beta,
                   const YViewType& y);
};

#if !defined(KOKKOSKERNELS_ETI_ONLY) || KOKKOSKERNELS_IMPL_COMPILE_LIBRARY
template <class ExecutionSpace, class AViewType, class XViewType, class YViewType>
struct SYMV<ExecutionSpace, AViewType, XViewType, YViewType, false, KOKKOSKERNELS_IMPL_COMPILE_LIBRARY> {
  static void symv(const ExecutionSpace& space, const char uplo[], typename AViewType::const_value_type& alpha,
                   const AViewType& A, const XViewType& x, typename YViewType::const_value_type& beta,
                   const YViewType& y) {
    Kokkos::Profiling::pushRegion(KOKKOSKERNELS_IMPL_COMPILE_LIBRARY ? "KokkosBlas::symv[ETI]"
                                                                     : "KokkosBlas::symv[noETI]");
    // Prefer int as the index type, but use a larger type if needed.
    if (A.extent(0) < static_cast<size_t>(INT_MAX)) {
      generalSymvImpl<int>(space, uplo, alpha, A, x, beta, y);
    } else {
      generalSymvImpl<int64_t>(space, uplo, alpha, A, x, beta, y);
    }
    Kokkos::Profiling::popRegion();
  }
};
#endif

}  // namespace Impl
}  // namespace KokkosBlas

//
// Macro for declaration of full specialization of
// KokkosBlas::Impl::SYMV.  This is NOT for users!!!
// All the declarations of full specializations go in this header
// file.  We may spread out definitions (see _DEF macro below) across
// one or more .cpp files.
//

#define KOKKOSBLAS2_SYMV_ETI_SPEC_DECL(SCALAR, LAYOUT, EXEC_SPACE)                                            \
  extern template struct SYMV<                                                                                \
      EXEC_SPACE, Kokkos::View<const SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
      Kokkos::View<const SCALAR*, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,              \
      Kokkos::View<SCALAR*, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, false, true>;

#include <generated_specializations_hpp/KokkosBlas2_symv_eti_spec_decl.hpp>

#define KOKKOSBLAS2_SYMV_ETI_SPEC_INST(SCALAR, LAYOUT, EXEC_SPACE)                                            \
  template struct SYMV<                                                                                       \
      EXEC_SPACE, Kokkos::View<const SCALAR**, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, \
      Kokkos::View<const SCALAR*, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >,              \
      Kokkos::View<SCALAR*, LAYOUT, EXEC_SPACE, Kokkos::MemoryTraits<Kokkos::Unmanaged> >, false, true>;

#include <KokkosBlas2_symv_tpl_spec_decl.hpp>

#endif  // KOKKOSBLAS2_SYMV_SPEC_HPP_
