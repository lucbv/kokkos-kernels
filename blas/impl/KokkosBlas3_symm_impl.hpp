// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project
#ifndef KOKKOSBLAS3_SYMM_IMPL_HPP
#define KOKKOSBLAS3_SYMM_IMPL_HPP

#include "KokkosKernels_config.h"
#include "Kokkos_Core.hpp"
#include "KokkosKernels_ExecSpaceUtils.hpp"
#include "KokkosKernels_ArithTraits.hpp"

namespace KokkosBlas {
namespace Impl {

template <class ExecutionSpace, class AViewType, class BViewType, class CViewType>
void symm(const ExecutionSpace& /*space*/, const char /*side*/[], const char /*uplo*/[],
                   typename AViewType::const_value_type& /*alpha*/, const AViewType& /*A*/, const BViewType& /*B*/,
                   typename CViewType::const_value_type& /*beta*/, const CViewType& /*C*/) {
    std::ostringstream os;
    os << "KokkosBlas::symm: the native implementation is not available yet!";
    KokkosKernels::Impl::throw_runtime_exception(os.str());
}

}  // namespace Impl
}  // namespace KokkosBlas

#endif  // KOKKOSBLAS2_SYMV_IMPL_HPP
