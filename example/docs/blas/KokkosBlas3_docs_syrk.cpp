// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <iostream>

#include <Kokkos_Core.hpp>
#include <KokkosBlas3_syrk.hpp>

int main(int argc, char* argv[]) {
  Kokkos::initialize(argc, argv);
  int numErrors = 0;
  {
    constexpr int N = 5;
    constexpr int K = 3;

    Kokkos::View<double**> A("A", N, K);
    Kokkos::View<double**> C("C", N, N);

    Kokkos::deep_copy(A, 2.0);
    Kokkos::deep_copy(C, 1.0);

    const double alpha = 2.0;
    const double beta  = -1.0;

    // C = beta*C + alpha*A*A^T, only the upper triangle of C is updated
    KokkosBlas::syrk("U", "N", alpha, A, beta, C);

    // The entries of the upper triangle should be -1 + 2 * (3 * 2 * 2) = 23,
    // the other ones should still be 1
    Kokkos::parallel_reduce(
        "check C", N,
        KOKKOS_LAMBDA(const int i, int& errors) {
          for (int j = 0; j < N; ++j) errors += (C(i, j) != (i <= j ? 23.0 : 1.0));
        },
        numErrors);
    if (numErrors != 0) std::cout << "syrk: " << numErrors << " entries are incorrect" << std::endl;
  }
  Kokkos::finalize();
  return numErrors;
}
