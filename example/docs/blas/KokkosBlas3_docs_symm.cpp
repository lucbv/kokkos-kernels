// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <iostream>

#include <Kokkos_Core.hpp>
#include <KokkosBlas3_symm.hpp>

int main(int argc, char* argv[]) {
  Kokkos::initialize(argc, argv);
  int numErrors = 0;
  {
    constexpr int M = 5;
    constexpr int N = 3;

    Kokkos::View<double**> A("A", M, M);
    Kokkos::View<double**> B("B", M, N);
    Kokkos::View<double**> C("C", M, N);

    // Only fill the upper triangle of A, the lower one is never referenced
    Kokkos::parallel_for(
        "fill upper triangle", M, KOKKOS_LAMBDA(const int i) {
          for (int j = i; j < M; ++j) A(i, j) = 1.0;
        });
    Kokkos::deep_copy(B, 3.0);
    Kokkos::deep_copy(C, 1.0);

    const double alpha = 2.0;
    const double beta  = -1.0;

    // C = beta*C + alpha*A*B
    KokkosBlas::symm("L", "U", alpha, A, B, beta, C);

    // Every entry of C should be -1 + 2 * (5 * 3) = 29
    Kokkos::parallel_reduce(
        "check C", M,
        KOKKOS_LAMBDA(const int i, int& errors) {
          for (int j = 0; j < N; ++j) errors += (C(i, j) != 29.0);
        },
        numErrors);
    if (numErrors != 0) std::cout << "symm: " << numErrors << " entries are incorrect" << std::endl;
  }
  Kokkos::finalize();
  return numErrors;
}
