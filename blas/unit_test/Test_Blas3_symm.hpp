// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <stdexcept>
#include <vector>
#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>
#include <Kokkos_Random.hpp>

#include <KokkosKernels_ArithTraits.hpp>
#include <KokkosBlas3_symm.hpp>

#include <KokkosKernels_TestUtils.hpp>

namespace Test {

// Reference implementation, only reads the triangle of A selected by uplo
template <class Scalar, class AMatrix, class BMatrix, class CMatrix>
void serial_symm(const char side, const char uplo, const Scalar alpha, const AMatrix& A, const BMatrix& B,
                 const Scalar beta, const CMatrix& C) {
  using KAT_S       = KokkosKernels::ArithTraits<Scalar>;
  const int numRows = C.extent_int(0);
  const int numCols = C.extent_int(1);
  const int N       = A.extent_int(0);
  const bool left   = (side == 'L') || (side == 'l');
  const bool upper  = (uplo == 'U') || (uplo == 'u');
  auto symA         = [&](const int i, const int j) { return (upper ? i <= j : j <= i) ? A(i, j) : A(j, i); };

  for (int i = 0; i < numRows; ++i) {
    for (int j = 0; j < numCols; ++j) {
      Scalar sum = KAT_S::zero();
      if (alpha != KAT_S::zero()) {
        for (int k = 0; k < N; ++k) {
          sum += left ? Scalar(symA(i, k) * B(k, j)) : Scalar(B(i, k) * symA(k, j));
        }
      }
      C(i, j) = (beta == KAT_S::zero()) ? Scalar(alpha * sum) : Scalar(beta * C(i, j) + alpha * sum);
    }
  }
}

// Small integer valued case for which the products are known. The two
// triangles of the matrix are different so that reading the wrong one, for
// instance because of the layout, makes the test fail.
template <class Scalar, class Layout, class Device>
void symm_analytic_test() {
  using execution_space = typename Device::execution_space;
  using mat_type        = Kokkos::View<Scalar**, Layout, Device>;

  constexpr int numRows         = 3;
  constexpr int numCols         = 2;
  const int AvalsLeft[3][3]     = {{1, 2, 3}, {-1, 4, 5}, {2, -3, 6}};
  const int AvalsRight[2][2]    = {{2, -3}, {5, 1}};
  const int Bvals[3][2]         = {{1, -2}, {3, 0}, {-1, 4}};
  const int Cvals[3][2]         = {{4, -1}, {0, 2}, {-3, 5}};
  const int leftUpper[3][2]     = {{4, 10}, {9, 16}, {12, 18}};
  const int leftLower[3][2]     = {{-4, 6}, {14, -10}, {-13, 20}};
  const int rightUpper[3][2]    = {{8, -5}, {6, -9}, {-14, 7}};
  const int rightLower[3][2]    = {{-8, 3}, {6, 15}, {18, -1}};
  const std::vector<int> coeffs = {0, 1, 2, -3};

  execution_space space{};
  mat_type Aleft("Aleft", numRows, numRows), Aright("Aright", numCols, numCols);
  mat_type B("B", numRows, numCols), C("C", numRows, numCols);
  auto Aleft_h  = Kokkos::create_mirror_view(Aleft);
  auto Aright_h = Kokkos::create_mirror_view(Aright);
  auto B_h      = Kokkos::create_mirror_view(B);
  auto C_h      = Kokkos::create_mirror_view(C);
  for (int i = 0; i < numRows; ++i) {
    for (int j = 0; j < numRows; ++j) Aleft_h(i, j) = Scalar(AvalsLeft[i][j]);
    for (int j = 0; j < numCols; ++j) B_h(i, j) = Scalar(Bvals[i][j]);
  }
  for (int i = 0; i < numCols; ++i) {
    for (int j = 0; j < numCols; ++j) Aright_h(i, j) = Scalar(AvalsRight[i][j]);
  }
  Kokkos::deep_copy(Aleft, Aleft_h);
  Kokkos::deep_copy(Aright, Aright_h);
  Kokkos::deep_copy(B, B_h);

  for (const char* side : {"L", "l", "R", "r"}) {
    const bool left = (side[0] == 'L' || side[0] == 'l');
    for (const char* uplo : {"U", "u", "L", "l"}) {
      const bool upper    = (uplo[0] == 'U' || uplo[0] == 'u');
      const auto& product = left ? (upper ? leftUpper : leftLower) : (upper ? rightUpper : rightLower);
      for (int alpha : coeffs) {
        for (int beta : coeffs) {
          for (int i = 0; i < numRows; ++i) {
            for (int j = 0; j < numCols; ++j) C_h(i, j) = Scalar(Cvals[i][j]);
          }
          Kokkos::deep_copy(C, C_h);
          KokkosBlas::symm(space, side, uplo, Scalar(alpha), left ? Aleft : Aright, B, Scalar(beta), C);
          Kokkos::deep_copy(C_h, C);
          // Everything is a small integer: the results are exact
          for (int i = 0; i < numRows; ++i) {
            for (int j = 0; j < numCols; ++j) {
              EXPECT_EQ(C_h(i, j), Scalar(beta * Cvals[i][j] + alpha * product[i][j]))
                  << "side=" << side << ", uplo=" << uplo << ", alpha=" << alpha << ", beta=" << beta << ", entry ("
                  << i << ", " << j << ")";
            }
          }
        }
      }
    }
  }
}

// Compare with the reference implementation using random values. The triangle
// that should not be referenced is filled with NaN.
template <class ViewTypeA, class ViewTypeB, class ViewTypeC, class Device>
void symm_test(const int numRows, const int numCols) {
  using execution_space = typename Device::execution_space;
  using Scalar          = typename ViewTypeA::non_const_value_type;
  using KAT_S           = KokkosKernels::ArithTraits<Scalar>;
  using mag_type        = typename KAT_S::mag_type;
  using host_mat_type   = Kokkos::View<Scalar**, Kokkos::LayoutRight, Kokkos::HostSpace>;

  execution_space space{};
  TestUtils::view_stride_adapter<ViewTypeB> B("B", numRows, numCols);
  TestUtils::view_stride_adapter<ViewTypeC> C("C", numRows, numCols);
  TestUtils::view_stride_adapter<ViewTypeC> Cini("Cini", numRows, numCols);
  host_mat_type product("product", numRows, numCols);

  // The entries are small enough for half precision not to overflow
  constexpr double maxVal = std::is_integral_v<mag_type> ? 10.0 : 1.0;
  Kokkos::Random_XorShift64_Pool<execution_space> rand_pool(13718);
  Scalar randStart, randEnd;
  TestUtils::getRandomBounds(maxVal, randStart, randEnd);
  Kokkos::fill_random(space, B.d_view, rand_pool, randStart, randEnd);
  Kokkos::fill_random(space, Cini.d_view, rand_pool, randStart, randEnd);
  space.fence();
  Kokkos::deep_copy(B.h_base, B.d_base);
  Kokkos::deep_copy(Cini.h_base, Cini.d_base);

  constexpr bool hasNan = !std::is_integral_v<mag_type>;
  std::vector<Scalar> coeffs{KAT_S::zero(), KAT_S::one(), Scalar(mag_type(3))};
  if constexpr (KAT_S::is_complex) coeffs.push_back(Scalar(mag_type(1), mag_type(-2)));

  auto countErrors = [&](auto&& expected, const double tol) {
    int numErrors = 0;
    for (int i = 0; i < numRows; ++i) {
      for (int j = 0; j < numCols; ++j) {
        // Written so that a NaN is an error
        if (!(static_cast<double>(KAT_S::abs(Scalar(C.h_view(i, j) - expected(i, j)))) <= tol)) ++numErrors;
      }
    }
    return numErrors;
  };

  for (char side : {'L', 'R'}) {
    const int N = (side == 'L') ? numRows : numCols;
    TestUtils::view_stride_adapter<ViewTypeA> A("A", N, N);

    // |alpha| and |beta| are at most 3, |a_ij| and |b_ij| at most sqrt(2)*maxVal
    // The results are exact with integers.
    double tol = 0.0;
    if constexpr (hasNan) {
      tol = 10.0 * (N + 1) * 3.0 * 2.0 * maxVal * maxVal *
            static_cast<double>(KokkosKernels::ArithTraits<mag_type>::eps());
    }

    for (char uplo : {'U', 'L'}) {
      Kokkos::fill_random(space, A.d_view, rand_pool, randStart, randEnd);
      space.fence();
      Kokkos::deep_copy(A.h_base, A.d_base);
      if constexpr (hasNan) {
        for (int i = 0; i < N; ++i) {
          for (int j = 0; j < N; ++j) {
            if (uplo == 'U' ? j < i : j > i) A.h_view(i, j) = KAT_S::nan();
          }
        }
        Kokkos::deep_copy(A.d_base, A.h_base);
      }
      serial_symm(side, uplo, KAT_S::one(), A.h_view, B.h_view, KAT_S::zero(), product);

      const char sideStr[] = {side, '\0'};
      const char uploStr[] = {uplo, '\0'};
      for (Scalar alpha : coeffs) {
        for (Scalar beta : coeffs) {
          Kokkos::deep_copy(C.d_base, Cini.d_base);

          // A and B can be passed with const or non-const values
          if (alpha == KAT_S::one()) {
            KokkosBlas::symm(sideStr, uploStr, alpha, A.d_view, B.d_view, beta, C.d_view);
          } else {
            KokkosBlas::symm(space, sideStr, uploStr, alpha, A.d_view_const, B.d_view_const, beta, C.d_view);
          }
          Kokkos::fence();
          Kokkos::deep_copy(C.h_base, C.d_base);

          auto expected = [&](const int i, const int j) {
            return Scalar(beta * Cini.h_view(i, j) + alpha * product(i, j));
          };
          EXPECT_EQ(countErrors(expected, tol), 0) << "side=" << side << ", uplo=" << uplo << ", size " << numRows
                                                   << "x" << numCols << ", alpha=" << alpha << ", beta=" << beta;
        }
      }

      // When beta is zero, C does not need to be initialized
      if constexpr (hasNan) {
        for (Scalar alpha : {KAT_S::zero(), KAT_S::one()}) {
          Kokkos::deep_copy(C.d_base, KAT_S::nan());
          KokkosBlas::symm(space, sideStr, uploStr, alpha, A.d_view, B.d_view, KAT_S::zero(), C.d_view);
          space.fence();
          Kokkos::deep_copy(C.h_base, C.d_base);
          auto expected = [&](const int i, const int j) { return Scalar(alpha * product(i, j)); };
          EXPECT_EQ(countErrors(expected, tol), 0) << "NaN in C with beta=0, side=" << side << ", uplo=" << uplo
                                                   << ", size " << numRows << "x" << numCols << ", alpha=" << alpha;
        }
      }
    }
  }
}

template <class Scalar, class Layout, class Device>
void symm_invalid_args_test() {
  using mat_type = Kokkos::View<Scalar**, Layout, Device>;
  mat_type A4("A4", 4, 4), A5("A5", 5, 5), rectangular("rectangular", 4, 5), B("B", 4, 5), C("C", 4, 5);
  mat_type wrongRows("wrong rows", 3, 5), wrongCols("wrong cols", 4, 6);
  const Scalar one = KokkosKernels::ArithTraits<Scalar>::one();

  EXPECT_THROW(KokkosBlas::symm("N", "U", one, A4, B, one, C), std::runtime_error);
  EXPECT_THROW(KokkosBlas::symm("L", "N", one, A4, B, one, C), std::runtime_error);
  EXPECT_THROW(KokkosBlas::symm("L", "U", one, rectangular, B, one, C), std::runtime_error);
  EXPECT_THROW(KokkosBlas::symm("L", "U", one, A5, B, one, C), std::runtime_error);
  EXPECT_THROW(KokkosBlas::symm("R", "U", one, A4, B, one, C), std::runtime_error);
  EXPECT_THROW(KokkosBlas::symm("L", "U", one, A4, B, one, wrongRows), std::runtime_error);
  EXPECT_THROW(KokkosBlas::symm("L", "U", one, A4, B, one, wrongCols), std::runtime_error);
}

}  // namespace Test

template <class Scalar, class Layout, class Device>
void test_symm_layout() {
  using mat_type = Kokkos::View<Scalar**, Layout, Device>;

  Test::symm_analytic_test<Scalar, Layout, Device>();
  Test::symm_invalid_args_test<Scalar, Layout, Device>();
  // The native implementation uses blocks of size 24 by 64 for C
  Test::symm_test<mat_type, mat_type, mat_type, Device>(0, 5);
  Test::symm_test<mat_type, mat_type, mat_type, Device>(5, 0);
  Test::symm_test<mat_type, mat_type, mat_type, Device>(1, 1);
  Test::symm_test<mat_type, mat_type, mat_type, Device>(1, 30);
  Test::symm_test<mat_type, mat_type, mat_type, Device>(24, 64);
  Test::symm_test<mat_type, mat_type, mat_type, Device>(77, 13);
  Test::symm_test<mat_type, mat_type, mat_type, Device>(132, 150);
}

template <class Scalar, class Device>
void test_symm() {
#if defined(KOKKOSKERNELS_INST_LAYOUTLEFT) || \
    (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS))
  test_symm_layout<Scalar, Kokkos::LayoutLeft, Device>();
#endif

#if defined(KOKKOSKERNELS_INST_LAYOUTRIGHT) || \
    (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS))
  test_symm_layout<Scalar, Kokkos::LayoutRight, Device>();
#endif

#if !defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS)
  // Different layouts for the three matrices, then strided matrices
  using mat_ll     = Kokkos::View<Scalar**, Kokkos::LayoutLeft, Device>;
  using mat_lr     = Kokkos::View<Scalar**, Kokkos::LayoutRight, Device>;
  using mat_stride = Kokkos::View<Scalar**, Kokkos::LayoutStride, Device>;
  Test::symm_test<mat_ll, mat_lr, mat_ll, Device>(50, 70);
  Test::symm_test<mat_lr, mat_ll, mat_ll, Device>(50, 70);
  Test::symm_test<mat_stride, mat_stride, mat_stride, Device>(50, 70);
#endif
}

#if defined(KOKKOSKERNELS_INST_HALF) || \
    (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS) && !KOKKOS_HALF_T_IS_FLOAT)
TEST_F(TestCategory, symm_half) { test_symm<Kokkos::Experimental::half_t, TestDevice>(); }
#endif

#if defined(KOKKOSKERNELS_INST_FLOAT) || \
    (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS))
TEST_F(TestCategory, symm_float) { test_symm<float, TestDevice>(); }
#endif

#if defined(KOKKOSKERNELS_INST_DOUBLE) || \
    (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS))
TEST_F(TestCategory, symm_double) { test_symm<double, TestDevice>(); }
#endif

#if defined(KOKKOSKERNELS_INST_COMPLEX_FLOAT) || \
    (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS))
TEST_F(TestCategory, symm_complex_float) { test_symm<Kokkos::complex<float>, TestDevice>(); }
#endif

#if defined(KOKKOSKERNELS_INST_COMPLEX_DOUBLE) || \
    (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS))
TEST_F(TestCategory, symm_complex_double) { test_symm<Kokkos::complex<double>, TestDevice>(); }
#endif

#if defined(KOKKOSKERNELS_INST_INT) || \
    (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS))
TEST_F(TestCategory, symm_int) { test_symm<int, TestDevice>(); }
#endif
