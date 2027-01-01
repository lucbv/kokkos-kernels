// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <stdexcept>
#include <vector>
#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>
#include <Kokkos_Random.hpp>

#include <KokkosKernels_ArithTraits.hpp>
#include <KokkosBlas3_syrk.hpp>

#include <KokkosKernels_TestUtils.hpp>

namespace Test {

// Small integer valued case for which the products are known. A and C are
// blocks of larger matrices, so that their leading dimensions are not their
// extents, and nothing outside of the selected triangle of C can change.
template <class Scalar, class Layout, class Device>
void syrk_analytic_test() {
  using execution_space = typename Device::execution_space;
  using mat_type        = Kokkos::View<Scalar**, Layout, Device>;

  constexpr int N               = 3;
  constexpr int K               = 2;
  constexpr int pad             = 2;
  const int Avals[3][2]         = {{1, -2}, {3, 0}, {-1, 4}};
  const int Cvals[3][3]         = {{4, -1, 2}, {5, 3, -2}, {-3, 1, 6}};
  const int product[3][3]       = {{5, 3, -9}, {3, 9, -3}, {-9, -3, 17}};
  const std::vector<int> coeffs = {0, 1, 2, -3};
  constexpr int outsideVal      = 7;

  execution_space space{};
  mat_type Abase("Abase", N + pad, K + pad), ATbase("ATbase", K + pad, N + pad), Cbase("Cbase", N + pad, N + pad);
  const Kokkos::pair<int, int> rangeN(1, 1 + N), rangeK(1, 1 + K);
  mat_type A  = Kokkos::subview(Abase, rangeN, rangeK);
  mat_type AT = Kokkos::subview(ATbase, rangeK, rangeN);
  mat_type C  = Kokkos::subview(Cbase, rangeN, rangeN);

  auto Abase_h  = Kokkos::create_mirror_view(Abase);
  auto ATbase_h = Kokkos::create_mirror_view(ATbase);
  auto Cbase_h  = Kokkos::create_mirror_view(Cbase);
  Kokkos::deep_copy(Abase_h, Scalar(outsideVal));
  Kokkos::deep_copy(ATbase_h, Scalar(outsideVal));
  for (int i = 0; i < N; ++i) {
    for (int j = 0; j < K; ++j) {
      Abase_h(i + 1, j + 1)  = Scalar(Avals[i][j]);
      ATbase_h(j + 1, i + 1) = Scalar(Avals[i][j]);
    }
  }
  Kokkos::deep_copy(Abase, Abase_h);
  Kokkos::deep_copy(ATbase, ATbase_h);

  std::vector<const char*> transVals{"N", "n", "T", "t"};
  if constexpr (!KokkosKernels::ArithTraits<Scalar>::is_complex) {
    transVals.push_back("C");
    transVals.push_back("c");
  }

  for (const char* uplo : {"U", "u", "L", "l"}) {
    const bool upper = (uplo[0] == 'U' || uplo[0] == 'u');
    for (const char* trans : transVals) {
      const bool noTrans = (trans[0] == 'N' || trans[0] == 'n');
      for (int alpha : coeffs) {
        for (int beta : coeffs) {
          Kokkos::deep_copy(Cbase_h, Scalar(outsideVal));
          for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) Cbase_h(i + 1, j + 1) = Scalar(Cvals[i][j]);
          }
          Kokkos::deep_copy(Cbase, Cbase_h);
          KokkosBlas::syrk(space, uplo, trans, Scalar(alpha), noTrans ? A : AT, Scalar(beta), C);
          Kokkos::deep_copy(Cbase_h, Cbase);
          // Everything is a small integer: the results are exact
          for (int i = -1; i < N + pad - 1; ++i) {
            for (int j = -1; j < N + pad - 1; ++j) {
              int expected = outsideVal;
              if (i >= 0 && i < N && j >= 0 && j < N) {
                const bool updated = upper ? i <= j : j <= i;
                expected           = updated ? beta * Cvals[i][j] + alpha * product[i][j] : Cvals[i][j];
              }
              EXPECT_EQ(Cbase_h(i + 1, j + 1), Scalar(expected))
                  << "uplo=" << uplo << ", trans=" << trans << ", alpha=" << alpha << ", beta=" << beta << ", entry ("
                  << i << ", " << j << ")";
            }
          }
        }
      }
    }
  }
}

// Compare with a reference implementation using random values, and check that
// the triangle that is not selected is not modified
template <class ViewTypeA, class ViewTypeC, class Device>
void syrk_test(const int N, const int K) {
  using execution_space = typename Device::execution_space;
  using Scalar          = typename ViewTypeA::non_const_value_type;
  using KAT_S           = KokkosKernels::ArithTraits<Scalar>;
  using mag_type        = typename KAT_S::mag_type;
  using host_mat_type   = Kokkos::View<Scalar**, Kokkos::LayoutRight, Kokkos::HostSpace>;

  execution_space space{};
  TestUtils::view_stride_adapter<ViewTypeC> C("C", N, N);
  TestUtils::view_stride_adapter<ViewTypeC> Cini("Cini", N, N);
  host_mat_type product("product", N, N);

  // The entries are small enough for half precision not to overflow
  constexpr double maxVal = std::is_integral_v<mag_type> ? 10.0 : 1.0;
  Kokkos::Random_XorShift64_Pool<execution_space> rand_pool(13718);
  Scalar randStart, randEnd;
  TestUtils::getRandomBounds(maxVal, randStart, randEnd);
  Kokkos::fill_random(space, Cini.d_view, rand_pool, randStart, randEnd);
  space.fence();
  Kokkos::deep_copy(Cini.h_base, Cini.d_base);

  constexpr bool hasNan = !std::is_integral_v<mag_type>;
  std::vector<Scalar> coeffs{KAT_S::zero(), KAT_S::one(), Scalar(mag_type(3))};
  if constexpr (KAT_S::is_complex) coeffs.push_back(Scalar(mag_type(1), mag_type(-2)));

  // |alpha| and |beta| are at most 3, |a_ij| and |c_ij| at most sqrt(2)*maxVal
  // The results are exact with integers.
  double tol = 0.0;
  if constexpr (hasNan) {
    tol =
        10.0 * (K + 1) * 3.0 * 2.0 * maxVal * maxVal * static_cast<double>(KokkosKernels::ArithTraits<mag_type>::eps());
  }

  for (char trans : {'N', 'T'}) {
    const bool noTrans = (trans == 'N');
    TestUtils::view_stride_adapter<ViewTypeA> A("A", noTrans ? N : K, noTrans ? K : N);
    Kokkos::fill_random(space, A.d_view, rand_pool, randStart, randEnd);
    space.fence();
    Kokkos::deep_copy(A.h_base, A.d_base);
    for (int i = 0; i < N; ++i) {
      for (int j = 0; j < N; ++j) {
        Scalar sum = KAT_S::zero();
        for (int k = 0; k < K; ++k) {
          sum += noTrans ? Scalar(A.h_view(i, k) * A.h_view(j, k)) : Scalar(A.h_view(k, i) * A.h_view(k, j));
        }
        product(i, j) = sum;
      }
    }

    for (char uplo : {'U', 'L'}) {
      auto inTriangle = [&](const int i, const int j) { return uplo == 'U' ? i <= j : j <= i; };

      // Number of incorrect entries of C in the selected triangle
      auto countErrors = [&](auto&& expected) {
        int numErrors = 0;
        for (int i = 0; i < N; ++i) {
          for (int j = 0; j < N; ++j) {
            // Written so that a NaN is an error
            if (inTriangle(i, j) && !(static_cast<double>(KAT_S::abs(Scalar(C.h_view(i, j) - expected(i, j)))) <= tol))
              ++numErrors;
          }
        }
        return numErrors;
      };

      const char uploStr[]  = {uplo, '\0'};
      const char transStr[] = {trans, '\0'};
      for (Scalar alpha : coeffs) {
        for (Scalar beta : coeffs) {
          Kokkos::deep_copy(C.d_base, Cini.d_base);

          // A can be passed with const or non-const values
          if (alpha == KAT_S::one()) {
            KokkosBlas::syrk(uploStr, transStr, alpha, A.d_view, beta, C.d_view);
          } else {
            KokkosBlas::syrk(space, uploStr, transStr, alpha, A.d_view_const, beta, C.d_view);
          }
          Kokkos::fence();
          Kokkos::deep_copy(C.h_base, C.d_base);

          auto expected = [&](const int i, const int j) {
            return Scalar(beta * Cini.h_view(i, j) + alpha * product(i, j));
          };
          EXPECT_EQ(countErrors(expected), 0) << "uplo=" << uplo << ", trans=" << trans << ", N=" << N << ", K=" << K
                                              << ", alpha=" << alpha << ", beta=" << beta;

          int numModified = 0;
          for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
              if (!inTriangle(i, j) && C.h_view(i, j) != Cini.h_view(i, j)) ++numModified;
            }
          }
          EXPECT_EQ(numModified, 0) << "entries modified in the other triangle, uplo=" << uplo << ", trans=" << trans
                                    << ", N=" << N << ", K=" << K << ", alpha=" << alpha << ", beta=" << beta;
        }
      }

      // When beta is zero, C does not need to be initialized
      if constexpr (hasNan) {
        for (Scalar alpha : {KAT_S::zero(), KAT_S::one()}) {
          Kokkos::deep_copy(C.d_base, KAT_S::nan());
          KokkosBlas::syrk(space, uploStr, transStr, alpha, A.d_view, KAT_S::zero(), C.d_view);
          space.fence();
          Kokkos::deep_copy(C.h_base, C.d_base);
          auto expected = [&](const int i, const int j) { return Scalar(alpha * product(i, j)); };
          EXPECT_EQ(countErrors(expected), 0) << "NaN in C with beta=0, uplo=" << uplo << ", trans=" << trans
                                              << ", N=" << N << ", K=" << K << ", alpha=" << alpha;
        }
      }
    }
  }
}

template <class Scalar, class Layout, class Device>
void syrk_invalid_args_test() {
  using mat_type = Kokkos::View<Scalar**, Layout, Device>;
  mat_type A("A", 4, 5), C4("C4", 4, 4), C5("C5", 5, 5), rectangular("rectangular", 4, 5);
  const Scalar one = KokkosKernels::ArithTraits<Scalar>::one();

  EXPECT_THROW(KokkosBlas::syrk("N", "N", one, A, one, C4), std::runtime_error);
  EXPECT_THROW(KokkosBlas::syrk("U", "U", one, A, one, C4), std::runtime_error);
  EXPECT_THROW(KokkosBlas::syrk("U", "N", one, A, one, rectangular), std::runtime_error);
  EXPECT_THROW(KokkosBlas::syrk("U", "N", one, A, one, C5), std::runtime_error);
  EXPECT_THROW(KokkosBlas::syrk("U", "T", one, A, one, C4), std::runtime_error);
  // The conjugate transpose is only accepted for real scalars, as in the reference BLAS
  if constexpr (KokkosKernels::ArithTraits<Scalar>::is_complex) {
    EXPECT_THROW(KokkosBlas::syrk("U", "C", one, A, one, C5), std::runtime_error);
  }
}

}  // namespace Test

template <class Scalar, class Layout, class Device>
void test_syrk_layout() {
  using mat_type = Kokkos::View<Scalar**, Layout, Device>;

  Test::syrk_analytic_test<Scalar, Layout, Device>();
  Test::syrk_invalid_args_test<Scalar, Layout, Device>();
  // The native implementation uses blocks of size 24 by 64 for C
  Test::syrk_test<mat_type, mat_type, Device>(0, 5);
  Test::syrk_test<mat_type, mat_type, Device>(5, 0);
  Test::syrk_test<mat_type, mat_type, Device>(1, 1);
  Test::syrk_test<mat_type, mat_type, Device>(24, 7);
  Test::syrk_test<mat_type, mat_type, Device>(64, 16);
  Test::syrk_test<mat_type, mat_type, Device>(65, 1);
  Test::syrk_test<mat_type, mat_type, Device>(150, 77);
}

template <class Scalar, class Device>
void test_syrk() {
#if defined(KOKKOSKERNELS_INST_LAYOUTLEFT) || \
    (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS))
  test_syrk_layout<Scalar, Kokkos::LayoutLeft, Device>();
#endif

#if defined(KOKKOSKERNELS_INST_LAYOUTRIGHT) || \
    (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS))
  test_syrk_layout<Scalar, Kokkos::LayoutRight, Device>();
#endif

#if !defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS)
  // Different layouts for the two matrices, then strided matrices
  using mat_ll     = Kokkos::View<Scalar**, Kokkos::LayoutLeft, Device>;
  using mat_lr     = Kokkos::View<Scalar**, Kokkos::LayoutRight, Device>;
  using mat_stride = Kokkos::View<Scalar**, Kokkos::LayoutStride, Device>;
  Test::syrk_test<mat_ll, mat_lr, Device>(70, 50);
  Test::syrk_test<mat_lr, mat_ll, Device>(70, 50);
  Test::syrk_test<mat_stride, mat_stride, Device>(70, 50);
#endif
}

#if defined(KOKKOSKERNELS_INST_HALF) || \
    (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS) && !KOKKOS_HALF_T_IS_FLOAT)
TEST_F(TestCategory, syrk_half) { test_syrk<Kokkos::Experimental::half_t, TestDevice>(); }
#endif

#if defined(KOKKOSKERNELS_INST_FLOAT) || \
    (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS))
TEST_F(TestCategory, syrk_float) { test_syrk<float, TestDevice>(); }
#endif

#if defined(KOKKOSKERNELS_INST_DOUBLE) || \
    (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS))
TEST_F(TestCategory, syrk_double) { test_syrk<double, TestDevice>(); }
#endif

#if defined(KOKKOSKERNELS_INST_COMPLEX_FLOAT) || \
    (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS))
TEST_F(TestCategory, syrk_complex_float) { test_syrk<Kokkos::complex<float>, TestDevice>(); }
#endif

#if defined(KOKKOSKERNELS_INST_COMPLEX_DOUBLE) || \
    (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS))
TEST_F(TestCategory, syrk_complex_double) { test_syrk<Kokkos::complex<double>, TestDevice>(); }
#endif

#if defined(KOKKOSKERNELS_INST_INT) || \
    (!defined(KOKKOSKERNELS_ETI_ONLY) && !defined(KOKKOSKERNELS_IMPL_CHECK_ETI_CALLS))
TEST_F(TestCategory, syrk_int) { test_syrk<int, TestDevice>(); }
#endif
