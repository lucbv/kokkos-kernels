// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPDX-FileCopyrightText: Copyright Contributors to the Kokkos project

#include <vector>
#include <algorithm>
#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>
#include <Kokkos_Random.hpp>

#include <KokkosKernels_ArithTraits.hpp>
#include <KokkosBlas2_symv.hpp>
#include <KokkosBlas2_gemv.hpp>

#include <KokkosKernels_TestUtils.hpp>

namespace Test {

template <class AMatrix, class XVector, class YVector, class Scalar>
void serial_symv(char const* uplo_, const Scalar alpha, const AMatrix& A,
		 const XVector& X, const Scalar beta, const YVector& Y) {
  using KAT_S = KokkosKernels::ArithTraits<typename YVector::non_const_value_type>;
  const int numRows = A.extent_int(0);

  if(beta == KAT_S::zero()) {
    Kokkos::deep_copy(Y, KAT_S::zero());
  } else if(beta == KAT_S::one()) {
    // do nothing
  } else {
    for(int rowIdx = 0; rowIdx < numRows; ++rowIdx) {
      Y(rowIdx) = beta*Y(rowIdx);
    }
  }

  if(alpha != KAT_S::zero()) {
    std::string uplo(1, uplo_[0]);
    std::transform(uplo.begin(), uplo.end(), uplo.begin(),
		   [](unsigned char c){ return std::tolower(c); });
    if(uplo.compare("u") == 0) {
      for(int rowIdx = 0; rowIdx < numRows; ++rowIdx) {
	for(int colIdx = rowIdx; colIdx < numRows; ++colIdx) {
	  Y(rowIdx) += alpha*A(rowIdx, colIdx)*X(colIdx);
	  if(colIdx > rowIdx) {
	    Y(colIdx) += alpha*A(rowIdx, colIdx)*X(rowIdx);
	  }
	}
      }
    } else if(uplo.compare("l") == 0) {
      for(int rowIdx = 0; rowIdx < numRows; ++rowIdx) {
	for(int colIdx = 0; colIdx < rowIdx + 1; ++colIdx) {
	  Y(rowIdx) += alpha*A(rowIdx, colIdx)*X(colIdx);
	  if(colIdx < rowIdx) {
	    Y(colIdx) += alpha*A(rowIdx, colIdx)*X(rowIdx);
	  }
	}
      }
    }
  }
}

template <class Scalar, class Layout, class Device>
void symv_analytic_test() {
  using execution_space = typename Device::execution_space;

  using mat_type = Kokkos::View<Scalar**, Layout, execution_space>;
  using vec_type = Kokkos::View<Scalar*, Layout, execution_space>;
  using KAT_S    = KokkosKernels::ArithTraits<Scalar>;

  execution_space space{};
  constexpr int numRows = 5;

  mat_type symA("symmetric matrix", numRows, numRows);
  typename mat_type::host_mirror_type symA_h = Kokkos::create_mirror_view(symA);

  vec_type X("X vector", numRows), Y("Y vector", numRows);
  typename vec_type::host_mirror_type X_h    = Kokkos::create_mirror_view(X);
  typename vec_type::host_mirror_type Y_h    = Kokkos::create_mirror_view(Y);
  typename vec_type::host_mirror_type Yini_h = Kokkos::create_mirror(Y);

  X_h(0) = 2; X_h(1) = 0; X_h(2) = -3; X_h(3) = 3; X_h(4) = -4;
  Yini_h(0) = -4; Yini_h(1) = 4; Yini_h(2) = -1; Yini_h(3) = -2; Yini_h(4) = -5;

  Kokkos::deep_copy(X, X_h);
  Kokkos::deep_copy(Y, Yini_h);

  std::vector<Scalar> betas ({KAT_S::zero(), KAT_S::one(), KAT_S::one()+KAT_S::one()});
  std::vector<Scalar> alphas({KAT_S::zero(), KAT_S::one(), KAT_S::one()+KAT_S::one()});

  {
    // Filling the full matrix symmetrically
    symA_h(0, 0) = 4; symA_h(0, 1) = -4; symA_h(0, 2) =  0; symA_h(0, 3) = -2; symA_h(0, 4) = -2;
    symA_h(1, 0) = 2; symA_h(1, 1) = -5; symA_h(1, 2) = -1; symA_h(1, 3) = -4; symA_h(1, 4) =  5;
    symA_h(2, 0) = 0; symA_h(2, 1) =  5; symA_h(2, 2) =  5; symA_h(2, 3) =  4; symA_h(2, 4) =  3;
    symA_h(3, 0) = 3; symA_h(3, 1) =  3; symA_h(3, 2) = -1; symA_h(3, 3) =  5; symA_h(3, 4) = -4;
    symA_h(4, 0) = 5; symA_h(4, 1) =  0; symA_h(4, 2) =  0; symA_h(4, 3) =  5; symA_h(4, 4) =  4;
    Kokkos::deep_copy(symA, symA_h);

    // Compute the vector A*X
    typename vec_type::host_mirror_type AX_h("AX vector values", numRows);
    if constexpr (std::is_same_v<Kokkos::LayoutLeft, Layout>) {
      AX_h(0) = -3; AX_h(1) = -2; AX_h(2) = -18; AX_h(3) = 4; AX_h(4) = 9;
    } else if constexpr (std::is_same_v<Kokkos::LayoutRight, Layout>) {
      AX_h(0) = 10; AX_h(1) = -37; AX_h(2) = -15; AX_h(3) = 15; AX_h(4) = -41;
    }

    for(Scalar beta : betas) {
      for(Scalar alpha : alphas) {
	Kokkos::deep_copy(Y, Yini_h);
	KokkosBlas::symv(space, "L", alpha, symA, X, beta, Y);

	Kokkos::deep_copy(Y_h, Y);
	for(int rowIdx = 0; rowIdx < numRows; ++rowIdx) {
	  EXPECT_NEAR_KK_REL(Y_h(rowIdx),
			     beta*Yini_h(rowIdx) + alpha*AX_h(rowIdx),
			     10*KAT_S::eps()) << "SYMV: Failed";
	}
      }
    }

    if constexpr (std::is_same_v<Kokkos::LayoutLeft, Layout>) {
      AX_h(0) = 10; AX_h(1) = -37; AX_h(2) = -15; AX_h(3) = 15; AX_h(4) = -41;
    } else if constexpr (std::is_same_v<Kokkos::LayoutRight, Layout>) {
      AX_h(0) = -3; AX_h(1) = -2; AX_h(2) = -18; AX_h(3) = 4; AX_h(4) = 9;
    }

    for(Scalar beta : betas) {
      for(Scalar alpha : alphas) {
	Kokkos::deep_copy(Y, Yini_h);
	KokkosBlas::symv(space, "U", alpha, symA, X, beta, Y);

	Kokkos::deep_copy(Y_h, Y);
	for(int rowIdx = 0; rowIdx < numRows; ++rowIdx) {
	  EXPECT_NEAR_KK_REL(Y_h(rowIdx),
			     beta*Yini_h(rowIdx) + alpha*AX_h(rowIdx),
			     10*KAT_S::eps()) << "SYMV: Failed";
	}
      }
    }
  }

}

template <class Scalar, class Layout, class Device>
void symv_large(const int numRows) {
  using execution_space = typename Device::execution_space;

  using mat_type = Kokkos::View<Scalar**, Layout, execution_space>;
  using vec_type = Kokkos::View<Scalar*,  Layout, execution_space>;
  using KAT_S    = KokkosKernels::ArithTraits<Scalar>;

  execution_space space{};

  mat_type A("matrix a", numRows, numRows);
  vec_type X("vector x", numRows);
  vec_type Y("vector y", numRows);

  Kokkos::Random_XorShift64_Pool<execution_space> rand_pool(13718);
  constexpr double max_val  = 10;
  constexpr double max_valX = max_val;
  constexpr double max_valY = max_val;
  constexpr double max_valA = max_val;
  {
    Scalar randStart, randEnd;

    TestUtils::getRandomBounds(max_valX, randStart, randEnd);
    Kokkos::fill_random(space, X, rand_pool, randStart, randEnd);

    TestUtils::getRandomBounds(max_valY, randStart, randEnd);
    Kokkos::fill_random(space, Y, rand_pool, randStart, randEnd);

    TestUtils::getRandomBounds(max_valA, randStart, randEnd);
    Kokkos::fill_random(space, A, rand_pool, randStart, randEnd);
  }

  typename mat_type::host_mirror_type A_h    = Kokkos::create_mirror_view(A);
  typename vec_type::host_mirror_type X_h    = Kokkos::create_mirror_view(X);
  typename vec_type::host_mirror_type Y_h    = Kokkos::create_mirror_view(Y);
  typename vec_type::host_mirror_type Yini_h = Kokkos::create_mirror(Y);
  typename vec_type::host_mirror_type Yref_h = Kokkos::create_mirror(Y);
  Kokkos::deep_copy(X_h, X);
  Kokkos::deep_copy(Yini_h, Y);

  std::string uplos = "UL";
  std::vector<Scalar> betas ({KAT_S::zero(), KAT_S::one(), KAT_S::one()+KAT_S::one()});
  std::vector<Scalar> alphas({KAT_S::zero(), KAT_S::one(), KAT_S::one()+KAT_S::one()});
  const double tol = 10*(max_valA*max_valX)*numRows*KAT_S::eps();
  for(char uplo : uplos) {
    for(auto alpha : alphas) {
      for(auto beta : betas) {
	Kokkos::deep_copy(Y, Yini_h);
	KokkosBlas::symv(space, &uplo, alpha, A, X, beta, Y);
	Kokkos::deep_copy(Y_h, Y);

	Kokkos::deep_copy(Yref_h, Yini_h);
	serial_symv(&uplo, alpha, A_h, X_h, beta, Yref_h);

	for(int rowIdx = 0; rowIdx < numRows; ++rowIdx) {
	  EXPECT_NEAR_KK_REL(Y_h(rowIdx), Yref_h(rowIdx), tol) << "SYMV: Failed";
	}
      }
    }
  }
}  // symv_large()

}  // namespace Test

template <class Scalar, class Device>
void test_symv() {
#if defined(KOKKOSKERNELS_INST_LAYOUTLEFT)
  Test::symv_analytic_test<Scalar, Kokkos::LayoutLeft, Device>();

  // Test::symv_large<Scalar, Kokkos::LayoutLeft, Device>(17);
  // Test::symv_large<Scalar, Kokkos::LayoutLeft, Device>(942);
  // Test::symv_large<Scalar, Kokkos::LayoutLeft, Device>(2539);
#endif

#if defined(KOKKOSKERNELS_INST_LAYOUTRIGHT)
  Test::symv_analytic_test<Scalar, Kokkos::LayoutRight, Device>();

  // Test::symv_large<Scalar, Kokkos::LayoutRight, Device>(17);
  // Test::symv_large<Scalar, Kokkos::LayoutRight, Device>(942);
  // Test::symv_large<Scalar, Kokkos::LayoutRight, Device>(2539);
#endif
}

#define KOKKOSKERNELS_EXECUTE_TEST(SCALAR, ORDINAL, OFFSET, DEVICE)		\
  TEST_F(TestCategory,                                                          \
         symv##_##SCALAR##_##ORDINAL##_##OFFSET##_##DEVICE) {                   \
    test_symv<SCALAR, DEVICE>();                                                \
  }

#define NO_TEST_COMPLEX

#include <Test_Common_Test_All_Type_Combos.hpp>

#undef KOKKOSKERNELS_EXECUTE_TEST
#undef NO_TEST_COMPLEX
