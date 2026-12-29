KokkosBlas::symm
################

Defined in header: :code:`KokkosBlas3_symm.hpp`

.. code:: c++

  template <class ExecutionSpace, class AViewType, class BViewType, class CViewType>
  void symm(const ExecutionSpace& space, const char side[], const char uplo[],
            typename AViewType::const_value_type& alpha, const AViewType& A, const BViewType& B,
            typename CViewType::const_value_type& beta, const CViewType& C);

  template <class AViewType, class BViewType, class CViewType>
  void symm(const char side[], const char uplo[], typename AViewType::const_value_type& alpha, const AViewType& A,
            const BViewType& B, typename CViewType::const_value_type& beta, const CViewType& C);

Perform a dense symmetric matrix-matrix multiplication

.. math::

   C = \beta * C + \alpha * A * B \quad \text{or} \quad C = \beta * C + \alpha * B * A

where only one triangle of ``A`` is referenced, the other one being deduced from ``A = A^T``.

When ``C`` has zero extent in the first or second dimension no computations are performed and ``symm`` returns immediately.
When ``alpha == 0``, ``C`` is scaled by ``beta`` and ``symm`` returns without referencing ``A`` and ``B``.

1. Compute the product using resources from the ``space`` instance, or
2. Compute the product using resources from the default instance of ``typename AViewType::execution_space``.

The function will throw a runtime exception if any of the following conditions are not met:

- ``side`` stores a valid control value, see below
- ``uplo`` stores a valid control value, see below
- ``A.extent(0) == A.extent(1)``
- ``B.extent(0) == C.extent(0) && B.extent(1) == C.extent(1)``
- ``A.extent(0) == B.extent(0)`` if ``A`` is applied on the left side, ``A.extent(0) == B.extent(1)`` if it is applied on the right side

.. note::

   For complex scalars, ``A`` is symmetric and not Hermitian: no entry is conjugated.

.. note::

   Third party libraries are only called when ``A``, ``B`` and ``C`` have the same scalar type and the same layout, either ``LayoutLeft`` or ``LayoutRight``. Otherwise the native implementation is used.

Parameters
==========

:space: execution space instance.

:side: "L" or "l" to compute ``A*B``, "R" or "r" to compute ``B*A``, all characters after the first one are ignored.

:uplo: "U" or "u" if the upper triangle of ``A`` is stored, "L" or "l" if the lower triangle of ``A`` is stored, all characters after the first one are ignored. This refers to the entries ``A(i, j)`` with ``i <= j`` and ``i >= j`` respectively, regardless of the layout of ``A``.

:alpha, beta: scaling parameters for the product and ``C``, respectively. If ``beta`` is zero, ``C`` does not need to be initialized.

:A: symmetric matrix being multiplied with ``B``.

:B, C: the matrix to multiply with ``A`` and the matrix where the scaled multiplication values will be accumulated.

Type Requirements
-----------------

- `execution_space` must be a Kokkos `execution space <https://kokkos.org/kokkos-core-wiki/API/core/execution_spaces.html>`_

- `AViewType` must be a Kokkos `View <https://kokkos.org/kokkos-core-wiki/API/core/view/view.html>`_ of rank 2 that satisfies

  - ``Kokkos::SpaceAccessibility<ExecutionSpace, typename AViewType::memory_space>::accessible``

- `BViewType` must be a Kokkos `View <https://kokkos.org/kokkos-core-wiki/API/core/view/view.html>`_ of rank 2 that satisfies

  - ``Kokkos::SpaceAccessibility<ExecutionSpace, typename BViewType::memory_space>::accessible``

- `CViewType` must be a Kokkos `View <https://kokkos.org/kokkos-core-wiki/API/core/view/view.html>`_ of rank 2 that satisfies

  - ``Kokkos::SpaceAccessibility<ExecutionSpace, typename CViewType::memory_space>::accessible``
  - ``std::is_same_v<typename CViewType::value_type, typename CViewType::non_const_value_type>``

Example
=======

.. literalinclude:: ../../../../example/docs/blas/KokkosBlas3_docs_symm.cpp
  :language: c++
