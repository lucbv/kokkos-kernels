KokkosBlas::syrk
################

Defined in header: :code:`KokkosBlas3_syrk.hpp`

.. code:: c++

  template <class ExecutionSpace, class AViewType, class CViewType>
  void syrk(const ExecutionSpace& space, const char uplo[], const char trans[],
            typename AViewType::const_value_type& alpha, const AViewType& A,
            typename CViewType::const_value_type& beta, const CViewType& C);

  template <class AViewType, class CViewType>
  void syrk(const char uplo[], const char trans[], typename AViewType::const_value_type& alpha, const AViewType& A,
            typename CViewType::const_value_type& beta, const CViewType& C);

Perform a symmetric rank-k update

.. math::

   C = \beta * C + \alpha * A * A^T \quad \text{or} \quad C = \beta * C + \alpha * A^T * A

where only one triangle of ``C`` is referenced and updated, the other one is left untouched.

When ``C`` has zero extent no computations are performed and ``syrk`` returns immediately.
When ``alpha == 0`` or when ``A`` is empty, the selected triangle of ``C`` is scaled by ``beta`` and ``syrk`` returns without referencing ``A``.

1. Compute the update using resources from the ``space`` instance, or
2. Compute the update using resources from the default instance of ``typename AViewType::execution_space``.

The function will throw a runtime exception if any of the following conditions are not met:

- ``uplo`` stores a valid control value, see below
- ``trans`` stores a valid control value, see below
- ``C.extent(0) == C.extent(1)``
- ``A.extent(0) == C.extent(0)`` to compute ``A * A^T``, ``A.extent(1) == C.extent(0)`` to compute ``A^T * A``

.. note::

   For complex scalars, ``C`` is symmetric and not Hermitian: no entry is conjugated.

.. note::

   Third party libraries are only called when ``A`` and ``C`` have the same scalar type and the same layout, either ``LayoutLeft`` or ``LayoutRight``. Otherwise the native implementation is used.

Parameters
==========

:space: execution space instance.

:uplo: "U" or "u" to update the upper triangle of ``C``, "L" or "l" to update the lower triangle of ``C``, all characters after the first one are ignored. This refers to the entries ``C(i, j)`` with ``i <= j`` and ``i >= j`` respectively, regardless of the layout of ``C``.

:trans: "N" or "n" to compute ``A * A^T``, "T" or "t" to compute ``A^T * A``, all characters after the first one are ignored. "C" and "c" are equivalent to "T" for real scalars and are not valid for complex scalars.

:alpha, beta: scaling parameters for the product and ``C``, respectively. If ``beta`` is zero, ``C`` does not need to be initialized.

:A: matrix multiplied with its transpose, of size ``n`` by ``k`` to compute ``A * A^T`` and ``k`` by ``n`` to compute ``A^T * A``.

:C: symmetric matrix of size ``n`` by ``n`` where the scaled multiplication values will be accumulated.

Type Requirements
-----------------

- `execution_space` must be a Kokkos `execution space <https://kokkos.org/kokkos-core-wiki/API/core/execution_spaces.html>`_

- `AViewType` must be a Kokkos `View <https://kokkos.org/kokkos-core-wiki/API/core/view/view.html>`_ of rank 2 that satisfies

  - ``Kokkos::SpaceAccessibility<ExecutionSpace, typename AViewType::memory_space>::accessible``

- `CViewType` must be a Kokkos `View <https://kokkos.org/kokkos-core-wiki/API/core/view/view.html>`_ of rank 2 that satisfies

  - ``Kokkos::SpaceAccessibility<ExecutionSpace, typename CViewType::memory_space>::accessible``
  - ``std::is_same_v<typename CViewType::value_type, typename CViewType::non_const_value_type>``

Example
=======

.. literalinclude:: ../../../../example/docs/blas/KokkosBlas3_docs_syrk.cpp
  :language: c++
