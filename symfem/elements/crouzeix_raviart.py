"""Crouzeix-Raviart elements on simplices.

This element's definition appears in https://doi.org/10.1051/m2an/197307R300331
(Crouzeix, Raviart, 1973)
"""

import typing
from itertools import product

import sympy
from sympy.polys.matrices import DomainMatrix

from symfem.finite_element import CiarletElement
from symfem.functionals import ListOfFunctionals, PointEvaluation
from symfem.functions import FunctionInput
from symfem.polynomials import polynomial_set_1d
from symfem.quadrature import get_quadrature
from symfem.references import Reference
from symfem.utils import ConstDict

__all__ = ["CrouzeixRaviart"]


class CrouzeixRaviart(CiarletElement):
    """Crouzeix-Raviart finite element."""

    def __init__(self, reference: Reference, order: int, variant: str = "gl"):
        """Create the element.

        Args:
            reference: The reference element
            order: The polynomial order
            variant: The variant of the element. On triangles, "gl" (the default) places
                the DOFs on each edge at Gauss-Legendre points, "equispaced" places them
                at equispaced points and "gll" uses Gauss-Lobatto-Legendre points
        """
        assert reference.name in ["triangle", "tetrahedron"]

        if order > 1:
            assert reference.name == "triangle"

        if variant == "gl" and reference.name == "triangle":
            # Gauss-Legendre points do not include the endpoints of the edge, so all
            # order points of the order-point rule are used
            points = [i[0] for i in get_quadrature("legendre", order).points]
            shift = 1
        else:
            # The DOFs on a tetrahedron are associated with its faces, so the
            # Gauss-Legendre rule for the edges of a triangle does not apply here
            rule = "equispaced" if variant == "gl" else variant
            points = [i[0] for i in get_quadrature(rule, order + reference.tdim).points]
            shift = 0

        dofs: ListOfFunctionals = []

        for e_n in range(reference.sub_entity_count(reference.tdim - 1)):
            entity = reference.sub_entity(reference.tdim - 1, e_n)
            for i in product(range(1, order + 1), repeat=reference.tdim - 1):
                if sum(i) < order + reference.tdim - 1:
                    dofs.append(
                        PointEvaluation(
                            reference,
                            tuple(
                                o + sum(a[j] * points[b - shift] for a, b in zip(entity.axes, i))
                                for j, o in enumerate(entity.origin)
                            ),
                            entity=(reference.tdim - 1, e_n),
                        )
                    )

        # The interior DOFs are placed on the equispaced lattice for every variant
        interior_rule = "equispaced" if variant == "gl" else variant
        points = [i[0] for i in get_quadrature(interior_rule, order + reference.tdim - 1).points]
        for i in product(range(1, order), repeat=reference.tdim):
            if sum(i) < order:
                dofs.append(
                    PointEvaluation(
                        reference,
                        tuple(
                            o + sum(a[j] * points[b] for a, b in zip(reference.axes, i))
                            for j, o in enumerate(reference.origin)
                        ),
                        entity=(reference.tdim, 0),
                    )
                )

        poly: list[FunctionInput] = []
        poly += polynomial_set_1d(reference.tdim, order)

        self.variant = variant
        super().__init__(reference, order, poly, dofs, reference.tdim, 1)

    def get_dual_matrix(
        self, inverse=False, caching=True
    ) -> sympy.matrices.dense.MutableDenseMatrix:
        """Get the dual matrix.

        The DOF points of the Gauss-Legendre variant involve sqrt(15) (and further radicals
        at higher orders), and inverting the dual matrix with sympy's LU decomposition gives
        very large unsimplified expressions. The inverse is therefore computed exactly over
        an algebraic number field.

        Args:
            inverse: Should the dual matrix be inverted?
            caching: Should the result be cached

        Returns:
            The dual matrix
        """
        if inverse and not caching and self.variant == "gl":
            mat = super().get_dual_matrix(inverse=False, caching=False)
            return DomainMatrix.from_Matrix(mat, extension=True).inv().to_Matrix()
        return super().get_dual_matrix(inverse, caching)

    def init_kwargs(self) -> dict[str, typing.Any]:
        """Return the kwargs used to create this element.

        Returns:
            Keyword argument dictionary
        """
        return {"variant": self.variant}

    @property
    def lagrange_subdegree(self) -> int:
        return self.order

    @property
    def lagrange_superdegree(self) -> int | None:
        return self.order

    @property
    def polynomial_subdegree(self) -> int:
        return self.order

    @property
    def polynomial_superdegree(self) -> int | None:
        return self.order

    names = (
        "Crouzeix-Raviart",
        "CR",
        "Crouzeix-Falk",
        "CF",
    )
    references = (
        "triangle",
        "tetrahedron",
    )
    min_order = 1
    max_order = ConstDict({"tetrahedron": 1})
    continuity = "L2"
    value_type = "scalar"
    last_updated = "2026.12"
