"""Test the Crouzeix-Raviart element."""

import pytest
import sympy

from symfem import create_element
from symfem.quadrature import legendre


def _assert_same_point(point, expected):
    assert len(point) == len(expected)
    for a, b in zip(point, expected):
        assert sympy.simplify(a - b) == 0


def _dofs_on_entity(element, entity):
    return [dof for dof in element.dofs if dof.entity == entity]


def test_crouzeix_falk_default_gl_points():
    element = create_element("triangle", "Crouzeix-Falk", 3)
    assert element.init_kwargs() == {"variant": "gl"}
    explicit = create_element("triangle", "Crouzeix-Falk", 3, variant="gl")
    assert explicit.init_kwargs() == {"variant": "gl"}

    # The Gauss-Legendre points of P3 on [0, 1]
    gauss = [
        sympy.Rational(1, 2) - sympy.sqrt(15) / 10,
        sympy.Rational(1, 2),
        sympy.Rational(1, 2) + sympy.sqrt(15) / 10,
    ]
    edges = [((0, 0), (1, 0)), ((0, 0), (0, 1)), ((1, 0), (0, 1))]
    for e_n, (start, end) in enumerate(edges):
        for e in [element, explicit]:
            dofs = _dofs_on_entity(e, (1, e_n))
            assert len(dofs) == 3
            for dof, g in zip(dofs, gauss):
                expected = tuple(a + g * (b - a) for a, b in zip(start, end))
                _assert_same_point(dof.dof_point(), expected)

    for e in [element, explicit]:
        interior = _dofs_on_entity(e, (2, 0))
        assert len(interior) == 1
        _assert_same_point(interior[0].dof_point(), (sympy.Rational(1, 3), sympy.Rational(1, 3)))


def test_crouzeix_falk_existing_variants():
    default = create_element("triangle", "Crouzeix-Falk", 3)
    equispaced = create_element("triangle", "Crouzeix-Falk", 3, variant="equispaced")
    gll = create_element("triangle", "Crouzeix-Falk", 3, variant="gll")
    assert equispaced.init_kwargs() == {"variant": "equispaced"}
    assert gll.init_kwargs() == {"variant": "gll"}

    def edge_x(e):
        return [dof.dof_point()[0] for dof in _dofs_on_entity(e, (1, 0))]

    assert edge_x(equispaced) == [
        sympy.Rational(1, 4),
        sympy.Rational(1, 2),
        sympy.Rational(3, 4),
    ]
    gll_points = [
        sympy.Rational(1, 2) - sympy.sqrt(21) / 14,
        sympy.Rational(1, 2),
        sympy.Rational(1, 2) + sympy.sqrt(21) / 14,
    ]
    for actual, expected in zip(edge_x(gll), gll_points):
        assert sympy.simplify(actual - expected) == 0
    assert edge_x(default) != edge_x(equispaced)

    # The interior DOFs of the existing variants are unchanged
    _assert_same_point(
        _dofs_on_entity(equispaced, (2, 0))[0].dof_point(),
        (sympy.Rational(1, 3), sympy.Rational(1, 3)),
    )
    gll_interior = sympy.Rational(1, 2) - sympy.sqrt(5) / 10
    _assert_same_point(_dofs_on_entity(gll, (2, 0))[0].dof_point(), (gll_interior, gll_interior))


@pytest.mark.parametrize("order", [1, 3, 5])
def test_crouzeix_raviart_gl_edge_points(order):
    element = create_element("triangle", "Crouzeix-Raviart", order)
    assert element.init_kwargs() == {"variant": "gl"}

    gauss = [p[0] for p in legendre(order).points]
    assert len(gauss) == order
    assert all(0 < float(g) < 1 for g in gauss)
    assert all(sympy.simplify(g) != 0 and sympy.simplify(g - 1) != 0 for g in gauss)

    # Edge 0 is [(0, 0), (1, 0)], so the x coordinates of its DOFs are the points
    edge0 = [dof.dof_point()[0] for dof in _dofs_on_entity(element, (1, 0))]
    assert len(edge0) == order
    for actual, expected in zip(edge0, gauss):
        assert sympy.simplify(actual - expected) == 0
    for e_n in range(3):
        assert len(_dofs_on_entity(element, (1, e_n))) == order

    # The interior DOFs are on the equispaced lattice
    interior = [dof.dof_point() for dof in _dofs_on_entity(element, (2, 0))]
    expected_interior = [
        (sympy.Rational(i, order), sympy.Rational(j, order))
        for i in range(1, order)
        for j in range(1, order)
        if i + j < order
    ]
    assert len(interior) == len(expected_interior) == (order - 1) * (order - 2) // 2
    for point, expected in zip(interior, expected_interior):
        _assert_same_point(point, expected)


@pytest.mark.parametrize("order", [1, 3, 5])
def test_crouzeix_raviart_gl_unisolvent(order):
    element = create_element("triangle", "Crouzeix-Falk", order)
    mat = element.get_dual_matrix(inverse=False, caching=False)
    inv = element.get_dual_matrix(inverse=True, caching=False)
    assert mat.shape == (len(element.dofs), len(element.dofs))
    product = (mat * inv).applyfunc(sympy.expand)
    assert product == sympy.eye(len(element.dofs))


def test_crouzeix_raviart_tetrahedron_default():
    element = create_element("tetrahedron", "Crouzeix-Raviart", 1)
    assert element.init_kwargs() == {"variant": "gl"}
    expected = [
        (sympy.Rational(1, 3), sympy.Rational(1, 3), 0),
        (sympy.Rational(1, 3), 0, sympy.Rational(1, 3)),
        (0, sympy.Rational(1, 3), sympy.Rational(1, 3)),
        (sympy.Rational(1, 3), sympy.Rational(1, 3), sympy.Rational(1, 3)),
    ]
    assert len(element.dofs) == 4
    for dof, point in zip(element.dofs, expected):
        assert dof.entity[0] == 2
        _assert_same_point(dof.dof_point(), point)
