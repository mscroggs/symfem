"""Test every element."""

import pytest

from symfem import create_element
from symfem.finite_element import DirectElement, EnrichedElement
from symfem.piecewise_functions import PiecewiseFunction

from .utils import test_elements


@pytest.mark.parametrize(
    ("cell_type", "element_type", "order", "kwargs"),
    [
        [reference, element, order, kwargs]
        for reference, i in test_elements.items()
        for element, j in i.items()
        for kwargs, k in j
        for order in k
    ],
)
def test_element(
    elements_to_test, cells_to_test, cell_type, element_type, order, kwargs, speed, has_basix
):
    """Run tests for each element."""
    if has_basix:
        from symfem.basix_interface import create_basix_element, generate_basix_element_code
    else:
        try:
            from symfem.basix_interface import create_basix_element, generate_basix_element_code
        except ImportError:
            pytest.skip("Basix, Numpy and UFL must be imported to run this test")

    if elements_to_test != "ALL" and element_type not in elements_to_test:
        pytest.skip()
    if cells_to_test != "ALL" and cell_type not in cells_to_test:
        pytest.skip()
    if speed == "fast":
        if order > 2:
            pytest.skip()
        if order == 2 and cell_type in ["tetrahedron", "hexahedron", "prism", "pyramid"]:
            pytest.skip()

    if order == 0:
        pytest.skip()

    if element_type in ["transition", "GLS", "Bernardi-Raugel", "FS"]:
        pytest.xfail("Cannot convert this element type to a Basix element")

    element = create_element(cell_type, element_type, order, **kwargs)

    if isinstance(element, (DirectElement, EnrichedElement)):
        pytest.xfail("Cannot convert this element type to a Basix element")
    for dof in element.dofs:
        if dof.nderivs > 0:
            pytest.xfail("Cannot convert this element type to a Basix element")
    for p in element.get_polynomial_basis():
        if isinstance(p, PiecewiseFunction):
            pytest.xfail("Cannot convert this element type to a Basix element")
    for dim in range(element.reference.tdim + 1):
        counts = {
            len(element.entity_dofs(dim, i)) for i in range(element.reference.sub_entity_count(dim))
        }
        if len(counts) > 1:
            with pytest.raises(NotImplementedError):
                create_basix_element(element)
            pytest.xfail("Cannot convert this element type to a Basix element")

    basix_element = create_basix_element(element)
    if element.range_shape is None:
        assert basix_element.value_shape == []
    else:
        assert basix_element.value_shape == list(element.range_shape)

    code_string = generate_basix_element_code(element)
    exec(code_string)  # noqa: S102
