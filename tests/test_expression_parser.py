"""Tests for restricted mathematical parsing."""

import numpy as np
import pytest

from math_engine.expression_parser import ExpressionError, MathExpressionParser


@pytest.fixture
def parser() -> MathExpressionParser:
    return MathExpressionParser()


def test_valid_function(parser: MathExpressionParser) -> None:
    function = parser.to_numpy_function("sin(x) * cos(y) + sqrt(x**2)")
    result = function(np.array([0.0, 1.0]), np.array([0.0, 0.0]))
    assert np.allclose(result, [0.0, np.sin(1.0) + 1.0])


def test_unknown_symbol_is_rejected(parser: MathExpressionParser) -> None:
    with pytest.raises(ExpressionError, match="Nombre no permitido"):
        parser.parse("sin(x) + z")


@pytest.mark.parametrize(
    "dangerous",
    [
        "__import__('os').system('dir')",
        "x.__class__",
        "open('secret.txt')",
        "[x for x in y]",
        "lambda: x",
    ],
)
def test_dangerous_python_is_rejected(
    parser: MathExpressionParser, dangerous: str
) -> None:
    with pytest.raises(ExpressionError):
        parser.parse(dangerous)


def test_allowed_constants(parser: MathExpressionParser) -> None:
    expression = parser.parse("exp(-x**2) + pi + E")
    assert not expression.free_symbols - {parser.x, parser.y}
