"""Restricted parser for functions of x and y."""

from __future__ import annotations

import io
import tokenize
from collections.abc import Callable

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    parse_expr,
    standard_transformations,
)


class ExpressionError(ValueError):
    """Raised when an expression is unsafe or invalid."""


class MathExpressionParser:
    """Validate mathematical text and compile it for NumPy arrays."""

    _function_names = {
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "sinh",
        "cosh",
        "tanh",
        "sqrt",
        "exp",
        "log",
        "Abs",
    }
    _constant_names = {"pi", "E"}
    _symbol_names = {"x", "y"}

    def __init__(self) -> None:
        self.x, self.y = sp.symbols("x y", real=True)
        self._local_dict: dict[str, object] = {
            "x": self.x,
            "y": self.y,
            "pi": sp.pi,
            "E": sp.E,
            **{name: getattr(sp, name) for name in self._function_names},
        }

    def parse(self, text: str) -> sp.Expr:
        """Return a SymPy expression after strict lexical validation."""
        source = text.strip()
        if not source:
            raise ExpressionError("La función no puede estar vacía.")
        if len(source) > 500:
            raise ExpressionError("La función es demasiado larga.")
        self._validate_tokens(source)
        try:
            expression = parse_expr(
                source,
                local_dict=self._local_dict,
                global_dict={
                    "Integer": sp.Integer,
                    "Float": sp.Float,
                    "Rational": sp.Rational,
                },
                transformations=standard_transformations + (convert_xor,),
                evaluate=True,
            )
        except Exception as exc:
            raise ExpressionError(f"Expresión matemática inválida: {exc}") from exc
        if not isinstance(expression, sp.Expr):
            raise ExpressionError("La entrada no produjo una expresión matemática.")
        unknown = expression.free_symbols - {self.x, self.y}
        if unknown:
            names = ", ".join(sorted(str(symbol) for symbol in unknown))
            raise ExpressionError(f"Símbolos no permitidos: {names}.")
        allowed_functions = {
            getattr(sp, name) for name in self._function_names if name != "sqrt"
        }
        for function in expression.atoms(sp.Function):
            if function.func not in allowed_functions:
                raise ExpressionError(f"Función no permitida: {function.func}.")
        return expression

    def to_numpy_function(
        self, text_or_expression: str | sp.Expr
    ) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
        """Compile validated input as a NumPy-compatible callable."""
        expression = (
            self.parse(text_or_expression)
            if isinstance(text_or_expression, str)
            else text_or_expression
        )
        if not isinstance(expression, sp.Expr):
            raise ExpressionError("Se esperaba una expresión SymPy válida.")
        return sp.lambdify((self.x, self.y), expression, modules="numpy")

    def _validate_tokens(self, source: str) -> None:
        allowed_names = self._symbol_names | self._constant_names | self._function_names
        allowed_operators = {"+", "-", "*", "/", "**", "^", "(", ")", ","}
        try:
            tokens = tokenize.generate_tokens(io.StringIO(source).readline)
            for token in tokens:
                if token.type == tokenize.NAME and token.string not in allowed_names:
                    raise ExpressionError(f"Nombre no permitido: {token.string}.")
                if token.type == tokenize.OP and token.string not in allowed_operators:
                    raise ExpressionError(f"Operador no permitido: {token.string}.")
                if token.type in {
                    tokenize.STRING,
                    tokenize.COMMENT,
                    tokenize.ERRORTOKEN,
                    tokenize.INDENT,
                }:
                    if token.string.strip():
                        raise ExpressionError(
                            "La expresión contiene texto no permitido."
                        )
                if token.type not in {
                    tokenize.NAME,
                    tokenize.NUMBER,
                    tokenize.OP,
                    tokenize.NEWLINE,
                    tokenize.NL,
                    tokenize.ENDMARKER,
                    tokenize.ENCODING,
                    tokenize.DEDENT,
                }:
                    raise ExpressionError(
                        "La expresión contiene sintaxis no permitida."
                    )
        except (tokenize.TokenError, IndentationError) as exc:
            raise ExpressionError("La sintaxis de la expresión no es válida.") from exc
