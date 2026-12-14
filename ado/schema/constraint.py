# Copyright IBM Corporation 2025, 2026
# SPDX-License-Identifier: MIT

"""Models for constraints on the values of properties.

A constraint names a requirement, optionally gated by a condition. The
requirement and the condition are predicates. A predicate is a comparison
of two operands, or a combination of predicates using allOf, anyOf, or not.
"""

import enum
from collections.abc import Iterable
from typing import TYPE_CHECKING, Annotated, NoReturn, Self

import pydantic
from pydantic import ConfigDict

if TYPE_CHECKING:  # pragma: nocover
    from rich.console import RenderableType

ScalarLiteral = (
    pydantic.StrictBool
    | pydantic.StrictInt
    | pydantic.StrictFloat
    | pydantic.StrictStr
    | None
)


class ComparisonOperator(enum.StrEnum):
    """Operator applied between the left and right operands of a comparison.

    ``in`` and ``notIn`` test whether the left operand is a member of the
    right operand. Every other operator compares two single values.

    Attributes:
        eq: Equal comparison operator.
        ne: Not equal comparison operator.
        lt: Less than comparison operator.
        le: Less than or equal comparison operator.
        gt: Greater than comparison operator.
        ge: Greater than or equal comparison operator.
        in_: Set membership comparison operator.
        notIn: Negated set membership comparison operator.
    """

    eq = "eq"
    ne = "ne"
    lt = "lt"
    le = "le"
    gt = "gt"
    ge = "ge"
    in_ = "in"
    notIn = "notIn"


_MEMBERSHIP_OPERATORS = frozenset({ComparisonOperator.in_, ComparisonOperator.notIn})
_ORDERING_OPERATORS = frozenset(
    {
        ComparisonOperator.lt,
        ComparisonOperator.le,
        ComparisonOperator.gt,
        ComparisonOperator.ge,
    }
)
_ORDERING_LITERAL_TYPES = (int, float)
_OPERATOR_SYMBOLS = {
    ComparisonOperator.eq: "==",
    ComparisonOperator.ne: "!=",
    ComparisonOperator.lt: "<",
    ComparisonOperator.le: "<=",
    ComparisonOperator.gt: ">",
    ComparisonOperator.ge: ">=",
    ComparisonOperator.in_: "in",
    ComparisonOperator.notIn: "not in",
}


def _raise_discriminator_validation_error(
    title: str,
    message: str,
    input_value: object,
) -> NoReturn:
    """Raise a ValidationError for a discriminator that cannot choose a variant.

    Args:
        title: Title used in the ValidationError.
        message: Human-readable error message.
        input_value: The value that could not be discriminated.

    Raises:
        pydantic.ValidationError: Always raised.
    """

    raise pydantic.ValidationError.from_exception_data(
        title,
        [
            {
                "type": "value_error",
                "loc": (),
                "input": input_value,
                "ctx": {"error": message},
            }
        ],
    )


class PropertyOperand(pydantic.BaseModel):
    """An operand that reads the value of the property referenced by the identifier."""  # noqa: DOC601, DOC603

    propertyIdentifier: Annotated[
        str,
        pydantic.Field(
            min_length=1,
            description="Identifier of the property whose value is compared",
        ),
    ]
    model_config = ConfigDict(extra="forbid", frozen=True)

    def property_identifiers(self) -> set[str]:
        """Return the property identifier this operand names.

        Returns:
            A set containing this operand's property identifier.
        """

        return {self.propertyIdentifier}

    def __str__(self) -> str:
        """Return the property identifier.

        Returns:
            This operand's property identifier.
        """

        return self.propertyIdentifier


class SingleValueOperand(pydantic.BaseModel):
    """An operand that is one literal value."""  # noqa: DOC601, DOC603

    value: Annotated[
        ScalarLiteral,
        pydantic.Field(description="A single literal value"),
    ]
    model_config = ConfigDict(extra="forbid", frozen=True)

    def property_identifiers(self) -> set[str]:
        """Return the property identifiers this operand names.

        Returns:
            An empty set.
        """

        return set()

    def __str__(self) -> str:
        """Return the literal value as a Python representation.

        Returns:
            ``repr`` of the literal value.
        """

        return repr(self.value)


class MultipleValuesOperand(pydantic.BaseModel):
    """An operand that is a set of literal values.

    Used as the right operand of ``in`` and ``notIn``.
    """  # noqa: DOC601, DOC603

    values: Annotated[
        tuple[ScalarLiteral, ...],
        pydantic.Field(
            min_length=1,
            description="Literal values for a membership comparison",
        ),
    ]
    model_config = ConfigDict(extra="forbid", frozen=True)

    def property_identifiers(self) -> set[str]:
        """Return the property identifiers this operand names.

        Returns:
            An empty set.
        """

        return set()

    def __str__(self) -> str:
        """Return the set of literal values as a brace-enclosed list.

        Returns:
            The literal values joined inside braces.
        """

        return "{" + ", ".join(repr(value) for value in self.values) + "}"


def _operand_tag(operand_mapping: dict[str, object]) -> str:
    """Return the operand tag for a mapping, requiring exactly one operand field.

    Args:
        operand_mapping: A mapping of operand field names to their values.

    Returns:
        The tag ``propertyIdentifier``, ``value``, or ``values``.

    Raises:
        ValueError: If the mapping does not set exactly one of those fields.
    """

    operand_fields_set = {"propertyIdentifier", "value", "values"}.intersection(
        operand_mapping
    )
    if len(operand_fields_set) != 1:
        raise ValueError(
            "A comparison operand must set exactly one of propertyIdentifier, value, or values"
        )
    return next(iter(operand_fields_set))


def _require_single_operand_field(
    operand: PropertyOperand
    | SingleValueOperand
    | MultipleValuesOperand
    | dict[str, object],
) -> PropertyOperand | SingleValueOperand | MultipleValuesOperand | dict[str, object]:
    """Reject mappings that do not set exactly one operand field.

    Args:
        operand: An operand model or a mapping of its fields.

    Returns:
        The operand unchanged when it is a model or a single-field mapping.
    """

    if isinstance(operand, dict):
        _operand_tag(operand)
    return operand


def _comparison_operand_discriminator(
    operand: PropertyOperand
    | SingleValueOperand
    | MultipleValuesOperand
    | dict[str, object],
) -> str:
    """Return the operand variant tag for a value.

    Args:
        operand: An operand model or a mapping of its fields.

    Returns:
        The tag ``propertyIdentifier``, ``value``, or ``values``.
    """

    if isinstance(operand, PropertyOperand):
        return "propertyIdentifier"
    if isinstance(operand, SingleValueOperand):
        return "value"
    if isinstance(operand, MultipleValuesOperand):
        return "values"
    if isinstance(operand, dict):
        return _operand_tag(operand)
    _raise_discriminator_validation_error(
        "ComparisonOperand",
        f"Unable to determine comparison operand type for {operand!r}",
        operand,
    )


ComparisonOperand = Annotated[
    Annotated[PropertyOperand, pydantic.Tag("propertyIdentifier")]
    | Annotated[SingleValueOperand, pydantic.Tag("value")]
    | Annotated[MultipleValuesOperand, pydantic.Tag("values")],
    pydantic.Discriminator(_comparison_operand_discriminator),
    pydantic.BeforeValidator(_require_single_operand_field),
]


class Comparison(pydantic.BaseModel):
    """A comparison of a left operand to a right operand.

    At least one operand names a property. Both may name properties, in
    which case the current values of those properties are compared.
    """  # noqa: DOC601, DOC603

    left: Annotated[
        ComparisonOperand,
        pydantic.Field(description="The left-hand operand"),
    ]
    operator: Annotated[
        ComparisonOperator,
        pydantic.Field(description="How the left operand is compared to the right"),
    ]
    right: Annotated[
        ComparisonOperand,
        pydantic.Field(description="The right-hand operand"),
    ]
    model_config = ConfigDict(extra="forbid", frozen=True)

    @pydantic.model_validator(mode="after")
    def validate_operands(self) -> Self:
        """Check that the operands match the operator.

        Returns:
            This comparison.

        Raises:
            ValueError: If neither operand names a property, the operand kinds
                do not match the operator, or an ordering operator is used
                with a non-numeric literal.
        """

        if not (
            isinstance(self.left, PropertyOperand)
            or isinstance(self.right, PropertyOperand)
        ):
            raise ValueError("At least one side of a comparison must be a property")

        if self.operator in _MEMBERSHIP_OPERATORS:
            if isinstance(self.left, MultipleValuesOperand):
                raise ValueError(
                    f"The left operand of {self.operator.value} is the value being tested. "
                    "Put the set on the right."
                )
            if isinstance(self.right, SingleValueOperand):
                raise ValueError(
                    f"The right operand of {self.operator.value} is the set. "
                    "Use values for a literal set."
                )
            return self

        if isinstance(self.left, MultipleValuesOperand) or isinstance(
            self.right, MultipleValuesOperand
        ):
            raise ValueError(
                f"Operator {self.operator.value} compares single values. "
                "Use value for a literal."
            )

        if self.operator in _ORDERING_OPERATORS:
            for side in (self.left, self.right):
                if (
                    isinstance(side, SingleValueOperand)
                    and type(side.value) not in _ORDERING_LITERAL_TYPES
                ):
                    raise ValueError(
                        f"Operator {self.operator.value} requires a numeric literal; "
                        f"got {side.value!r}"
                    )
        return self

    def property_identifiers(self) -> set[str]:
        """Return the property identifiers this comparison references.

        Returns:
            Identifiers named by the left and right operands.
        """

        return self.left.property_identifiers() | self.right.property_identifiers()

    def __str__(self) -> str:
        """Return this comparison as ``left operator right``.

        Returns:
            The comparison formatted as ``left operator right``.
        """

        return f"{self.left} {_OPERATOR_SYMBOLS[self.operator]} {self.right}"


def _format_combinator_parts(predicates: Iterable["Predicate"], joiner: str) -> str:
    """Join nested predicates, parenthesizing nested combinators.

    Args:
        predicates: The nested predicates to format.
        joiner: The string used between parts, including surrounding spaces.

    Returns:
        The joined expression.
    """

    parts = [
        str(predicate) if isinstance(predicate, Comparison) else f"({predicate})"
        for predicate in predicates
    ]
    return joiner.join(parts)


class AllOf(pydantic.BaseModel):
    """A predicate that holds when every nested predicate holds."""  # noqa: DOC601, DOC603

    allOf: Annotated[
        tuple["Predicate", ...],
        pydantic.Field(
            min_length=1,
            description="Predicates that must all hold",
        ),
    ]
    model_config = ConfigDict(extra="forbid", frozen=True)

    def property_identifiers(self) -> set[str]:
        """Return the property identifiers referenced by nested predicates.

        Returns:
            The union of identifiers referenced by each predicate in allOf.
        """

        identifiers: set[str] = set()
        for predicate in self.allOf:
            identifiers.update(predicate.property_identifiers())
        return identifiers

    def __str__(self) -> str:
        """Return the nested predicates joined by ``and``.

        Returns:
            The nested predicates joined by ``and``.
        """

        return _format_combinator_parts(self.allOf, " and ")


class AnyOf(pydantic.BaseModel):
    """A predicate that holds when at least one nested predicate holds."""  # noqa: DOC601, DOC603

    anyOf: Annotated[
        tuple["Predicate", ...],
        pydantic.Field(
            min_length=1,
            description="Predicates of which at least one must hold",
        ),
    ]
    model_config = ConfigDict(extra="forbid", frozen=True)

    def property_identifiers(self) -> set[str]:
        """Return the property identifiers referenced by nested predicates.

        Returns:
            The union of identifiers referenced by each predicate in anyOf.
        """

        identifiers: set[str] = set()
        for predicate in self.anyOf:
            identifiers.update(predicate.property_identifiers())
        return identifiers

    def __str__(self) -> str:
        """Return the nested predicates joined by ``or``.

        Returns:
            The nested predicates joined by ``or``.
        """

        return _format_combinator_parts(self.anyOf, " or ")


class Not(pydantic.BaseModel):
    """A predicate that holds when the nested predicate does not hold."""  # noqa: DOC601, DOC603

    not_: Annotated[
        "Predicate",
        pydantic.Field(
            alias="not",
            description="Predicate that must not hold",
        ),
    ]
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        populate_by_name=True,
        serialize_by_alias=True,
    )

    def property_identifiers(self) -> set[str]:
        """Return the property identifiers referenced by the nested predicate.

        Returns:
            Identifiers referenced by the negated predicate.
        """

        return self.not_.property_identifiers()

    def __str__(self) -> str:
        """Return this predicate as ``not (nested)``.

        Returns:
            The nested predicate wrapped as ``not (nested)``.
        """

        return f"not ({self.not_})"


def _predicate_tag(predicate: dict[str, object]) -> str:
    """Return the predicate tag for a mapping.

    Args:
        predicate: A mapping of predicate fields.

    Returns:
        The tag ``comparison``, ``allOf``, ``anyOf``, or ``not``.

    Raises:
        ValueError: If the mapping mixes predicate forms or is not a predicate.
    """

    combinators = {"allOf", "anyOf", "not"}.intersection(predicate)
    comparison_keys = {"left", "operator", "right"}.intersection(predicate)

    if combinators and comparison_keys:
        raise ValueError(
            f"A predicate must be a comparison or a combinator, not both; "
            f"got combinators {sorted(combinators)!r} and comparison keys {sorted(comparison_keys)!r}"
        )
    if len(combinators) > 1:
        raise ValueError(
            f"A predicate must use exactly one combinator (allOf, anyOf, or not); "
            f"got {sorted(combinators)!r}"
        )

    if combinators:
        return next(iter(combinators))
    if comparison_keys:
        return "comparison"
    raise ValueError(f"Unable to determine predicate type for {predicate!r}")


def _require_single_predicate_form(
    predicate: Comparison | AllOf | AnyOf | Not | dict[str, object],
) -> Comparison | AllOf | AnyOf | Not | dict[str, object]:
    """Reject mappings that mix predicate forms.

    Args:
        predicate: A predicate model or a mapping of its fields.

    Returns:
        The predicate unchanged when it is a model or a single predicate form.
    """

    if isinstance(predicate, dict):
        _predicate_tag(predicate)
    return predicate


def _predicate_discriminator(
    predicate: Comparison | AllOf | AnyOf | Not | dict[str, object],
) -> str:
    """Return the predicate variant tag for a value.

    Args:
        predicate: A predicate model or a mapping of its fields.

    Returns:
        The tag ``comparison``, ``allOf``, ``anyOf``, or ``not``.
    """

    if isinstance(predicate, Comparison):
        return "comparison"
    if isinstance(predicate, AllOf):
        return "allOf"
    if isinstance(predicate, AnyOf):
        return "anyOf"
    if isinstance(predicate, Not):
        return "not"
    if isinstance(predicate, dict):
        return _predicate_tag(predicate)
    _raise_discriminator_validation_error(
        "Predicate",
        f"Unable to determine predicate type for {predicate!r}",
        predicate,
    )


Predicate = Annotated[
    Annotated[Comparison, pydantic.Tag("comparison")]
    | Annotated[AllOf, pydantic.Tag("allOf")]
    | Annotated[AnyOf, pydantic.Tag("anyOf")]
    | Annotated[Not, pydantic.Tag("not")],
    pydantic.Discriminator(_predicate_discriminator),
    pydantic.BeforeValidator(_require_single_predicate_form),
]

# Resolve the recursive predicate references now that Predicate is defined.
AllOf.model_rebuild()
AnyOf.model_rebuild()
Not.model_rebuild()


def _format_constraint_predicate(predicate: Predicate) -> str:
    """Return a predicate for use as a constraint side.

    Args:
        predicate: The when or require predicate.

    Returns:
        The predicate text, in parentheses when it is a combinator or negation.
    """

    if isinstance(predicate, Comparison):
        return str(predicate)
    return f"({predicate})"


class PropertyConstraint(pydantic.BaseModel):
    """A named requirement on property values, optionally under a condition.

    ``require`` must hold wherever ``when`` holds. Omit ``when`` to enforce
    ``require`` at every point.
    """  # noqa: DOC601, DOC603

    name: Annotated[
        str,
        pydantic.Field(min_length=1, description="Name of this constraint"),
    ]
    when: Annotated[
        Predicate | None,
        pydantic.Field(
            description=(
                "Gates the constraint. require is enforced only where when is true. "
                "Omit to enforce require at every point."
            ),
        ),
    ] = None
    require: Annotated[
        Predicate,
        pydantic.Field(description="Predicate that must hold wherever when holds"),
    ]
    model_config = ConfigDict(extra="forbid", frozen=True)

    def property_identifiers(self) -> set[str]:
        """Return the property identifiers this constraint references.

        Returns:
            Identifiers referenced by require and, when set, by when.
        """

        identifiers = self.require.property_identifiers()
        if self.when is not None:
            identifiers |= self.when.property_identifiers()
        return identifiers

    def __str__(self) -> str:
        """Return this constraint as a compact expression.

        Combinators and negations used as when or require are parenthesized.

        Returns:
            ``name: require``, or ``name: when when => require`` when ``when`` is set.
        """

        require = _format_constraint_predicate(self.require)
        if self.when is None:
            return f"{self.name}: {require}"
        when = _format_constraint_predicate(self.when)
        return f"{self.name}: when {when} => {require}"

    def __rich__(self) -> "RenderableType":
        """Render this constraint as a compact expression.

        Returns:
            A rich Text containing the compact form of this constraint.
        """

        from rich.text import Text

        return Text(str(self))


def constraints_as_rich_table(
    constraints: Iterable[PropertyConstraint],
) -> "RenderableType":
    """Render constraints as a table with name, when, and require columns.

    Cell text is escaped so characters that look like rich markup are shown
    literally. Every column wraps within the console width. An omitted when is
    shown as always.

    Args:
        constraints: The constraints to render.

    Returns:
        A rich Table of the constraints.
    """

    import pandas as pd
    from rich.markup import escape

    from ado.utilities.rich import dataframe_to_rich_table

    rows = [
        [
            escape(constraint.name),
            escape("always" if constraint.when is None else str(constraint.when)),
            escape(str(constraint.require)),
        ]
        for constraint in constraints
    ]
    return dataframe_to_rich_table(
        pd.DataFrame(rows, columns=["name", "when", "require"]),
        overflow="fold",
    )


def check_constraints_against_properties(
    constraints: Iterable[PropertyConstraint],
    property_identifiers: Iterable[str],
) -> None:
    """Check that constraints have unique names and reference only known properties.

    Args:
        constraints: The constraints to check.
        property_identifiers: Identifiers of the properties the constraints may reference.

    Raises:
        ValueError: If two constraints share a name, or a constraint references
            an identifier not in property_identifiers.
    """

    known_identifiers = set(property_identifiers)
    seen_names: set[str] = set()
    duplicate_names: set[str] = set()
    for constraint in constraints:
        if constraint.name in seen_names:
            duplicate_names.add(constraint.name)
        seen_names.add(constraint.name)

        unknown_identifiers = constraint.property_identifiers() - known_identifiers
        if unknown_identifiers:
            raise ValueError(
                f"Constraint {constraint.name} references unknown properties "
                f"{sorted(unknown_identifiers)}. Known properties: {sorted(known_identifiers)}"
            )

    if duplicate_names:
        raise ValueError(
            f"Constraint names must be unique. Duplicated: {sorted(duplicate_names)}"
        )
