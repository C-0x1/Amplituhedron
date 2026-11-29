import pytest

from amplituhedron.core.errors import (
    AmplituhedronError,
    DegeneracyError,
    DimensionError,
    OptionalDependencyError,
    PositivityError,
    PrecisionError,
    ValidationError,
    require,
)


def test_hierarchy():
    assert issubclass(ValidationError, AmplituhedronError) and issubclass(ValidationError, ValueError)
    assert issubclass(DimensionError, ValidationError) and issubclass(PositivityError, ValidationError)
    assert issubclass(DegeneracyError, AmplituhedronError) and issubclass(PrecisionError, AmplituhedronError)
    assert issubclass(OptionalDependencyError, ImportError)


def test_require():
    assert require("math", "none").pi > 3
    with pytest.raises(OptionalDependencyError, match=r"amplituhedron\[ml\]"):
        require("definitely_missing_xyz", "ml")
