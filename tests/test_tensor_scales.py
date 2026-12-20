# mypy: disable-error-code="call-arg, attr-defined, unused-ignore"
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from morrigan import InvalidNumberError, Operations, Tensor, Weights

pytestmark = pytest.mark.xfail(strict=True, raises=(TypeError, AttributeError, AssertionError))

_TWELVE = Weights(plus=3, zeros=5, minus=4)
_NONE = Weights(plus=0, zeros=0, minus=0)
_ZEROS = Weights(plus=0, zeros=12, minus=0)


class TestTensor:
    def test_keeps_the_weights_and_their_shape(self) -> None:
        tensor = Tensor(_TWELVE, outputs=3, scales=6)

        assert (tensor.weights, tensor.outputs, tensor.scales) == (_TWELVE, 3, 6)

    def test_shows_what_it_holds(self) -> None:
        assert repr(Tensor(_TWELVE, outputs=3, scales=3)) == (
            "Tensor(weights=Weights(plus=3, zeros=5, minus=4), outputs=3, scales=3)"
        )

    def test_is_equal_to_a_tensor_with_the_same_weights_and_shape(self) -> None:
        tensor = Tensor(_TWELVE, outputs=3, scales=3)

        assert tensor == Tensor(Weights(plus=3, zeros=5, minus=4), outputs=3, scales=3)
        assert tensor != Tensor(_TWELVE, outputs=4, scales=3)
        assert tensor != Tensor(_TWELVE, outputs=3, scales=4)
        assert hash(tensor) == hash(Tensor(_TWELVE, outputs=3, scales=3))

    def test_cannot_be_changed(self) -> None:
        tensor = Tensor(_TWELVE, outputs=3, scales=3)

        with pytest.raises(AttributeError):
            tensor.scales = 4  # type: ignore[misc]

    def test_reads_its_counts_as_plain_ints(self) -> None:
        class Count(int):
            pass

        tensor = Tensor(_TWELVE, outputs=Count(3), scales=Count(6))

        assert type(tensor.outputs) is int
        assert type(tensor.scales) is int

    # Scales need not split the rows evenly: a row can have more scales than another, as
    # when a model was trained in parts, and a row of zeros needs none.
    @pytest.mark.parametrize(
        ("weights", "outputs", "scales"),
        [
            (_TWELVE, 3, 1),
            (_TWELVE, 3, 5),
            (_TWELVE, 1, 12),
            (_ZEROS, 3, 0),
            (_ZEROS, 3, 12),
            (_NONE, 0, 0),
            (_NONE, 5, 0),
        ],
    )
    def test_takes_any_number_of_scales_that_fits_the_weights(
        self, weights: Weights, outputs: int, scales: int
    ) -> None:
        assert Tensor(weights, outputs=outputs, scales=scales).scales == scales


class TestScaleOperations:
    def test_multiplies_and_adds_once_for_each_scale(self) -> None:
        assert Tensor(_TWELVE, outputs=2, scales=6).scale_operations() == Operations(
            additions=6, subtractions=0, multiplications=6, skipped=0
        )

    def test_costs_nothing_without_scales(self) -> None:
        assert Tensor(_ZEROS, outputs=3, scales=0).scale_operations() == Operations(
            additions=0, subtractions=0, multiplications=0, skipped=0
        )


class TestRefusals:
    @pytest.mark.parametrize(
        ("weights", "outputs", "scales", "message"),
        [
            (_TWELVE, -1, 1, "outputs must be zero or more, not -1"),
            (_TWELVE, 3, -1, "scales must be zero or more, not -1"),
            (_TWELVE, 0, 1, "cannot split 12 weights into 0 outputs"),
            (Weights(plus=0, zeros=1, minus=0), 0, 0, "cannot split 1 weight into 0 outputs"),
            (_TWELVE, 5, 1, "cannot split 12 weights evenly into 5 outputs"),
            (
                Weights(plus=1, zeros=0, minus=0),
                2,
                1,
                "cannot split 1 weight evenly into 2 outputs",
            ),
            (_TWELVE, 3, 13, "12 weights cannot have 13 scales"),
            (Weights(plus=1, zeros=0, minus=0), 1, 2, "1 weight cannot have 2 scales"),
            (_NONE, 5, 1, "0 weights cannot have 1 scale"),
            (_TWELVE, 3, 0, "weights other than zero need a scale"),
            (Weights(plus=0, zeros=11, minus=1), 1, 0, "weights other than zero need a scale"),
            (Weights(plus=2, zeros=0, minus=2), 1, 0, "weights other than zero need a scale"),
            (Weights(plus=1, zeros=11, minus=0), 1, 0, "weights other than zero need a scale"),
        ],
    )
    def test_refuses_a_shape_that_does_not_fit_the_weights(
        self, weights: Weights, outputs: int, scales: int, message: str
    ) -> None:
        with pytest.raises(InvalidNumberError) as caught:
            Tensor(weights, outputs=outputs, scales=scales)

        assert str(caught.value) == message

    @pytest.mark.parametrize(
        ("weights", "outputs", "scales", "message"),
        [
            ({"plus": 3}, 3, 1, "weights must be Weights, not dict"),
            (_TWELVE, True, 1, "outputs must be a whole number, not a bool"),
            (_TWELVE, 3, 1.0, "scales must be a whole number, not float"),
        ],
    )
    def test_refuses_what_is_not_weights_or_counts(
        self, weights: Any, outputs: Any, scales: Any, message: str
    ) -> None:
        with pytest.raises(TypeError) as caught:
            Tensor(weights, outputs=outputs, scales=scales)

        assert str(caught.value) == message


@given(
    st.integers(min_value=1, max_value=50),
    st.integers(min_value=1, max_value=50),
    st.data(),
)
def test_each_scale_costs_one_multiplication_and_one_addition_and_no_more_than_dense(
    outputs: int, row: int, data: st.DataObject
) -> None:
    count = outputs * row
    zeros = data.draw(st.integers(min_value=0, max_value=count - 1))
    plus = data.draw(st.integers(min_value=0, max_value=count - zeros))
    weights = Weights(plus=plus, zeros=zeros, minus=count - zeros - plus)
    scales = data.draw(st.integers(min_value=1, max_value=count))

    operations = Tensor(weights, outputs=outputs, scales=scales).scale_operations()

    assert operations == Operations(
        additions=scales, subtractions=0, multiplications=scales, skipped=0
    )
    assert operations.multiplications <= weights.dense_operations.multiplications
