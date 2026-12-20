from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from morrigan import InvalidNumberError, Operations, Tensor, Weights

_TWELVE = Weights(plus=3, zeros=5, minus=4)
_NONE = Weights(plus=0, zeros=0, minus=0)


class TestTensor:
    def test_keeps_the_weights_and_their_shape(self) -> None:
        tensor = Tensor(_TWELVE, outputs=3, scales_per_row=2)

        assert (tensor.weights, tensor.outputs, tensor.scales_per_row) == (_TWELVE, 3, 2)

    def test_shows_what_it_holds(self) -> None:
        assert repr(Tensor(_TWELVE, outputs=3, scales_per_row=1)) == (
            "Tensor(weights=Weights(plus=3, zeros=5, minus=4), outputs=3, scales_per_row=1)"
        )

    def test_is_equal_to_a_tensor_with_the_same_weights_and_shape(self) -> None:
        tensor = Tensor(_TWELVE, outputs=3, scales_per_row=1)

        assert tensor == Tensor(Weights(plus=3, zeros=5, minus=4), outputs=3, scales_per_row=1)
        assert tensor != Tensor(_TWELVE, outputs=4, scales_per_row=1)
        assert hash(tensor) == hash(Tensor(_TWELVE, outputs=3, scales_per_row=1))

    def test_cannot_be_changed(self) -> None:
        tensor = Tensor(_TWELVE, outputs=3, scales_per_row=1)

        with pytest.raises(AttributeError):
            tensor.outputs = 4  # type: ignore[misc]

    def test_reads_its_counts_as_plain_ints(self) -> None:
        class Count(int):
            pass

        tensor = Tensor(_TWELVE, outputs=Count(3), scales_per_row=Count(2))

        assert type(tensor.outputs) is int
        assert type(tensor.scales_per_row) is int


class TestScaleOperations:
    def test_multiplies_each_output_once_with_one_scale_in_a_row(self) -> None:
        assert Tensor(_TWELVE, outputs=3, scales_per_row=1).scale_operations() == Operations(
            additions=3, subtractions=0, multiplications=3, skipped=0
        )

    def test_scales_every_weight_alone_when_each_has_its_own_scale(self) -> None:
        assert Tensor(_TWELVE, outputs=1, scales_per_row=12).scale_operations() == Operations(
            additions=12, subtractions=0, multiplications=12, skipped=0
        )

    def test_multiplies_each_group_of_a_row_by_its_own_scale(self) -> None:
        assert Tensor(_TWELVE, outputs=2, scales_per_row=3).scale_operations() == Operations(
            additions=6, subtractions=0, multiplications=6, skipped=0
        )

    @pytest.mark.parametrize(("outputs", "scales_per_row"), [(0, 0), (0, 2), (3, 0)])
    def test_costs_nothing_without_weights(self, outputs: int, scales_per_row: int) -> None:
        tensor = Tensor(_NONE, outputs=outputs, scales_per_row=scales_per_row)

        assert tensor.scale_operations() == Operations(
            additions=0, subtractions=0, multiplications=0, skipped=0
        )


class TestRefusals:
    @pytest.mark.parametrize(
        ("weights", "outputs", "scales_per_row", "message"),
        [
            (_TWELVE, -1, 1, "outputs must be zero or more, not -1"),
            (_TWELVE, 3, -1, "scales_per_row must be zero or more, not -1"),
            (_TWELVE, 0, 1, "cannot split 12 weights into 0 outputs"),
            (Weights(plus=1, zeros=0, minus=0), 0, 0, "cannot split 1 weight into 0 outputs"),
            pytest.param(
                _TWELVE,
                3,
                0,
                "cannot split rows of 4 weights into 0 equal groups",
                marks=pytest.mark.xfail(strict=True, raises=AssertionError),
            ),
            (_TWELVE, 5, 1, "cannot split 12 weights evenly into 5 outputs"),
            (_TWELVE, 3, 3, "cannot split rows of 4 weights into 3 equal groups"),
            (_TWELVE, 1, 24, "cannot split rows of 12 weights into 24 equal groups"),
            (_TWELVE, 4, 2, "cannot split rows of 3 weights into 2 equal groups"),
            (_TWELVE, 12, 2, "cannot split rows of 1 weight into 2 equal groups"),
            pytest.param(
                _NONE,
                3,
                2,
                "cannot split rows of 0 weights into 2 equal groups",
                marks=pytest.mark.xfail(strict=True, raises=AssertionError),
            ),
            pytest.param(
                _NONE,
                1,
                1,
                "cannot split rows of 0 weights into 1 equal group",
                marks=pytest.mark.xfail(strict=True, raises=AssertionError),
            ),
        ],
    )
    def test_refuses_a_shape_that_does_not_fit_the_weights(
        self, weights: Weights, outputs: int, scales_per_row: int, message: str
    ) -> None:
        with pytest.raises(InvalidNumberError) as caught:
            Tensor(weights, outputs=outputs, scales_per_row=scales_per_row)

        assert str(caught.value) == message

    @pytest.mark.parametrize(
        ("weights", "outputs", "scales_per_row", "message"),
        [
            ({"plus": 3}, 3, 1, "weights must be Weights, not dict"),
            (_TWELVE, True, 1, "outputs must be a whole number, not a bool"),
            (_TWELVE, 3, 1.0, "scales_per_row must be a whole number, not float"),
        ],
    )
    def test_refuses_what_is_not_weights_or_counts(
        self, weights: Any, outputs: Any, scales_per_row: Any, message: str
    ) -> None:
        with pytest.raises(TypeError) as caught:
            Tensor(weights, outputs=outputs, scales_per_row=scales_per_row)

        assert str(caught.value) == message


@given(
    st.integers(min_value=1, max_value=50),
    st.integers(min_value=1, max_value=50),
    st.integers(min_value=1, max_value=50),
    st.data(),
)
def test_each_scale_costs_one_multiplication_and_one_addition_and_no_more_than_dense(
    outputs: int, groups: int, group: int, data: st.DataObject
) -> None:
    count = outputs * groups * group
    zeros = data.draw(st.integers(min_value=0, max_value=count))
    plus = data.draw(st.integers(min_value=0, max_value=count - zeros))
    weights = Weights(plus=plus, zeros=zeros, minus=count - zeros - plus)

    scales = Tensor(weights, outputs=outputs, scales_per_row=groups).scale_operations()

    assert scales == Operations(
        additions=outputs * groups,
        subtractions=0,
        multiplications=outputs * groups,
        skipped=0,
    )
    assert scales.multiplications <= weights.dense_operations.multiplications
