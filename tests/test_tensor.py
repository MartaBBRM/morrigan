from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from morrigan import InvalidNumberError, Operations, Tensor, Weights

_TWELVE = Weights(plus=3, zeros=5, minus=4)
_NONE = Weights(plus=0, zeros=0, minus=0)
_ZEROS = Weights(plus=0, zeros=12, minus=0)


class TestTensor:
    def test_keeps_the_weights_and_their_shape(self) -> None:
        tensor = Tensor(_TWELVE, outputs=3, scaled_sums=6)

        assert (tensor.weights, tensor.outputs, tensor.scaled_sums) == (_TWELVE, 3, 6)

    def test_shows_what_it_holds(self) -> None:
        assert repr(Tensor(_TWELVE, outputs=3, scaled_sums=3)) == (
            "Tensor(weights=Weights(plus=3, zeros=5, minus=4), outputs=3, scaled_sums=3)"
        )

    def test_is_equal_to_a_tensor_with_the_same_weights_and_shape(self) -> None:
        tensor = Tensor(_TWELVE, outputs=3, scaled_sums=3)

        assert tensor == Tensor(Weights(plus=3, zeros=5, minus=4), outputs=3, scaled_sums=3)
        assert tensor != Tensor(_TWELVE, outputs=4, scaled_sums=3)
        assert tensor != Tensor(_TWELVE, outputs=3, scaled_sums=4)
        assert hash(tensor) == hash(Tensor(_TWELVE, outputs=3, scaled_sums=3))

    def test_cannot_be_changed(self) -> None:
        tensor = Tensor(_TWELVE, outputs=3, scaled_sums=3)

        with pytest.raises(AttributeError):
            tensor.scaled_sums = 4  # type: ignore[misc]

    def test_reads_its_counts_as_plain_ints(self) -> None:
        class Count(int):
            pass

        tensor = Tensor(_TWELVE, outputs=Count(3), scaled_sums=Count(6))

        assert type(tensor.outputs) is int
        assert type(tensor.scaled_sums) is int

    # Scaled sums need not split the rows evenly: a row can have more than another, as
    # when a model was trained in parts, and a row of zeros needs none.
    @pytest.mark.parametrize(
        ("weights", "outputs", "sums"),
        [
            (_TWELVE, 3, 2),
            (Weights(plus=1, zeros=11, minus=0), 3, 1),
            (_TWELVE, 3, 5),
            (_TWELVE, 1, 12),
            (_ZEROS, 3, 0),
            (_ZEROS, 3, 12),
            (_NONE, 0, 0),
            (_NONE, 5, 0),
        ],
    )
    def test_takes_any_number_of_scaled_sums_that_fits_the_weights(
        self, weights: Weights, outputs: int, sums: int
    ) -> None:
        assert Tensor(weights, outputs=outputs, scaled_sums=sums).scaled_sums == sums


@pytest.mark.xfail(strict=True, raises=(AssertionError, pytest.fail.Exception))
class TestOneScaleForTheTensor:
    # 4096 outputs of 4096 weights, 10 million of them other than zero, as in the README.
    _LAYER = Weights(plus=5_000_000, zeros=6_777_216, minus=5_000_000)

    def test_refuses_one_scaled_sum_for_one_scale(self) -> None:
        with pytest.raises(InvalidNumberError) as caught:
            Tensor(self._LAYER, outputs=4096, scaled_sums=1)

        assert str(caught.value) == (
            "weights other than zero, 10000000 in rows of 4096,"
            " need at least 2442 scaled sums, not 1"
        )

    def test_takes_as_few_scaled_sums_as_rows_can_hold_the_weights(self) -> None:
        # 2441 rows of 4096 hold 9,998,336 weights, short of 10 million.
        with pytest.raises(InvalidNumberError):
            Tensor(self._LAYER, outputs=4096, scaled_sums=2441)

        assert Tensor(self._LAYER, outputs=4096, scaled_sums=2442).scaled_sums == 2442


class TestScaleOperations:
    def test_multiplies_and_adds_once_for_each_scaled_sum(self) -> None:
        assert Tensor(_TWELVE, outputs=2, scaled_sums=6).scale_operations() == Operations(
            additions=6, subtractions=0, multiplications=6, skipped=0, lookups=0
        )

    def test_scales_the_sum_of_every_output_with_one_scale_for_the_tensor(self) -> None:
        # One scale for the whole tensor is one scaled sum for each output, not one.
        tensor = Tensor(_TWELVE, outputs=3, scaled_sums=3)

        assert tensor.scale_operations().multiplications == tensor.outputs

    def test_costs_nothing_without_scaled_sums(self) -> None:
        assert Tensor(_ZEROS, outputs=3, scaled_sums=0).scale_operations() == Operations(
            additions=0, subtractions=0, multiplications=0, skipped=0, lookups=0
        )


class TestRefusals:
    @pytest.mark.parametrize(
        ("weights", "outputs", "sums", "message"),
        [
            (_TWELVE, -1, 1, "outputs must be zero or more, not -1"),
            (_TWELVE, 3, -1, "scaled_sums must be zero or more, not -1"),
            (_TWELVE, 0, 1, "cannot split 12 weights into 0 outputs"),
            (Weights(plus=0, zeros=1, minus=0), 0, 0, "cannot split 1 weight into 0 outputs"),
            (_TWELVE, 5, 1, "cannot split 12 weights evenly into 5 outputs"),
            (
                Weights(plus=1, zeros=0, minus=0),
                2,
                1,
                "cannot split 1 weight evenly into 2 outputs",
            ),
            (_TWELVE, 3, 13, "12 weights cannot make 13 scaled sums"),
            (Weights(plus=1, zeros=0, minus=0), 1, 2, "1 weight cannot make 2 scaled sums"),
            (_NONE, 5, 1, "0 weights cannot make 1 scaled sum"),
            pytest.param(
                _TWELVE,
                3,
                0,
                "weights other than zero, 7 in rows of 4, need at least 2 scaled sums, not 0",
                marks=pytest.mark.xfail(
                    strict=True, raises=(AssertionError, pytest.fail.Exception)
                ),
            ),
            pytest.param(
                _TWELVE,
                3,
                1,
                "weights other than zero, 7 in rows of 4, need at least 2 scaled sums, not 1",
                marks=pytest.mark.xfail(
                    strict=True, raises=(AssertionError, pytest.fail.Exception)
                ),
            ),
            pytest.param(
                _TWELVE,
                1,
                0,
                "weights other than zero, 7 in rows of 12, need at least 1 scaled sum, not 0",
                marks=pytest.mark.xfail(
                    strict=True, raises=(AssertionError, pytest.fail.Exception)
                ),
            ),
            pytest.param(
                Weights(plus=2, zeros=0, minus=2),
                4,
                3,
                "weights other than zero, 4 in rows of 1, need at least 4 scaled sums, not 3",
                marks=pytest.mark.xfail(
                    strict=True, raises=(AssertionError, pytest.fail.Exception)
                ),
            ),
        ],
    )
    def test_refuses_a_shape_that_does_not_fit_the_weights(
        self, weights: Weights, outputs: int, sums: int, message: str
    ) -> None:
        with pytest.raises(InvalidNumberError) as caught:
            Tensor(weights, outputs=outputs, scaled_sums=sums)

        assert str(caught.value) == message

    @pytest.mark.parametrize(
        ("weights", "outputs", "sums", "message"),
        [
            ({"plus": 3}, 3, 1, "weights must be Weights, not dict"),
            (_TWELVE, True, 1, "outputs must be a whole number, not a bool"),
            (_TWELVE, 3, 1.0, "scaled_sums must be a whole number, not float"),
        ],
    )
    def test_refuses_what_is_not_weights_or_counts(
        self, weights: Any, outputs: Any, sums: Any, message: str
    ) -> None:
        with pytest.raises(TypeError) as caught:
            Tensor(weights, outputs=outputs, scaled_sums=sums)

        assert str(caught.value) == message


@given(
    st.integers(min_value=1, max_value=50),
    st.integers(min_value=1, max_value=50),
    st.data(),
)
def test_each_scaled_sum_costs_one_multiplication_and_one_addition_and_no_more_than_dense(
    outputs: int, row: int, data: st.DataObject
) -> None:
    count = outputs * row
    zeros = data.draw(st.integers(min_value=0, max_value=count - 1))
    plus = data.draw(st.integers(min_value=0, max_value=count - zeros))
    weights = Weights(plus=plus, zeros=zeros, minus=count - zeros - plus)
    # A scaled sum lies in one row: the weights other than zero need as many as the
    # fewest rows that hold them.
    fewest = -(-(count - zeros) // row)
    sums = data.draw(st.integers(min_value=fewest, max_value=count))

    operations = Tensor(weights, outputs=outputs, scaled_sums=sums).scale_operations()

    assert operations == Operations(
        additions=sums, subtractions=0, multiplications=sums, skipped=0, lookups=0
    )
    assert operations.multiplications <= weights.dense_operations.multiplications
