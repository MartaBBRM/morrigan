# Working on morrigan

Conventions for anyone (human or AI assistant) changing this repository.

## Setup

```sh
uv sync            # create .venv with the package and the dev tools
make install-hooks # pre-commit checks + `make gate` on pre-push
make gate          # lint + types + tests: must pass before every push
```

## Layout

- `src/morrigan/`: the library. Public names are re-exported from `__init__.py`;
  everything else lives in `_private` modules.
- `tests/`: acceptance, example and property-based tests.

Decisions are recorded where they apply: in the docstring or comment next to the code
they shape, so they cannot drift away from it.

## Rules

1. **No runtime dependencies.** Everything comes from the standard library; dev tools go
   in the `dev` dependency group. NumPy is never a dependency: its numbers are accepted
   through `__index__` and `as_integer_ratio()`, like any other number.
2. **Exact counts.** Bits and operations are whole numbers, energy is a `Fraction`.
   Numbers are read at their exact value at the API boundary and no float enters the
   arithmetic. Reject bools, NaN and infinity.
3. **Count, never guess.** Morrigan counts what follows from the weights and the costs it
   is given. It does not estimate speed, memory traffic or hardware, and the README says
   what is not counted.
4. **Fail loudly.** Invalid input raises the package's own exception (subclassing the
   matching built-in, e.g. `ValueError`). Never round a weight to -1, 0 or 1, never
   truncate or guess silently.
5. **Small public API.** Everything public is listed in `__all__`.
6. **Immutable values.** `@dataclass(frozen=True, slots=True)`; optional arguments are
   keyword-only; no boolean flag parameters.
7. **Tests prove behaviour.** Test first (`test:` commit red, `feat:` commit green). Use
   `pytest.mark.xfail(strict=True, raises=...)` for the red step. Property-based tests
   (Hypothesis) for every invariant, written as module-level functions (mutation
   testing cannot run them as methods); full-value assertions, including complete error
   messages. README examples run as doctests.
8. **Docstrings** open with a one-line summary; every public function and named method
   has an `Example:` section that runs as a doctest.
9. **Commits** follow Conventional Commits, are atomic, explain *why* in the body and
   pass `make gate`. Only content that could be public today goes into history.

See `CODE_REVIEW.md` for the review checklist.
