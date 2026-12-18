# Morrigan

Count exactly what ternary weights cost: bits, operations and energy.

> Status: alpha. The API may still change before 1.0.

## Development

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv sync
make install-hooks  # checks on commit, the full gate on push
make gate           # lint, strict type checks, tests with coverage and doctests
```

`make mutate` runs mutation testing and `make gate-matrix` runs the tests on every
supported Python.

## License

[MIT](https://github.com/MartaBBRM/morrigan/blob/main/LICENSE) © 2026 Marta Błahuta
