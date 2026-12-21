# Contributing

Thank you for helping. Bug reports, questions and pull requests are all welcome.

## Before you start

- **Bugs:** open an issue with the smallest code that shows the problem, what you
  expected and what happened.
- **New features or API changes:** open an issue first, so we can agree on the shape
  before you spend time on code. The public API is deliberately small.

## Making a change

[`AGENTS.md`](AGENTS.md) has the setup, the conventions and the quality gate;
[`CODE_REVIEW.md`](CODE_REVIEW.md) says what a review looks at. GitHub Actions runs the
same gate on pull requests, and the tests on every supported Python.

- In the pull request, say how each new test failed before the change, and why that was
  the right failure.
- Add a line to [`CHANGELOG.md`](CHANGELOG.md) under `Unreleased` for anything a user
  would notice.

## Releasing (maintainers)

1. In a pull request: set `__version__` in `src/morrigan/__init__.py`, move the
   `Unreleased` entries in `CHANGELOG.md` under the new version and date, and update
   `version` and `date-released` in `CITATION.cff`.
2. After the merge, tag that commit on `main` and push the tag:
   `git tag -a vX.Y.Z -m "morrigan X.Y.Z"` and `git push origin vX.Y.Z`.
3. The Release workflow runs the gate, builds and checks that the tag matches the version.
   Publishing then waits for a maintainer to approve it in the `pypi` environment, and
   goes to PyPI through Trusted Publishing with signed attestations: no token is stored
   anywhere.
4. Create the GitHub release for the tag.
5. Start the next version: in a pull request, set `__version__` to the next version with
   `.dev0`, so a build from `main` never passes for the published release: the next
   patch version (e.g. `0.1.1.dev0`) while only fixes are planned, the next minor version
   (e.g. `0.2.0.dev0`) once new features are.

## License

By contributing, you agree that your contribution is licensed under the
[MIT License](LICENSE), like the rest of the project.
