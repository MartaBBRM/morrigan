# Code review

The checklist for reviewing a pull request in this repository, by a human or by a review
agent.

## Rules for the reviewer

- **Never review your own code.** The reviewer is a person or a session that did not
  write the change. A different model than the author is even better.
- **Don't repeat the gate.** Formatting, lint, types, coverage and the test run are
  checked by `make gate`. Look at what a machine can't judge.
- **Read the evidence first:** the PR description (what it promises, the red reason of
  each new test, how it was verified), then the diff, then the code around it.
- **Every finding points at something concrete:** a file and a line, what is wrong, why it
  matters, and a fix.
- **Look for a recorded decision before raising a finding again.** Decisions live next to
  the code they shape, in a docstring or a comment. If you disagree with one, argue with
  its reasons; don't repeat the finding.

## What to check first

The order ranks attention, not what may be skipped: the whole checklist applies. When two
concerns conflict, the higher one wins.

1. **The evidence is real:** each test checks something, red for the right reason, nothing
   reported as proven that wasn't.
2. **Counts are honest:** every bit, operation and cost is counted exactly as documented;
   nothing is estimated, averaged or rounded without saying so.
3. **Exactness:** no value is rounded, truncated or approximated without saying so. Floats
   are converted exactly at the boundary and never enter the arithmetic.
4. **Fail safe:** invalid input raises a specific error with a useful message; nothing
   fails silently.
5. **Contracts:** the public API (`__all__`, signatures, error types and messages) changes
   only by adding, unless the version says otherwise.
6. **Simplicity and no duplication.**

## Severity

| Severity | Meaning | Blocks the merge? |
|---|---|---|
| **blocker** | wrong result, a missing or fake test, a broken contract | yes |
| **major** | a design or maintainability problem that will cost us soon | yes |
| **minor** | could be clearer or simpler, no real risk | yes |
| **nit** | a small fix with a checkable reason: a written rule, or a concrete effect | yes |
| **suggestion** | taste, with no written rule and no concrete effect | no: offered, never a finding |

Every finding blocks; small ones are cheapest to fix now. A finding closes when it is
fixed, or when the author shows it is wrong (or fixes it another way) and the reviewer
agrees. If they don't agree, the maintainer decides. Only the maintainer defers a finding,
explicitly.

## Checklist

### 1. Tests and evidence

- [ ] Each new test was red first, for the right reason (an assertion or a missing piece of
      behaviour), not a typo, a broken import or a collection error.
- [ ] For a bug fix, the regression test was shown to fail without the fix.
- [ ] Tests check behaviour, not implementation details.
- [ ] No test was skipped, xfailed, deleted or weakened, and the gate config was not loosened.

### 1b. Does each test test what it should?

- [ ] **Would it fail if the behaviour broke?** Flip a condition, return early, swap two
      arguments: if the test still passes, it guards nothing. (`make mutate` checks this by
      machine.)
- [ ] **The name says the behaviour and the situation**, not `test_bits_2`.
- [ ] **One behaviour per test**, with arrange / act / assert easy to see.
- [ ] **Precise assertions:** compare the whole expected value, including full error messages.
- [ ] **Expected values are written out**, not computed with the same logic as the code (such
      a test can only agree with the bug).
- [ ] **No logic in the test:** no `if`, no loops that build the expectation. Variants go into
      `@pytest.mark.parametrize`; invariants over many inputs into Hypothesis strategies that
      generate exactly the case under test.
- [ ] **Not only the happy path:** zero, negative values, huge integers, values out of range.
- [ ] **A failure explains itself:** when it goes red, you can tell what broke without a
      debugger.

### 1c. Try to break it

- [ ] **List what the PR claims** (title, description, removed xfails, docstrings, README) and
      check each claim, not only the diff.
- [ ] **Try to sneak an inexact value through** every entry point: floats, bools, strings,
      `Decimal`, NumPy scalars, `Fraction` subclasses, huge numbers.
- [ ] **Try to sneak a weight through that is not -1, 0 or 1:** 0.5, 1.0000000000000002,
      NaN, a number subclass that lies about its value, a set that merges weights.
- [ ] **A rule used in two places is one function**, or a test proves the two agree.
- [ ] **What does this change do to decisions recorded in the code?**

### 2. Correctness

- [ ] The change does what the PR says, and only that.
- [ ] Edge cases: zero, negatives, division by zero, the largest values a user might pass.
- [ ] Errors are the package's own exceptions with a useful message. Nothing is swallowed.

### 3. Design

- [ ] No runtime dependencies beyond the standard library.
- [ ] No code "for later" (YAGNI), no abstraction with only one hypothetical user.
- [ ] No duplication: every rule, constant and piece of logic has one source.

### 4. Types and documentation

- [ ] Public names are in `__all__`, typed, and documented with a doctest example.
- [ ] No `Any` leaking out of a module. Each `# type: ignore` has an error code.
- [ ] Comments explain why, briefly. No commented-out code.

### 5. Scope and hygiene

- [ ] One task per PR. No unrelated changes or drive-by refactors.
- [ ] A new dev dependency is justified in the PR description.
- [ ] If the change alters a rule or a command, `AGENTS.md` is updated too.
- [ ] No secrets, personal data or private notes in the diff.

## The verdict

The verdict follows from the findings; the reviewer does not choose it.

- **Any finding means changes requested.** There is no "approve, fix it later", and praise
  for the rest of the PR never offsets a finding.
- **Out of the diff is not out of scope:** a finding is in scope when it breaks a promise
  the PR makes or relies on.
- **A successful attack is a major.** If an inexact value got through, the PR does not keep
  its promise.
- **The author checks each finding** before acting on it: a reviewer can be wrong too. A
  finding shown to be wrong is answered in the PR, with the reason.

## Output format

```markdown
**Claims checked**
- "<claim>" (title / description / removed xfail / docstring / README): kept | broken (finding <n>)

**Findings**
1. [blocker] src/morrigan/_weights.py:42: <what is wrong>. <why it matters>. Fix: <...>
2. [nit] tests/test_weights.py:10: <...>

**Verdict:** approve | changes requested

**Good** (optional): what is worth keeping as a pattern. It does not change the verdict.
```
