# GazeReader

Hands-free PDF reader: webcam eye tracking that scrolls and turns pages as you read.
Python 3.12, uv, PySide6, PyMuPDF, OpenCV, MediaPipe.

- Run: `uv run gazereader --sample` (camera) or `uv run gazereader --sample --mouse` (mouse demo)
- Test: `uv run pytest` (Qt tests run offscreen)
- Raw calibration / session data lives in `~/Library/Application Support/GazeReader/`. Never commit it.
- Commits: no `Co-Authored-By` trailer.

## Code style (match the owner's own code)

Write code the way the owner writes it, taken from their own graded solutions.

**Naming: keep it short**
- camelCase for variables, functions, methods, parameters and attributes, in Python too.
- Short names for everything, not just locals. Aim for 2-8 characters, at most two short words:
  variables `lst`, `res`, `que`, `curr`, `cnt`, `key`, `memo`, `dp`, `pts`, `sp`, `vh`, `lineId`, `adjList`;
  functions/methods `dfs`, `bfs`, `rec`, `getFeats`, `toPx`, `mkLayout`, `setLines`, `goTo`, `say`.
- Abbreviate freely: `mk`/`get`/`set` prefixes, `Pts`, `Err`, `Lbl`, `Act`, `Win`, `T` for a time.
- Never long descriptive names like `computeFeatures`, `lineIsLastOnPage`, `startCalibration`.
- Classes PascalCase (`ReadingTracker`), constants UPPER_SNAKE (`MODEL_PATH`), file names lowercase.
- Avoid names that clash with Qt widget methods (`scroll`, `layout`, `move`, `size`, `x`, `y`).
- Test functions short too: `testFollow`, `testGlance`, `testHeadMove`.

**Structure**
- A helper used by only one function goes inside that function (closures, `nonlocal` when needed).
- Plain classes with `__init__`; no dataclasses.
- Default arguments and keyword arguments written with spaces: `def update(self, t, gaze = None)`,
  `lst.sort(reverse = True)`.
- An import used by only one function can live inside that function
  (`from collections import deque` right where the queue is built).
- Memo pattern: `key = (i, j)`, `if key in memo: return memo[key]`, `memo[key] = ...`, `return memo[key]`.

**Expressions**
- Inline conditionals: `x = dp[i - 1][j] if i - 1 >= 0 else float('-inf')`, `return 1 if ok else 0`.
- `float('inf')` / `float('-inf')` as sentinels; `[[0] * m for _ in range(n)]`; `[0]*n`.
- Index loops are fine: `for i in range(len(lst))`; unpack pairs: `for u, v in edges`.
- Single quotes for strings.

**Comments**
- No docstrings and no type hints.
- Few, short `#` comments, only where the reason isn't obvious.
- A blank line or two between logical blocks inside a function.

**JavaScript (if any)**: no semicolons, `for (let x of arr)`, async/await with try/catch.
