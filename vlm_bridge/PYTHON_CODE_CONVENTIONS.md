# Python Code Conventions

These rules define how Python code should be written so it is readable, consistent, and easy to maintain across projects. They are based on PEP 8, PEP 257, CKAN's coding standards, and common best practices.

AI assistants: **follow these rules unless the user explicitly overrides them.**

---

## 1. General Principles

- Prioritize **readability** and consistency over cleverness. Code is read more than written.
- Follow this guide consistently within a file and project; local consistency is most important.
- Prefer clear, simple solutions over "smart" tricks.
- Avoid duplication (DRY): extract shared code into functions, methods, or modules.
- Avoid magic numbers: replace any non-obvious numeric or string literal with a named constant.

```python
# Bad
time.sleep(3)

# Good
RETRY_DELAY_SECONDS = 3
time.sleep(RETRY_DELAY_SECONDS)
```

---

## 2. Code Layout

### 2.1 Indentation and Tabs

- Use **4 spaces** per indentation level. Never use tabs in new code.
- Do not mix tabs and spaces.

### 2.2 Maximum Line Length

- Limit lines to **88 characters** (Black formatter default). Up to 120 is acceptable if the team agrees.
- Limit comments and docstrings to **72 characters** per line.
- Prefer implicit line breaks with parentheses/brackets/braces over backslashes.

### 2.3 Blank Lines

- Two blank lines before top-level **functions** and **classes**.
- One blank line between methods inside a class.
- Use blank lines sparingly inside functions to separate logical sections.

### 2.4 Module Guard

- Every script that can be both imported and run directly must use a `__main__` guard:

```python
def main() -> None:
    """Entry point for the script."""
    pass

if __name__ == "__main__":
    main()
```

---

## 3. Imports

- Place imports at the **top of the file**, after any module docstring and module-level dunders.
- Group imports in this order, with a blank line between groups:
  1. Standard library
  2. Third-party libraries
  3. Local / application-specific imports
- Prefer **one import per line**:
  `import os` and `import sys`, not `import os, sys`.
- Add `from __future__ import annotations` at the top of files to enable modern type hint syntax on older Python versions.
- Prefer **absolute imports**; use explicit relative imports only when they improve clarity inside a package.
- **Never use** `from module import *` except in rare, deliberate API-reexport cases.

---

## 4. Whitespace and Formatting

### 4.1 Around Operators and Commas

- Use a **single space** around assignment and binary operators:
  `x = a + b` not `x=a+b`.
- No space immediately inside parentheses, brackets, or braces:
  `func(x, y)` not `func( x, y )`.
- No space before commas, colons, or semicolons. Single space after commas:
  `if x == 4: print(x, y)` not `if x == 4 : print(x , y)`.

### 4.2 Function Calls and Indexing

- No space before the opening parenthesis of function calls or indexes:
  `func(1)` not `func (1)`; `items[0]` not `items [0]`.

### 4.3 Trailing Whitespace

- Do **not** leave trailing whitespace at the end of lines.

---

## 5. Naming Conventions

Follow PEP 8 naming rules.

- **Modules & packages**: `lowercase`, optional underscores, short names.
- **Classes & exceptions**: `CapWords` (CamelCase). Exception classes should end with `Error`.
- **Functions & methods**: `lower_case_with_underscores`.
- **Variables**: `lower_case_with_underscores`.
- **Constants**: `UPPER_CASE_WITH_UNDERSCORES`, defined at module level.
- **Instance methods**: first parameter is `self`.
- **Class methods**: first parameter is `cls`.
- Avoid single-letter names except for very short-lived variables like `i`, `j` in small loops; never use single `l`, `O`, or `I`.

---

## 6. Type Hints

- Add **type hints to all public function and method signatures**. This includes parameters and return types.
- Use `from __future__ import annotations` so type hints are evaluated lazily (allows forward references and modern syntax on Python 3.9+).
- Use `None` as the return type for functions that do not return a value.
- Use types from the `collections.abc` module for abstract types (`Sequence`, `Mapping`, `Callable`).
- Use `X | Y` union syntax (Python 3.10+) or `Optional[X]` for nullable values.

```python
from __future__ import annotations

from collections.abc import Sequence


def filter_items(items: Sequence[str], threshold: int = 10) -> list[str]:
    """Return items with length above threshold."""
    return [item for item in items if len(item) > threshold]
```

---

## 7. Strings and Text

### 7.1 String Quotes

- Pick **one style** (single or double quotes) and be consistent in a project.
- Prefer single quotes for simple literals, but use the opposite quote if it avoids escaping:
  `"You've got an error!"` → use double quotes instead: `"You've got an error!"`.

### 7.2 String Formatting

- Prefer **f-strings** for interpolation. Use `str.format()` for templates that are defined separately from their call site.
- Avoid old `%` formatting.
- For human-readable messages, use named fields for clarity:
  `f"{name} failed with reason: {reason}"`.

---

## 8. Docstrings and Comments

### 8.1 Docstrings (PEP 257 style)

- Write docstrings for all **public modules, classes, functions, and methods**.
- Keep docstrings **short, clear, and focused** on what the function does and how to use it.
- First line: a short summary (imperative mood), then a blank line, then more detail if needed.
- Use triple quotes; one-line docstrings may keep closing quotes on the same line.

For parameter/return documentation (Sphinx-style):

```python
def fetch_data(url: str, timeout: int = 30) -> dict:
    """Fetch JSON data from the given URL.

    :param url: The endpoint to request
    :type url: str
    :param timeout: Request timeout in seconds
    :type timeout: int
    :returns: Parsed JSON response as a dictionary
    :rtype: dict
    :raises ValueError: If the response is not valid JSON
    :raises TimeoutError: If the request exceeds the timeout
    """
```

### 8.2 Comments

- Keep comments **accurate and up to date**; outdated comments are worse than none.
- Use comments to explain **why**, not what the code obviously does.
- Block comments: full sentences, `#` followed by a space, aligned with the code they describe.
- Inline comments: use sparingly; at least two spaces before `#`.

---

## 9. File System Operations

- Always use **`pathlib.Path`** for file system operations instead of `os.path`.
- `pathlib` is cleaner, chainable, and fully cross-platform.

```python
# Bad
import os
path = os.path.join(base_dir, "data", "file.csv")
with open(path, "r") as f:
    content = f.read()

# Good
from pathlib import Path
path = Path(base_dir) / "data" / "file.csv"
content = path.read_text(encoding="utf-8")
```

---

## 10. Functions and Structure

- Prefer **small, focused functions** that do one thing well.
- Avoid long functions; extract internal logic into helpers when it improves clarity.
- Avoid multiple deeply nested `if/for/while` blocks; refactor into guard clauses or helper functions.
- Avoid unnecessary global state; prefer explicit parameters and return values.

---

## 11. Exceptions and Error Handling

- Raise and catch **specific exception types**, not bare `except:`.
- Use `except Exception:` only when you truly want to catch all non-system errors. Never mask `KeyboardInterrupt` and `SystemExit` unintentionally.
- Keep `try` blocks as small as possible; only the lines that may raise the handled exception should be inside the `try`.
- Use `with` statements for resources (files, sockets, locks) so they are always released.

```python
from pathlib import Path
import json


def load_config(path: Path) -> dict:
    """Load configuration from a JSON file.

    :param path: Path to the configuration file
    :type path: Path
    :returns: Parsed configuration dictionary
    :rtype: dict
    :raises FileNotFoundError: If the file does not exist
    :raises ValueError: If the file content is invalid JSON
    """
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}") from exc
```

---

## 12. Data Structures

- Use **tuples** for fixed, immutable sequences.
- Use **lists** when the collection is ordered and may change.
- Use **dicts** for key–value mappings, especially when you need fast lookup.
- Do not misuse lists as key–value mappings; use dicts instead.

---

## 13. Logging

- Use the standard `logging` module instead of `print` for library or application logging.
- Create a module-level logger:

```python
import logging

logger = logging.getLogger(__name__)
```

- Log structured, concise messages; include identifiers instead of full object reprs when possible.
- Choose appropriate levels: `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`.
- Never use `print()` for runtime status, warnings, or errors in non-script code.

---

## 14. Testing

- Use **`pytest`** as the testing framework.
- Place all tests in a `tests/` directory at the project root.
- Name test files `test_<module_name>.py` — pytest discovers them automatically.
- Name test functions `test_<what_it_does>` — be descriptive:
  `test_login_fails_with_wrong_password`, not `test_login`.

### 14.1 AAA Pattern

Structure every test in three steps:

```python
def test_filter_items_removes_short_strings() -> None:
    # Arrange
    items = ["hi", "hello", "world", "ok"]
    threshold = 3

    # Act
    result = filter_items(items, threshold)

    # Assert
    assert result == ["hello", "world"]
```

### 14.2 Rules

- **One test = one behavior**: do not test multiple behaviors in a single test function.
- **Tests must be independent**: no test should rely on another test having run first.
- **Test both happy path and failure cases**: valid inputs AND invalid/edge case inputs.
- Use `pytest.raises` to assert expected exceptions:

```python
import pytest

def test_load_config_raises_on_missing_file() -> None:
    with pytest.raises(FileNotFoundError):
        load_config(Path("nonexistent.json"))
```

- Use **fixtures** (`@pytest.fixture`) for shared setup/teardown instead of repeating setup code.
- Use **mocking** (`unittest.mock` or `pytest-mock`) to replace external dependencies (APIs, hardware, databases) so tests run without real connections.

---

## 15. Tools and Quality Checks

- Use automated tools to enforce these rules where possible:
  - Style & linting: `ruff` (preferred, fast), or `flake8` + `pycodestyle`
  - Static type checking: `mypy`
  - Formatting: `black` (88-char line length)
  - Testing: `pytest`
- Fix genuine issues but avoid large, purely-stylistic rewrites that create noisy diffs on stable branches.

---

---

## 17. Security Basics

- **Never hardcode secrets** — API keys, passwords, tokens, and credentials must never appear in source code or be committed to version control.
- Load secrets from environment variables at runtime. Fail loudly if a required variable is missing:

```python
import os

API_KEY = os.environ["MY_API_KEY"]      # Raises KeyError if not set — intentional
DB_PASSWORD = os.environ["DB_PASSWORD"]
```

- Use a `.env` file locally (loaded with `python-dotenv`) and a secrets manager (e.g. Vault, AWS Secrets Manager) in production. Always add `.env` to `.gitignore`.
- **Never log secrets** — check that log messages do not include tokens, passwords, or personal data.
- Validate and sanitise all external input (user input, API responses, file contents) before using it.
- Use `secrets` module (not `random`) for generating tokens, passwords, or any security-sensitive random values:

```python
import secrets

token = secrets.token_hex(32)  # Cryptographically secure
```

---

## 18. List Comprehensions vs Loops

- Prefer **list comprehensions** for simple, single-expression transformations — they are more readable and faster:

```python
# Good — simple transformation
squares = [x ** 2 for x in range(10)]

# Good — simple filter
evens = [x for x in numbers if x % 2 == 0]
```

- Use a plain **`for` loop** when logic is complex, spans multiple lines, or involves side effects:

```python
# Bad — comprehension is hard to read here
results = [process(item) for item in data if item.is_valid() and not item.is_archived()]

# Good — loop is clearer
results = []
for item in data:
    if item.is_valid() and not item.is_archived():
        results.append(process(item))
```

- **Never use comprehensions for side effects** (e.g. logging, writing to files). Use a `for` loop instead:

```python
# Bad — comprehension used purely for side effects
[logger.info(item) for item in items]

# Good
for item in items:
    logger.info(item)
```

- The same rules apply to **dict and set comprehensions**.
- Prefer **generators** (`(x for x in ...)`) over list comprehensions when you only iterate once and do not need the full list in memory.

---

## 16. AI-Specific Instructions

When generating Python code:

1. **Always**:
   - Respect these conventions for indentation, imports, naming, and docstrings.
   - Include type hints for all public functions and methods.
   - Add short docstrings for all public functions, classes, and methods.
   - Use `pathlib.Path` for any file system operations.
   - Use `logging` instead of `print` in non-script code.
   - Add a `if __name__ == "__main__":` guard to any standalone script.

2. **Prefer**:
   - Clear, explicit control flow over clever one-liners.
   - Using `with` for file and resource handling.
   - Named constants over magic numbers or strings.
   - f-strings for string interpolation.
   - Extracting repeated patterns into reusable helpers (DRY).

3. **Avoid**:
   - Wildcard imports (`from x import *`).
   - Bare `except:` blocks.
   - Overly generic exception catching without re-raising or logging.
   - Excessive nesting, excessively long functions, and global mutable state.
   - `os.path` for file system operations (use `pathlib` instead).
   - Hardcoded secrets, credentials, or API keys in source code.
   - List comprehensions for complex logic or side effects — use a `for` loop instead.

If the user's existing code clearly follows a different but internally consistent style, **match that local style**, but do not violate critical correctness and safety rules above.
