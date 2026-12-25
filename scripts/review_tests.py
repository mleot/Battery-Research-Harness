"""Run the existing unittest suite and export counts even when assertions fail."""

import json
import os
import sys
import unittest


def main() -> None:
    pattern = sys.argv[1] if len(sys.argv) > 1 else "test*.py"
    suite = unittest.defaultTestLoader.discover("tests", pattern=pattern)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    issues = [case.id() for case, _ in result.failures + result.errors]
    issues.extend(case.id() for case in result.unexpectedSuccesses)
    stats = dict(
        run=result.testsRun,
        skipped=len(result.skipped),
        expected_failures=len(result.expectedFailures),
        issues=len(issues),
        examples=issues[:3],
    )
    if output := os.getenv("GITHUB_OUTPUT"):
        with open(output, "a") as stream:
            print("stats=" + json.dumps(stats), file=stream)
    raise SystemExit(0 if result.wasSuccessful() and result.testsRun else 1)


if __name__ == "__main__":
    main()
