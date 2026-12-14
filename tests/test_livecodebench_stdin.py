"""Exercise the stdin grader without loading the model evaluation stack."""

import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import pytest


@pytest.fixture(scope="module", params=["LiveCodeBench", "LiveCodeBenchv5", "LiveCodeBenchv5_official"])
def run_test_std(request):
    benchmarks = Path(__file__).resolve().parents[1] / "eval" / "chat_benchmarks"
    return runpy.run_path(str(benchmarks / request.param / "livecodebench_utils.py"))["run_test_std"]


@pytest.fixture(autouse=True)
def preserve_streams():
    with patch.object(sys, "stdin", sys.stdin), patch.object(sys, "stdout", sys.stdout):
        yield


@pytest.mark.parametrize(
    "program",
    [
        "print(input())",
        'if __name__ == "__main__": print(input())',
        "if __name__ == '__main__': print(input())",
        'if __name__=="__main__": print(input())',
        'from __future__ import annotations\nif __name__ == "__main__": print(input())',
    ],
)
def test_stdin_script_entry_point(run_test_std, program):
    assert run_test_std(program, "hello\n", "hello") == (True, "hello")


def test_stdin_wrong_answer_still_fails(run_test_std):
    assert run_test_std("print(input())", "wrong\n", "hello") == (False, "wrong")


@pytest.mark.parametrize("code", ["0", "None"])
def test_stdin_clean_exit_still_checks_output(run_test_std, code):
    program = f"import sys\nif __name__ == '__main__':\n    print(input())\n    sys.exit({code})"
    assert run_test_std(program, "hello\n", "hello") == (True, "hello")
    assert run_test_std(program, "wrong\n", "hello") == (False, "wrong")


@pytest.mark.parametrize("code", ["1", "'0'"])
def test_stdin_unsuccessful_exit_cannot_pass_with_matching_output(run_test_std, code):
    program = f"import sys\nprint(input())\nsys.exit({code})"
    passed, _ = run_test_std(program, "hello\n", "hello")
    assert not passed


def test_stdin_restores_callers_streams_after_error(run_test_std):
    with patch.object(sys, "stdin") as stdin, patch.object(sys, "stdout") as stdout:
        with pytest.raises(ValueError):
            run_test_std("raise ValueError('bad input')", "", "")
        assert sys.stdin is stdin
        assert sys.stdout is stdout
