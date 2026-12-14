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
    with patch.object(sys, "stdin", sys.stdin), patch.object(sys, "stdout", sys.stdout):
        assert run_test_std(program, "hello\n", "hello") == (True, "hello")


def test_stdin_wrong_answer_still_fails(run_test_std):
    with patch.object(sys, "stdin", sys.stdin), patch.object(sys, "stdout", sys.stdout):
        assert run_test_std("print(input())", "wrong\n", "hello") == (False, "wrong")
