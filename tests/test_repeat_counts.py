from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from eval.task import BaseBenchmark, dist


class ExampleBenchmark(BaseBenchmark):
    def generate_responses(self, model):
        raise NotImplementedError

    def evaluate_responses(self, results):
        raise NotImplementedError


def prompts(n):
    return [SimpleNamespace(args=(str(i), {})) for i in range(n)]


@pytest.mark.parametrize("batch", [[], ["a", "c"], ["a", "b", "c", "d"], None, "abc"])
def test_bad_repeat(batch):
    model = SimpleNamespace(world_size=1, generate_until=lambda _: batch)
    with pytest.raises(ValueError, match="Example repeat 1, rank 0: expected 3 responses"):
        ExampleBenchmark().compute(model, prompts(3), repeat_idx=1)


@pytest.mark.parametrize("batch", [[], ["a", "", "c"]])
def test_complete_repeat(batch):
    model = SimpleNamespace(world_size=1, generate_until=lambda _: batch)
    assert ExampleBenchmark().compute(model, prompts(len(batch)), repeat_idx=0) == batch


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("shards", [(["a"], ["b", "c"]), (["a", "c"], []), (None, ["b"])])
def test_bad_shard_after_gather(monkeypatch, rank, shards):
    gather = Mock(side_effect=lambda dest, local: dest.__setitem__(slice(None), shards))
    monkeypatch.setattr(dist, "all_gather_object", gather)
    model = SimpleNamespace(world_size=2, rank=rank, generate_until=lambda _: shards[rank])
    with pytest.raises(ValueError, match="Example repeat 0, rank"):
        ExampleBenchmark().compute(model, prompts(3), repeat_idx=0)
    gather.assert_called_once()


@pytest.mark.parametrize("n", [1, 3])
def test_uneven_shards(monkeypatch, n):
    answers = ["a", "b", "c"][:n]

    def gather(dest, local):
        dest[:] = [local, answers[1::2]]

    monkeypatch.setattr(dist, "all_gather_object", gather)

    def generate(batch):
        assert [item.args[0] for item in batch] == [str(i) for i in range(0, n, 2)]
        return answers[::2]

    model = SimpleNamespace(world_size=2, rank=0, generate_until=generate)
    assert ExampleBenchmark().compute(model, prompts(n), repeat_idx=0) == answers


@pytest.mark.parametrize("adapter", ["AIME24", "LiveCodeBench"])
def test_short_second_repeat_stops_before_pairing(adapter, monkeypatch):
    from eval.chat_benchmarks.AIME24.eval_instruct import AIME24Benchmark
    from eval.chat_benchmarks.LiveCodeBench.eval_instruct import LiveCodeBenchBenchmark

    task = AIME24Benchmark() if adapter == "AIME24" else LiveCodeBenchBenchmark()
    task.n_repeat = 3
    rows = [dict(prompt=q, is_stdin=False, problem=q, expected_answer=q) for q in "abc"]
    monkeypatch.setattr(task, "load_questions", lambda: rows)
    monkeypatch.setattr(task, "_normalize_model_args", lambda model, inputs: inputs)
    generate = Mock(side_effect=[["a", "b", "c"], ["a", "c"], ["a", "b", "c"]])
    model = SimpleNamespace(world_size=1, rank=0, generate_until=generate, apply_chat_template=str)
    with pytest.raises(ValueError, match=f"{adapter} repeat 1, rank 0: expected 3 responses, got 2"):
        task.generate_responses(model)
    assert generate.call_count == 2
    assert all("model_outputs" not in row for row in rows)


def test_missing_response_in_full_length_batch():
    model = SimpleNamespace(world_size=1, generate_until=lambda _: ["a", "c", None])
    with pytest.raises(ValueError, match="missing response in batch"):
        ExampleBenchmark().compute(model, prompts(3), repeat_idx=0)


def test_complete_score_keeps_blank_answer_in_denominator(monkeypatch):
    from eval.chat_benchmarks.LiveCodeBench.eval_instruct import LiveCodeBenchBenchmark

    task = LiveCodeBenchBenchmark()
    task.n_repeat = 2
    rows = [dict(prompt=q, is_stdin=False, difficulty="easy") for q in "abc"]
    monkeypatch.setattr(task, "load_questions", lambda: rows)
    monkeypatch.setattr(task, "_normalize_model_args", lambda model, inputs: inputs)
    monkeypatch.setattr(
        task, "evaluate_single_example", lambda row: {"correctness": row["model_output"] == row["prompt"]}
    )
    generate = Mock(side_effect=[["a", "b", "x"], ["a", "b", ""]])
    model = SimpleNamespace(world_size=1, rank=0, generate_until=generate, apply_chat_template=str)
    report = task.evaluate_responses(task.generate_responses(model))
    assert report["num_total"] == 3
    assert report["accuracy_avg"] == pytest.approx(2 / 3)


def test_unsliced_nonrepeat_preserves_existing_merge(monkeypatch):
    def gather(dest, local):
        dest[:] = [local, ["b"]]

    monkeypatch.setattr(dist, "all_gather_object", gather)
    model = SimpleNamespace(world_size=2, rank=0, generate_until=lambda batch: ["a", "c"])
    assert ExampleBenchmark().compute(model, prompts(2), do_slice=False) == ["a", "b", "c"]
