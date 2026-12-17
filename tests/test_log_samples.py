import copy
import glob
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from eval.chat_benchmarks.AIME24.eval_instruct import AIME24Benchmark
from eval.chat_benchmarks.AIME25.eval_instruct import AIME25Benchmark
from eval.chat_benchmarks.AMC23.eval_instruct import AMC23Benchmark
from eval.chat_benchmarks.GPQADiamond.eval_instruct import GPQADiamondBenchmark
from eval.chat_benchmarks.HumanEval.eval_instruct import HumanEvalBenchmark
from eval.chat_benchmarks.LiveCodeBench.eval_instruct import LiveCodeBenchBenchmark
from eval.chat_benchmarks.MATH500.eval_instruct import MATH500Benchmark
from eval.chat_benchmarks.sample_utils import build_lm_eval_sample
from eval.eval import evaluate, handle_evaluation_output
from eval.eval_tracker import DCEvaluationTracker


class MockLM:
    def __init__(self, response_fn):
        self.rank = 0
        self.world_size = 1
        self.model_args = {"model": "mock-model"}
        self.batch_size_per_gpu = 1
        self.batch_size = 1
        self._response_fn = response_fn
        self.recorded_prompts = []

    def apply_chat_template(self, messages):
        return "<|chat|>" + "|".join(f"{m['role']}:{m['content']}" for m in messages) + "<|/chat|>"

    def generate_until(self, instances):
        outputs = []
        for idx, inst in enumerate(instances):
            prompt = inst.args[0]
            self.recorded_prompts.append((getattr(inst, "repeat_idx", 0), idx, prompt))
            outputs.append(self._response_fn(inst, idx))
        return outputs


def _make_tracker(tmpdir: str) -> DCEvaluationTracker:
    tracker = DCEvaluationTracker(output_path=tmpdir)
    tracker.general_config_tracker.log_experiment_args(
        model_source="hf",
        model_args="pretrained=dummy",
        system_instruction=None,
        chat_template=None,
        fewshot_as_multiturn=False,
    )
    return tracker


def _make_args(**overrides) -> types.SimpleNamespace:
    base = dict(
        log_samples=True,
        show_config=False,
        use_database=False,
        debug=True,
        model="hf",
        model_args="pretrained=dummy",
        gen_kwargs="",
        limit=None,
        num_fewshot=None,
        annotator_model=None,
        batch_size="1",
        device=None,
        use_cache=None,
        check_integrity=False,
        write_out=False,
        system_instruction=None,
        apply_chat_template=False,
        fewshot_as_multiturn=False,
        verbosity="INFO",
        predict_only=False,
        seed=[0, 1234, 1234, 1234],
        max_batch_size=None,
    )
    base.update(overrides)
    return types.SimpleNamespace(**base)


class TestHandleEvaluationOutputAndTracker(unittest.TestCase):
    def test_missing_samples_and_configs_does_not_crash(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = _make_tracker(tmpdir)
            args = _make_args(log_samples=True)
            results = {
                "results": {"AIME24": {"accuracy_avg": 0.0, "examples": []}},
                "config": {"batch_sizes": [1]},
            }
            handle_evaluation_output(results, args, tracker, wandb_logger=None)
            res_files = list(Path(tmpdir, "dummy").glob("results_*.json"))
            self.assertEqual(len(res_files), 1)
            data = json.loads(res_files[0].read_text(encoding="utf-8"))
            self.assertEqual(data["task_hashes"], {})
            self.assertEqual(list(Path(tmpdir, "dummy").glob("samples_*.jsonl")), [])

    def test_log_samples_writes_sanitized_jsonl_without_mutating_input(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = _make_tracker(tmpdir)
            args = _make_args(log_samples=True)
            sample = build_lm_eval_sample(
                doc_id=0,
                doc={"id": "q0", "problem": "1+1?"},
                target=2,
                prompt="<|chat|>1+1?<|/chat|>",
                resps=["\\boxed{2}"],
                filtered_resps=["2"],
                metrics={"accuracy": 1.0},
                gen_kwargs={"max_new_tokens": 64},
            )
            original_sample = copy.deepcopy(sample)
            results = {
                "results": {"AIME24": {"accuracy_avg": 1.0, "examples": []}},
                "configs": {"AIME24": {"task": "AIME24"}},
                "n-samples": {"AIME24": {"original": 30, "effective": 1}},
                "samples": {"AIME24": [sample]},
                "config": {"batch_sizes": [1]},
            }
            handle_evaluation_output(results, args, tracker, wandb_logger=None)

            # Input sample dict must not be mutated
            self.assertEqual(sample, original_sample)

            res_files = list(Path(tmpdir, "dummy").glob("results_*.json"))
            sample_files = list(Path(tmpdir, "dummy").glob("samples_AIME24_*.jsonl"))
            self.assertEqual(len(res_files), 1)
            self.assertEqual(len(sample_files), 1)

            ts_res = res_files[0].stem.rsplit("_", 1)[-1]
            ts_smp = sample_files[0].stem.rsplit("_", 1)[-1]
            self.assertEqual(ts_res, ts_smp)

            agg = json.loads(res_files[0].read_text(encoding="utf-8"))
            self.assertNotIn("samples", agg)
            self.assertIn("AIME24", agg["task_hashes"])
            self.assertEqual(len(agg["task_hashes"]["AIME24"]), 64)

            lines = [json.loads(line) for line in sample_files[0].read_text(encoding="utf-8").splitlines() if line]
            self.assertEqual(len(lines), 1)
            row = lines[0]
            self.assertEqual(row["doc_id"], 0)
            self.assertEqual(row["target"], "2")
            self.assertEqual(row["arguments"], {"gen_args_0": {"arg_0": "<|chat|>1+1?<|/chat|>", "arg_1": {"max_new_tokens": 64}}})
            self.assertEqual(row["resps"], [["\\boxed{2}"]])
            self.assertEqual(row["filtered_resps"], ["2"])

    def test_log_samples_false_skips_jsonl(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = _make_tracker(tmpdir)
            args = _make_args(log_samples=False)
            results = {
                "results": {"AIME24": {"accuracy_avg": 0.0, "examples": []}},
                "config": {"batch_sizes": [1]},
            }
            handle_evaluation_output(results, args, tracker, wandb_logger=None)
            self.assertEqual(len(list(Path(tmpdir, "dummy").glob("results_*.json"))), 1)
            self.assertEqual(list(Path(tmpdir, "dummy").glob("samples_*.jsonl")), [])


class TestEvaluateCommonLayer(unittest.TestCase):
    def _mock_managers(self, eval_result, pretrain_result=None):
        task_manager = MagicMock()
        task_manager.tasks = {"DummyChat": object()}
        task_manager.get_list_generate_responses.return_value = [lambda lm: {"raw": True}]
        task_manager.get_list_evaluates.return_value = [lambda gen: copy.deepcopy(eval_result)]

        pretrain_manager = MagicMock()
        pretrain_manager.all_tasks = {"arc_easy": object()} if pretrain_result is not None else {}
        return task_manager, pretrain_manager

    def test_chat_samples_extracted_only_when_log_samples_true(self):
        sample = build_lm_eval_sample(0, {"id": 0}, "1", "p", ["r"], ["1"], {"accuracy": 1.0})
        eval_result = {"accuracy": 1.0, "samples": [sample], "_n_samples": {"original": 10, "effective": 1}}
        lm = MockLM(lambda inst, idx: "1")

        # log_samples=True
        tm, pm = self._mock_managers(eval_result)
        res_on = evaluate(lm, tm, pm, ["DummyChat"], [1], args=_make_args(log_samples=True))
        self.assertIn("samples", res_on)
        self.assertIn("DummyChat", res_on["samples"])
        self.assertEqual(res_on["configs"], {"DummyChat": {"task": "DummyChat"}})
        self.assertEqual(res_on["n-samples"], {"DummyChat": {"original": 10, "effective": 1}})
        self.assertNotIn("samples", res_on["results"]["DummyChat"])
        self.assertNotIn("_n_samples", res_on["results"]["DummyChat"])

        # log_samples=False
        tm, pm = self._mock_managers(eval_result)
        res_off = evaluate(lm, tm, pm, ["DummyChat"], [1], args=_make_args(log_samples=False))
        self.assertNotIn("samples", res_off)
        self.assertNotIn("configs", res_off)
        self.assertNotIn("n-samples", res_off)
        self.assertNotIn("samples", res_off["results"]["DummyChat"])
        self.assertNotIn("_n_samples", res_off["results"]["DummyChat"])

    def test_chat_without_samples_warns_not_crashes(self):
        lm = MockLM(lambda inst, idx: "1")
        tm, pm = self._mock_managers({"accuracy": 0.5})
        with self.assertLogs("lm-eval", level="WARNING"):
            res = evaluate(lm, tm, pm, ["DummyChat"], [1], args=_make_args(log_samples=True))
        self.assertEqual(res["results"]["DummyChat"], {"accuracy": 0.5})

    @patch("eval.eval.pretrain_evaluator.simple_evaluate")
    def test_pretrain_preserves_configs_n_samples_and_samples(self, mock_simple_eval):
        pretrain_ret = {
            "results": {"arc_easy": {"acc,none": 0.5}},
            "configs": {"arc_easy": {"task": "arc_easy"}},
            "n-samples": {"arc_easy": {"original": 2376, "effective": 2}},
            "samples": {"arc_easy": [{"doc_id": 0}, {"doc_id": 1}]},
        }
        mock_simple_eval.return_value = pretrain_ret
        tm, pm = self._mock_managers({}, pretrain_result=pretrain_ret)
        lm = MockLM(lambda inst, idx: "")

        res_on = evaluate(lm, tm, pm, ["arc_easy"], [1], args=_make_args(log_samples=True))
        self.assertEqual(res_on["configs"]["arc_easy"], {"task": "arc_easy"})
        self.assertEqual(res_on["n-samples"]["arc_easy"], {"original": 2376, "effective": 2})
        self.assertEqual(len(res_on["samples"]["arc_easy"]), 2)

        res_off = evaluate(lm, tm, pm, ["arc_easy"], [1], args=_make_args(log_samples=False))
        self.assertNotIn("samples", res_off)
        self.assertIn("configs", res_off)


class TestSevenBenchmarks(unittest.TestCase):
    def _assert_sample_schema(self, sample):
        for key in ("doc_id", "doc", "target", "arguments", "resps", "filtered_resps", "filter", "metrics", "doc_hash", "prompt_hash", "target_hash"):
            self.assertIn(key, sample)
        self.assertEqual(len(sample["doc_hash"]), 64)
        self.assertEqual(len(sample["prompt_hash"]), 64)
        self.assertEqual(len(sample["target_hash"]), 64)
        self.assertTrue(len(sample["arguments"][0][0]) > 0)

    def test_aime24_aime25_amc23(self):
        configs = [
            (AIME24Benchmark, "expected_answer", 30),
            (AIME25Benchmark, "answer", 30),
            (AMC23Benchmark, "answer", 40),
        ]
        for cls, ans_key, orig_count in configs:
            with self.subTest(benchmark=cls.__name__):
                bench = cls(debug=True, max_tokens=64)
                bench.n_repeat = 2

                def resp_fn(inst, idx, key=ans_key):
                    if idx == 0:
                        return f"\\boxed{{{inst.doc[key]}}}"
                    return "\\boxed{WRONG_ANSWER}"

                lm = MockLM(resp_fn)
                gen = bench.generate_responses(lm)
                res = bench.evaluate_responses(gen)

                self.assertEqual(res["accuracy_avg"], 0.5)
                self.assertEqual(res["_n_samples"], {"original": orig_count, "effective": 2})
                for ex in res["examples"]:
                    self.assertNotIn("prompt", ex)
                self.assertEqual(len(res["samples"]), 2)
                for s in res["samples"]:
                    self._assert_sample_schema(s)
                    self.assertEqual(len(s["resps"][0]), 2)
                    self.assertEqual(len(s["filtered_resps"]), 2)
                mean_acc = sum(s["accuracy"] for s in res["samples"]) / len(res["samples"])
                self.assertAlmostEqual(mean_acc, res["accuracy_avg"])

    def test_gpqa_diamond(self):
        bench = GPQADiamondBenchmark(debug=False, max_tokens=64)
        bench.n_repeat = 2
        synthetic = [
            {
                "Question": "Q1?",
                "Correct Answer": "right1",
                "Incorrect Answer 1": "w1",
                "Incorrect Answer 2": "w2",
                "Incorrect Answer 3": "w3",
            },
            {
                "Question": "Q2?",
                "Correct Answer": "right2",
                "Incorrect Answer 1": "x1",
                "Incorrect Answer 2": "x2",
                "Incorrect Answer 3": "x3",
            },
        ]
        with patch.object(bench, "load_questions", return_value=copy.deepcopy(synthetic)):
            lm = MockLM(lambda inst, idx: f"\\boxed{{{inst.doc['answer']}}}" if idx == 0 else "\\boxed{Z}")
            gen = bench.generate_responses(lm)
            res = bench.evaluate_responses(gen)

        self.assertEqual(res["accuracy_avg"], 0.5)
        self.assertEqual(res["_n_samples"], {"original": 2, "effective": 2})
        for ex in res["examples"]:
            self.assertNotIn("prompt", ex)
        self.assertEqual(len(res["samples"]), 2)
        for s in res["samples"]:
            self._assert_sample_schema(s)
        self.assertAlmostEqual(sum(s["accuracy"] for s in res["samples"]) / 2, res["accuracy_avg"])

    def test_math500(self):
        bench = MATH500Benchmark(debug=True, max_tokens=64)
        lm = MockLM(lambda inst, idx: f"\\boxed{{{inst.doc['answer']}}}" if idx == 0 else "\\boxed{WRONG}")
        gen = bench.generate_responses(lm)
        res = bench.evaluate_responses(gen)

        self.assertEqual(res["num_total"], 2)
        self.assertEqual(res["num_solved"], 1)
        self.assertEqual(res["accuracy"], 0.5)
        self.assertEqual(res["_n_samples"], {"original": 500, "effective": 2})
        for ex in res["examples"]:
            self.assertNotIn("prompt", ex)
        self.assertEqual(len(res["samples"]), 2)
        for s in res["samples"]:
            self._assert_sample_schema(s)
        self.assertEqual(sum(s["accuracy"] for s in res["samples"]), res["num_solved"])

    def test_livecodebench_prompt_not_nested_across_repeats(self):
        bench = LiveCodeBenchBenchmark(debug=False, max_tokens=64)
        bench.n_repeat = 3
        synthetic = [
            {
                "prompt": "Write add(a, b).",
                "test": [{"testtype": "functional", "input": "[1, 2]", "output": "3"}],
                "entry_point": "def add(a, b):",
                "task_id": "lcb_0",
                "is_stdin": False,
                "public_test_cases": "[]",
                "difficulty": "easy",
            },
            {
                "prompt": "Write sub(a, b).",
                "test": [{"testtype": "functional", "input": "[3, 1]", "output": "2"}],
                "entry_point": "def sub(a, b):",
                "task_id": "lcb_1",
                "is_stdin": True,
                "public_test_cases": "[]",
                "difficulty": "medium",
            },
        ]
        with (
            patch.object(bench, "load_questions", return_value=copy.deepcopy(synthetic)),
            patch.object(bench, "check_correctness", side_effect=lambda problem, **kwargs: problem["task_id"] == "lcb_0"),
        ):
            lm = MockLM(lambda inst, idx: "```python\ndef f(): return 1\n```")
            gen = bench.generate_responses(lm)
            res = bench.evaluate_responses(gen)

        # Prompt must stay identical across all 3 repeats (no nested chat templates)
        for doc_idx in (0, 1):
            prompts_for_doc = [p for (_, i, p) in lm.recorded_prompts if i == doc_idx]
            self.assertEqual(len(prompts_for_doc), 3)
            self.assertEqual(len(set(prompts_for_doc)), 1)

        self.assertEqual(res["accuracy_avg"], 0.5)
        self.assertEqual(res["_n_samples"], {"original": 2, "effective": 2})
        self.assertEqual(len(res["samples"]), 2)
        for idx, s in enumerate(res["samples"]):
            self._assert_sample_schema(s)
            self.assertEqual(len(s["resps"][0]), 3)
            self.assertEqual(len(s["filtered_resps"]), 3)
            self.assertEqual(len(s["per_repeat_correct"]), 3)
            self.assertEqual(s["target"], f"lcb_{idx}")
            self.assertNotIn("test", s["doc"])
            self.assertNotIn("public_test_cases", s["doc"])
            self.assertEqual(s["doc"]["prompt"], synthetic[idx]["prompt"])
            self.assertNotEqual(s["arguments"][0][0], synthetic[idx]["prompt"])
        self.assertAlmostEqual(sum(s["accuracy"] for s in res["samples"]) / 2, res["accuracy_avg"])

    def test_humaneval_real_functional_correctness_and_tracker(self):
        bench = HumanEvalBenchmark(languages=["python"], debug=True, max_tokens=256, num_workers=2)

        def resp_fn(inst, idx):
            if idx == 0:
                return "```python\n" + inst.doc["prompt"] + inst.doc["canonical_solution"] + "\n```"
            return "```python\n" + inst.doc["prompt"] + "    return None\n```"

        lm = MockLM(resp_fn)
        gen = bench.generate_responses(lm)
        res = bench.evaluate_responses(gen)

        self.assertEqual(res["python_pass@1"], 0.5)
        self.assertEqual(res["_n_samples"], {"original": 164, "effective": 2})
        self.assertEqual(len(res["samples"]), 2)
        for s in res["samples"]:
            self._assert_sample_schema(s)

        s0, s1 = res["samples"]
        self.assertTrue(s0["passed"])
        self.assertEqual(s0["pass@1"], 1.0)
        self.assertEqual(s0["result"], "passed")
        self.assertFalse(s1["passed"])
        self.assertEqual(s1["pass@1"], 0.0)
        self.assertIn("<|chat|>", s0["arguments"][0][0])

        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = _make_tracker(tmpdir)
            args = _make_args(log_samples=True)
            samples = res.pop("samples")
            n_samples = res.pop("_n_samples")
            payload = {
                "results": {"HumanEval": res},
                "configs": {"HumanEval": {"task": "HumanEval"}},
                "n-samples": {"HumanEval": n_samples},
                "samples": {"HumanEval": samples},
                "config": {"batch_sizes": [1]},
            }
            handle_evaluation_output(payload, args, tracker, wandb_logger=None)
            jsonl_files = list(Path(tmpdir, "dummy").glob("samples_HumanEval_*.jsonl"))
            self.assertEqual(len(jsonl_files), 1)
            rows = [json.loads(line) for line in jsonl_files[0].read_text(encoding="utf-8").splitlines() if line]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["passed"], True)
            self.assertEqual(rows[1]["passed"], False)


if __name__ == "__main__":
    unittest.main()
