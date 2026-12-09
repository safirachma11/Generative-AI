# 20.5 Automated Regression Testing
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass
class RegressionTestCase:
    id: str
    input: dict  # request payload
    expected: dict  # expected keys/values in response
    eval_fns: list[str]  # names of eval functions to run


class RegressionSuite:
    """
    Run a fixed set of test cases against the current app.
    Compare scores to a baseline to detect regressions.
    """

    def __init__(self, baseline_path: str = "baselines/eval_baseline.json"):
        self.baseline_path = Path(baseline_path)
        self._baseline = self._load_baseline()

    def _load_baseline(self) -> dict:
        if self.baseline_path.exists():
            return json.loads(self.baseline_path.read_text(encoding="utf-8"))
        return {}

    def save_baseline(self, results: dict) -> None:
        self.baseline_path.parent.mkdir(parents=True, exist_ok=True)
        self.baseline_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Baseline saved to {self.baseline_path}")

    def compare_to_baseline(
        self, current: dict, threshold: float = 0.05
    ) -> list[dict]:
        """
        Flag any metric that dropped by more than `threshold` vs baseline.
        Returns list of regressions.
        """
        regressions = []
        for metric, current_score in current.get("summary", {}).items():
            if metric == "n":
                continue
            baseline_score = self._baseline.get("summary", {}).get(metric)
            if baseline_score is None:
                continue
            drop = baseline_score - current_score
            if drop > threshold:
                regressions.append(
                    {
                        "metric": metric,
                        "baseline": baseline_score,
                        "current": current_score,
                        "drop": round(drop, 4),
                    }
                )
        return regressions


def _load_judge_module():
    judge_path = Path(__file__).with_name("20.4 LLM-as-Judge Evaluation.py")
    spec = importlib.util.spec_from_file_location("llm_judge_mod", judge_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {judge_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_regression_check(
    pipeline_fn: Callable[[str], dict],
    test_cases: list[dict],
    suite: RegressionSuite,
) -> bool:
    """
    Returns True if no regressions detected.
    Each test_case: {"question": str, "context": str, "ground_truth": str}
    """
    judge_mod = _load_judge_module()
    eval_cases = []
    for tc in test_cases:
        result = pipeline_fn(tc["question"])
        context = "\n\n".join(s["text"] for s in result.get("sources", []))
        eval_cases.append(
            judge_mod.RAGEvalCase(
                question=tc["question"],
                context=context or tc.get("context", ""),
                answer=result.get("answer", ""),
                ground_truth=tc["ground_truth"],
            )
        )
    current_results = judge_mod.run_eval_suite(eval_cases)
    regressions = suite.compare_to_baseline(current_results)
    if regressions:
        print("REGRESSIONS DETECTED:")
        for r in regressions:
            print(
                f"  {r['metric']}: {r['baseline']:.3f} -> {r['current']:.3f} (drop: {r['drop']:.3f})"
            )
        return False
    print(f"No regressions. Scores: {current_results['summary']}")
    return True


if __name__ == "__main__":
    suite = RegressionSuite(baseline_path="baselines/demo_baseline.json")
    baseline = {
        "summary": {
            "faithfulness": 0.92,
            "answer_relevance": 0.90,
            "hallucination": 0.95,
            "n": 5,
        }
    }
    suite.save_baseline(baseline)
    suite._baseline = baseline
    candidate = {
        "summary": {
            "faithfulness": 0.84,
            "answer_relevance": 0.89,
            "hallucination": 0.94,
            "n": 5,
        }
    }
    print("Detected regressions:", suite.compare_to_baseline(candidate))
