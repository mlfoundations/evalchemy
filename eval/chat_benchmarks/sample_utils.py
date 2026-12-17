import json
from typing import Any, Dict, List, Optional

from lm_eval.utils import handle_non_serializable, hash_string


def build_lm_eval_sample(
    doc_id: int,
    doc: Dict[str, Any],
    target: Any,
    prompt: str,
    resps: List[Any],
    filtered_resps: List[Any],
    metrics: Dict[str, Any],
    filter_name: str = "none",
    gen_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a sample dictionary compatible with lm-eval's EvaluationTracker."""
    doc_json = json.dumps(doc, indent=2, default=handle_non_serializable, ensure_ascii=False)
    target_str = str(target)
    sample = {
        "doc_id": doc_id,
        "doc": doc,
        "target": target_str,
        "arguments": [(prompt, gen_kwargs or {})],
        "resps": [resps],
        "filtered_resps": filtered_resps,
        "filter": filter_name,
        "metrics": list(metrics.keys()),
        "doc_hash": hash_string(doc_json),
        "prompt_hash": hash_string(str(prompt)),
        "target_hash": hash_string(target_str),
    }
    sample.update(metrics)
    return sample
