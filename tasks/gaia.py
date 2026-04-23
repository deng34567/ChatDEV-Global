import json
import math
import os
from typing import Any, Dict, List, Optional

from tqdm import tqdm

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import pyarrow.parquet as pq
except ImportError:
    pq = None


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if pd is not None:
        try:
            return pd.isna(value)
        except Exception:
            pass
    return isinstance(value, float) and math.isnan(value)


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _candidate_split_dirs(data_dir: str, mode: str) -> List[str]:
    root = os.path.abspath(data_dir)
    return [
        os.path.join(root, "2023", mode),
        os.path.join(root, mode),
    ]


def _load_split_records(split_dir: str, level: Optional[int]) -> List[Dict[str, Any]]:
    level_suffix = f".level{level}" if level in {1, 2, 3} else ""
    candidates = [
        os.path.join(split_dir, f"metadata{level_suffix}.parquet"),
        os.path.join(split_dir, f"metadata{level_suffix}.jsonl"),
        os.path.join(split_dir, "metadata.parquet"),
        os.path.join(split_dir, "metadata.jsonl"),
    ]

    metadata_path = next((path for path in candidates if os.path.exists(path)), None)
    if metadata_path is None:
        raise FileNotFoundError(
            "Could not find GAIA metadata under split dir '{}'. Checked: {}".format(
                split_dir, candidates
            )
        )

    if metadata_path.endswith(".parquet"):
        if pd is not None:
            records = pd.read_parquet(metadata_path).to_dict("records")
        elif pq is not None:
            records = pq.read_table(metadata_path).to_pylist()
        else:
            raise ImportError(
                "Found GAIA parquet metadata at '{}', but neither pandas nor pyarrow is installed. "
                "Install one of them or provide metadata.jsonl instead.".format(metadata_path)
            )
    else:
        records = _read_jsonl(metadata_path)

    if level in {1, 2, 3} and os.path.basename(metadata_path) in {"metadata.parquet", "metadata.jsonl"}:
        records = [row for row in records if str(row.get("Level")) == str(level)]

    return records


def load_dataset(mode: str, data_limit: Optional[int] = None, level: Optional[int] = 1, data_dir: str = "data/GAIA") -> List[Dict[str, Any]]:
    split_dir = next((path for path in _candidate_split_dirs(data_dir, mode) if os.path.isdir(path)), None)
    if split_dir is None:
        raise FileNotFoundError(
            "GAIA split directory not found under '{}'. Expected one of: {}".format(
                os.path.abspath(data_dir),
                _candidate_split_dirs(data_dir, mode),
            )
        )

    records = _load_split_records(split_dir, level)
    return records[:data_limit] if data_limit else records


def _resolve_attachment_path(row: Dict[str, Any], data_dir: str, mode: str) -> Optional[str]:
    dataset_root = os.path.abspath(data_dir)

    file_path = row.get("file_path")
    if not _is_missing(file_path):
        candidate = str(file_path).strip()
        if candidate:
            if os.path.isabs(candidate):
                return candidate if os.path.exists(candidate) else candidate
            absolute = os.path.abspath(os.path.join(dataset_root, candidate))
            return absolute

    file_name = row.get("file_name")
    if _is_missing(file_name):
        return None

    basename = str(file_name).strip()
    if not basename:
        return None

    candidates = [
        os.path.join(dataset_root, "2023", mode, basename),
        os.path.join(dataset_root, mode, basename),
        os.path.join(dataset_root, basename),
    ]
    existing = next((path for path in candidates if os.path.exists(path)), None)
    return os.path.abspath(existing or candidates[0])


def format_question(row: Dict[str, Any], mode: str, data_dir: str) -> Dict[str, Any]:
    question = str(row.get("Question", "")).strip()
    answer = row.get("Final answer")
    attachment_path = _resolve_attachment_path(row, data_dir, mode)

    prompt = (
        "You need to solve this GAIA benchmark task. Use tools when needed, and provide the final answer in the required concise format.\n"
        "Problem: "
        + question
    )
    if attachment_path:
        prompt += (
            "\nThis task includes a local attachment. Use the file-reading tool if that attachment is relevant."
            f"\nAttachment path: {attachment_path}"
        )

    task = {
        "type": "GAIA",
        "dataset_name": "GAIA",
        "dataset_mode": mode,
        "mode": mode,
        "Question": prompt,
        "Answer": None if _is_missing(answer) else str(answer),
        "id": row.get("task_id", row.get("id", "N/A")),
        "level": row.get("Level"),
    }
    if attachment_path:
        task["file_name"] = attachment_path
    return task


def run(runner, evaluator, results_dir, mode, data_limit=None, args=None):
    level = getattr(args, "level", 1) if args is not None else 1
    data_dir = getattr(args, "gaia_data_dir", "data/GAIA") if args is not None else "data/GAIA"

    dataset = load_dataset(mode, data_limit=data_limit, level=level, data_dir=data_dir)
    result_path = os.path.join(results_dir, f"GAIA_{mode}_level{level}.jsonl")
    correct_count = 0
    scored_count = 0

    with open(result_path, "w", encoding="utf-8") as fd:
        for row in tqdm(dataset, total=len(dataset)):
            task = format_question(row, mode=mode, data_dir=data_dir)
            # Keep the ground-truth answer in the runtime task so GraphReasoning.finalize()
            # can assign GAIA terminal reward and feed the recorder. Agent prompts only use
            # task["Question"], so this does not expose labels to the online agents.
            runtime_task = dict(task)
            final_ans = runner.run_reasoning(runtime_task)

            has_ground_truth = task["Answer"] not in (None, "")
            flag = evaluator.check_gaia(final_ans, task["Answer"]) if has_ground_truth else None
            if flag is not None:
                scored_count += 1
                if flag:
                    correct_count += 1

            record = {
                "id": task["id"],
                "level": task.get("level"),
                "pred": final_ans,
                "correct": flag,
            }
            if has_ground_truth:
                record["answer"] = task["Answer"]
            if "file_name" in task:
                record["file_name"] = task["file_name"]
            fd.write(json.dumps(record, ensure_ascii=False) + "\n")

    if scored_count > 0:
        print(
            "GAIA Accuracy (level {}): {}/{} = {}".format(
                level,
                correct_count,
                scored_count,
                correct_count / scored_count,
            )
        )
    else:
        print(
            "GAIA run complete (level {}). Processed {} samples. This split does not expose ground-truth answers, so no accuracy was computed.".format(
                level,
                len(dataset),
            )
        )
