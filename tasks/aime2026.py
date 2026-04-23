import json
import os
from pathlib import Path

import pandas as pd
from tqdm import tqdm


DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "AIME2026"


def load_dataset(mode, data_limit=None):
    preferred_path = DATA_DIR / f"{mode}.parquet"
    fallback_path = DATA_DIR / "train.parquet"
    path = preferred_path if preferred_path.exists() else fallback_path
    data = pd.read_parquet(path)
    return data[:data_limit] if data_limit else data


def format_question(row):
    return {
        "type": "AIME2026",
        "Question": "You need to write python program to solve math problems:\n" + row["problem"],
        "Answer": row["answer"],
        "id": row["problem_idx"],
    }


def run(runner, evaluator, results_dir, mode, data_limit=None):
    dataset = load_dataset(mode, data_limit)
    result_path = os.path.join(results_dir, f"AIME2026_{mode}.jsonl")
    acc = 0

    with open(result_path, "w", encoding="utf-8") as fd:
        for _, row in tqdm(dataset.iterrows(), total=len(dataset)):
            task = format_question(row)
            final_ans = runner.run_reasoning(task)
            flag = evaluator.check_gsm8k(final_ans, task["Answer"])
            if flag:
                acc += 1
            record = {
                "id": task["id"],
                "pred": final_ans,
                "correct": flag,
            }
            fd.write(json.dumps(record, ensure_ascii=False) + "\n")
