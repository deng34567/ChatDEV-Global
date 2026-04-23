import argparse
import json
import os
import sys

from utils.runtime_config import apply_runtime_env_overrides, load_global_config


def main():
    parser = argparse.ArgumentParser(description="Run benchmark tasks")
    parser.add_argument("task", choices=["MMLU-Pro", "gsm-hard", "SRDD", "CW", "GAIA", "AIME2026"])
    parser.add_argument("mode", choices=["validation", "test"])
    parser.add_argument("--level", type=int, default=1)
    parser.add_argument("--index", type=int, default=-1)
    parser.add_argument("--data_limit", type=int, default=1)
    parser.add_argument("--personas", type=str, default="personas/personas.jsonl")
    parser.add_argument("--gaia_data_dir", type=str, default="data/GAIA")
    parser.add_argument("--model_path", type=str, default="")
    parser.add_argument("--openai_base_url", type=str, default="")
    parser.add_argument("--openai_api_key", type=str, default="")
    parser.add_argument("--agent_model_path", type=str, default="")
    parser.add_argument("--agent_openai_base_url", type=str, default="")
    parser.add_argument("--agent_openai_api_key", type=str, default="")
    parser.add_argument("--selector_model_path", type=str, default="")
    parser.add_argument("--selector_openai_base_url", type=str, default="")
    parser.add_argument("--selector_openai_api_key", type=str, default="")

    args = parser.parse_args()
    args.data_limit_explicit = any(arg == "--data_limit" or arg.startswith("--data_limit=") for arg in sys.argv[1:])
    apply_runtime_env_overrides(args)

    from tasks import aime2026, creative_writing, gaia, gsm_hard, mmlu_pro, srdd
    from tasks.evaluator import BenchmarkEvaluator
    from tasks.runner import BenchmarkRunner

    # load global config
    global_config = load_global_config()

    runner = BenchmarkRunner(args.personas, global_config)
    evaluator = BenchmarkEvaluator()

    results_dir = os.path.join(os.getcwd(), "results", f"{args.task}_{args.mode}")
    os.makedirs(results_dir, exist_ok=True)

    # change policy.json
    config_path = "config/policy.json"
    with open(config_path, 'r') as f:
        config = json.load(f)

    config["dataset_name"] = args.task
    config["dataset_mode"] = args.mode
    config['paths']["checkpoint_path"] = f"checkpoint/{args.task}_{args.mode}"
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=4)

    task_map = {
        "MMLU-Pro": mmlu_pro.run,
        "gsm-hard": gsm_hard.run,
        "SRDD": srdd.run,
        "CW": creative_writing.run,
        "GAIA": gaia.run,
        "AIME2026": aime2026.run,
    }

    if args.task in task_map:
        if args.task == "GAIA":
            task_map[args.task](
                runner,
                evaluator,
                results_dir,
                args.mode,
                args.data_limit,
                args=args,
            )
        else:
            task_map[args.task](runner, evaluator, results_dir, args.mode, args.data_limit)
    else:
        print(f"Unknown task: {args.task}")

if __name__ == "__main__":
    main()
