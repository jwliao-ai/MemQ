from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from mrl_tg.configs.config import MempConfig
from mrl_tg.providers.embedding import OpenAIEmbedder
from mrl_tg.region_analysis import analyze_regions


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze fixed VPI regions for LLB")
    parser.add_argument("--config", required=True)
    parser.add_argument("--candidates", default="4,6,8,10,12")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    config = MempConfig.from_yaml(args.config)
    data_path = Path(config.experiment.split_file)
    if not data_path.is_absolute():
        data_path = PROJECT_ROOT / data_path
    dataset = json.loads(data_path.read_text(encoding="utf-8"))
    task_ids = sorted(dataset, key=lambda value: str(value))
    queries = [
        str(dataset[task_id].get("instruction") or dataset[task_id].get("question") or "")
        for task_id in task_ids
    ]
    embedder = OpenAIEmbedder(
        api_key=config.embedding.api_key,
        base_url=config.embedding.base_url,
        model=config.embedding.model,
        max_text_len=config.embedding.max_text_len,
        max_token_len=config.embedding.max_token_len,
    )
    report = analyze_regions(
        embedder=embedder,
        queries=queries,
        task_ids=task_ids,
        candidates=[int(value) for value in args.candidates.split(",") if value.strip()],
        output_dir=args.output_dir,
        seed=int(config.experiment.random_seed or 42),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
