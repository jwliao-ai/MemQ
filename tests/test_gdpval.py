import json

import pandas as pd

from mrl_tg.configs.config import VPIConfig
from mrl_tg.gdpval_eval.dataset import validate_dataset, write_routing_manifest
from mrl_tg.prompts import (
    GDPVAL_Q_PACKET_INSTRUCTIONS,
    GDPVAL_Q_SYSTEM,
    gdpval_td_prompt,
)


def test_gdpval_validation_and_occupation_routing(tmp_path):
    root = tmp_path / "gdpval"
    (root / "data").mkdir(parents=True)
    rows = []
    for occupation in ("Occupation A", "Occupation B"):
        for index in range(5):
            task_id = f"{occupation[-1]}-{index}"
            reference = f"reference_files/{task_id}/input.txt"
            deliverable = f"deliverable_files/{task_id}/output.txt"
            for relative in (reference, deliverable):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("content")
            rows.append({
                "task_id": task_id,
                "sector": "Sector",
                "occupation": occupation,
                "prompt": "Do work\u2028with a source line separator" if index == 0 else "Do work",
                "reference_files": [reference],
                "deliverable_files": [deliverable],
                "rubric_json": json.dumps([{"score": 1, "criterion": "Correct"}]),
            })
    pd.DataFrame(rows).to_parquet(root / "data" / "train-00000-of-00001.parquet")

    report = validate_dataset(
        root,
        expected_tasks=10,
        expected_occupations=2,
        tasks_per_occupation=5,
    )
    manifest = write_routing_manifest(root, tmp_path / "routing.jsonl")
    records = [json.loads(line) for line in manifest.read_text().splitlines()]

    assert report["tasks"] == 10
    assert report["regions"] == 2
    assert report["tasks_per_region"] == {5: 2}
    assert {record["region_id"] for record in records} == {0, 1}
    assert len(manifest.read_text().splitlines()) == 10


def test_gdpval_vpi_prompt_is_artifact_specific_and_reward_blind():
    config = VPIConfig(
        enabled=True,
        textual_value_granularity="trajectory",
        textual_feedback_mode="gdpval_rubric",
        textual_critic_update_mode="direct_td_batch",
    )
    assert config.textual_feedback_mode == "gdpval_rubric"
    assert "artifact" in GDPVAL_Q_SYSTEM.lower()
    assert "medical" not in GDPVAL_Q_SYSTEM.lower()
    assert "rubric" not in GDPVAL_Q_PACKET_INSTRUCTIONS.lower()

    prompt = gdpval_td_prompt(
        "build workbook",
        "created answer.xlsx",
        "Q_TEXT: reward blind",
        {"local_proxy_score": None, "rubric_grades": [{"verdict": "unknown"}]},
    )
    assert "unknown verdicts as unavailable supervision" in prompt
    assert "inputs required by the forward criterion" in prompt
