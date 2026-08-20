from memq.run.healthbench_retry import run_until_complete


def test_task_retry_retries_only_incomplete_items_and_preserves_order():
    calls = {"a": 0, "b": 0, "c": 0}
    sleeps = []

    def work(item):
        calls[item] += 1
        if item == "b" and calls[item] == 1:
            raise ValueError("malformed JSON")
        return {"id": item, "complete": True}

    results = run_until_complete(
        work,
        ["a", "b", "c"],
        workers=3,
        is_complete=lambda item: bool(item.get("complete")),
        item_id=str,
        label="test grader",
        retry_delay_seconds=30.0,
        sleep_fn=sleeps.append,
    )

    assert [item["id"] for item in results] == ["a", "b", "c"]
    assert calls == {"a": 1, "b": 2, "c": 1}
    assert sleeps == [30.0]


def test_task_retry_retries_handler_result_marked_incomplete():
    calls = 0
    sleeps = []

    def work(_):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("temporary gateway failure")
        return {"complete": True}

    results = run_until_complete(
        work,
        ["task"],
        workers=1,
        is_complete=lambda item: bool(item.get("complete")),
        item_id=str,
        label="test actor",
        error_handler=lambda _, error: {"complete": False, "error": str(error)},
        sleep_fn=sleeps.append,
    )

    assert results == [{"complete": True}]
    assert calls == 2
    assert sleeps == [30.0]
