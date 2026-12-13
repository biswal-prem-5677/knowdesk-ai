from evaluation.run_eval import run


def test_ask_your_data_meets_accuracy_bar():
    r = run(write=False)
    failures = r["details"][~r["details"]["pass"]]
    assert r["accuracy"] >= 0.95 and r["ungrounded_answers"] == 0, failures.to_string()
