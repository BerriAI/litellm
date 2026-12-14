from typing import Final

from litellm.types.fine_tuning_job import LiteLLMFineTuningJob

PROVIDER_JOB: Final = {
    "id": "ftjob-abc123",
    "object": "fine_tuning.job",
    "created_at": 1700000000,
    "fine_tuned_model": None,
    "finished_at": None,
    "hyperparameters": {"n_epochs": 3},
    "model": "gpt-4.1-nano",
    "organization_id": "org-test",
    "result_files": [],
    "status": "queued",
    "trained_tokens": None,
    "training_file": "file-train",
    "validation_file": None,
}


def test_an_empty_hidden_params_dict_stays_the_callers_dict() -> None:
    hidden_params: Final[dict[str, object]] = {}

    job: Final = LiteLLMFineTuningJob(**PROVIDER_JOB, _hidden_params=hidden_params)

    assert job.hidden_params is hidden_params
