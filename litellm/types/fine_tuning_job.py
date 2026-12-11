from typing import Literal

from openai.types.fine_tuning.fine_tuning_job import FineTuningJob
from pydantic import ConfigDict

from litellm.types.llms.base import LiteLLMBaseModel


class Hyperparameters(LiteLLMBaseModel):
    batch_size: str | int | None = None  # "Number of examples in each batch."
    learning_rate_multiplier: str | float | None = None  # Scaling factor for the learning rate
    n_epochs: str | int | None = None  # "The number of epochs to train the model for"

    model_config = {"extra": "allow"}


class FineTuningJobCreate(LiteLLMBaseModel):
    """
    FineTuningJobCreate - Create a fine-tuning job

    Example Request
    ```
    {
        "model": "gpt-3.5-turbo",
        "training_file": "file-abc123",
        "hyperparameters": {
            "batch_size": "auto",
            "learning_rate_multiplier": 0.1,
            "n_epochs": 3
        },
        "suffix": "custom-model-name",
        "validation_file": "file-xyz789",
        "integrations": ["slack"],
        "seed": 42
    }
    ```
    """

    model: str  # "The name of the model to fine-tune."
    training_file: str  # "The ID of an uploaded file that contains training data."
    hyperparameters: Hyperparameters | None = None  # "The hyperparameters used for the fine-tuning job."
    suffix: str | None = None  # "A string of up to 18 characters that will be added to your fine-tuned model name."
    validation_file: str | None = None  # "The ID of an uploaded file that contains validation data."
    integrations: list[str] | None = None  # "A list of integrations to enable for your fine-tuning job."
    seed: int | None = None  # "The seed controls the reproducibility of the job."


class LiteLLMFineTuningJobCreate(FineTuningJobCreate):
    custom_llm_provider: Literal["openai", "azure", "vertex_ai"] | None = None

    model_config = ConfigDict(extra="allow")  # This allows the model to accept additional fields


class LiteLLMFineTuningJob(FineTuningJob):
    _hidden_params: dict = {}

    @property
    def hidden_params(self) -> dict[str, object]:  # mutable-ok: API requires mutation
        return self._hidden_params

    @hidden_params.setter
    def hidden_params(self, hidden_params: dict[str, object]) -> None:  # mutable-ok: API requires mutation
        self._hidden_params = hidden_params

    seed: int | None = None

    def __init__(self, **kwargs) -> None:
        if "error" in kwargs and kwargs["error"] is not None:
            # check if error is all None - if so, set error to None
            if all(value is None for value in kwargs["error"].values()):
                kwargs["error"] = None
        super().__init__(**kwargs)
        self._hidden_params = kwargs.get("_hidden_params", {})
