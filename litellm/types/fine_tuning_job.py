from typing import Final, Literal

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


def _as_json_object(value: object) -> dict[str, object] | None:  # mutable-ok: the caller's own dict is kept
    return value if isinstance(value, dict) else None


class LiteLLMFineTuningJob(FineTuningJob):
    _hidden_params: dict[str, object] = {}

    @property
    def hidden_params(self) -> dict[str, object]:  # mutable-ok: API requires mutation
        return self._hidden_params

    @hidden_params.setter
    def hidden_params(self, hidden_params: dict[str, object]) -> None:  # mutable-ok: API requires mutation
        self._hidden_params = hidden_params

    seed: int | None = None  # pyright: ignore[reportIncompatibleVariableOverride]  # providers other than OpenAI return no seed

    def __init__(self, **kwargs: object) -> None:
        error: Final = _as_json_object(kwargs.get("error"))
        every_error_field_is_unset: Final = error is not None and all(value is None for value in error.values())
        fields: Final = {**kwargs, "error": None} if every_error_field_is_unset else kwargs
        super().__init__(**fields)  # pyright: ignore[reportArgumentType]  # pydantic validates the caller's fields
        hidden_params: Final = _as_json_object(kwargs.get("_hidden_params"))
        self._hidden_params = {} if hidden_params is None else hidden_params


__all__ = [
    "FineTuningJobCreate",
    "Hyperparameters",
    "LiteLLMFineTuningJob",
    "LiteLLMFineTuningJobCreate",
]
