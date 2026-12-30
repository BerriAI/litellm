from collections.abc import Iterator
from typing import Final

import pytest

import litellm
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.proxy.policy_engine.attachment_registry import AttachmentRegistry, get_attachment_registry
from litellm.proxy.policy_engine.policy_registry import PolicyRegistry, get_policy_registry
from litellm.rust_bridge.policy_engine import current_policy_engine
from litellm.types.proxy.policy_engine import (
    GuardrailPipeline,
    PipelineStep,
    Policy,
    PolicyAttachment,
    PolicyGuardrails,
    PolicyMatchContext,
)


@pytest.fixture
def registries() -> Iterator[tuple[PolicyRegistry, AttachmentRegistry]]:
    policy_registry: Final = get_policy_registry()
    attachment_registry: Final = get_attachment_registry()
    policy_registry.clear()
    attachment_registry.clear()
    yield policy_registry, attachment_registry
    policy_registry.clear()
    attachment_registry.clear()


def test_a_registry_change_is_resolved_with_the_new_policies(
    registries: tuple[PolicyRegistry, AttachmentRegistry],
) -> None:
    policy_registry, attachment_registry = registries
    policy_registry.add_policy("base", Policy(guardrails=PolicyGuardrails(add=["pii"])))
    attachment_registry.add_attachment(PolicyAttachment(policy="base", scope="*"))
    context: Final = PolicyMatchContext(model="gpt-4")

    first: Final = current_policy_engine()
    assert first.resolve(context).guardrails == ("pii",)
    assert current_policy_engine() is first
    policy_registry.add_policy("base", Policy(guardrails=PolicyGuardrails(add=["audit"])))
    assert current_policy_engine().resolve(context).guardrails == ("audit",)
    attachment_registry.clear()
    assert current_policy_engine().resolve(context).guardrails == ()


def test_pipelines_come_back_as_the_policy_objects_of_the_registry_or_version(
    registries: tuple[PolicyRegistry, AttachmentRegistry],
) -> None:
    policy_registry: Final = registries[0]
    pipeline: Final = GuardrailPipeline(mode="pre_call", steps=[PipelineStep(guardrail="judge")])
    version_pipeline: Final = GuardrailPipeline(mode="post_call", steps=[PipelineStep(guardrail="pii")])
    policy_registry.add_policy("base", Policy(pipeline=pipeline))
    policy_registry.add_policy("draft", Policy())
    policy_registry._policies_by_id = {"v1": ("draft", Policy(pipeline=version_pipeline))}  # pyright: ignore[reportPrivateUsage]  # no public setter for the version cache

    resolution: Final = current_policy_engine().resolve(PolicyMatchContext(model="gpt-4"), ("base",), ("v1",))

    assert resolution.pipelines == (("base", pipeline), ("draft", version_pipeline))
    assert resolution.pipelines[0][1] is pipeline
    assert resolution.pipeline_managed_guardrails == frozenset({"judge", "pii"})


def test_a_guardrail_initialized_after_the_engine_was_built_counts_on_the_next_request(
    registries: tuple[PolicyRegistry, AttachmentRegistry], monkeypatch: pytest.MonkeyPatch
) -> None:
    policy_registry, attachment_registry = registries
    for name, mode in (("default-output", "post_call"), ("team-input", "pre_call")):
        policy_registry.add_policy(
            name, Policy(pipeline=GuardrailPipeline(mode=mode, steps=[PipelineStep(guardrail=f"{name}-scan")]))
        )
    attachment_registry.add_attachment(PolicyAttachment(policy="default-output", scope="*", default=True))
    attachment_registry.add_attachment(PolicyAttachment(policy="team-input", scope="*"))
    output_scan: Final = CustomGuardrail(guardrail_name="default-output-scan", event_hook="post_call")
    input_scan: Final = CustomGuardrail(guardrail_name="team-input-scan", event_hook="pre_call")
    callbacks: Final[list[object]] = [output_scan]
    monkeypatch.setattr(litellm, "callbacks", callbacks)
    engine: Final = current_policy_engine()
    context: Final = PolicyMatchContext(model="gpt-4")

    assert engine.resolve(context).applied_policies == ("team-input",)
    callbacks.append(input_scan)
    assert current_policy_engine() is engine
    assert engine.resolve(context).applied_policies == ("default-output", "team-input")
