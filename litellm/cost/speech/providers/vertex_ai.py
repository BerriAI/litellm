def vertex_speech_cost(model: str) -> float | None:
    from litellm.llms.vertex_ai.common_utils import get_vertex_ai_lyria_generation_cost

    return get_vertex_ai_lyria_generation_cost(model=model)
