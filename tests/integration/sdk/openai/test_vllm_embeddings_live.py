# /// script
# requires-python = ">=3.11"
# dependencies = ["openai==3.49.0", "pytest==8.4.2"]
# ///
"""Live vLLM Embeddings checks through a loopback Praxis gateway."""

import math
import os
import sys

import pytest
from openai import BadRequestError, NotFoundError, OpenAI


@pytest.fixture(scope="module")
def client():
    if os.getenv("PRAXIS_LIVE_VLLM_EMBEDDINGS") != "1":
        pytest.skip("Set PRAXIS_LIVE_VLLM_EMBEDDINGS=1 to opt in")
    with OpenAI(
        base_url="http://127.0.0.1:8080/v1",
        api_key="local-test",
        max_retries=0,
        timeout=60,
    ) as sdk:
        yield sdk


def cosine_similarity(left, right):
    dot_product = math.fsum(a * b for a, b in zip(left, right, strict=True))
    return dot_product / (math.hypot(*left) * math.hypot(*right))


def test_embedding_batch(client):
    model = os.environ["EMBEDDING_MODEL"]
    inputs = ["A blue sky.", "A deep ocean."]
    batch = client.embeddings.create(model=model, input=inputs, encoding_format="float")
    assert batch.model == model
    assert [item.index for item in batch.data] == [0, 1]
    singles = [
        client.embeddings.create(model=model, input=text, encoding_format="float").data[0].embedding
        for text in inputs
    ]
    for embedding in [*singles, *(item.embedding for item in batch.data)]:
        assert len(embedding) == 768
        assert all(math.isfinite(value) for value in embedding)
        assert math.hypot(*embedding) > 0
    for index, item in enumerate(batch.data):
        # CPU inference can vary slightly with batch shape. Compare the whole
        # vector and verify it is closer to its own input than any other input.
        similarities = [cosine_similarity(item.embedding, single) for single in singles]
        assert similarities[index] >= 0.999
        assert all(
            similarities[index] > similarity
            for other_index, similarity in enumerate(similarities)
            if other_index != index
        )
    assert batch.usage.prompt_tokens > 0
    assert batch.usage.total_tokens == batch.usage.prompt_tokens


def test_embedding_batch_rejects_input_over_model_limit(client):
    model = os.environ["EMBEDDING_MODEL"]
    # The qualification server sets max_model_len=512. Token IDs keep the
    # oversized input independent of tokenization and fit in a small request.
    with pytest.raises(BadRequestError) as error:
        client.embeddings.create(model=model, input=[[100], [100] * 513])
    assert error.value.status_code == 400
    assert "512" in str(error.value)


def test_embedding_batch_accepts_32_inputs(client):
    model = os.environ["EMBEDDING_MODEL"]
    response = client.embeddings.create(model=model, input=["test"] * 32, encoding_format="float")
    assert [item.index for item in response.data] == list(range(32))
    assert all(len(item.embedding) == 768 for item in response.data)
    assert response.usage.prompt_tokens >= 32


def test_unknown_embedding_model(client):
    with pytest.raises(NotFoundError):
        client.embeddings.create(model="praxis-missing-embedding-model", input="hello")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
