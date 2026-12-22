from typing import List

from litellm import batch_completion

from .models import Evaluation


def get_gpt_responses(
    model: str,
    messages: List[List[dict]],
) -> List[Evaluation]:
    """Sends batch completion requests to GPT and returns the responses."""
    responses = batch_completion(
        model=model,
        messages=messages,
        response_format=Evaluation,
    )
    return responses
