"""Token helpers shared by the scientific scripts."""

from __future__ import annotations

from typing import List, Sequence


DEFAULT_PAD_TOKEN = "<pad>"
DEFAULT_PAD_TOKEN_ID = 0
CLASS_TOKEN = "<cls>"


def is_padding_token(
    token: object,
    pad_token: str = DEFAULT_PAD_TOKEN,
) -> bool:
    """Return whether a token is padding using the tokenizer's exact token."""
    return isinstance(token, str) and token == pad_token


def content_token_indices(
    tokens: Sequence[object],
    *,
    token_ids: Sequence[int] | None = None,
    pad_token_id: int = DEFAULT_PAD_TOKEN_ID,
    pad_token: str = DEFAULT_PAD_TOKEN,
) -> List[int]:
    """Return content-token indices, excluding a leading class token."""
    start = 1 if tokens and tokens[0] == CLASS_TOKEN else 0
    if token_ids is None:
        return [
            index
            for index in range(start, len(tokens))
            if not is_padding_token(tokens[index], pad_token)
        ]
    if len(token_ids) != len(tokens):
        raise ValueError("token_ids and tokens must have the same length")
    return [
        index
        for index in range(start, len(tokens))
        if int(token_ids[index]) != pad_token_id
    ]


def content_token_count(
    tokens: Sequence[object],
    *,
    token_ids: Sequence[int] | None = None,
    pad_token_id: int = DEFAULT_PAD_TOKEN_ID,
    pad_token: str = DEFAULT_PAD_TOKEN,
) -> int:
    """Count non-padding tokens after the leading class token."""
    return len(
        content_token_indices(
            tokens,
            token_ids=token_ids,
            pad_token_id=pad_token_id,
            pad_token=pad_token,
        )
    )
