"""Streaming ChatML validation and model-specific training-data preparation."""

import hashlib
import json
from pathlib import Path

import anyio

from modal_plane.config import UPLOAD_BYTES, UPLOAD_LINE_BYTES
from modal_plane.contracts import RequestError


# Preserve an optional leading system instruction and require complete
# user/assistant pairs. Forward only role and content to the trainer.
def parse_row(raw_line: bytes, line_number: int) -> dict:
    if len(raw_line) > UPLOAD_LINE_BYTES:
        raise RequestError(413, "line_too_large", "A JSONL row exceeds the line limit.", line=line_number)
    try:
        row = json.loads(raw_line.decode("utf-8"))
        messages = row.get("messages") if isinstance(row, dict) else None
        if not isinstance(messages, list) or not messages:
            raise ValueError
        roles = []
        for message in messages:
            if not isinstance(message, dict):
                raise ValueError
            role, content = message.get("role"), message.get("content")
            if not isinstance(content, str) or (role == "assistant" and not content.strip()):
                raise ValueError
            roles.append(role)
        dialogue = roles[1:] if roles[0] == "system" else roles
        if len(dialogue) < 2 or len(dialogue) % 2 or any(
            role != ("user" if index % 2 == 0 else "assistant")
            for index, role in enumerate(dialogue)
        ):
            raise ValueError
    except (ValueError, UnicodeError, RecursionError):
        raise RequestError(
            422, "invalid_jsonl_row", "Expected alternating user and assistant ChatML turns.",
            line=line_number,
        ) from None
    return {"messages": [{"role": message["role"], "content": message["content"]} for message in messages]}


# Hash the exact uploaded bytes while streaming them to disk. Keep only the
# unfinished row in memory so chunk boundaries do not change JSONL parsing.
async def stage_jsonl(chunks, path: Path) -> dict:
    rows = 0
    size = 0
    pending = bytearray()
    digest = hashlib.sha256()
    async with await anyio.open_file(path, "wb") as destination:
        async for chunk in chunks:
            size += len(chunk)
            if size > UPLOAD_BYTES:
                raise RequestError(413, "dataset_too_large", "The dataset exceeds the upload limit.")
            digest.update(chunk)
            await destination.write(chunk)
            offset = 0
            while offset < len(chunk):
                newline = chunk.find(b"\n", offset)
                end = len(chunk) if newline == -1 else newline
                if end - offset + len(pending) > UPLOAD_LINE_BYTES:
                    raise RequestError(413, "line_too_large", "A JSONL row exceeds the line limit.", line=rows + 1)
                pending.extend(chunk[offset:end])
                if newline == -1:
                    break
                parse_row(pending, rows + 1)
                rows += 1
                pending.clear()
                offset = newline + 1
        if pending:
            parse_row(pending, rows + 1)
            rows += 1
    if not rows:
        raise RequestError(422, "empty_dataset", "The dataset must contain at least one JSONL row.")
    return {"dataset_sha256": digest.hexdigest(), "row_count": rows, "size_bytes": size}


def prepare_training_data(source: Path, output: Path, holdout: Path, tokenizer, spec, expected_digest: str):
    """Validate the committed snapshot and keep the final row as a deterministic holdout."""
    digest = hashlib.sha256()
    row_count = token_count = 0
    # Delay writing a row until the next one has been validated. This leaves
    # the final example available as a deterministic holdout without rereading.
    previous = None
    previous_tokens = 0
    with source.open("rb") as rows, output.open("w", encoding="utf-8", newline="\n") as training:
        for raw_line in rows:
            row_count += 1
            digest.update(raw_line)
            row = parse_row(raw_line.rstrip(b"\n"), row_count)
            token_ids = tokenizer.apply_chat_template(
                row["messages"], tokenize=True, add_generation_prompt=False, return_dict=False,
            )
            if len(token_ids) > spec.max_training_tokens:
                raise RequestError(422, "row_token_limit", "A row exceeds the selected model's training limit.", line=row_count)
            if previous is not None:
                training.write(json.dumps(previous, ensure_ascii=False) + "\n")
                token_count += previous_tokens
            previous, previous_tokens = row, len(token_ids)

    if digest.hexdigest() != expected_digest:
        raise RequestError(422, "dataset_digest_mismatch", "The committed data does not match the requested digest.")
    if row_count < 11:
        raise RequestError(422, "insufficient_training_rows", "At least ten training rows and one holdout row are required.")
    holdout.write_text(json.dumps(previous, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"training_rows": row_count - 1, "holdout_rows": 1, "tokens_per_epoch": token_count}
