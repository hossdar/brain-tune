"""Streaming JSONL validation and preparation of supervised Dojo examples."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import anyio

from modal_plane.config import UPLOAD_BYTES, UPLOAD_LINE_BYTES
from modal_plane.contracts import (
    ConversationTrainingData, PromptCompletionTrainingData, RequestError, TrainingData,
)


# Keep numeric text and object member order intact for mapped JSON values.
# Whole-record training uses the original line and preserves its spelling.
@dataclass(frozen=True)
class _JsonNumber:
    text: str


@dataclass(frozen=True)
class _JsonObject:
    members: list[tuple[str, object]]


def _reject_non_json_constant(_value: str):
    raise ValueError("Non-JSON number")


def parse_jsonl_row(raw_line: bytes | bytearray, line_number: int) -> object:
    if len(raw_line) > UPLOAD_LINE_BYTES:
        raise RequestError(413, "line_too_large", "A JSONL row exceeds the line limit.", line=line_number)
    try:
        return json.loads(
            raw_line.decode("utf-8"), parse_int=_JsonNumber, parse_float=_JsonNumber,
            object_pairs_hook=_JsonObject, parse_constant=_reject_non_json_constant,
        )
    except (ValueError, RecursionError):
        raise RequestError(
            422, "invalid_jsonl_row", "Each line must contain one valid UTF-8 JSON value.",
            line=line_number,
        ) from None


def _at_pointer(value: object, pointer: str) -> object:
    for part in pointer.split("/")[1:]:
        key = part.replace("~1", "/").replace("~0", "~")
        if isinstance(value, _JsonObject):
            matches = [member for name, member in value.members if name == key]
            if len(matches) != 1:
                raise LookupError
            value = matches[0]
        elif isinstance(value, list) and re.fullmatch(r"0|[1-9][0-9]*", key):
            value = value[int(key)]
        else:
            raise LookupError
    return value


def _json_text(value: object) -> str:
    if isinstance(value, _JsonNumber):
        return value.text
    if isinstance(value, _JsonObject):
        members = (json.dumps(name) + ":" + _json_text(item) for name, item in value.members)
        return "{" + ",".join(members) + "}"
    if isinstance(value, list):
        return "[" + ",".join(_json_text(item) for item in value) + "]"
    return json.dumps(value)


def _training_text(value: object) -> str:
    return value if isinstance(value, str) else _json_text(value)


# Preserve the ordered turns for existing conversation jobs and send only
# the role and content fields to Dojo.
def _conversation_messages(value: object) -> list[dict[str, str]]:
    if not isinstance(value, list) or not value:
        raise ValueError
    messages = []
    for message in value:
        role = _at_pointer(message, "/role")
        content = _at_pointer(message, "/content")
        if not isinstance(role, str) or not isinstance(content, str):
            raise ValueError
        if role == "assistant" and not content.strip():
            raise ValueError
        messages.append({"role": role, "content": content})
    dialogue = messages[1:] if messages[0]["role"] == "system" else messages
    if len(dialogue) < 2 or len(dialogue) % 2 or any(
        message["role"] != ("user" if index % 2 == 0 else "assistant")
        for index, message in enumerate(dialogue)
    ):
        raise ValueError
    return messages


def _prepare_row(raw_line: bytes, line_number: int, training_data: TrainingData) -> dict:
    value = parse_jsonl_row(raw_line, line_number)
    try:
        if isinstance(training_data, ConversationTrainingData):
            messages = _conversation_messages(_at_pointer(value, training_data.messages_path))
        else:
            if isinstance(training_data, PromptCompletionTrainingData):
                prompt = _training_text(_at_pointer(value, training_data.prompt_path))
                completion = _training_text(_at_pointer(value, training_data.completion_path))
            else:
                prompt, completion = training_data.prompt, raw_line.decode("utf-8")
            if not completion.strip():
                raise ValueError
            messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": completion}]
        for message in messages:
            message["content"].encode("utf-8")
    except (LookupError, ValueError, RecursionError):
        raise RequestError(
            422, "invalid_training_row", "The row does not match the selected training mode or field mapping.",
            line=line_number,
        ) from None
    return {"messages": messages}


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
                parse_jsonl_row(pending, rows + 1)
                rows += 1
                pending.clear()
                offset = newline + 1
        if pending:
            parse_jsonl_row(pending, rows + 1)
            rows += 1
    if not rows:
        raise RequestError(422, "empty_dataset", "The dataset must contain at least one JSONL row.")
    return {"dataset_sha256": digest.hexdigest(), "row_count": rows, "size_bytes": size}


def prepare_training_data(
    source: Path, output: Path, holdout: Path, tokenizer, spec, expected_digest: str,
    *, training_data: TrainingData | None = None,
):
    """Validate the committed snapshot and keep the final row as a deterministic holdout."""
    digest = hashlib.sha256()
    row_count = token_count = 0
    if training_data is None:
        training_data = ConversationTrainingData()
    # Delay writing a row until the next one has been validated. This leaves
    # the final example available as a deterministic holdout without rereading.
    previous = None
    previous_tokens = 0
    with source.open("rb") as rows, output.open("w", encoding="utf-8", newline="\n") as training:
        for raw_line in rows:
            row_count += 1
            digest.update(raw_line)
            record = raw_line[:-2] if raw_line.endswith(b"\r\n") else raw_line.removesuffix(b"\n")
            row = _prepare_row(record, row_count, training_data)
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
