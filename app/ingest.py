"""Ingest: raw DynamoDB-export record -> (Generation, [Song, ...]) tuple."""

from __future__ import annotations

import uuid
from typing import Any

from app.dynamo import first_str, unwrap
from app.embeddings import embed, pick_embedding_text
from app.models import Generation, Song


def _bpm(technical: dict | None) -> int | None:
    if not technical:
        return None
    raw = technical.get("bpm")
    if raw is None:
        return None
    try:
        return int(float(raw))
    except (TypeError, ValueError):
        return None


def _str_or_none(v: Any) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    return s or None


def record_to_rows(raw: dict) -> tuple[Generation, list[Song]]:
    """Parse one raw export record and return a Generation + its Song children.

    The input shape is DynamoDB-wrapped. We fully unwrap `search_metadata` up
    front and then read out of the flat dict.
    """
    gen_id = uuid.UUID(raw["id"])

    sm = unwrap(raw.get("search_metadata")) or {}

    technical = sm.get("technical") or {}
    core = sm.get("core_attributes") or {}
    genre = (core.get("genre") or {})
    mood = (core.get("mood") or {})
    vocals = (core.get("vocals") or {})

    acoustic_prompt_descriptive = _str_or_none(sm.get("acoustic_prompt_descriptive"))
    acoustic_prompt = _str_or_none(sm.get("acoustic_prompt"))
    prompt_sm = _str_or_none(sm.get("prompt"))

    # Prefer the explicit top-level prompt from the record; fall back to the one
    # embedded in search_metadata.
    prompt = _str_or_none(raw.get("prompt")) or prompt_sm

    title = _str_or_none(raw.get("title"))
    lyrics = _str_or_none(raw.get("lyrics"))

    all_tags_raw = sm.get("all_tags") or []
    # unwrap already flattened this to a list[str].
    all_tags = [t for t in all_tags_raw if isinstance(t, str) and t]

    gen = Generation(
        id=gen_id,
        title=title,
        prompt=prompt,
        lyrics=lyrics,
        acoustic_prompt=acoustic_prompt,
        acoustic_prompt_descriptive=acoustic_prompt_descriptive,
        bpm=_bpm(technical),
        key=_str_or_none(technical.get("key")),
        primary_genre=_str_or_none(genre.get("primary_genre")),
        primary_mood=_str_or_none(mood.get("primary_mood")),
        vocal_gender=first_str(vocals.get("vocal_gender")),
        all_tags=all_tags,
        search_metadata=sm,  # raw unwrapped blob, for debugging / future features
    )

    songs: list[Song] = []
    for idx in (1, 2):
        path = _str_or_none(raw.get(f"conversion_path_{idx}"))
        if not path:
            continue
        sounds = _str_or_none(raw.get(f"sounds_{idx}"))
        lyrics_n = _str_or_none(raw.get(f"lyrics_{idx}"))

        embed_text, embed_source = pick_embedding_text(
            acoustic_prompt_descriptive=acoustic_prompt_descriptive,
            sounds=sounds,
            prompt=prompt,
            title=title,
        )
        vec = embed(embed_text)

        song = Song(
            id=uuid.uuid4(),
            generation_id=gen_id,
            variant_index=idx,
            conversion_path=path,
            sounds=sounds,
            lyrics=lyrics_n,
            # denormalized for the FTS generated column
            title=title,
            acoustic_prompt_descriptive=acoustic_prompt_descriptive,
            prompt=prompt,
            embedding=vec,
            embedding_source=embed_source,
        )
        songs.append(song)

    return gen, songs
