"""Vision / figure understanding for extracted PDF images.

Uses the existing configured GenAI infrastructure: `gpt-4o-mini` through the
OpenAI-compatible API (`OPENAI_API_KEY`). This is intentionally separate
from the Groq text pipeline, since Groq is not configured for vision in
this project. If `OPENAI_API_KEY` is not set, or any call fails, this
module degrades gracefully:

- PDF processing / text-only RAG continues unaffected.
- No fake/placeholder figure descriptions are ever produced.
- Failures are only logged (in DEBUG_MODE); they never raise out of
  `describe_document_images`.

Descriptions are cached under `data/vision/<document_id>.json`, keyed by
the SHA-256 document id, so re-processing the same PDF bytes does not
re-call the vision model for images already described.
"""

import base64
import json
import os
from typing import Any, Dict, List, Tuple

from .scope import scoped
from .config import VISION_MODEL_NAME, VISION_ENV_VAR, VISION_CACHE_DIR, debug_log

_EXT_TO_MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def vision_available() -> bool:
    return bool(os.getenv(VISION_ENV_VAR))


def _cache_path(document_id: str) -> str:
    return os.path.join(scoped(VISION_CACHE_DIR), f"{document_id}.json")


def _load_cache(document_id: str) -> Dict[str, Any]:
    path = _cache_path(document_id)
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_cache(document_id: str, cache: Dict[str, Any]) -> None:
    os.makedirs(scoped(VISION_CACHE_DIR), exist_ok=True)
    with open(_cache_path(document_id), "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def _encode_image(image_path: str) -> Tuple[str, str]:
    ext = os.path.splitext(image_path)[1].lower()
    mime = _EXT_TO_MIME.get(ext, "image/png")
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return b64, mime


def _call_vision_model(client, image_path: str) -> str:
    b64, mime = _encode_image(image_path)
    response = client.chat.completions.create(
        model=VISION_MODEL_NAME,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Describe exactly what this figure/chart/graph shows: "
                            "the type of visualization, axes or categories, the "
                            "trend or key values visible, and any labeled data. "
                            "Be factual and concise (2-4 sentences). If the image "
                            "is not a meaningful chart or figure (e.g. a logo, "
                            "icon, or decorative graphic), say so briefly instead "
                            "of inventing a description."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{b64}"},
                    },
                ],
            }
        ],
        max_tokens=250,
    )
    return (response.choices[0].message.content or "").strip()


def describe_document_images(
    pages: List[dict],
    doc_meta: dict,
) -> List[Tuple[str, dict]]:
    """Describe every meaningful image extracted from a document's pages.

    Args:
        pages: The `pages` list returned by `parser.extract_text_and_images`
            (each item: {"page_num", "text", "images": [paths]}).
        doc_meta: Base document metadata from
            `metadata.build_document_metadata` (must include `document_id`,
            `document_name`).

    Returns:
        A list of (description_text, metadata) tuples — one per
        successfully described image — ready to be treated exactly like
        text chunks by the caller (embedded into Chroma + BM25 alongside
        the document's text chunks, so figures become retrievable).
        Returns [] if vision is unavailable or nothing could be described;
        never raises.
    """
    document_id = doc_meta.get("document_id")
    if not document_id:
        return []

    if not vision_available():
        debug_log("VISION", f"{VISION_ENV_VAR} not set; skipping figure understanding (text-only fallback).")
        return []

    try:
        from openai import OpenAI
    except Exception as e:
        debug_log("VISION", f"openai package unavailable ({e}); skipping figure understanding.")
        return []

    try:
        client = OpenAI()
    except Exception as e:
        debug_log("VISION", f"Failed to initialize vision client: {e}. Skipping figure understanding.")
        return []

    cache = _load_cache(document_id)
    cache_dirty = False
    results: List[Tuple[str, dict]] = []

    for page in pages:
        page_num = page.get("page_num")
        for image_path in page.get("images", []) or []:
            image_id = os.path.splitext(os.path.basename(image_path))[0]

            if image_id in cache:
                description = cache[image_id].get("description", "")
                debug_log("VISION", f"Cache hit for image {image_id}.")
            else:
                try:
                    description = _call_vision_model(client, image_path)
                except Exception as e:
                    debug_log("VISION", f"Failed to describe {image_path}: {e}. Continuing text-only for this image.")
                    continue
                cache[image_id] = {"description": description, "page_number": page_num}
                cache_dirty = True

            if not description:
                continue

            meta = {
                **doc_meta,
                "type": "image",
                "page_number": page_num,
                "image_id": image_id,
                "image_path": image_path,
                "chunk_id": f"{document_id}_img_{image_id}",
            }
            chunk_text = f"[Figure on page {page_num} of {doc_meta.get('document_name', 'document')}]: {description}"
            results.append((chunk_text, meta))

    if cache_dirty:
        _save_cache(document_id, cache)

    debug_log("VISION", f"Described {len(results)} figure(s) for document {document_id[:8]}.")
    return results
