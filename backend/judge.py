"""
3.1 spatial judge — sends frame + geometry stats to the model, gets structured JSON back.
Model: JUDGE_MODEL env var (default: claude-sonnet-4-6). Josh specified "3.1" = cheaper/flash tier.

When the frame is part of the precomputed inference set (see
backend/inference_context.py), we ALSO inject monocular depth percentiles +
SAM segment summaries into the prompt so the judge can ground spatial
claims in real geometry instead of guessing from the 2D image.
"""
import os, base64, json, pathlib
from llm_client import call_vlm_json

from inference_context import build_judge_payload

MODEL = os.getenv("JUDGE_MODEL", "claude-sonnet-4-6")

ONTOLOGY = [
    "worker", "scaffold", "guardrail", "handrail",
    "open_edge", "ladder", "material_stack", "blocked_path",
]

SYSTEM = """You are a construction site safety AI (OSHA CFR 29 1926 domain).
Given:
- A fisheye egocentric frame from a worker's bodycam
- 3D point cloud geometry stats for the same timestamp
- (When available) Monocular depth statistics from depth-anything-v2 — relative
  inverse-depth percentiles + per-quadrant means. Larger values = closer to
  the camera. Use these to ground "near" vs "far" claims rather than guessing
  from the 2D image alone.
- (When available) SAM segmentation summary — for each salient object: a
  bounding box + a list of depth percentiles.
Your job: classify this event (P/C/NC) and identify any spatial safety claims
or OSHA violations. Every spatial safety claim MUST cite a specific object, its
distance category (near/medium/far), and details/evidence from the depth stats.
Return JSON ONLY (no prose, no markdown fences). Schema:
{
  "pnc": "P|C|NC",
  "activity": "<short description of primary work seen>",
  "spatial_claims": [
    {
      "object": "<what>",
      "distance": "near|medium|far",
      "distance_meters": <float|null>,
      "details": "<how the object is oriented, block course layer, what it is next to>",
      "evidence": "<specific visual/depth cues supporting this claim>"
    }
  ],
  "confidence": <0.0-1.0>,
  "reasoning": "<2-3 sentences explaining your analysis>"
}

Ontology classes: """ + ", ".join(ONTOLOGY)


def _encode_image(frame_path: str) -> tuple[str, str]:
    data = pathlib.Path(frame_path).read_bytes()
    ext = pathlib.Path(frame_path).suffix.lower().lstrip(".")
    media_type = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png"}.get(ext, "image/jpeg")
    return base64.standard_b64encode(data).decode(), media_type


def judge_event(
    frame_path: str,
    geometry_stats: dict,
    event_id: str,
    timestamp_s: float,
) -> dict:
    b64, media_type = _encode_image(frame_path)

    # Optional: enrich with precomputed depth + SAM stats if this frame is in
    # the inference manifest. Falls back silently to the geometry-only flow
    # for live-uploaded frames that aren't part of the fixed set.
    inference_payload = build_judge_payload(frame_path)
    inference_block = ""
    if inference_payload is not None:
        inference_block = (
            "\n\nMonocular depth + SAM segmentation context:\n"
            + json.dumps(inference_payload, indent=2)
        )

    text_part = f"""Event: {event_id} @ {timestamp_s:.1f}s

Point cloud geometry stats:
{json.dumps(geometry_stats, indent=2)}{inference_block}

Classify this event and identify any spatial safety claims or OSHA violations.
Return the JSON schema exactly as specified."""

    result, provider = call_vlm_json(
        system_prompt=SYSTEM,
        image_blocks=[{"b64": b64, "media_type": media_type}],
        text_parts=[text_part],
        max_tokens=800,
    )

    result["event_id"] = event_id
    result["timestamp_s"] = timestamp_s
    result["frame_path"] = frame_path
    result["model"] = provider
    # Surface whether the spatial-grounding context was actually attached, so
    # downstream consumers (UI, ablations) can tell informed claims from
    # vision-only ones.
    result["used_inference_context"] = inference_payload is not None
    return result
