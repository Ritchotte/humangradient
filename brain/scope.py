"""Looking inside the real model with Gemma Scope 2.

Gemma Scope is a set of small networks from Google that split a layer's activity
into about 16,000 features. The math is one line, so I load the weights
myself instead of adding a library: activity @ w_enc + b_enc, and anything under
its threshold counts as off.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
import torch

from brain.interface import Features

if TYPE_CHECKING:
    from brain.gemma import GemmaBrain

REPO = "google/gemma-scope-2-1b-it"
REVISION = "b0fa29457c3601df0a70c48a15534c738d7c10e0"
FILE = "resid_post/layer_{layer}_width_16k_l0_medium/params.safetensors"
LAYERS = [13, 17]
LABELS = "https://www.neuronpedia.org/api/feature/gemma-3-1b-it/{layer}-gemmascope-2-res-16k/{id}"
DOTS_PER_LAYER = 1000


@dataclass
class Scope:
    w_enc: torch.Tensor  # model width x features
    b_enc: torch.Tensor
    threshold: torch.Tensor
    w_dec: torch.Tensor  # features x model width, the direction each one stands for

    def encode(self, activity: torch.Tensor) -> torch.Tensor:
        raw = activity @ self.w_enc + self.b_enc
        return torch.where(raw > self.threshold, raw, torch.zeros_like(raw))


def load_scopes(device: str) -> dict[int, Scope]:
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    scopes = {}
    for layer in LAYERS:
        file = hf_hub_download(REPO, FILE.format(layer=layer), revision=REVISION)
        weights = load_file(file, device=device)
        scopes[layer] = Scope(
            **{name: weights[name].float() for name in ("w_enc", "b_enc", "threshold", "w_dec")}
        )
    return scopes


def active_features(
    brain: "GemmaBrain", scopes: dict[int, Scope], texts: list[str], adapter: Path | None
) -> Features:
    """Average strength of every feature that's on for at least one question."""
    activity = brain.activations(texts, list(scopes), adapter)
    result: Features = {}
    for layer, scope in scopes.items():
        average = scope.encode(activity[layer]).mean(dim=0)
        for i in average.nonzero().flatten().tolist():
            result[layer, i] = average[i].item()
    return result


def label(layer: int, id: int) -> str:
    """Neuronpedia's label for a feature. Another AI wrote these, so they can be wrong."""
    try:
        reply = httpx.get(LABELS.format(layer=layer, id=id), timeout=20)
        reply.raise_for_status()
        explanations = reply.json().get("explanations") or []
        return explanations[0]["description"].strip()[:120]
    except (httpx.HTTPError, ValueError, KeyError, IndexError, AttributeError):
        return f"Feature {id}, no label"


def real_map(texts: list[str]) -> list[dict]:
    """Places for the features that are busiest on my questions. Similar ones sit together."""
    from sklearn.manifold import TSNE

    from brain.gemma import GemmaBrain

    brain = GemmaBrain()
    strengths = brain.features(texts)
    chosen = []
    for layer in LAYERS:
        busiest = sorted((f for f in strengths if f[0] == layer), key=lambda f: -strengths[f])
        chosen += busiest[:DOTS_PER_LAYER]
    directions = torch.stack([brain.scopes[layer].w_dec[i] for layer, i in chosen]).cpu().numpy()
    places = TSNE(n_components=3, metric="cosine", init="random", random_state=0).fit_transform(
        directions
    )
    places = places / abs(places).max()

    # Two thousand small requests. Saved as I go, so a dropped connection is fine.
    saved = Path("data/labels.json")
    labels = json.loads(saved.read_text("utf-8")) if saved.exists() else {}
    for layer, i in chosen:
        if f"{layer}/{i}" not in labels:
            labels[f"{layer}/{i}"] = label(layer, i)
            saved.write_text(json.dumps(labels), "utf-8")
            time.sleep(0.2)  # it's a free service, so go easy on it
    return [
        {
            "layer": layer,
            "id": i,
            **dict(zip("xyz", (round(float(v), 3) for v in place), strict=True)),
            "label": labels[f"{layer}/{i}"],
        }
        for (layer, i), place in zip(chosen, places, strict=True)
    ]
