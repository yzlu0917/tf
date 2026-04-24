from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _load_texts(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise SystemExit(f"expected a JSON list: {path}")
    texts: list[str] = []
    for row in data:
        if isinstance(row, dict) and "text" in row:
            texts.append(str(row["text"]))
        else:
            texts.append(str(row))
    return texts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_json", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument(
        "--embedding_model_path",
        type=str,
        required=True,
        help="SentenceTransformers model path (e.g. models/Qwen3-Embedding-0.6B).",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--k", type=int, default=32, help="Number of clusters / consolidated experiences to keep.")
    args = parser.parse_args()

    in_path = Path(args.in_json)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    texts = _load_texts(in_path)
    if not texts:
        raise SystemExit(f"no experiences found in {in_path}")

    k = int(args.k)
    if k <= 0:
        raise SystemExit("--k must be >0")
    k = min(k, len(texts))

    # Lazy import so the script can be imported without heavy deps.
    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import KMeans

    model = SentenceTransformer(str(args.embedding_model_path), device=str(args.device))
    emb = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    emb = np.asarray(emb, dtype=np.float32)

    km = KMeans(n_clusters=k, random_state=int(args.seed), n_init="auto")
    labels = km.fit_predict(emb)
    centers = np.asarray(km.cluster_centers_, dtype=np.float32)

    reps: list[int] = []
    rep_rows: list[dict] = []
    for c in range(k):
        idxs = np.where(labels == c)[0]
        if idxs.size == 0:
            continue
        center = centers[c]
        # emb are normalized; cosine similarity is dot product. Center isn't necessarily normalized.
        sims = emb[idxs] @ center
        rep = int(idxs[int(np.argmax(sims))])
        reps.append(rep)

    # Deterministic ordering: larger clusters first, then by source index.
    cluster_sizes = np.bincount(labels, minlength=k).astype(int)
    reps = sorted(reps, key=lambda i: (-int(cluster_sizes[int(labels[i])]), int(i)))

    for rep in reps:
        rep_rows.append(
            {
                "text": texts[rep],
                "source_idx": int(rep),
                "cluster": int(labels[rep]),
                "cluster_size": int(cluster_sizes[int(labels[rep])]),
            }
        )

    out_path.write_text(json.dumps(rep_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"in": str(in_path), "out": str(out_path), "k": k, "n_in": len(texts), "n_out": len(rep_rows)}))


if __name__ == "__main__":
    main()

