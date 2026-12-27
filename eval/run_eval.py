# --- Imports ---
import argparse
import json
from pathlib import Path
import sys
import time

from dotenv import load_dotenv
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.ingest import get_vectorstore, ingest_directory
from app.rag_graph import retrieve_chunks


# --- Evaluation Runner ---
def run_evaluation(golden_path: Path, top_k: int = 3, do_ingest: bool = False) -> pd.DataFrame:
    if do_ingest:
        ingest_directory(ROOT_DIR / "sample_docs")

    vectorstore = get_vectorstore()
    existing = vectorstore.get()
    if not existing.get("ids"):
        raise RuntimeError(
            "ChromaDB collection is empty. Run `python -m app.ingest --dir ./sample_docs` "
            "or pass `--ingest` to eval/run_eval.py."
        )

    qa_pairs = json.loads(golden_path.read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = []

    for item in qa_pairs:
        start = time.perf_counter()
        docs = retrieve_chunks(item["question"], top_k=top_k)
        latency_ms = (time.perf_counter() - start) * 1000.0
        sources = [str(doc.metadata.get("source", "")) for doc in docs]
        hit = int(item["expected_source"] in sources)
        rows.append(
            {
                "id": item["id"],
                "expected_source": item["expected_source"],
                "retrieved_sources": ", ".join(sources),
                "hit_at_k": hit,
                "latency_ms": round(latency_ms, 2),
            }
        )

    df = pd.DataFrame(rows)
    hit_rate = float(np.mean(df["hit_at_k"].to_numpy()))
    avg_latency = float(np.mean(df["latency_ms"].to_numpy()))
    p95_latency = float(np.percentile(df["latency_ms"].to_numpy(), 95))

    print("\nMigraGuard Retrieval Evaluation")
    print(df.to_string(index=False))
    print("\nSummary Metrics")
    print(f"hit_rate@{top_k}: {hit_rate:.3f}")
    print(f"avg_latency_ms: {avg_latency:.2f}")
    print(f"p95_latency_ms: {p95_latency:.2f}")

    output_csv = golden_path.parent / "eval_results.csv"
    df.to_csv(output_csv, index=False)
    print(f"\nSaved per-question results to {output_csv}")
    return df


# --- CLI Entrypoint ---
def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Evaluate MigraGuard retrieval quality.")
    parser.add_argument("--golden", type=Path, default=Path(__file__).parent / "golden_qa.json")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--ingest", action="store_true")
    args = parser.parse_args()
    run_evaluation(golden_path=args.golden, top_k=args.top_k, do_ingest=args.ingest)


if __name__ == "__main__":
    main()
