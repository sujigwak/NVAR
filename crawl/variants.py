# run_uniprot_variants_sharded.py
import os
import time
import json
import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
import pandas as pd


# ----------------------------
# UniProt fetch with retry
# ----------------------------
def fetch_uniprot_json(
    accession: str,
    timeout_s: int = 20,
    max_retries: int = 8,
    backoff_cap_s: int = 120,
) -> Dict[str, Any]:
    """
    Fetch UniProt entry JSON with timeout + retry.
    - Retries on 429 and 5xx plus network exceptions.
    - Honors Retry-After header if provided.
    """
    url = f"https://rest.uniprot.org/uniprotkb/{accession}.json"
    last_err: Optional[Exception] = None

    for attempt in range(1, max_retries + 1):
        try:
            r = requests.get(url, timeout=timeout_s)

            if r.status_code == 200:
                return r.json()

            # Retryable HTTP codes
            if r.status_code in (429, 500, 502, 503, 504):
                retry_after = r.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    sleep_s = int(retry_after)
                else:
                    sleep_s = min(backoff_cap_s, 2 ** attempt)
                print(f"[{accession}] HTTP {r.status_code}. Retry in {sleep_s}s.", flush=True)
                time.sleep(sleep_s)
                continue

            # Non-retryable
            raise RuntimeError(f"Non-retryable HTTP {r.status_code}: {r.text[:200]}")

        except Exception as e:
            last_err = e
            sleep_s = min(backoff_cap_s, 2 ** attempt)
            print(f"[{accession}] Exception: {repr(e)}. Retry in {sleep_s}s.", flush=True)
            time.sleep(sleep_s)

    raise RuntimeError(f"Failed to fetch {accession} after {max_retries} retries. Last error: {repr(last_err)}")


# ----------------------------
# Variant extraction utilities
# ----------------------------
def is_natural_variant(feature: Dict[str, Any]) -> bool:
    t = (feature.get("type") or "").strip().lower()
    # UniProt sometimes uses 'VARIANT' or 'Natural variant' depending on output.
    return t in {"natural variant", "variant"}


def get_alt_values(feature: Dict[str, Any]) -> List[str]:
    alt_obj = feature.get("alternativeSequence")

    if isinstance(alt_obj, dict):
        alts = alt_obj.get("alternativeSequences")
        if isinstance(alts, list):
            return [a for a in alts if isinstance(a, str)]
        single = alt_obj.get("alternativeSequence")
        if isinstance(single, str):
            return [single]
        return []

    if isinstance(alt_obj, list):
        return [a for a in alt_obj if isinstance(a, str)]
    if isinstance(alt_obj, str):
        return [alt_obj]
    return []


def get_orig_value(
    feature: Dict[str, Any],
    s0: Optional[int],
    e0: Optional[int],
    canonical_seq: Optional[str],
) -> Optional[str]:
    alt_obj = feature.get("alternativeSequence")
    if isinstance(alt_obj, dict):
        for key in ("originalSequence", "wildType", "original", "reference"):
            v = alt_obj.get(key)
            if isinstance(v, str):
                return v
    for key in ("wildType", "original", "reference"):
        v = feature.get(key)
        if isinstance(v, str):
            return v
    if canonical_seq is not None and isinstance(s0, int) and isinstance(e0, int) and 0 <= s0 <= e0 <= len(canonical_seq):
        return canonical_seq[s0:e0]
    return None


def create_extended_variant_dataset(entry: Dict[str, Any]) -> pd.DataFrame:
    """
    Output columns (superset of your original):
    - protein_id
    - position_start, position_end
    - original residue, variated residue
    - original sequence, variated sequence
    - description, is_variated
    """
    seq = (entry.get("sequence") or {}).get("value")
    if not isinstance(seq, str) or not seq:
        return pd.DataFrame([])

    features = entry.get("features") or []
    rows: List[Dict[str, Any]] = []

    for ft in features:
        if not isinstance(ft, dict):
            continue
        if not is_natural_variant(ft):
            continue

        loc = ft.get("location") or {}
        start = (loc.get("start") or {}).get("value")
        end = (loc.get("end") or {}).get("value")
        desc = ft.get("description")

        if not isinstance(start, int) or not isinstance(end, int):
            continue

        # UniProt positions: 1-based inclusive. We'll convert to python slice:
        s = max(start - 1, 0)
        e = min(end, len(seq))  # end is inclusive in UniProt, but their JSON "end" typically matches 1-based inclusive.
                                # In your original code you used seq[:s] + alt + seq[e:] where e=min(end,len(seq)),
                                # which effectively treats end as 1-based inclusive. We'll keep that behavior.

        # Original
        original = get_orig_value(ft, s, e, seq)

        # Alternatives (one row per alt)
        alt_list = get_alt_values(ft)
        if not alt_list:
            continue

        for alt_raw in alt_list:
            alt_for_seq = "" if alt_raw in (None, "-", "") else alt_raw
            var_seq = seq[:s] + alt_for_seq + seq[e:]

            rows.append(
                {
                    "position_start": start,
                    "position_end": end,
                    "original residue": original,
                    "variated residue": alt_raw,
                    "original sequence": seq,
                    "variated sequence": var_seq,
                    "description": desc,
                    "is_variated": 1 if var_seq != seq else 0,
                }
            )

    return pd.DataFrame(rows)


# ----------------------------
# Atomic writing (robust to kill)
# ----------------------------
def atomic_write_parquet(df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    df.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, out_path)  # atomic on POSIX for same filesystem


def atomic_write_json(obj: Any, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp_path, out_path)


# ----------------------------
# Main sharded runner
# ----------------------------
def load_accessions(path: str) -> List[str]:
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accessions", required=True, help="Text file: one accession per line")
    ap.add_argument("--outdir", default="variants_per_protein", help="Output directory (per protein files)")
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--shard-id", type=int, required=True)
    ap.add_argument("--timeout", type=int, default=20)
    ap.add_argument("--max-retries", type=int, default=8)
    ap.add_argument("--min-sleep", type=float, default=0.0, help="Optional fixed sleep between requests")
    ap.add_argument("--fail-log", default="failed.tsv")
    ap.add_argument("--write-empty", action="store_true", help="Write empty parquet even if no variants (marks processed)")
    args = ap.parse_args()

    accs = load_accessions(args.accessions)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    fail_log = Path(args.fail_log)

    processed = 0
    skipped = 0
    failed = 0
    seen = 0

    for idx, acc in enumerate(accs):
        if idx % args.num_shards != args.shard_id:
            continue

        seen += 1
        out_path = outdir / f"{acc}.parquet"
        if out_path.exists():
            skipped += 1
            continue

        try:
            entry = fetch_uniprot_json(
                acc,
                timeout_s=args.timeout,
                max_retries=args.max_retries,
            )
            df = create_extended_variant_dataset(entry)
            df.insert(0, "protein_id", acc)

            if len(df) > 0 or args.write_empty:
                atomic_write_parquet(df, out_path)
            else:
                # If you don't write empty, then "no variants" proteins are not marked done
                # which makes resume ambiguous. So I'd recommend --write-empty for deterministic progress.
                pass

            processed += 1
            if args.min_sleep > 0:
                time.sleep(args.min_sleep)

            if processed % 200 == 0:
                print(
                    f"[shard {args.shard_id}] processed={processed}, skipped={skipped}, failed={failed}, seen={seen}",
                    flush=True,
                )

        except Exception as e:
            failed += 1
            with open(fail_log, "a") as f:
                f.write(f"{acc}\t{repr(e)}\n")
            continue

    print(
        f"[shard {args.shard_id}] DONE processed={processed}, skipped={skipped}, failed={failed}, seen={seen}",
        flush=True,
    )


if __name__ == "__main__":
    main()
