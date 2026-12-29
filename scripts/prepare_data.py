"""Download, clean, embed, and freeze the authoritative Enron benchmark snapshots.

Outputs (gitignored under .local_data/):
  .local_data/raw/enron_mail_20150507.tar.gz
  .local_data/benchmarks/enron_3k/
    docs.jsonl
    vectors.npy                (float32, L2-normalized, shape (3000, 384))
    queries_semantic.json      (200 Holdout queries, shared across 3k/30k)
    queries_semantic_vec.npy   (float32, L2-normalized, shape (200, 384))
    gt_semantic.npy            (int64, Exact IndexFlatL2 Top-10 doc_ids)
    gt_semantic_scores.npy     (float32, cosine = 1 - d_L2^2 / 2)
    queries_keyword.json       (30 exact/id-code/metadata queries with rule GT)
    queries_keyword_vec.npy    (float32, L2-normalized, shape (30, 384))
  .local_data/benchmarks/enron_30k/
    (same schema, N=30000)

Tracked manifest:
  outputs/baselines/data_manifest.json
"""

from __future__ import annotations

import argparse
import email
import email.policy
import email.utils
import hashlib
import json
import re
import tarfile
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

SOURCE_URL = "https://www.cs.cmu.edu/~enron/enron_mail_20150507.tar.gz"
SOURCE_VERSION = "enron_mail_20150507"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
EMBED_DIM = 384
SEED = 42
MIN_BODY_CHARS = 30
MAX_BODY_CHARS = 1500
HOLDOUT_POOL_SIZE = 500
NUM_SEMANTIC_QUERIES = 200
NUM_KEYWORD_QUERIES = 30
N_3K = 3000
N_30K = 30000

ID_CODE_RE = re.compile(r"\b(?:[A-Z]{2,}-\d+|\d{4,}|[A-Z0-9]{2,}\d+[A-Z0-9-]*)\b")
WS_RE = re.compile(r"[ \t\r\f\v]+")
MULTI_NL_RE = re.compile(r"\n{3,}")
QUOTED_FWD_RE = re.compile(
    r"(?m)^(?:-{2,}\s*(?:Original Message|Forwarded by).*|From:\s+.+\nSent:\s+.+)$"
)
# Exclude plain calendar years 1990..2005 when picking informative ID/code tokens
YEAR_RE = re.compile(r"^(?:199\d|200[0-5])$")
# Clean alphanumeric-ish token for rare term extraction
RARE_TERM_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_-]{5,18}\b")

COMMON_STOPWORDS = {
    "message", "subject", "please", "thanks", "attached", "forward", "forwarded",
    "original", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
    "sunday", "january", "february", "august", "september", "october", "november",
    "december", "information", "meeting", "should", "would", "could", "there",
    "their", "about", "which", "these", "those", "because", "through", "before",
    "after", "between", "under", "again", "further", "while", "where", "other",
    "email", "enron", "company", "agreement", "contract", "following", "questions",
    "question", "review", "update", "report", "market", "markets", "energy", "power",
    "trading", "price", "prices", "number", "office", "phone", "today", "tomorrow",
    "yesterday", "looking", "getting", "having", "making", "trying", "going",
    "wanted", "needed", "called", "received", "sending", "working", "discuss",
    "discussion", "schedule", "scheduled", "available", "contact", "change",
    "changes", "confirm", "confirmed", "request", "requested", "comments", "comment",
    "issues", "issue", "process", "system", "access", "group", "business", "global",
    "houston", "texas", "california", "services", "service", "management", "manager",
    "director", "president", "legal", "final", "draft", "version", "copy", "copies",
    "credit", "financial", "account", "accounts", "monthly", "weekly", "daily",
    "annual", "project", "support", "team", "members", "person", "people", "anyone",
    "everyone", "someone", "something", "nothing", "anything", "within", "without",
    "during", "against", "around", "however", "therefore", "although", "whether",
    "already", "always", "really", "actually", "probably", "currently", "recently",
    "directly", "additional", "regarding", "concerning", "according", "including",
    "following", "based", "related", "potential", "proposed", "existing", "current",
    "another", "several", "different", "important", "general", "specific", "certain",
    "provided", "provide", "include", "included", "includes", "required", "require",
    "think", "know", "need", "want", "like", "just", "also", "very", "well", "good",
    "great", "best", "time", "week", "month", "year", "days", "back", "here", "from",
    "this", "that", "with", "have", "will", "your", "been", "into", "more", "some",
    "what", "when", "they", "were", "only", "over", "such", "make", "made", "take",
}


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def download_with_progress(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    t0 = time.time()
    print(f"[download] {url} -> {dest}", flush=True)
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        got = 0
        last_log = 0.0
        while True:
            buf = resp.read(1 << 20)
            if not buf:
                break
            out.write(buf)
            got += len(buf)
            now = time.time()
            if now - last_log >= 5.0 or (total and got >= total):
                mb = got / (1024 * 1024)
                tot_mb = total / (1024 * 1024) if total else 0
                pct = (got / total * 100) if total else 0
                rate = mb / max(now - t0, 1e-6)
                print(
                    f"  {mb:.1f} / {tot_mb:.1f} MB ({pct:.1f}%) @ {rate:.2f} MB/s",
                    flush=True,
                )
                last_log = now
    tmp.replace(dest)
    print(f"[download] done in {time.time() - t0:.1f}s", flush=True)


def clean_whitespace(text: str) -> str:
    text = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = WS_RE.sub(" ", text)
    lines = [ln.strip() for ln in text.split("\n")]
    text = "\n".join(lines)
    text = MULTI_NL_RE.sub("\n\n", text)
    return text.strip()


def extract_body(msg: email.message.Message) -> str:
    if msg.is_multipart():
        parts = []
        for part in msg.walk():
            if part.get_content_type() == "text/plain":
                payload = part.get_payload(decode=True)
                if payload:
                    charset = part.get_content_charset() or "utf-8"
                    parts.append(payload.decode(charset, errors="replace"))
        body = "\n\n".join(parts)
    else:
        payload = msg.get_payload(decode=True)
        if isinstance(payload, (bytes, bytearray)):
            charset = msg.get_content_charset() or "utf-8"
            body = payload.decode(charset, errors="replace")
        else:
            body = str(payload or "")
    body = clean_whitespace(body)
    return body


def parse_iso_date(raw_date: str | None) -> str:
    if not raw_date:
        return ""
    try:
        dt = email.utils.parsedate_to_datetime(raw_date)
        return dt.strftime("%Y-%m-%d")
    except Exception:
        return ""


def parse_enron_tarball(tar_path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    t0 = time.time()
    parser = email.parser.BytesParser(policy=email.policy.compat32)
    records: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    stats = {
        "raw_total_files": 0,
        "dropped_parse_error": 0,
        "dropped_short_body": 0,
        "dropped_duplicate": 0,
    }

    print(f"[parse] streaming {tar_path} ...", flush=True)
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            stats["raw_total_files"] += 1
            if stats["raw_total_files"] % 100000 == 0:
                print(
                    f"  scanned={stats['raw_total_files']:,} kept={len(records):,} "
                    f"({time.time() - t0:.1f}s)",
                    flush=True,
                )
            fobj = tf.extractfile(member)
            if fobj is None:
                stats["dropped_parse_error"] += 1
                continue
            try:
                raw_bytes = fobj.read()
                msg = parser.parsebytes(raw_bytes)
                subject = clean_whitespace(str(msg.get("Subject") or ""))
                sender = clean_whitespace(str(msg.get("From") or ""))
                date_iso = parse_iso_date(msg.get("Date"))
                body = extract_body(msg)
            except Exception:
                stats["dropped_parse_error"] += 1
                continue

            if len(body) < MIN_BODY_CHARS:
                stats["dropped_short_body"] += 1
                continue

            body_trunc = body[:MAX_BODY_CHARS]
            dedup_key = (subject.lower(), body_trunc[:200])
            if dedup_key in seen_keys:
                stats["dropped_duplicate"] += 1
                continue
            seen_keys.add(dedup_key)

            text_for_embed = f"Subject: {subject}\n\n{body_trunc}" if subject else body_trunc
            records.append(
                {
                    "source_path": member.name,
                    "sender": sender,
                    "date": date_iso,
                    "subject": subject,
                    "body": body_trunc,
                    "text_for_embed": text_for_embed,
                }
            )

    records.sort(key=lambda r: r["source_path"])
    stats["after_dedup_count"] = len(records)
    stats["parse_elapsed_s"] = round(time.time() - t0, 2)
    print(f"[parse] done: {json.dumps(stats)}", flush=True)
    return records, stats


def first_paragraph(body: str) -> str:
    # Prefer text before quoted/forwarded blocks if non-trivial
    m = QUOTED_FWD_RE.search(body)
    head = body[: m.start()].strip() if m and m.start() >= 40 else body
    paras = [p.strip() for p in head.split("\n\n") if len(p.strip()) >= 20]
    return paras[0] if paras else head


def embed_texts(texts: list[str], batch_size: int = 256) -> tuple[np.ndarray, float, float]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[embed] loading {EMBED_MODEL} on {device} ...", flush=True)
    model = SentenceTransformer(EMBED_MODEL, device=device)
    if device == "cuda":
        model.half()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.time()
    vecs = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    elapsed = time.time() - t0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024 * 1024))
        if device == "cuda"
        else 0.0
    )
    vecs = np.ascontiguousarray(vecs, dtype=np.float32)
    faiss.normalize_L2(vecs)
    norms = np.linalg.norm(vecs, axis=1)
    print(
        f"[embed] n={len(texts):,} dim={vecs.shape[1]} dt={elapsed:.2f}s "
        f"({len(texts)/max(elapsed,1e-6):.1f} docs/s) "
        f"peak_vram={peak_vram_mb:.1f} MB "
        f"norm=[{norms.min():.6f}, {norms.max():.6f}]",
        flush=True,
    )
    return vecs, elapsed, peak_vram_mb


def compute_exact_gt(
    xb: np.ndarray, xq: np.ndarray, k: int = 10
) -> tuple[np.ndarray, np.ndarray]:
    index = faiss.IndexFlatL2(xb.shape[1])
    index.add(xb)
    d2, idx = index.search(xq, k)
    cos = np.clip(1.0 - d2 / 2.0, -1.0, 1.0).astype(np.float32)
    return idx.astype(np.int64), cos


def summarize_anchor(top1_cos: np.ndarray) -> dict[str, float]:
    return {
        "min": round(float(np.min(top1_cos)), 4),
        "p10": round(float(np.percentile(top1_cos, 10)), 4),
        "p25": round(float(np.percentile(top1_cos, 25)), 4),
        "p50": round(float(np.percentile(top1_cos, 50)), 4),
        "p75": round(float(np.percentile(top1_cos, 75)), 4),
        "p90": round(float(np.percentile(top1_cos, 90)), 4),
        "max": round(float(np.max(top1_cos)), 4),
        "mean": round(float(np.mean(top1_cos)), 4),
        "std": round(float(np.std(top1_cos)), 4),
    }


def doc_matches_rule(doc: dict[str, Any], term: str, filters: dict[str, str] | None) -> bool:
    hay = f"{doc['subject']} {doc['body']}".lower()
    if term.lower() not in hay:
        return False
    if filters:
        sender_sub = filters.get("sender_contains")
        if sender_sub and sender_sub.lower() not in doc["sender"].lower():
            return False
        d_from = filters.get("date_from")
        if d_from and (not doc["date"] or doc["date"] < d_from):
            return False
        d_to = filters.get("date_to")
        if d_to and (not doc["date"] or doc["date"] > d_to):
            return False
    return True


def build_keyword_queries(
    docs_3k: list[dict[str, Any]],
    docs_30k: list[dict[str, Any]],
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Deterministically build 30 realistic exact-match / ID-code / metadata queries.

    Composition:
      - 10 id_code queries (exact contract/deal/phone/ID tokens with >=1 and <=30 hits in 3k)
      - 10 rare_term queries (exact proper noun / technical term appearing 1..15 times in 3k)
      - 10 metadata_filter queries (keyword + sender_contains or date_range constraint)
    """
    id_df: Counter[str] = Counter()
    term_df: Counter[str] = Counter()
    sender_counts: Counter[str] = Counter()

    for doc in docs_3k:
        text = f"{doc['subject']} {doc['body']}"
        ids = {
            tok
            for tok in ID_CODE_RE.findall(text)
            if len(tok) >= 5 and len(tok) <= 20 and not YEAR_RE.match(tok)
        }
        # Skip pure repeating zeros or trivial numbers
        ids = {t for t in ids if not (t.isdigit() and (len(set(t)) <= 2 or len(t) > 10))}
        for t in ids:
            id_df[t] += 1

        terms = {
            tok.lower()
            for tok in RARE_TERM_RE.findall(text)
            if tok.lower() not in COMMON_STOPWORDS
            and not tok.isdigit()
            and any(c.isalpha() for c in tok)
            and "_" not in tok
        }
        for t in terms:
            term_df[t] += 1

        if doc["sender"] and "@" in doc["sender"]:
            sender_counts[doc["sender"].lower()] += 1

    id_candidates = sorted([t for t, c in id_df.items() if 1 <= c <= 20])
    # Prefer alphanumeric IDs or hyphenated codes for realism
    id_alnum = [t for t in id_candidates if any(c.isalpha() for c in t) or "-" in t]
    id_pool = id_alnum if len(id_alnum) >= 20 else id_candidates
    chosen_ids = list(rng.choice(id_pool, size=min(10, len(id_pool)), replace=False))

    rare_candidates = sorted([t for t, c in term_df.items() if 2 <= c <= 12 and t.isalpha()])
    chosen_terms = list(
        rng.choice(rare_candidates, size=min(10, len(rare_candidates)), replace=False)
    )

    queries: list[dict[str, Any]] = []
    qid = 0

    for tok in chosen_ids:
        qtext = str(tok)
        rel_3k = [d["doc_id"] for d in docs_3k if doc_matches_rule(d, qtext, None)]
        rel_30k = [d["doc_id"] for d in docs_30k if doc_matches_rule(d, qtext, None)]
        queries.append(
            {
                "query_id": qid,
                "query_type": "id_code",
                "query_text": qtext,
                "filters": None,
                "relevant_doc_ids_3k": rel_3k,
                "relevant_doc_ids_30k": rel_30k,
                "n_rel_3k": len(rel_3k),
                "n_rel_30k": len(rel_30k),
            }
        )
        qid += 1

    for tok in chosen_terms:
        qtext = str(tok)
        rel_3k = [d["doc_id"] for d in docs_3k if doc_matches_rule(d, qtext, None)]
        rel_30k = [d["doc_id"] for d in docs_30k if doc_matches_rule(d, qtext, None)]
        queries.append(
            {
                "query_id": qid,
                "query_type": "rare_term",
                "query_text": qtext,
                "filters": None,
                "relevant_doc_ids_3k": rel_3k,
                "relevant_doc_ids_30k": rel_30k,
                "n_rel_3k": len(rel_3k),
                "n_rel_30k": len(rel_30k),
            }
        )
        qid += 1

    # 10 metadata_filter queries: 5 sender+term, 5 date_range+term
    meta_target = NUM_KEYWORD_QUERIES - len(queries)
    meta_added = 0
    order = rng.permutation(len(docs_3k))
    used_pairs: set[tuple[str, str]] = set()
    for idx in order:
        if meta_added >= meta_target:
            break
        doc = docs_3k[int(idx)]
        if not doc["sender"] or "@" not in doc["sender"] or not doc["date"]:
            continue
        # Pick a clean non-stopword token >= 6 chars from this doc
        toks = [
            t.lower()
            for t in RARE_TERM_RE.findall(f"{doc['subject']} {doc['body']}")
            if t.isalpha() and len(t) >= 6 and t.lower() not in COMMON_STOPWORDS
        ]
        if not toks:
            continue
        term = toks[0]
        if meta_added < 5:
            # sender_contains filter
            if sender_counts[doc["sender"].lower()] < 2:
                continue
            key = ("sender", doc["sender"].lower() + "|" + term)
            if key in used_pairs:
                continue
            used_pairs.add(key)
            filters = {"sender_contains": doc["sender"].split("@")[0]}
        else:
            # date_range filter (calendar month of the doc)
            ym = doc["date"][:7]
            key = ("date", ym + "|" + term)
            if key in used_pairs:
                continue
            used_pairs.add(key)
            filters = {"date_from": f"{ym}-01", "date_to": f"{ym}-31"}

        rel_3k = [d["doc_id"] for d in docs_3k if doc_matches_rule(d, term, filters)]
        rel_30k = [d["doc_id"] for d in docs_30k if doc_matches_rule(d, term, filters)]
        if not (1 <= len(rel_3k) <= 15):
            continue
        queries.append(
            {
                "query_id": qid,
                "query_type": "metadata_filter",
                "query_text": term,
                "filters": filters,
                "relevant_doc_ids_3k": rel_3k,
                "relevant_doc_ids_30k": rel_30k,
                "n_rel_3k": len(rel_3k),
                "n_rel_30k": len(rel_30k),
            }
        )
        qid += 1
        meta_added += 1

    return queries


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_json(path: Path, obj: Any) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def hash_snapshot_dir(snap_dir: Path) -> dict[str, dict[str, Any]]:
    out = {}
    for p in sorted(snap_dir.iterdir()):
        if p.is_file():
            out[p.name] = {
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    t_start = time.time()
    root = args.root.resolve()
    raw_path = root / ".local_data" / "raw" / "enron_mail_20150507.tar.gz"
    bench_root = root / ".local_data" / "benchmarks"
    dir_3k = bench_root / "enron_3k"
    dir_30k = bench_root / "enron_30k"
    manifest_path = root / "outputs" / "baselines" / "data_manifest.json"
    dir_3k.mkdir(parents=True, exist_ok=True)
    dir_30k.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    if not raw_path.exists():
        if args.skip_download:
            raise FileNotFoundError(f"Raw archive missing: {raw_path}")
        download_with_progress(SOURCE_URL, raw_path)
    else:
        print(f"[download] reuse existing {raw_path} ({raw_path.stat().st_size:,} bytes)", flush=True)

    print("[hash] computing raw archive SHA256 ...", flush=True)
    raw_sha256 = sha256_file(raw_path)
    raw_bytes = raw_path.stat().st_size

    all_records, parse_stats = parse_enron_tarball(raw_path)
    if len(all_records) < HOLDOUT_POOL_SIZE + N_30K:
        raise RuntimeError(
            f"Not enough cleaned unique emails: {len(all_records)} < {HOLDOUT_POOL_SIZE + N_30K}"
        )

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(all_records))
    holdout_pool = [all_records[i] for i in perm[:HOLDOUT_POOL_SIZE]]
    corpus_30k_raw = [all_records[i] for i in perm[HOLDOUT_POOL_SIZE : HOLDOUT_POOL_SIZE + N_30K]]

    # Assign doc_id 0..N-1 deterministically (enron_3k is prefix of enron_30k)
    docs_30k = []
    for doc_id, r in enumerate(corpus_30k_raw):
        docs_30k.append(
            {
                "doc_id": doc_id,
                "sender": r["sender"],
                "date": r["date"],
                "subject": r["subject"],
                "body": r["body"],
                "text_for_embed": r["text_for_embed"],
            }
        )
    docs_3k = docs_30k[:N_3K]

    # Build 200 semantic queries from Holdout pool
    eligible_holdout = []
    for r in holdout_pool:
        fp = first_paragraph(r["body"])
        if len(r["subject"].strip()) >= 3 and len(fp) >= 40:
            eligible_holdout.append((r, fp))
    print(f"[queries] eligible holdout={len(eligible_holdout)} / {len(holdout_pool)}", flush=True)
    if len(eligible_holdout) < NUM_SEMANTIC_QUERIES:
        raise RuntimeError(
            f"Eligible holdout {len(eligible_holdout)} < {NUM_SEMANTIC_QUERIES}"
        )
    q_idx = rng.choice(len(eligible_holdout), size=NUM_SEMANTIC_QUERIES, replace=False)
    queries_semantic = []
    for qid, i in enumerate(sorted(int(x) for x in q_idx)):
        r, fp = eligible_holdout[i]
        qtext = f"{r['subject'].strip()}\n{fp[:200].strip()}"
        queries_semantic.append(
            {
                "query_id": qid,
                "source_subject": r["subject"],
                "source_sender": r["sender"],
                "source_date": r["date"],
                "query_text": qtext,
            }
        )

    # Build 30 keyword/metadata queries from in-corpus emails
    queries_keyword = build_keyword_queries(docs_3k, docs_30k, rng)
    kw_counts = Counter(q["query_type"] for q in queries_keyword)
    print(f"[queries] keyword queries={len(queries_keyword)} breakdown={dict(kw_counts)}", flush=True)

    # Embed corpus (30k) + semantic queries (200) + keyword queries (30)
    all_texts = (
        [d["text_for_embed"] for d in docs_30k]
        + [q["query_text"] for q in queries_semantic]
        + [q["query_text"] for q in queries_keyword]
    )
    all_vecs, embed_dt, peak_vram_mb = embed_texts(all_texts, batch_size=args.batch_size)
    vec_30k = np.ascontiguousarray(all_vecs[:N_30K])
    vec_3k = np.ascontiguousarray(vec_30k[:N_3K])
    vec_q_sem = np.ascontiguousarray(all_vecs[N_30K : N_30K + NUM_SEMANTIC_QUERIES])
    vec_q_kw = np.ascontiguousarray(all_vecs[N_30K + NUM_SEMANTIC_QUERIES :])

    # Compute Exact Flat (IndexFlatL2) Ground Truth on both snapshots
    gt_3k_idx, gt_3k_cos = compute_exact_gt(vec_3k, vec_q_sem, k=10)
    gt_30k_idx, gt_30k_cos = compute_exact_gt(vec_30k, vec_q_sem, k=10)
    anchor_3k = summarize_anchor(gt_3k_cos[:, 0])
    anchor_30k = summarize_anchor(gt_30k_cos[:, 0])
    print(f"[anchor] enron_3k  GT Top-1 cos: {json.dumps(anchor_3k)}", flush=True)
    print(f"[anchor] enron_30k GT Top-1 cos: {json.dumps(anchor_30k)}", flush=True)

    # Persist frozen snapshots
    for snap_name, snap_dir, docs, vecs, gt_idx, gt_cos in [
        ("enron_3k", dir_3k, docs_3k, vec_3k, gt_3k_idx, gt_3k_cos),
        ("enron_30k", dir_30k, docs_30k, vec_30k, gt_30k_idx, gt_30k_cos),
    ]:
        write_jsonl(snap_dir / "docs.jsonl", docs)
        np.save(snap_dir / "vectors.npy", vecs)
        write_json(snap_dir / "queries_semantic.json", queries_semantic)
        np.save(snap_dir / "queries_semantic_vec.npy", vec_q_sem)
        np.save(snap_dir / "gt_semantic.npy", gt_idx)
        np.save(snap_dir / "gt_semantic_scores.npy", gt_cos)
        write_json(snap_dir / "queries_keyword.json", queries_keyword)
        np.save(snap_dir / "queries_keyword_vec.npy", vec_q_kw)
        print(f"[save] {snap_name} -> {snap_dir}", flush=True)

    # Write manifest (tracked in Git)
    manifest = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "name": "CMU Enron Email Dataset",
            "url": SOURCE_URL,
            "version": SOURCE_VERSION,
            "raw_file": ".local_data/raw/enron_mail_20150507.tar.gz",
            "raw_file_bytes": raw_bytes,
            "raw_file_sha256": raw_sha256,
        },
        "cleaning_rules": {
            "seed": SEED,
            "min_body_chars": MIN_BODY_CHARS,
            "max_body_chars": MAX_BODY_CHARS,
            "dedup_key": "(subject.lower(), body_prefix_200)",
            "text_for_embed_format": "Subject: {subject}\\n\\n{body}",
            "holdout_pool_size": HOLDOUT_POOL_SIZE,
            "enron_3k_is_prefix_of_enron_30k": True,
        },
        "embedding": {
            "model": EMBED_MODEL,
            "dim": EMBED_DIM,
            "precision_inference": "float16 (CUDA)",
            "precision_stored": "float32 (L2 unit-normalized)",
            "distance_metric": "L2 (cos = 1 - d_L2^2 / 2)",
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "batch_size": args.batch_size,
            "total_texts_embedded": len(all_texts),
            "elapsed_s": round(embed_dt, 2),
            "throughput_docs_per_s": round(len(all_texts) / max(embed_dt, 1e-6), 1),
            "peak_vram_mb": round(peak_vram_mb, 1),
        },
        "parse_stats": parse_stats,
        "queries": {
            "semantic_count": len(queries_semantic),
            "semantic_rule": "Holdout emails (non-empty subject>=3, first_para>=40), Subject + first_para[:200]",
            "keyword_count": len(queries_keyword),
            "keyword_breakdown": dict(kw_counts),
        },
        "anchor_stats_gt_top1_cosine": {
            "enron_3k": anchor_3k,
            "enron_30k": anchor_30k,
        },
        "snapshots": {
            "enron_3k": {
                "path": ".local_data/benchmarks/enron_3k",
                "n_docs": len(docs_3k),
                "files": hash_snapshot_dir(dir_3k),
            },
            "enron_30k": {
                "path": ".local_data/benchmarks/enron_30k",
                "n_docs": len(docs_30k),
                "files": hash_snapshot_dir(dir_30k),
            },
        },
        "total_elapsed_s": round(time.time() - t_start, 2),
    }
    write_json(manifest_path, manifest)
    print(f"[manifest] wrote {manifest_path}", flush=True)
    print(f"[done] total elapsed {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
