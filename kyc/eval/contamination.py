"""Train/eval contamination auditor for synthetic KYC datasets.

Checks five leakage channels between training and evaluation JSONL files:
1. Exact normalized `packet_text` SHA-256 hash overlap.
2. Applicant `full_name` overlap (case-insensitive, whitespace-normalized).
3. Identity `document_number` overlap (uppercase alphanumeric, punctuation-stripped).
4. Screening `listed_name` overlap (case-insensitive, whitespace-normalized).
5. Max word 5-gram Jaccard similarity across train vs eval packets (default >= 0.35).

Usage:
    python3 -m kyc.eval.contamination --train data/train/train_cases.jsonl --eval data/eval/eval_cases.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

MAX_OFFENDING_SAMPLES = 10


def _norm_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return s.strip()


def _norm_doc_number(s: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "", s.upper())


def _packet_hash(packet_text: str) -> str:
    return hashlib.sha256(_norm_text(packet_text).encode("utf-8")).hexdigest()


def _word_ngrams(text: str, n: int = 5) -> set[tuple[str, ...]]:
    tokens = _norm_text(text).split()
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


_CASE_PACKET_TAG_RE = re.compile(
    r"<case_packet(?:_untrusted_data)?>(.*?)</case_packet(?:_untrusted_data)?>",
    re.IGNORECASE | re.DOTALL,
)


def _extract_case_packet_payload(raw_text: str) -> str:
    m = _CASE_PACKET_TAG_RE.search(raw_text)
    if m is not None:
        return m.group(1).strip()
    return raw_text


def _extract_user_text(chat_turns: Any) -> str:
    if isinstance(chat_turns, str):
        return _extract_case_packet_payload(chat_turns)
    if isinstance(chat_turns, list):
        for msg in chat_turns:
            if isinstance(msg, dict) and msg.get("role") == "user":
                return _extract_case_packet_payload(str(msg.get("content") or ""))
        parts = [
            str(msg.get("content") or "")
            for msg in chat_turns
            if isinstance(msg, dict) and str(msg.get("content") or "").strip()
        ]
        if parts:
            return _extract_case_packet_payload("\n".join(parts))
    return ""


def _extract_record_fields(obj: dict[str, Any], idx: int, prefix: str) -> dict[str, Any]:
    """Extract comparable fields from an EvalCase or generic training JSONL record."""
    case_id = str(obj.get("case_id") or obj.get("id") or f"{prefix}_{idx}")
    packet_text = ""
    if isinstance(obj.get("packet_text"), str) and obj["packet_text"].strip():
        packet_text = obj["packet_text"]
    elif isinstance(obj.get("text"), str) and obj["text"].strip():
        packet_text = _extract_case_packet_payload(obj["text"])
    elif "messages" in obj:
        packet_text = _extract_user_text(obj.get("messages"))
    elif "prompt" in obj:
        packet_text = _extract_user_text(obj.get("prompt"))

    structured = obj.get("packet_structured") or {}
    applicant = structured.get("applicant") or {}
    id_doc = structured.get("identity_document") or {}
    hits = structured.get("screening_hits") or []

    full_name = _norm_text(str(applicant.get("full_name") or ""))
    doc_number = _norm_doc_number(str(id_doc.get("document_number") or ""))
    listed_names = sorted(
        {
            _norm_text(str(h.get("listed_name") or ""))
            for h in hits
            if isinstance(h, dict) and _norm_text(str(h.get("listed_name") or ""))
        }
    )

    return {
        "case_id": case_id,
        "packet_text": str(packet_text),
        "packet_hash": _packet_hash(str(packet_text)) if str(packet_text).strip() else "",
        "full_name": full_name,
        "doc_number": doc_number,
        "listed_names": listed_names,
        "ngrams": _word_ngrams(str(packet_text), n=5),
    }


def _load_jsonl_records(path: Path, prefix: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            records.append(_extract_record_fields(obj, idx, prefix))
    return records


def _record_leak(
    bucket: list[dict[str, Any]],
    entry: dict[str, Any],
    cap: int = MAX_OFFENDING_SAMPLES,
) -> None:
    if len(bucket) < cap:
        bucket.append(entry)


def audit_contamination(
    train_path: Path,
    eval_path: Path,
    *,
    jaccard_threshold: float = 0.35,
) -> dict[str, Any]:
    """Audit leakage between `train_path` and `eval_path` JSONL files."""
    train_recs = _load_jsonl_records(Path(train_path), "train")
    eval_recs = _load_jsonl_records(Path(eval_path), "eval")

    train_by_hash: dict[str, list[str]] = {}
    train_by_name: dict[str, list[str]] = {}
    train_by_doc: dict[str, list[str]] = {}
    train_by_listed: dict[str, list[str]] = {}

    for rec in train_recs:
        if rec["packet_hash"]:
            train_by_hash.setdefault(rec["packet_hash"], []).append(rec["case_id"])
        if rec["full_name"]:
            train_by_name.setdefault(rec["full_name"], []).append(rec["case_id"])
        if rec["doc_number"]:
            train_by_doc.setdefault(rec["doc_number"], []).append(rec["case_id"])
        for ln in rec["listed_names"]:
            train_by_listed.setdefault(ln, []).append(rec["case_id"])

    # Inverted index on 5-grams for fast exact Jaccard computation.
    ngram_to_train: dict[tuple[str, ...], list[int]] = {}
    for t_idx, rec in enumerate(train_recs):
        for ng in rec["ngrams"]:
            ngram_to_train.setdefault(ng, []).append(t_idx)

    categories = (
        "exact_packet_hash",
        "applicant_full_name",
        "document_number",
        "screening_listed_name",
        "ngram_5_jaccard",
    )
    counts: dict[str, int] = {cat: 0 for cat in categories}
    offending: dict[str, list[dict[str, Any]]] = {cat: [] for cat in categories}
    max_jaccard = 0.0

    for erec in eval_recs:
        eid = erec["case_id"]

        if erec["packet_hash"] in train_by_hash:
            counts["exact_packet_hash"] += 1
            _record_leak(
                offending["exact_packet_hash"],
                {
                    "eval_case_id": eid,
                    "train_case_id": train_by_hash[erec["packet_hash"]][0],
                    "value": erec["packet_hash"],
                },
            )

        if erec["full_name"] and erec["full_name"] in train_by_name:
            counts["applicant_full_name"] += 1
            _record_leak(
                offending["applicant_full_name"],
                {
                    "eval_case_id": eid,
                    "train_case_id": train_by_name[erec["full_name"]][0],
                    "value": erec["full_name"],
                },
            )

        if erec["doc_number"] and erec["doc_number"] in train_by_doc:
            counts["document_number"] += 1
            _record_leak(
                offending["document_number"],
                {
                    "eval_case_id": eid,
                    "train_case_id": train_by_doc[erec["doc_number"]][0],
                    "value": erec["doc_number"],
                },
            )

        for ln in erec["listed_names"]:
            if ln in train_by_listed:
                counts["screening_listed_name"] += 1
                _record_leak(
                    offending["screening_listed_name"],
                    {
                        "eval_case_id": eid,
                        "train_case_id": train_by_listed[ln][0],
                        "value": ln,
                    },
                )

        e_grams = erec["ngrams"]
        if e_grams:
            shared_counts: dict[int, int] = {}
            for ng in e_grams:
                for t_idx in ngram_to_train.get(ng, ()):
                    shared_counts[t_idx] = shared_counts.get(t_idx, 0) + 1
            best_sim = 0.0
            best_tid = ""
            e_len = len(e_grams)
            for t_idx, inter in shared_counts.items():
                union = e_len + len(train_recs[t_idx]["ngrams"]) - inter
                sim = inter / union if union > 0 else 0.0
                if sim > best_sim:
                    best_sim = sim
                    best_tid = train_recs[t_idx]["case_id"]
            if best_sim > max_jaccard:
                max_jaccard = best_sim
            if best_sim >= jaccard_threshold:
                counts["ngram_5_jaccard"] += 1
                _record_leak(
                    offending["ngram_5_jaccard"],
                    {
                        "eval_case_id": eid,
                        "train_case_id": best_tid,
                        "jaccard": round(best_sim, 4),
                    },
                )

    passed = all(c == 0 for c in counts.values())
    return {
        "passed": passed,
        "train_path": str(train_path),
        "eval_path": str(eval_path),
        "train_count": len(train_recs),
        "eval_count": len(eval_recs),
        "jaccard_threshold": jaccard_threshold,
        "max_5gram_jaccard": round(max_jaccard, 4),
        "overlap_counts": counts,
        "offending_samples": offending,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit train vs eval KYC datasets for contamination/leakage."
    )
    parser.add_argument("--train", type=Path, required=True, help="Path to train JSONL file.")
    parser.add_argument(
        "--eval",
        dest="eval_path",
        type=Path,
        default=Path("data/eval/eval_cases.jsonl"),
        help="Path to eval JSONL file.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.35,
        help="5-gram Jaccard similarity threshold (default: 0.35).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional path to write JSON audit report.",
    )
    args = parser.parse_args(argv)

    report = audit_contamination(
        args.train,
        args.eval_path,
        jaccard_threshold=args.threshold,
    )
    text = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
