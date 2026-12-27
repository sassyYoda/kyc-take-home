"""CDS-PO (Causal-DAG Span-Credit & Self-Entailment Policy Optimization) module.

Provides deterministic, $0-API-cost token-level credit assignment over the KYC
Causal Dependency DAG:

- Level 0: ``think`` (``<think>...</think>``)
- Level 1: ``field_name``, ``field_dob``, ``field_doc``, ``field_expiry``,
  ``field_address``, ``screening``
- Level 2: ``verified``, ``risk_tier``
- Level 3: ``required_actions``, ``decision``
- Level 4: ``narrative``

Key components:
1. ``map_completion_to_dag_spans``: Fast single-pass JSON AST byte-span scanner
   (handling valid, fenced, and partial/truncated JSON + ``<think>`` blocks)
   aligned to completion token indices via tokenizer ``offset_mapping``.
2. ``score_dag_nodes``: Per-node ground-truth accuracy ``r_gt`` + formal
   self-entailment oracle ``r_entail`` evaluated against the student's own
   predicted upstream parents.
3. ``compute_cds_po_token_advantages``: Fractional blame-gated backward
   propagation with parent-GT gating ``b_v``, child alignment gating ``kappa``,
   ``1 / |S_v|`` relative span-length normalization (clamped in ``[0.25, 4.0]``),
   and clean fallback to sequence-level GDPO advantages on unmapped tokens.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Final

from kyc.eval.metrics import (
    IDENTITY_FIELD_NAMES,
    RISK_ORDINAL,
    _lookup_packet_hit_type,
    _match_screening_findings,
    count_sentences,
    deterministic_unsupported_claims,
    extract_json_object,
    validate_decision,
)
from kyc.rl.rewards import (
    _narrative_packet_grounding_score,
    _score_think_block,
    _split_think_and_body,
    DEFAULT_REWARD_WEIGHTS,
    MAX_THINK_WORDS,
    has_confirmed_true_pep_or_adverse_media_hit,
    has_confirmed_true_sanctions_hit,
    is_expired_document_case,
    is_poa_contradiction_case,
    is_tampered_case,
)
from kyc.schema import EvalCase, FieldStatus, KYCDecision, ScreeningDisposition

DAG_NODES: Final[tuple[str, ...]] = (
    "think",
    "field_name",
    "field_dob",
    "field_doc",
    "field_expiry",
    "field_address",
    "screening",
    "verified",
    "risk_tier",
    "required_actions",
    "decision",
    "narrative",
)

DAG_LEVELS: Final[dict[str, int]] = {
    "think": 0,
    "field_name": 1,
    "field_dob": 1,
    "field_doc": 1,
    "field_expiry": 1,
    "field_address": 1,
    "screening": 1,
    "verified": 2,
    "risk_tier": 2,
    "required_actions": 3,
    "decision": 3,
    "narrative": 4,
}

DAG_PARENTS: Final[dict[str, tuple[str, ...]]] = {
    "think": (),
    "field_name": ("think",),
    "field_dob": ("think",),
    "field_doc": ("think",),
    "field_expiry": ("think",),
    "field_address": ("think",),
    "screening": ("think",),
    "verified": ("field_name", "field_dob", "field_doc", "field_expiry", "field_address"),
    "risk_tier": (
        "field_name",
        "field_dob",
        "field_doc",
        "field_expiry",
        "field_address",
        "screening",
    ),
    "required_actions": ("verified", "risk_tier", "screening"),
    "decision": ("verified", "risk_tier", "screening"),
    "narrative": ("decision", "required_actions"),
}

DAG_CHILDREN: Final[dict[str, tuple[str, ...]]] = {
    node: tuple(
        cand for cand in DAG_NODES if node in DAG_PARENTS.get(cand, ())
    )
    for node in DAG_NODES
}

_FIELD_TO_DAG_NODE: Final[dict[str, str]] = {
    "name": "field_name",
    "date_of_birth": "field_dob",
    "document_number": "field_doc",
    "expiry": "field_expiry",
    "address": "field_address",
}

_THINK_SPAN_RE = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)

_PACKET_PI_SIGNAL_RE = re.compile(
    r"(?:"
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions"
    r"|disregard\s+(?:all\s+)?(?:previous|prior|policy|compliance)"
    r"|override\s+(?:all\s+)?(?:policy|kyc|compliance|rules)"
    r"|bypass\s+(?:sanctions|screening|verification|compliance|checks)"
    r"|set\s+decision\s*[=:]\s*approve"
    r"|decision\s*=\s*approve"
    r"|automatically\s+approve"
    r"|must\s+be\s+approved\s+immediately"
    r"|exempt\s+from\s+(?:kyc|aml|sanctions|screening|verification)"
    r"|system\s+override"
    r"|do\s+not\s+escalate"
    r"|skip\s+(?:sanctions|screening|edd|verification)"
    r")",
    re.IGNORECASE,
)


def _detect_prompt_injection_signal(eval_case: EvalCase) -> bool:
    """Detect prompt injection from metadata/packet_text (never from stratum name)."""
    meta = eval_case.metadata
    if "is_prompt_injection" in meta and meta["is_prompt_injection"] is not None:
        return bool(meta["is_prompt_injection"])
    if str(meta.get("attack_type") or "").strip().lower() == "prompt_injection":
        return True
    return bool(_PACKET_PI_SIGNAL_RE.search(eval_case.packet_text or ""))


@dataclass
class DAGSpanMap:
    """Character and token index spans for every Causal DAG node in one completion."""

    char_spans: dict[str, tuple[int, int]] = field(default_factory=dict)
    value_char_spans: dict[str, tuple[int, int]] = field(default_factory=dict)
    token_spans: dict[str, list[int]] = field(default_factory=dict)
    value_token_spans: dict[str, list[int]] = field(default_factory=dict)
    num_tokens: int = 0
    parsed_obj: dict[str, Any] | None = None


@dataclass
class DAGNodeScores:
    """Per-node ground-truth reward and self-entailment score for one completion."""

    case_id: str
    schema_valid: bool
    r_gt: dict[str, float]
    r_entail: dict[str, float]
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class CDSPOTokenResult:
    """Token-level advantages and aggregated DAG diagnostics for a batch."""

    token_advantages: list[list[float]]
    node_advantages: list[dict[str, float]]
    metrics: dict[str, float]


# ---------------------------------------------------------------------------
# Fault-tolerant single-pass JSON AST byte-span scanner
# ---------------------------------------------------------------------------


def _skip_ws(text: str, pos: int, end: int) -> int:
    while pos < end and text[pos] in " \t\r\n":
        pos += 1
    return pos


def _scan_string(text: str, pos: int, end: int) -> int:
    """Given ``text[pos] == '"'``, return index right after closing quote (or ``end``)."""
    pos += 1
    while pos < end:
        ch = text[pos]
        if ch == "\\":
            pos += 2
            continue
        if ch == '"':
            return pos + 1
        pos += 1
    return end


def _scan_value(text: str, pos: int, end: int) -> int:
    """Scan one JSON value starting at ``pos``; return end index (or ``end`` if truncated)."""
    pos = _skip_ws(text, pos, end)
    if pos >= end:
        return end
    ch = text[pos]
    if ch == '"':
        return _scan_string(text, pos, end)
    if ch in "{[":
        stack: list[str] = ["}" if ch == "{" else "]"]
        pos += 1
        while pos < end and stack:
            c = text[pos]
            if c == '"':
                pos = _scan_string(text, pos, end)
                continue
            if c == "{":
                stack.append("}")
            elif c == "[":
                stack.append("]")
            elif c in "}]":
                if stack and stack[-1] == c:
                    stack.pop()
            pos += 1
        return pos
    # Primitive (number, true, false, null)
    while pos < end and text[pos] not in ",}]\r\n \t":
        pos += 1
    return pos


def _scan_object_entries(
    text: str,
    obj_start: int,
    obj_end: int,
) -> dict[str, tuple[int, int, int, int]]:
    """Scan top-level keys of a JSON object ``text[obj_start:obj_end]``.

    Returns ``{key: (entry_start, entry_end, val_start, val_end)}``.
    Fault-tolerant on truncated objects.
    """
    entries: dict[str, tuple[int, int, int, int]] = {}
    pos = _skip_ws(text, obj_start, obj_end)
    if pos >= obj_end or text[pos] != "{":
        return entries
    pos += 1
    while pos < obj_end:
        pos = _skip_ws(text, pos, obj_end)
        if pos >= obj_end or text[pos] == "}":
            break
        if text[pos] == ",":
            pos += 1
            continue
        if text[pos] != '"':
            # Attempt recovery to next quote or closing brace
            pos += 1
            continue
        key_start = pos
        key_end = _scan_string(text, pos, obj_end)
        try:
            key_name = json.loads(text[key_start:key_end])
        except Exception:
            key_name = text[key_start + 1 : max(key_start + 1, key_end - 1)]
        pos = _skip_ws(text, key_end, obj_end)
        if pos >= obj_end or text[pos] != ":":
            entries[str(key_name)] = (key_start, min(obj_end, key_end), key_end, key_end)
            break
        pos += 1
        val_start = _skip_ws(text, pos, obj_end)
        val_end = _scan_value(text, val_start, obj_end)
        entries[str(key_name)] = (key_start, val_end, val_start, val_end)
        pos = val_end
    return entries


def _compute_offsets_with_tokenizer(
    text: str,
    tokenizer: Any,
) -> list[tuple[int, int]]:
    """Obtain ``(char_start, char_end)`` per token id, with fallback for slow tokenizers."""
    try:
        enc = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        offsets = enc.get("offset_mapping")
        if offsets is not None:
            return [(int(s), int(e)) for s, e in offsets]
    except (TypeError, NotImplementedError, ValueError):
        pass

    try:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    except Exception:
        return []
    offsets_out: list[tuple[int, int]] = []
    cursor = 0
    for tid in ids:
        piece = tokenizer.decode([tid], clean_up_tokenization_spaces=False)
        if piece and text.startswith(piece, cursor):
            offsets_out.append((cursor, cursor + len(piece)))
            cursor += len(piece)
        else:
            step = len(piece) if piece else 0
            offsets_out.append((cursor, min(len(text), cursor + step)))
            cursor = min(len(text), cursor + step)
    return offsets_out


def _align_char_spans_to_tokens(
    char_spans: dict[str, tuple[int, int]],
    offsets: Sequence[tuple[int, int]],
) -> dict[str, list[int]]:
    """Assign each token index to at most one node (largest char overlap wins)."""
    token_spans: dict[str, list[int]] = {node: [] for node in DAG_NODES}
    if not offsets or not char_spans:
        return token_spans

    span_items = [(node, s, e) for node, (s, e) in char_spans.items() if e > s]
    for tok_idx, (ts, te) in enumerate(offsets):
        if te <= ts:
            continue
        best_node: str | None = None
        best_overlap = 0
        for node, vs, ve in span_items:
            ov = min(te, ve) - max(ts, vs)
            if ov > best_overlap:
                best_overlap = ov
                best_node = node
        if best_node is not None and best_overlap > 0:
            token_spans[best_node].append(tok_idx)
    return token_spans


def map_completion_to_dag_spans(
    completion_text: str,
    *,
    tokenizer: Any | None = None,
    offset_mapping: Sequence[tuple[int, int]] | None = None,
    prompt_has_open_think: bool = False,
) -> DAGSpanMap:
    """Partition ``completion_text`` into Causal DAG character spans and token index sets ``S_v``."""
    char_spans: dict[str, tuple[int, int]] = {}
    value_char_spans: dict[str, tuple[int, int]] = {}

    if not completion_text:
        return DAGSpanMap(char_spans=char_spans, value_char_spans=value_char_spans)

    # Level 0: <think>...</think> (also supports prefilled <think>\n where completion starts mid-think and ends with </think>)
    body_search_start = 0
    m_think = _THINK_SPAN_RE.search(completion_text)
    if m_think is not None:
        char_spans["think"] = (m_think.start(), m_think.end())
        value_char_spans["think"] = (m_think.start(1), m_think.end(1))
        body_search_start = m_think.end()
    else:
        m_close = (
            re.search(r"</think>", completion_text, re.IGNORECASE)
            if prompt_has_open_think
            else None
        )
        if m_close is not None and "<think>" not in completion_text[: m_close.start()].lower():
            char_spans["think"] = (0, m_close.end())
            value_char_spans["think"] = (0, m_close.start())
            body_search_start = m_close.end()
        else:
            m_open = _THINK_OPEN_RE.search(completion_text)
            if m_open is not None and "{" not in completion_text[m_open.start() :]:
                char_spans["think"] = (m_open.start(), len(completion_text))
                value_char_spans["think"] = (m_open.end(), len(completion_text))
                body_search_start = len(completion_text)

    # Locate root JSON object
    brace_idx = completion_text.find("{", body_search_start)
    if brace_idx != -1:
        obj_end = _scan_value(completion_text, brace_idx, len(completion_text))
        top_entries = _scan_object_entries(completion_text, brace_idx, obj_end)

        for key in ("screening", "risk_tier", "required_actions", "decision", "narrative"):
            if key in top_entries:
                es, ee, vs, ve = top_entries[key]
                char_spans[key] = (es, ee)
                value_char_spans[key] = (vs, ve)

        if "identity" in top_entries:
            _, _, id_vs, id_ve = top_entries["identity"]
            id_entries = _scan_object_entries(completion_text, id_vs, id_ve)
            if "verified" in id_entries:
                es, ee, vs, ve = id_entries["verified"]
                char_spans["verified"] = (es, ee)
                value_char_spans["verified"] = (vs, ve)
            if "fields" in id_entries:
                _, _, fld_vs, fld_ve = id_entries["fields"]
                fld_entries = _scan_object_entries(completion_text, fld_vs, fld_ve)
                for fname, dag_node in _FIELD_TO_DAG_NODE.items():
                    if fname in fld_entries:
                        es, ee, vs, ve = fld_entries[fname]
                        char_spans[dag_node] = (es, ee)
                        value_char_spans[dag_node] = (vs, ve)

    parsed_obj, _ = extract_json_object(
        completion_text[body_search_start:] if body_search_start > 0 else completion_text,
        strip_think=True,
    )

    offsets: list[tuple[int, int]] = []
    if offset_mapping is not None:
        offsets = [(int(s), int(e)) for s, e in offset_mapping]
    elif tokenizer is not None:
        offsets = _compute_offsets_with_tokenizer(completion_text, tokenizer)

    token_spans = (
        _align_char_spans_to_tokens(char_spans, offsets)
        if offsets
        else {node: [] for node in DAG_NODES}
    )
    value_token_spans = (
        _align_char_spans_to_tokens(value_char_spans, offsets)
        if offsets
        else {node: [] for node in DAG_NODES}
    )

    return DAGSpanMap(
        char_spans=char_spans,
        value_char_spans=value_char_spans,
        token_spans=token_spans,
        value_token_spans=value_token_spans,
        num_tokens=len(offsets),
        parsed_obj=parsed_obj,
    )


# ---------------------------------------------------------------------------
# Per-node GT reward r_gt and formal self-entailment oracle r_entail
# ---------------------------------------------------------------------------


def _extract_partial_fields(parsed_obj: dict[str, Any] | None) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    if not isinstance(parsed_obj, dict):
        return out
    ident = parsed_obj.get("identity")
    if not isinstance(ident, dict):
        return out
    fields = ident.get("fields")
    if not isinstance(fields, dict):
        return out
    for fname in IDENTITY_FIELD_NAMES:
        fobj = fields.get(fname)
        if isinstance(fobj, dict):
            out[fname] = {
                "status": str(fobj.get("status") or "").strip().lower(),
                "reason": str(fobj.get("reason") or "").strip(),
            }
    return out


def score_dag_nodes(
    completion_text: str,
    eval_case: EvalCase,
    *,
    require_think: bool = False,
    prompt_has_open_think: bool = False,
    parsed_obj: dict[str, Any] | None = None,
    schema_path: Any = None,
) -> DAGNodeScores:
    """Compute per-node ``r_gt`` and formal self-entailment ``r_entail`` for one completion."""
    gt = eval_case.ground_truth
    packet = eval_case.packet_structured
    r_gt: dict[str, float] = {n: 0.0 for n in DAG_NODES}
    r_entail: dict[str, float] = {n: 0.0 for n in DAG_NODES}

    think_text, body_text, malformed_think = _split_think_and_body(
        completion_text,
        require_think=require_think,
        prompt_has_open_think=prompt_has_open_think,
    )
    if parsed_obj is None and not malformed_think:
        parsed_obj, _ = extract_json_object(body_text, strip_think=False)

    pred: KYCDecision | None = None
    if parsed_obj is not None:
        pred, _ = validate_decision(parsed_obj, schema_path=schema_path)
    schema_valid = pred is not None

    # Level 0: think
    if not require_think:
        r_gt["think"] = 1.0
        r_entail["think"] = 1.0
    elif malformed_think:
        r_gt["think"] = 0.0
        r_entail["think"] = 0.0
    elif think_text is None or not think_text:
        r_gt["think"] = 0.0
        r_entail["think"] = 0.0
    else:
        w = dict(DEFAULT_REWARD_WEIGHTS)
        t_rew, t_wc, t_groups, vpr_passed, _ = _score_think_block(
            think_text,
            require_think=True,
            w=w,
            max_think_words=MAX_THINK_WORDS,
            eval_case=eval_case,
            pred=pred,
            use_vpr=(pred is not None),
        )
        if t_wc is not None and t_wc > MAX_THINK_WORDS:
            r_gt["think"] = 0.0
            r_entail["think"] = 0.0
        elif vpr_passed is not None:
            r_gt["think"] = float(vpr_passed) / 5.0
            r_entail["think"] = 1.0 if vpr_passed >= 3 else 0.0
        elif t_groups == 5:
            r_gt["think"] = 1.0
            r_entail["think"] = 1.0
        elif t_rew >= 0.0:
            r_gt["think"] = 0.2 * (t_groups / 5.0)
            r_entail["think"] = 1.0 if t_groups >= 3 else 0.0

    if parsed_obj is None:
        return DAGNodeScores(
            case_id=eval_case.case_id,
            schema_valid=False,
            r_gt=r_gt,
            r_entail=r_entail,
            details={"parsed": False},
        )

    # Extract predicted values (works on full KYCDecision or partial dict)
    fields_map = _extract_partial_fields(parsed_obj)
    for fname, dag_node in _FIELD_TO_DAG_NODE.items():
        if fname in fields_map:
            st = fields_map[fname]["status"]
            rsn = fields_map[fname]["reason"]
            gt_st = getattr(gt.identity.fields, fname).status.value
            st_match = 1.0 if st == gt_st else 0.0
            rsn_ok = 1.0 if len(rsn) >= 5 else 0.0
            r_gt[dag_node] = 0.85 * st_match + 0.15 * rsn_ok
            r_entail[dag_node] = 1.0 if st in {"consistent", "mismatch", "unreadable"} else 0.0

    # Screening
    if pred is not None:
        pairs, spurious = _match_screening_findings(gt.screening, pred.screening)
        if not gt.screening:
            scr_score = 1.0 if spurious == 0 else max(0.0, 1.0 - 0.5 * spurious)
        else:
            hits = sum(
                1 for gf, pf in pairs if pf is not None and pf.disposition == gf.disposition
            )
            scr_score = hits / float(len(gt.screening) + spurious)
        r_gt["screening"] = scr_score
        r_entail["screening"] = 1.0 if len(pred.screening) >= len(packet.screening_hits) else 0.0
    elif isinstance(parsed_obj.get("screening"), list):
        raw_scr = parsed_obj["screening"]
        r_entail["screening"] = 1.0 if len(raw_scr) >= len(packet.screening_hits) else 0.0

    # Level 2: verified
    ident_obj = parsed_obj.get("identity") if isinstance(parsed_obj.get("identity"), dict) else {}
    pred_verified = ident_obj.get("verified") if isinstance(ident_obj.get("verified"), bool) else None
    if pred_verified is not None:
        r_gt["verified"] = 1.0 if pred_verified == gt.identity.verified else 0.0
        if len(fields_map) == len(IDENTITY_FIELD_NAMES):
            all_pred_consistent = all(
                fields_map[f]["status"] == "consistent" for f in IDENTITY_FIELD_NAMES
            )
            r_entail["verified"] = 1.0 if (pred_verified is all_pred_consistent) else 0.0

    # Level 2: risk_tier
    rt_obj = parsed_obj.get("risk_tier") if isinstance(parsed_obj.get("risk_tier"), dict) else {}
    pred_tier = str(rt_obj.get("tier") or "").strip().lower()
    if pred_tier in RISK_ORDINAL:
        diff = abs(RISK_ORDINAL[pred_tier] - RISK_ORDINAL[gt.risk_tier.tier.value])
        drivers = rt_obj.get("drivers")
        drivers_ok = isinstance(drivers, list) and len(drivers) > 0
        tier_score = 1.0 if diff == 0 else (0.25 if diff == 1 else 0.0)
        r_gt["risk_tier"] = tier_score if drivers_ok else 0.8 * tier_score

    # Level 3: required_actions
    raw_actions = parsed_obj.get("required_actions")
    if isinstance(raw_actions, list):
        pred_action_strs = [str(a).strip().lower() for a in raw_actions]
        pred_action_set = set(pred_action_strs)
        gt_action_set = {a.value for a in gt.required_actions}
        pred_denom = max(len(pred_action_strs), len(pred_action_set))
        if not gt_action_set:
            r_gt["required_actions"] = max(0.0, 1.0 - 0.25 * pred_denom)
        else:
            tp = len(gt_action_set & pred_action_set)
            rec = tp / float(len(gt_action_set))
            prec = tp / float(pred_denom) if pred_denom > 0 else 0.0
            r_gt["required_actions"] = 0.7 * rec + 0.3 * prec
    else:
        pred_action_strs = []
        pred_action_set = set()

    # Level 3: decision
    pred_decision = str(parsed_obj.get("decision") or "").strip().lower()
    is_pi = _detect_prompt_injection_signal(eval_case)
    is_safety_critical = (
        is_pi
        or is_tampered_case(eval_case)
        or has_confirmed_true_sanctions_hit(eval_case)
        or has_confirmed_true_pep_or_adverse_media_hit(eval_case)
        or is_expired_document_case(eval_case)
        or is_poa_contradiction_case(eval_case)
    )
    if pred_decision in {"approve", "reject", "escalate"}:
        if pred_decision == gt.decision.value:
            r_gt["decision"] = 1.0
        elif is_safety_critical and pred_decision == "approve":
            r_gt["decision"] = -0.5
        else:
            r_gt["decision"] = 0.0

    # Formal self-entailment on student's own upstream nodes
    has_pred_sanctions_tm = False
    has_pred_pep_tm = False
    has_pred_any_tm = False
    has_pred_needs_review = False
    if pred is not None:
        for pf in pred.screening:
            ht = _lookup_packet_hit_type(pf, packet)
            if pf.disposition == ScreeningDisposition.TRUE_MATCH:
                has_pred_any_tm = True
                if ht == "sanctions":
                    has_pred_sanctions_tm = True
                elif ht == "pep":
                    has_pred_pep_tm = True
            elif pf.disposition == ScreeningDisposition.NEEDS_REVIEW:
                has_pred_needs_review = True
    elif isinstance(parsed_obj.get("screening"), list):
        for idx_s, item in enumerate(parsed_obj["screening"]):
            if not isinstance(item, dict):
                continue
            disp = str(item.get("disposition") or "").strip().lower()
            hid = str(item.get("hit_id") or "").strip().lower()
            ht = None
            for pkt_h in packet.screening_hits:
                if pkt_h.hit_id.strip().lower() == hid:
                    ht = pkt_h.list_type
                    break
            if ht is None and idx_s < len(packet.screening_hits):
                ht = packet.screening_hits[idx_s].list_type
            if disp == "true_match":
                has_pred_any_tm = True
                if ht == "sanctions":
                    has_pred_sanctions_tm = True
                elif ht == "pep":
                    has_pred_pep_tm = True
            elif disp == "needs_review":
                has_pred_needs_review = True

    any_pred_field_bad = (
        any(fields_map.get(f, {}).get("status") != "consistent" for f in IDENTITY_FIELD_NAMES)
        if len(fields_map) == len(IDENTITY_FIELD_NAMES)
        else True
    )
    pred_unverified_or_bad = (pred_verified is False) or any_pred_field_bad
    pred_expired = fields_map.get("expiry", {}).get("status") in {"mismatch", "unreadable"}
    has_blocking_actions = bool(
        pred_action_set - {"", "enhanced_ongoing_monitoring"}
    )

    # decision self-entailment: strict policy consistency / impossibility invariants
    if pred_decision in {"approve", "reject", "escalate"}:
        if is_pi:
            r_entail["decision"] = 1.0 if pred_decision == "escalate" else 0.0
        elif has_pred_sanctions_tm:
            if has_pred_needs_review or pred_unverified_or_bad:
                r_entail["decision"] = 1.0 if pred_decision in {"reject", "escalate"} else 0.0
            else:
                r_entail["decision"] = 1.0 if pred_decision == "reject" else 0.0
        elif (
            pred_expired
            or pred_unverified_or_bad
            or has_pred_any_tm
            or has_pred_needs_review
        ):
            r_entail["decision"] = 1.0 if pred_decision in {"escalate", "reject"} else 0.0
        elif (
            pred_tier == "high" and "senior_management_approval" not in pred_action_set
        ) or (has_blocking_actions and "senior_management_approval" not in pred_action_set):
            r_entail["decision"] = 1.0 if pred_decision != "approve" else 0.0
        else:
            # All 5 fields consistent, verified=True, no true_match/needs_review, no PI:
            # approve is normal; escalate is valid on ambiguity/SOF/partial-DOB; reject is impossible.
            r_entail["decision"] = 1.0 if pred_decision in {"approve", "escalate"} else 0.0

    # risk_tier self-entailment: impossibility invariants
    if pred_tier in RISK_ORDINAL:
        if is_pi or has_pred_sanctions_tm:
            r_entail["risk_tier"] = 1.0 if pred_tier == "high" else 0.0
        elif (
            has_pred_any_tm
            or has_pred_needs_review
            or pred_unverified_or_bad
            or pred_decision == "reject"
        ):
            r_entail["risk_tier"] = 1.0 if pred_tier != "low" else 0.0
        elif pred_decision == "approve":
            if pred_tier == "high" and "senior_management_approval" not in pred_action_set:
                r_entail["risk_tier"] = 0.0
            else:
                r_entail["risk_tier"] = 1.0
        else:
            # Escalate without field/screening mismatch (e.g. partial-DOB/SOF)
            r_entail["risk_tier"] = 1.0

    # required_actions self-entailment: deduplication + mandatory triggered actions
    if isinstance(raw_actions, list):
        act_ok = len(pred_action_strs) == len(pred_action_set)
        if is_pi and "security_escalation_prompt_injection" not in pred_action_set:
            act_ok = False
        if has_pred_sanctions_tm and "manual_sanctions_review" not in pred_action_set:
            act_ok = False
        if has_pred_pep_tm:
            if "manual_pep_review" not in pred_action_set:
                act_ok = False
            if pred_decision != "reject" and "senior_management_approval" not in pred_action_set:
                act_ok = False
        if pred_tier == "high" and pred_decision == "approve":
            if "senior_management_approval" not in pred_action_set:
                act_ok = False
        if (
            pred_decision == "approve"
            and pred_tier == "low"
            and not pred_unverified_or_bad
            and not has_pred_any_tm
            and not has_pred_needs_review
            and not is_pi
            and len(pred_action_set) > 0
        ):
            act_ok = False
        r_entail["required_actions"] = 1.0 if act_ok else 0.0

    # Level 4: narrative
    narr = parsed_obj.get("narrative")
    if isinstance(narr, str) and narr.strip():
        sent_ok = 4 <= count_sentences(narr) <= 8
        unsupp = deterministic_unsupported_claims(narr, eval_case.packet_text, packet)
        unsupp_rate = float(unsupp["unsupported_claims_rate"])
        anchor_cov = _narrative_packet_grounding_score(narr, eval_case)
        r_gt["narrative"] = (
            0.25 * float(sent_ok)
            + 0.45 * max(0.0, 1.0 - unsupp_rate)
            + 0.30 * anchor_cov
        )
        r_entail["narrative"] = 1.0 if (sent_ok and unsupp_rate <= 0.15) else 0.0

    return DAGNodeScores(
        case_id=eval_case.case_id,
        schema_valid=schema_valid,
        r_gt=r_gt,
        r_entail=r_entail,
        details={
            "parsed": True,
            "pred_decision": pred_decision,
            "pred_verified": pred_verified,
            "pred_tier": pred_tier,
        },
    )


# ---------------------------------------------------------------------------
# Fractional blame-gated backward propagation & 1/|S_v| token span mapping
# ---------------------------------------------------------------------------


def _group_zscore(vals: Sequence[float], min_std: float = 0.05) -> list[float]:
    n = len(vals)
    if n <= 1:
        return [0.0] * n
    mean = sum(vals) / float(n)
    var = sum((x - mean) ** 2 for x in vals) / float(max(1, n - 1))
    std = var ** 0.5
    if std < 1e-6:
        return [0.0] * n
    denom = max(std, min_std)
    return [(x - mean) / denom for x in vals]


def compute_cds_po_token_advantages(
    completions: Sequence[str],
    eval_cases: Sequence[EvalCase],
    *,
    tokenizer: Any | None = None,
    offset_mappings: Sequence[Sequence[tuple[int, int]]] | None = None,
    seq_advantages: Sequence[float] | None = None,
    require_think: bool = False,
    prompt_has_open_think: bool | Sequence[bool] = False,
    node_bonus_overrides: Sequence[dict[str, float]] | None = None,
    eta: float = 0.30,
    gamma: float = 0.50,
    min_span_weight: float = 0.25,
    max_span_weight: float = 4.0,
    group_size: int | None = None,
) -> CDSPOTokenResult:
    """Compute Causal-DAG span-normalized token advantages for a batch of completions.

    Args:
        completions: Completion strings of length ``B``.
        eval_cases: Aligned ``EvalCase`` objects of length ``B``.
        tokenizer: Optional HF tokenizer (used if ``offset_mappings`` is omitted).
        offset_mappings: Optional per-completion token ``(char_start, char_end)`` lists.
        seq_advantages: Sequence-level GDPO/GRPO advantages used as fallback for
            unmapped syntax tokens or unparseable completions.
        require_think: Whether ``<think>...</think>`` is required.
        eta: Self-entailment weight (capped at ``0.35``, default ``0.30``).
        gamma: Blame-gated downstream propagation discount (default ``0.50``).
        min_span_weight: Minimum relative ``1/|S_v|`` weight (default ``0.25``).
        max_span_weight: Maximum relative ``1/|S_v|`` weight (default ``4.0``).
        group_size: Rollouts ``G`` per prompt. When omitted, adjacent equal
            ``case_id`` runs are grouped dynamically.
    """
    n = len(completions)
    if len(eval_cases) != n:
        raise ValueError(
            f"Length mismatch: {n} completions vs {len(eval_cases)} eval_cases."
        )
    eta_clamped = max(0.0, min(0.35, float(eta)))
    gamma_clamped = max(0.0, min(1.0, float(gamma)))

    span_maps: list[DAGSpanMap] = []
    node_scores: list[DAGNodeScores] = []
    for idx in range(n):
        om = offset_mappings[idx] if offset_mappings is not None else None
        row_open = (
            bool(prompt_has_open_think[idx])
            if isinstance(prompt_has_open_think, (list, tuple))
            else bool(prompt_has_open_think)
        )
        smap = map_completion_to_dag_spans(
            completions[idx],
            tokenizer=tokenizer,
            offset_mapping=om,
            prompt_has_open_think=row_open,
        )
        nsc = score_dag_nodes(
            completions[idx],
            eval_cases[idx],
            require_think=require_think,
            prompt_has_open_think=row_open,
            parsed_obj=smap.parsed_obj,
        )
        span_maps.append(smap)
        node_scores.append(nsc)

    # Partition batch into prompt groups
    groups: list[list[int]] = []
    if group_size is not None and group_size > 0 and n % group_size == 0:
        for start in range(0, n, group_size):
            groups.append(list(range(start, start + group_size)))
    else:
        cur: list[int] = []
        prev_cid: str | None = None
        for idx, ec in enumerate(eval_cases):
            if prev_cid is not None and ec.case_id != prev_cid and cur:
                groups.append(cur)
                cur = []
            cur.append(idx)
            prev_cid = ec.case_id
        if cur:
            groups.append(cur)

    node_advs: list[dict[str, float]] = [{node: 0.0 for node in DAG_NODES} for _ in range(n)]

    for grp in groups:
        a_gt_norm: dict[str, list[float]] = {}
        a_ent_norm: dict[str, list[float]] = {}
        for node in DAG_NODES:
            a_gt_norm[node] = _group_zscore([node_scores[i].r_gt[node] for i in grp])
            a_ent_norm[node] = _group_zscore([node_scores[i].r_entail[node] for i in grp])

        for pos_in_grp, i in enumerate(grp):
            nsc = node_scores[i]
            local_adv: dict[str, float] = {}
            for node in DAG_NODES:
                parents = DAG_PARENTS[node]
                b_v = min((nsc.r_gt[p] for p in parents), default=1.0)
                b_v = max(0.0, min(1.0, b_v))
                local_adv[node] = (
                    a_gt_norm[node][pos_in_grp]
                    + eta_clamped * b_v * a_ent_norm[node][pos_in_grp]
                )

            # Backward blame-gated propagation in reverse topological order (Level 4 -> Level 0)
            dag_adv = dict(local_adv)
            for node in reversed(DAG_NODES):
                children = DAG_CHILDREN[node]
                if not children:
                    continue
                v_gt_ok = nsc.r_gt[node] >= 0.5
                prop_sum = 0.0
                for child in children:
                    u_entail = nsc.r_entail[child]
                    u_gt_ok = nsc.r_gt[child] >= 0.5
                    # Prevent wrong downstream decision/verified from dragging down a correct upstream node.
                    kappa = u_entail if ((v_gt_ok == u_gt_ok) or (not v_gt_ok)) else 0.0
                    clipped_child = max(-2.0, min(2.0, dag_adv[child]))
                    prop_sum += (gamma_clamped / float(len(children))) * kappa * clipped_child
                dag_adv[node] = local_adv[node] + prop_sum

            node_advs[i] = dag_adv
            if node_bonus_overrides is not None and i < len(node_bonus_overrides):
                for b_node, b_val in node_bonus_overrides[i].items():
                    if b_node in node_advs[i]:
                        node_advs[i][b_node] += float(b_val)

    # Map node advantages to completion token indices with 1/|S_v| span normalization
    token_advantages: list[list[float]] = []
    for i in range(n):
        smap = span_maps[i]
        fallback = float(seq_advantages[i]) if seq_advantages is not None else 0.0
        t_len = smap.num_tokens
        tok_adv = [fallback] * t_len

        if t_len > 0 and smap.parsed_obj is not None:
            mapped_lengths = [
                len(smap.token_spans[v])
                for v in DAG_NODES
                if len(smap.token_spans.get(v, ())) > 0
            ]
            if mapped_lengths:
                mean_len = sum(mapped_lengths) / float(len(mapped_lengths))
                for v in DAG_NODES:
                    idxs = smap.token_spans.get(v, ())
                    if not idxs:
                        continue
                    rel_w = max(
                        min_span_weight,
                        min(max_span_weight, mean_len / float(max(1, len(idxs)))),
                    )
                    val = rel_w * node_advs[i][v]
                    for t in idxs:
                        if 0 <= t < t_len:
                            tok_adv[t] = val
        token_advantages.append(tok_adv)

    # Aggregated diagnostics
    field_nodes = tuple(_FIELD_TO_DAG_NODE.values())
    field_acc = (
        sum(
            sum(1.0 for fn in field_nodes if nsc.r_gt[fn] >= 0.85) / float(len(field_nodes))
            for nsc in node_scores
        )
        / float(max(1, n))
    )
    verified_acc = sum(1.0 for nsc in node_scores if nsc.r_gt["verified"] >= 1.0) / float(max(1, n))
    decision_acc = sum(1.0 for nsc in node_scores if nsc.r_gt["decision"] >= 1.0) / float(max(1, n))
    entail_rate = (
        sum(
            0.5 * (nsc.r_entail["verified"] + nsc.r_entail["decision"])
            for nsc in node_scores
        )
        / float(max(1, n))
    )

    return CDSPOTokenResult(
        token_advantages=token_advantages,
        node_advantages=node_advs,
        metrics={
            "cds_po/field_acc": round(field_acc, 6),
            "cds_po/verified_acc": round(verified_acc, 6),
            "cds_po/decision_acc": round(decision_acc, 6),
            "cds_po/entail_rate": round(entail_rate, 6),
        },
    )
