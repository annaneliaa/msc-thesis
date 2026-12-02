from __future__ import annotations

import json
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

from thesis.schemas.groups import AlertGroup
from thesis.schemas.preprocessing import ATTR_SIMILARITY_COLUMNS
from thesis.preprocessing.suricata_tokenization import QUALIFIER_WORDS

# Candidate categorical fields one-hot expanded into per-value predicate
# columns (for example category=EXPLOIT). These are CSCAS fields with exactly
# one value per alert group, since a CSCAS group is one signature matching one
# external host. build_categorical_predicate_matrix sets exactly one column to 1
# per row, and compute_predicate_contrast_stats's _mutually_exclusive check
# relies on that. Do not add a field here unless a group can only have one
# value for it. For fields that can hold several values, see
# SET_VALUED_CATEGORICAL_FIELDS.
MULTI_VALUED_CATEGORICAL_FIELDS: tuple[str, ...] = (
    "category",
    "ruleset",
    "proto",
    "scas",
)

# AIT-ADS counterpart to MULTI_VALUED_CATEGORICAL_FIELDS for fields that can
# hold several values in one alert group, since a grouping basket bundles many
# alerts. On cached data (fox and harrison), 97 to 99% of groups have more than
# one distinct "sig" token and 11 to 82% more than one "short" code, so
# collapsing to one value would discard common heterogeneity. Cardinality is
# small (about 66 short codes, 26 sig keywords, 11 to 13 hosts per scenario).
# Each is a set of the distinct values in the group, so
# build_categorical_predicate_matrix and _mutually_exclusive branch on
# membership in this tuple and set several columns per row. Cross-value pairs
# are not assumed mutually exclusive.
SET_VALUED_CATEGORICAL_FIELDS: tuple[str, ...] = ("short", "sig", "host")

# Opt-in coarser AIT-ADS token levels (mining comparison). They are set
# valued too, but only become mining candidates when a caller passes them to
# build_categorical_predicate_matrix(include_fields=...), so existing schemas
# and cache fingerprints are unchanged. They are always computed, so a schema
# mined with them can be evaluated at encode time.
#   short_src     "A" / "S" / "W"        (AMiner / Suricata / Wazuh)
#   short_cat     e.g. "W-Aut", "A-Dns"  (source-category, 18 values)
#   short_family  e.g. "authentication"  (configs/abstraction_map.json, 14)
#   sig_family    e.g. "web_access"      (same map, for sig keywords, 6)
COARSE_SET_VALUED_FIELDS: tuple[str, ...] = (
    "short_src",
    "short_cat",
    "short_family",
    "sig_family",
)
# Every set-valued field (several values per group possible), coarse or not.
ALL_SET_VALUED_FIELDS: tuple[str, ...] = (
    SET_VALUED_CATEGORICAL_FIELDS + COARSE_SET_VALUED_FIELDS
)

# Application-layer *Similarity columns grouped by protocol, for the
# applicable_layer:* binary features that show which app-layer protocols fired.
# AppProto, Ext*, Int* and Proto columns are generic connection metadata and are
# excluded.
_LAYER_PREFIXES: tuple[str, ...] = ("Dns", "Email", "Http", "Smtp", "Ssh", "Tls")
_LAYER_COLUMNS: dict[str, tuple[str, ...]] = {
    prefix.lower(): tuple(c for c in ATTR_SIMILARITY_COLUMNS if c.startswith(prefix))
    for prefix in _LAYER_PREFIXES
}

# Empirically dominant protocol (IANA number, 1 ICMP, 6 TCP, 17 UDP) per
# Suricata rule category, from the observed proto distribution in the CSCAS
# cache. This is a data-driven convention. MALWARE and ADWARE_PUP are mixed, so
# proto_mismatch is a weaker signal for those than for DNS/SNMP or
# WEB_SERVER/USER_AGENTS, which are close to unanimous.
_CATEGORY_EXPECTED_PROTO: dict[str, int] = {
    "DNS": 17,
    "SNMP": 17,
    "RPC": 17,
    "DOS": 17,
    "VOIP": 17,
    "MALWARE": 17,
    "WEB_SERVER": 6,
    "USER_AGENTS": 6,
    "EXPLOIT": 6,
    "WEB_SPECIFIC_APPS": 6,
    "ADWARE_PUP": 6,
    "SQL": 6,
    "NETBIOS": 6,
    "COINMINER": 6,
    "POLICY": 6,
    "PHISHING": 6,
    "JA3": 6,
    "ATTACK_RESPONSE": 6,
    "FTP": 6,
    "WORM": 6,
    "WEB_CLIENT": 6,
    "HUNTING": 6,
    "TELNET": 6,
    "EXPLOIT_KIT": 6,
    "CHAT": 6,
    "MOBILE_MALWARE": 6,
    "INFO": 6,
}

# Candidate categorical fields that are already single binary predicates.
BINARY_CATEGORICAL_FIELDS: tuple[str, ...] = (
    "cve_present",
    "multi_target",
    "multi_ext_port",
    "multi_int_port",
    "proto_mismatch",
    *(f"qualifier_{w}" for w in sorted(QUALIFIER_WORDS)),
    *(f"attr_populated:{name}" for name in ATTR_SIMILARITY_COLUMNS),
    *(f"applicable_layer:{layer}" for layer in _LAYER_COLUMNS),
)

# Candidate numeric base features handed to Step 2 regardless of Step 1's outcome.
NUMERIC_FIELDS: tuple[str, ...] = (
    "signature_matches_per_day",
    "alert_count",
    "similarity",
    "signature_id_similarity",
    "cve_age_years",
    *(f"attr_value:{name}" for name in ATTR_SIMILARITY_COLUMNS),
)

# CSCAS-only "oracle" fields derived from the paper's offline outlier verdict
# (SCAS) and its Similarity pipeline. A real deployment could not compute them
# for a fresh alert, and baselines/cscas_base.py already excludes all of them.
# They are named as one set so a caller can exclude them from mining in a
# single call.
CSCAS_ORACLE_FIELDS: frozenset[str] = frozenset(
    {
        "scas",
        "similarity",
        "signature_id_similarity",
        *(f"attr_value:{name}" for name in ATTR_SIMILARITY_COLUMNS),
        *(f"attr_populated:{name}" for name in ATTR_SIMILARITY_COLUMNS),
        *(f"applicable_layer:{layer}" for layer in _LAYER_COLUMNS),
    }
)


# CSCAS candidate fields derived from the Suricata signature (rule metadata
# and text) instead of the traffic. They are deployable, since a fresh alert
# carries its rule metadata, but every CSCAS signature is class-pure, so a
# near-pure value can stand in for SignatureID. They are excluded wholesale for
# the "mining without signature-derived items" ablation, which leaves proto,
# multi_target, multi_ext_port, multi_int_port and the counts. proto_mismatch is
# included because it is computed from category.
CSCAS_SIGNATURE_DERIVED_FIELDS: frozenset[str] = frozenset(
    {
        "category",
        "ruleset",
        "cve_present",
        "cve_age_years",
        "proto_mismatch",
        *(f"qualifier_{w}" for w in QUALIFIER_WORDS),
    }
)


def default_leaky_attribute_fields(scenario: str) -> set[str]:
    """Attribute-mining candidate fields excluded by default for `scenario`
    because they come from a non-deployable offline oracle (CSCAS_ORACLE_FIELDS,
    including SCAS, a near-oracle proxy for the label).

    attribute_schema_cache.mine_or_reuse_attribute_schema calls this when its
    `exclude_fields` argument is None. Pass an explicit (possibly empty) set to
    override. The baseline scripts' LEAKY_ATTRIBUTE_FIELDS should delegate here.

    Returns an empty set for every scenario other than "cscas", where these
    fields are filled with a constant sentinel.
    """
    if scenario == "cscas":
        return set(CSCAS_ORACLE_FIELDS)
    return set()


_NOT_APPLICABLE = -1.0


def _cve_year(cve_ref: str) -> int | None:
    """Extract the year embedded in a 'CVE-YYYY-NNNN' identifier."""
    parts = cve_ref.split("-")
    if len(parts) < 2:
        return None
    try:
        return int(parts[1])
    except ValueError:
        return None


def cve_age_years(cve_refs: set[str] | None, as_of_ts: int) -> float | None:
    """
    Years between the oldest referenced CVE's publication year and the alert
    group's own timestamp. No external CVE database needed, the year is
    already encoded in the CVE-YYYY-NNNN identifier itself.
    """
    if not cve_refs:
        return None
    years = [y for y in (_cve_year(c) for c in cve_refs) if y is not None]
    if not years:
        return None
    alert_year = datetime.fromtimestamp(as_of_ts, tz=timezone.utc).year
    return float(alert_year - min(years))


def _proto_mismatch(category: str | None, proto: int | None) -> bool:
    """
    True iff this category has a known dominant protocol (see
    _CATEGORY_EXPECTED_PROTO) and the alert group's actual proto differs from
    it. False (not a mismatch) whenever we can't tell either way: unknown
    category, or proto == -1 (CSCAS's "multiple protocols collapsed" sentinel,
    same convention as ext_port/int_port).
    """
    if not category or proto is None or proto == -1:
        return False
    expected = _CATEGORY_EXPECTED_PROTO.get(category)
    if expected is None:
        return False
    return proto != expected


def _tokens_with_prefix(raw_items: set[str] | None, prefix: str) -> set[str]:
    """The distinct values of a raw_items token family with the prefix stripped, for
    example {"short:A-Acc-Chr1"} gives {"A-Acc-Chr1"} for prefix="short:". It
    returns an empty set when raw_items is empty or has no such tokens. This holds
    for every CSCAS group, whose raw_items use an unprefixed vocabulary, so these
    fields are harmlessly empty and constant there.
    """
    if not raw_items:
        return set()
    plen = len(prefix)
    return {item[plen:] for item in raw_items if item.startswith(prefix)}


def _normalize_host(host: str) -> str:
    """Collapse a per-employee mail host (for example "smith_mail") to a generic
    "user_mail" token, so mined host predicates generalize across AIT-ADS
    scenarios. Employee names do not exist in other scenarios and can collide
    between unrelated people ("smith_mail" is a different employee in harrison,
    shaw and wardbeck). Across every cached scenario, per-employee hosts follow
    the "<name>_mail" pattern and shared infrastructure hosts (mail, mail4, vpn,
    webserver, monitoring, cloud_share, internal_share, intranet_server, inet-dns,
    inet-firewall) never match it. "mail" is too short to end in "_mail".
    """
    if host.endswith("_mail"):
        return "user_mail"
    return host


@lru_cache(maxsize=1)
def _abstraction_families() -> dict[str, str]:
    """token ("short:<code>" / "sig:<kw>") -> its top-level family in
    configs/abstraction_map.json (the last, most general level)."""
    from thesis.paths import ABSTRACTION_MAP_PATH

    with open(ABSTRACTION_MAP_PATH, encoding="utf-8") as f:
        return {tok: levels[-1] for tok, levels in json.load(f).items() if levels}


def _short_parts(code: str) -> tuple[str, str]:
    """("A", "A-Acc") for "A-Acc-Chr1": source and source-category."""
    parts = code.split("-")
    return parts[0], "-".join(parts[:2])


def compute_ait_ads_attribute_features(tx: AlertGroup) -> dict[str, set[str]]:
    """AIT-ADS's SET_VALUED_CATEGORICAL_FIELDS, derived from the raw_items tokens
    that every grouping method produces (see build_feature_tokens in
    preprocessing/tokenization.py). Each is the set of distinct values across the
    group's alerts. "host" is normalized (see _normalize_host) so per-employee
    mailboxes do not leak scenario-specific identities. It is merged into
    compute_candidate_attribute_features's result and is called at mining and
    encode time.
    """
    shorts = _tokens_with_prefix(tx.raw_items, "short:")
    sigs = _tokens_with_prefix(tx.raw_items, "sig:")
    families = _abstraction_families()
    return {
        "short": shorts,
        "sig": sigs,
        "host": {
            _normalize_host(h) for h in _tokens_with_prefix(tx.raw_items, "host:")
        },
        # Coarse levels (COARSE_SET_VALUED_FIELDS). Unknown tokens are skipped.
        "short_src": {_short_parts(c)[0] for c in shorts},
        "short_cat": {_short_parts(c)[1] for c in shorts},
        "short_family": {
            families[f"short:{c}"] for c in shorts if f"short:{c}" in families
        },
        "sig_family": {families[f"sig:{k}"] for k in sigs if f"sig:{k}" in families},
    }


def compute_candidate_attribute_features(tx: AlertGroup) -> dict[str, Any]:
    """Single source of truth for the candidate per-alert-group attribute space.
    It runs at mining time (building the training matrix) and at encode time
    (evaluating a schema's predicates on a new group), so the two cannot drift.
    """
    cve_refs = tx.cve_refs or set()
    qualifiers = tx.qualifiers or set()
    attr_similarities = tx.attr_similarities or {}

    age = cve_age_years(cve_refs, tx.start_ts)

    features: dict[str, Any] = {
        "category": tx.category or "",
        "ruleset": tx.ruleset or "",
        "proto": tx.proto if tx.proto is not None else -1,
        "scas": tx.scas if tx.scas is not None else -1,
        "cve_present": bool(cve_refs),
        "multi_target": bool(tx.int_ip_is_multiple),
        "multi_ext_port": bool(tx.ext_port_is_multiple),
        "multi_int_port": bool(tx.int_port_is_multiple),
        "proto_mismatch": _proto_mismatch(tx.category, tx.proto),
        "signature_matches_per_day": (
            tx.signature_matches_per_day
            if tx.signature_matches_per_day is not None
            else 0.0
        ),
        "alert_count": float(tx.n_alerts),
        "similarity": tx.similarity if tx.similarity is not None else 0.0,
        "signature_id_similarity": (
            tx.signature_id_similarity
            if tx.signature_id_similarity is not None
            else 0.0
        ),
        "cve_age_years": age if age is not None else _NOT_APPLICABLE,
    }

    for word in QUALIFIER_WORDS:
        features[f"qualifier_{word}"] = word in qualifiers

    for name in ATTR_SIMILARITY_COLUMNS:
        value = attr_similarities.get(name, _NOT_APPLICABLE)
        populated = value != _NOT_APPLICABLE
        features[f"attr_populated:{name}"] = populated
        features[f"attr_value:{name}"] = value

    for layer, cols in _LAYER_COLUMNS.items():
        features[f"applicable_layer:{layer}"] = any(
            attr_similarities.get(c, _NOT_APPLICABLE) != _NOT_APPLICABLE for c in cols
        )

    features.update(compute_ait_ads_attribute_features(tx))

    return features
