"""
SKINCARE MARKETING INTELLIGENCE PIPELINE v4.5
============================================
anwar and seif
Same pipeline as v4.0, with targeted reliability fixes:

SPF / sunscreen correction
--------------------------
The previous version counted generic text like "use sunscreen after this
product" as a sun_protection claim, while category extraction still returned
0 sunscreen products. This version separates actual SPF products from usage
instructions.

Only actual sunscreen/SPF products now receive:
  - category.category = "sunscreen"
  - claim = "sun_protection"

Strict domain correction
------------------------
The previous domain classifier used broad corpus text, so products could be
marked haircare/bodycare/supplement simply because the description mentioned
"hair", "body", or "capsule". This version only assigns non-skincare domains
when product name or raw category provides strong evidence.

Strong name/category override
-----------------------------
If raw category is generic, such as "cleansers", but product name clearly says
"body wash", "hair mask", "shampoo", or "tablet", the product category/domain
is corrected from the product name. This avoids both false non-skincare labels
and false all-skincare masking.

Medicine vs supplement correction
---------------------------------
Tablets/capsules with dosage-style medicine names are classified as medicine,
not supplements. Supplement is reserved for explicit supplement/beauty-vitamin
signals such as gummies, collagen drink, dietary supplement, or vitamin
supplement context.

Catalog QA and scope separation
-------------------------------
The audit now checks category-domain mismatches, SPF mismatches,
medicine/supplement conflicts, suspicious skincare labels, unknown categories,
and non-core catalog share. The pipeline also writes a skincare-only SWOT input
so skincare SWOT can run without bodycare/haircare/medicine dilution.

Each domain result now includes:
  - domain
  - confidence
  - basis
  - evidence

Everything else is intentionally unchanged.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# CONFIG - only section you need to change per pharmacy
# ---------------------------------------------------------------------------

CONFIG = {
    "INPUT_FILE": "/content/drive/MyDrive/Grad_Project/bloom/bloom_skincare_master.csv",
    "OUTPUT_DIR": "/content/drive/MyDrive/Grad_Project/outputs",
    "PREFIX": "bloom",
    "PRICE_TIERS": {"budget": 200, "mid": 500, "premium": 1000},
    "PREMIUM_PRICE_FLOOR": 800,
}


# ---------------------------------------------------------------------------
# VOCABULARY TABLES
# ---------------------------------------------------------------------------

INGREDIENT_VOCAB: dict[str, tuple[str, list[str]]] = {
    "niacinamide": ("niacinamide", ["brightening", "oil_control", "pore_minimizing"]),
    "hyaluronic acid": ("hyaluronic_acid", ["hydration", "plumping"]),
    "sodium hyaluronate": ("hyaluronic_acid", ["hydration", "plumping"]),
    "ceramide": ("ceramide", ["barrier_repair", "hydration"]),
    "salicylic acid": ("salicylic_acid", ["acne_control", "exfoliation", "pore_clearing"]),
    "retinol": ("retinol", ["anti_aging", "cell_turnover"]),
    "retinal": ("retinal", ["anti_aging", "cell_turnover"]),
    "vitamin c": ("vitamin_c", ["brightening", "antioxidant"]),
    "ascorbic acid": ("vitamin_c", ["brightening", "antioxidant"]),
    "glycolic acid": ("glycolic_acid", ["exfoliation", "brightening"]),
    "lactic acid": ("lactic_acid", ["exfoliation", "hydration"]),
    "azelaic acid": ("azelaic_acid", ["brightening", "acne_control"]),
    "benzoyl peroxide": ("benzoyl_peroxide", ["acne_control", "antibacterial"]),
    "zinc": ("zinc", ["oil_control", "acne_control"]),
    "peptide": ("peptide", ["anti_aging", "firming"]),
    "collagen": ("collagen", ["anti_aging", "firming"]),
    "arbutin": ("arbutin", ["brightening", "hyperpigmentation"]),
    "alpha arbutin": ("arbutin", ["brightening", "hyperpigmentation"]),
    "kojic acid": ("kojic_acid", ["brightening", "hyperpigmentation"]),
    "tranexamic acid": ("tranexamic_acid", ["brightening", "hyperpigmentation"]),
    "panthenol": ("panthenol", ["soothing", "hydration"]),
    "aloe vera": ("aloe_vera", ["soothing", "hydration"]),
    "aloe": ("aloe_vera", ["soothing", "hydration"]),
    "shea butter": ("shea_butter", ["moisturizing", "barrier_repair"]),
    "squalane": ("squalane", ["moisturizing", "barrier_repair"]),
    "bakuchiol": ("bakuchiol", ["anti_aging", "cell_turnover"]),
    "allantoin": ("allantoin", ["soothing", "healing"]),
    "centella": ("centella_asiatica", ["soothing", "healing"]),
    "cica": ("centella_asiatica", ["soothing", "healing"]),
    "glycerin": ("glycerin", ["hydration", "moisturizing"]),
    "spf": ("spf_filter", ["sun_protection"]),
    "sunscreen": ("spf_filter", ["sun_protection"]),
    "zinc oxide": ("zinc_oxide", ["sun_protection", "acne_control"]),
    "titanium dioxide": ("titanium_dioxide", ["sun_protection"]),
    "tea tree": ("tea_tree_oil", ["acne_control", "antibacterial"]),
    "sulfur": ("sulfur", ["acne_control", "oil_control"]),
    "licorice": ("licorice_extract", ["brightening", "soothing"]),
    "niacinamide 4": ("niacinamide", ["brightening", "oil_control"]),
}


CLAIM_VOCAB: list[tuple[str, str]] = [
    ("hyperpigmentation", "hyperpigmentation"),
    ("dark spot", "hyperpigmentation"),
    ("dark spots", "hyperpigmentation"),
    ("brightening", "brightening"),
    ("brightens", "brightening"),
    ("radiance", "brightening"),
    ("glow", "brightening"),
    ("luminous", "brightening"),
    ("hydrat", "hydration"),
    ("moisture", "hydration"),
    ("moisturis", "hydration"),
    ("moisturiz", "hydration"),
    ("humectant", "hydration"),
    ("anti-acne", "anti_acne"),
    ("anti acne", "anti_acne"),
    ("blemish", "anti_acne"),
    ("acne", "anti_acne"),
    ("breakout", "anti_acne"),
    ("pimple", "anti_acne"),
    ("blackhead", "anti_acne"),
    ("anti-aging", "anti_aging"),
    ("anti aging", "anti_aging"),
    ("anti-ageing", "anti_aging"),
    ("wrinkle", "anti_aging"),
    ("fine line", "anti_aging"),
    ("firming", "anti_aging"),
    ("lifting", "anti_aging"),
    ("barrier", "barrier_repair"),
    ("ceramide", "barrier_repair"),
    ("soothe", "soothing"),
    ("soothing", "soothing"),
    ("calm", "soothing"),
    ("sensitive", "soothing"),
    ("exfoliat", "exfoliation"),
    ("peeling", "exfoliation"),
    ("spf", "sun_protection"),
    ("sunscreen", "sun_protection"),
    ("uv protect", "sun_protection"),
    ("oil control", "oil_control"),
    ("sebum", "oil_control"),
    ("mattif", "oil_control"),
    ("pore", "oil_control"),
    ("dermatologist", "dermatologist_recommended"),
]


AUDIENCE_VOCAB: list[tuple[str, str]] = [
    ("oily skin", "oily_skin"),
    ("oily and", "oily_skin"),
    ("oily or", "oily_skin"),
    ("combination skin", "combination_skin"),
    ("dry skin", "dry_skin"),
    ("dry and", "dry_skin"),
    ("sensitive skin", "sensitive_skin"),
    ("sensitive and", "sensitive_skin"),
    ("acne prone", "acne_prone"),
    ("acne-prone", "acne_prone"),
    ("blemish-prone", "acne_prone"),
    ("all skin types", "all_skin_types"),
    ("all types", "all_skin_types"),
    ("normal skin", "normal_skin"),
    ("mature skin", "mature_skin"),
    ("aging skin", "mature_skin"),
    ("ageing skin", "mature_skin"),
]


CATEGORY_MAP: dict[str, str] = {
    "moisturizer": "moisturizer",
    "moisturizers": "moisturizer",
    "cleanser": "facial_cleanser",
    "cleansers": "facial_cleanser",
    "facial_cleanser": "facial_cleanser",
    "serum": "serum",
    "serums": "serum",
    "toner": "toner",
    "toners": "toner",
    "mask": "mask",
    "masks": "mask",
    "scrub": "scrub",
    "scrubs": "scrub",
    "sunscreen": "sunscreen",
    "sunscreens": "sunscreen",
    "sun_screen": "sunscreen",
    "sun_screens": "sunscreen",
    "sunblock": "sunscreen",
    "sunblocks": "sunscreen",
    "sun_care": "sunscreen",
    "suncare": "sunscreen",
    "spf": "sunscreen",
    "eye": "eye_care",
    "eye_cream": "eye_care",
    "lip": "lip_care",
    "body": "body_care",
    "hair": "hair_care",
}


BRAND_MAP: dict[str, str] = {
    "cerave": "CeraVe",
    "la roche": "La Roche-Posay",
    "la roche-posay": "La Roche-Posay",
    "lrp": "La Roche-Posay",
    "vichy": "Vichy",
    "bioderma": "Bioderma",
    "cetaphil": "Cetaphil",
    "eucerin": "Eucerin",
    "neutrogena": "Neutrogena",
    "garnier": "Garnier",
    "nivea": "Nivea",
    "dove": "Dove",
    "l'oreal": "L'Oréal",
    "loreal": "L'Oréal",
    "l oreal": "L'Oréal",
    "the ordinary": "The Ordinary",
    "ordinary": "The Ordinary",
    "cosrx": "COSRX",
    "skinceuticals": "SkinCeuticals",
    "skin ceuticals": "SkinCeuticals",
    "paula's choice": "Paula's Choice",
    "paulas choice": "Paula's Choice",
    "isis pharma": "Isis Pharma",
    "isispharma": "Isis Pharma",
    "uriage": "Uriage",
    "avene": "Avène",
    "avène": "Avène",
    "ducray": "Ducray",
    "roc": "RoC",
    "olay": "Olay",
    "clarins": "Clarins",
    "clinique": "Clinique",
    "estee lauder": "Estée Lauder",
    "estée lauder": "Estée Lauder",
    "shiseido": "Shiseido",
    "kiehl's": "Kiehl's",
    "kiehls": "Kiehl's",
    "eva cosmetics": "Eva Cosmetics",
    "eva": "Eva",
    "starville": "Starville",
    "dermactive": "Dermactive",
    "medicube": "Medicube",
    "skin1004": "Skin 1004",
    "skin 1004": "Skin 1004",
    "bionnex": "Bionnex",
    "hayah": "Hayah",
    "bubblzz": "Bubblzz",
}


SKINCARE_DOMAIN_CATEGORIES = {
    "facial_cleanser",
    "sunscreen",
    "moisturizer",
    "toner",
    "mask",
    "scrub",
    "serum",
    "eye_care",
    "lip_care",
}

CATEGORY_EXPECTED_DOMAIN = {
    "facial_cleanser": "skincare",
    "sunscreen": "skincare",
    "moisturizer": "skincare",
    "toner": "skincare",
    "mask": "skincare",
    "scrub": "skincare",
    "serum": "skincare",
    "eye_care": "skincare",
    "lip_care": "skincare",
    "body_care": "bodycare",
    "hair_care": "haircare",
    "supplement": "supplement",
    "medicine": "medicine",
}

HAIRCARE_CATEGORY_SLUGS = {
    "hair",
    "haircare",
    "hair_care",
    "shampoo",
    "shampoos",
    "conditioner",
    "conditioners",
    "scalp",
    "hair_mask",
    "hair_masks",
}

SUPPLEMENT_CATEGORY_SLUGS = {
    "supplement",
    "supplements",
    "vitamin",
    "vitamins",
}

MEDICINE_CATEGORY_SLUGS = {
    "medicine",
    "medicines",
    "medication",
    "medications",
    "drug",
    "drugs",
    "pharmaceutical",
    "pharmaceuticals",
    "tablet",
    "tablets",
    "capsule",
    "capsules",
}

BODYCARE_CATEGORY_SLUGS = {
    "body",
    "bodycare",
    "body_care",
    "body_lotion",
    "body_wash",
    "hand_cream",
    "foot_cream",
    "body_butter",
}

HAIRCARE_STRONG_TERMS = [
    "shampoo",
    "conditioner",
    "hair mask",
    "hair wash",
    "hair serum",
    "hair oil",
    "hair spray",
    "leave-in",
    "leave in",
    "scalp",
    "dandruff",
]

SUPPLEMENT_STRONG_TERMS = [
    "gummies",
    "dietary supplement",
    "vitamin supplement",
    "collagen drink",
    "beauty supplement",
    "hair supplement",
    "skin supplement",
]

SUPPLEMENT_INGESTION_TERMS = [
    "dietary",
    "supplement",
    "beauty",
    "vitamin",
    "collagen",
    "chewable",
    "softgel",
    "softgels",
    "gummies",
]

MEDICINE_FORM_TERMS = [
    "tablet",
    "tablets",
    "capsule",
    "capsules",
    "sachet",
    "sachets",
    "ampoule",
    "ampoules",
]

MEDICINE_DOSAGE_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|iu|%)\b",
    re.IGNORECASE,
)

MEDICINE_RELEASE_TERMS = [
    "xr",
    "sr",
    "er",
    "mr",
    "retard",
]

MEDICINE_INGESTION_TERMS = [
    "take",
    "taken",
    "oral",
    "orally",
    "swallow",
    "dose",
    "dosage",
]

SKINCARE_FORM_TERMS = [
    "cream",
    "gel",
    "serum",
    "lotion",
    "cleanser",
    "toner",
    "mask",
    "scrub",
    "balm",
    "essence",
    "ampoule",
    "moisturizer",
    "moisturiser",
    "wash",
]

BODYCARE_STRONG_TERMS = [
    "body, face and hair wash",
    "body face and hair wash",
    "body face hair wash",
    "body lotion",
    "body wash",
    "body butter",
    "body oil",
    "body milk",
    "body peeling",
    "body scrub",
    "hand cream",
    "foot cream",
    "shower gel",
]

BODYCARE_WEAK_NAME_TERMS = [
    "face & body",
    "face and body",
    "body cream",
]


CLINICAL_SIGNALS = [
    "dermatologist",
    "clinically tested",
    "clinically proven",
    "dermo",
    "pharmacy-grade",
    "derma-skincare",
    "developed with dermatologists",
    "recommended by dermatologists",
]
PREMIUM_SIGNALS = ["luxury", "prestige", "professional grade", "haute", "couture"]
NATURAL_SIGNALS = [
    "natural",
    "organic",
    "botanical",
    "plant-based",
    "clean beauty",
    "eco-certified",
    "vegan",
    "cruelty-free",
    "no sulfate",
    "sulfate free",
    "paraben free",
    "paraben-free",
]


SUNSCREEN_PRODUCT_TERMS = [
    "sunscreen",
    "sun screen",
    "sunblock",
    "sun block",
    "sun cream",
    "sun fluid",
    "sun milk",
    "sun gel",
    "spf cream",
    "spf lotion",
    "spf fluid",
    "spf gel",
    "uv cream",
    "uv fluid",
    "photo protection",
    "photoprotection",
    "broad spectrum",
]

SUNSCREEN_CATEGORY_TERMS = [
    "sunscreen",
    "sunscreens",
    "sun_screen",
    "sun_screens",
    "sunblock",
    "sunblocks",
    "sun_care",
    "suncare",
    "spf",
]

SUNSCREEN_USAGE_ONLY_PATTERNS = [
    r"\bapply\s+(?:a\s+)?sunscreen\b",
    r"\bapply\s+spf\b",
    r"\bfollow\s+with\s+(?:a\s+)?sunscreen\b",
    r"\bfollow\s+with\s+spf\b",
    r"\buse\s+(?:a\s+)?sunscreen\b",
    r"\buse\s+spf\b",
    r"\bwear\s+(?:a\s+)?sunscreen\b",
    r"\bwear\s+spf\b",
    r"\bduring\s+the\s+day.*\bsunscreen\b",
    r"\bduring\s+the\s+day.*\bspf\b",
    r"\bavoid\s+sun\s+exposure\b",
]


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------


def _clean_cell(x: Any) -> str | None:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    s = str(x).strip()
    return None if s.lower() in {"nan", "none", "null", ""} else s


def _make_corpus(row: pd.Series) -> str:
    fields = ["name", "overview", "features", "skin_type", "ingredients", "how_to_use", "raw_text", "material"]
    parts = [str(row[f]) for f in fields if f in row.index and _clean_cell(row[f])]
    return " ".join(parts).lower()


def _normalise_slug(raw: Any) -> str:
    s = str(raw).strip().lower() if raw else ""
    slug = s.split("/")[-1].split("\\")[-1].strip()
    slug = re.sub(r"[^a-z0-9]+", "_", slug).strip("_")
    return slug


def _category_from_product_name(name: str) -> dict | None:
    """
    Correct generic source categories using strong product-name evidence.

    This does not use broad description text. It only trusts the product name,
    which is the strongest merchandising signal for category.
    """
    name = name.lower()

    body_term = _find_first_term(name, BODYCARE_STRONG_TERMS)
    if body_term:
        return {
            "category": "body_care",
            "confidence": 0.93,
            "raw": body_term,
            "basis": "product_name",
        }

    hair_term = _find_first_term(name, HAIRCARE_STRONG_TERMS)
    if hair_term:
        return {
            "category": "hair_care",
            "confidence": 0.95,
            "raw": hair_term,
            "basis": "product_name",
        }

    weak_body_term = _find_first_term(name, BODYCARE_WEAK_NAME_TERMS)
    if weak_body_term:
        return {
            "category": "body_care",
            "confidence": 0.80,
            "raw": weak_body_term,
            "basis": "product_name",
        }

    if _has_medicine_context(name):
        return {
            "category": "medicine",
            "confidence": 0.90,
            "raw": "medicine_form_with_dosage_or_ingestion_context",
            "basis": "product_name",
        }

    supplement_term = _find_first_term(name, SUPPLEMENT_STRONG_TERMS)
    if supplement_term:
        return {
            "category": "supplement",
            "confidence": 0.93,
            "raw": supplement_term,
            "basis": "product_name",
        }

    if _has_capsule_supplement_context(name):
        return {
            "category": "supplement",
            "confidence": 0.85,
            "raw": "capsule_with_ingestion_context",
            "basis": "product_name",
        }

    return None


def _has_spf_number(text: str) -> bool:
    match = re.search(r"\bspf\s*([1-9]\d?)\b", text)
    if not match:
        return False
    value = int(match.group(1))
    return 15 <= value <= 100


def _is_usage_instruction_only(text: str) -> bool:
    return any(re.search(pattern, text) for pattern in SUNSCREEN_USAGE_ONLY_PATTERNS)


def _is_actual_sunscreen_product(row: pd.Series, corpus: str) -> bool:
    """
    True only when the product itself appears to be SPF/sunscreen.

    This avoids counting instruction text such as "apply sunscreen after use"
    as a sunscreen product or sun_protection claim.
    """
    name = (_clean_cell(row.get("name")) or "").lower()
    raw_category = _normalise_slug(row.get("category"))
    overview = (_clean_cell(row.get("overview")) or "").lower()
    features = (_clean_cell(row.get("features")) or "").lower()
    material = (_clean_cell(row.get("material")) or "").lower()
    focused_text = " ".join([name, raw_category.replace("_", " "), overview, features, material])

    if raw_category in SUNSCREEN_CATEGORY_TERMS:
        return True

    if any(term in name for term in SUNSCREEN_PRODUCT_TERMS):
        return True

    if _has_spf_number(name):
        return True

    if _has_spf_number(focused_text) and any(
        term in focused_text
        for term in ["uva", "uvb", "broad spectrum", "sun protection", "sunscreen", "sunblock", "photoprotection"]
    ):
        return True

    if any(term in focused_text for term in ["broad spectrum", "photoprotection"]):
        return True

    sunscreen_mentions = any(term in corpus for term in ["sunscreen", "spf", "uv protection", "sun protection"])
    if sunscreen_mentions and _is_usage_instruction_only(corpus):
        return False

    return False


def _find_first_term(text: str, terms: list[str]) -> str | None:
    for term in terms:
        if term in text:
            return term
    return None


def _has_capsule_supplement_context(text: str) -> bool:
    has_capsule_word = re.search(r"\bcapsules?\b", text) is not None
    if not has_capsule_word:
        return False

    has_skincare_form = _find_first_term(text, SKINCARE_FORM_TERMS) is not None
    if has_skincare_form:
        return False

    return _find_first_term(text, SUPPLEMENT_INGESTION_TERMS) is not None


def _has_medicine_context(text: str) -> bool:
    has_medicine_form = _find_first_term(text, MEDICINE_FORM_TERMS) is not None
    if not has_medicine_form:
        return False

    if _find_first_term(text, SKINCARE_FORM_TERMS):
        return False

    if MEDICINE_DOSAGE_PATTERN.search(text):
        return True

    if _find_first_term(text, MEDICINE_RELEASE_TERMS):
        return True

    return _find_first_term(text, MEDICINE_INGESTION_TERMS) is not None


def _domain_result(domain: str, confidence: float, basis: str, evidence: list[str] | None = None) -> dict:
    return {
        "domain": domain,
        "confidence": confidence,
        "basis": basis,
        "evidence": evidence or [],
    }


def _extract_price(raw: Any) -> dict:
    s = str(raw) if raw else ""
    m = re.search(r"[\d,]+\.?\d*", s.replace(",", ""))
    if m:
        value = float(m.group().replace(",", ""))
        if value > 0:
            approx = "from " in s.lower() or "starting" in s.lower()
            return {
                "value": value,
                "currency": "EGP",
                "approximate": approx,
                "raw": s,
                "confidence": 0.85 if approx else 0.95,
            }
    return {"value": None, "currency": None, "approximate": False, "raw": s, "confidence": 0.0}


def _extract_category(raw: Any, is_sunscreen_product: bool = False, product_name: str | None = None) -> dict:
    if is_sunscreen_product:
        return {
            "category": "sunscreen",
            "confidence": 0.95,
            "raw": _normalise_slug(raw),
            "basis": "spf_product_signal",
        }

    name_category = _category_from_product_name(product_name or "")
    if name_category:
        return name_category

    slug = _normalise_slug(raw)
    canonical = CATEGORY_MAP.get(slug)
    if canonical:
        return {"category": canonical, "confidence": 0.95, "raw": slug, "basis": "raw_category"}

    for keyword, canonical_name in CATEGORY_MAP.items():
        if keyword in slug:
            return {"category": canonical_name, "confidence": 0.75, "raw": slug, "basis": "raw_category_keyword"}

    return {"category": "other", "confidence": 0.3, "raw": slug, "basis": "unmatched"}


def _canonical_brand(raw: Any) -> str:
    s = str(raw).strip() if raw else "unknown"
    s_lower = s.lower()
    for fragment, canonical in BRAND_MAP.items():
        if fragment in s_lower:
            return canonical
    return s.title() if s != "unknown" else s


def _extract_ingredients(corpus: str, dedicated_col: str | None, is_sunscreen_product: bool = False) -> list[dict]:
    found: dict[str, dict] = {}
    ded = (dedicated_col or "").lower()

    for phrase, (canonical, benefits) in INGREDIENT_VOCAB.items():
        if canonical in found:
            continue

        if canonical == "spf_filter" and not is_sunscreen_product:
            continue

        in_dedicated = phrase in ded
        in_corpus = phrase in corpus

        if in_dedicated:
            found[canonical] = {
                "ingredient": canonical,
                "benefits": benefits,
                "confidence": 0.95,
                "source": "ingredients_column",
            }
        elif in_corpus:
            found[canonical] = {
                "ingredient": canonical,
                "benefits": benefits,
                "confidence": 0.70,
                "source": "text_corpus",
            }

    return list(found.values())


def _extract_claims(corpus: str, overview: str | None, is_sunscreen_product: bool = False) -> list[dict]:
    found: dict[str, float] = {}
    ov = (overview or "").lower()

    for phrase, canonical in CLAIM_VOCAB:
        if canonical == "sun_protection" and not is_sunscreen_product:
            continue

        in_overview = phrase in ov
        in_corpus = phrase in corpus
        if not in_corpus:
            continue

        conf = 0.85 if in_overview else 0.65
        if canonical not in found or conf > found[canonical]:
            found[canonical] = conf

    return [{"claim": c, "confidence": round(conf, 2)} for c, conf in found.items()]


def _extract_audience(corpus: str, skin_type_col: str | None) -> list[dict]:
    found: dict[str, float] = {}
    st = (skin_type_col or "").lower()

    for phrase, canonical in AUDIENCE_VOCAB:
        if phrase in st:
            found[canonical] = max(found.get(canonical, 0), 0.92)

    for phrase, canonical in AUDIENCE_VOCAB:
        if phrase in corpus and canonical not in found:
            found[canonical] = 0.68

    return [{"audience": a, "confidence": round(conf, 2)} for a, conf in found.items()]


def _extract_ratings(reviews_text: str | None) -> tuple[float | None, int]:
    if not reviews_text:
        return None, 0
    stars = [int(x) for x in re.findall(r"\[(\d)\u2605\]", str(reviews_text))]
    if not stars:
        return None, 0
    return round(sum(stars) / len(stars), 2), len(stars)


def _extract_positioning(corpus: str, price: float | None) -> dict:
    clinical_score = sum(1 for s in CLINICAL_SIGNALS if s in corpus)
    premium_score = (1 if (price or 0) >= CONFIG["PREMIUM_PRICE_FLOOR"] else 0) + sum(
        1 for s in PREMIUM_SIGNALS if s in corpus
    )
    natural_score = sum(1 for s in NATURAL_SIGNALS if s in corpus)

    def _conf(score: int) -> float:
        return round(min(0.50 + 0.08 * score, 0.95), 2)

    if clinical_score >= 2:
        return {"positioning": "clinical", "confidence": _conf(clinical_score)}
    if clinical_score == 1 and premium_score >= 1:
        return {"positioning": "clinical", "confidence": 0.60}
    if premium_score >= 2:
        return {"positioning": "premium", "confidence": _conf(premium_score)}
    if natural_score >= 3:
        return {"positioning": "natural", "confidence": _conf(natural_score)}
    if natural_score >= 2:
        return {"positioning": "natural", "confidence": 0.62}
    if premium_score == 1:
        return {"positioning": "premium", "confidence": 0.58}
    return {"positioning": "mass_market", "confidence": 0.75}


def _extract_trust_signals(corpus: str, rating: float | None, review_count: int, review_p75: float) -> dict:
    signals: list[str] = []

    if review_count >= review_p75 and review_p75 > 0:
        signals.append("high_review_volume")
    if rating and rating >= 4.5:
        signals.append("high_rating")
    if any(s in corpus for s in CLINICAL_SIGNALS):
        signals.append("dermatologist_positioning")
    if "clinically tested" in corpus or "clinically proven" in corpus:
        signals.append("clinical_claim")
    if "award" in corpus and ("winning" in corpus or "winner" in corpus):
        signals.append("award_winning")

    score = round(len(signals) / 5, 2)
    return {"signals": signals, "score": score}


def _classify_domain(row: pd.Series, corpus: str, category_name: str) -> dict:
    """
    Conservative domain classifier.

    Non-skincare domains require strong evidence from product name or raw
    category. The broad text corpus is intentionally not used for domain
    switching because usage instructions and SEO text create false positives.
    """
    name = (_clean_cell(row.get("name")) or "").lower()
    raw_category_slug = _normalise_slug(row.get("category"))
    raw_category_text = raw_category_slug.replace("_", " ")
    focused_text = f"{name} {raw_category_text}".strip()

    if category_name == "hair_care":
        return _domain_result("haircare", 0.95, "category_signal", [category_name])

    if raw_category_slug in HAIRCARE_CATEGORY_SLUGS:
        return _domain_result("haircare", 0.95, "raw_category", [raw_category_slug])

    if category_name == "supplement":
        return _domain_result("supplement", 0.95, "category_signal", [category_name])

    if raw_category_slug in SUPPLEMENT_CATEGORY_SLUGS:
        return _domain_result("supplement", 0.95, "raw_category", [raw_category_slug])

    if category_name == "medicine":
        return _domain_result("medicine", 0.90, "category_signal", [category_name])

    if raw_category_slug in MEDICINE_CATEGORY_SLUGS:
        return _domain_result("medicine", 0.90, "raw_category", [raw_category_slug])

    if category_name == "body_care":
        return _domain_result("bodycare", 0.90, "category_signal", [category_name])

    if raw_category_slug in BODYCARE_CATEGORY_SLUGS:
        return _domain_result("bodycare", 0.90, "raw_category", [raw_category_slug])

    if category_name in SKINCARE_DOMAIN_CATEGORIES:
        return _domain_result("skincare", 0.95, "skincare_category", [category_name])

    hair_term = _find_first_term(focused_text, HAIRCARE_STRONG_TERMS)
    if hair_term:
        return _domain_result("haircare", 0.90, "name_or_category_term", [hair_term])

    supplement_term = _find_first_term(focused_text, SUPPLEMENT_STRONG_TERMS)
    if supplement_term:
        return _domain_result("supplement", 0.90, "name_or_category_term", [supplement_term])

    if _has_capsule_supplement_context(focused_text):
        return _domain_result("supplement", 0.85, "capsule_with_ingestion_context", ["capsule"])

    body_term = _find_first_term(focused_text, BODYCARE_STRONG_TERMS)
    if body_term:
        return _domain_result("bodycare", 0.85, "name_or_category_term", [body_term])

    return _domain_result("skincare", 0.75, "conservative_default", [])


def _build_product_id(brand: str, name: str) -> str:
    return hashlib.md5(f"{brand}|{name}".encode()).hexdigest()


# ---------------------------------------------------------------------------
# RECORD ASSEMBLY
# ---------------------------------------------------------------------------


def build_swot_record(row: pd.Series, review_p75: float) -> dict:
    corpus = _make_corpus(row)

    name = _clean_cell(row.get("name")) or "unknown"
    brand = _canonical_brand(row.get("brand"))

    price_info = _extract_price(row.get("price"))
    price_val = price_info["value"]

    is_sunscreen_product = _is_actual_sunscreen_product(row, corpus)
    category = _extract_category(row.get("category"), is_sunscreen_product, name)

    rating_parsed, review_count_parsed = _extract_ratings(row.get("reviews"))

    rating_col = None
    raw_avg = row.get("average_rating")
    if raw_avg is not None:
        m = re.search(r"\d+\.?\d*", str(raw_avg))
        if m:
            rating_col = float(m.group())
    rating = rating_parsed if rating_parsed is not None else rating_col

    rc_col = 0
    raw_rc = row.get("review_count")
    if raw_rc is not None:
        m = re.search(r"\d+", str(raw_rc))
        if m:
            rc_col = int(m.group())
    review_count = max(review_count_parsed, rc_col)

    ingredients = _extract_ingredients(corpus, _clean_cell(row.get("ingredients")), is_sunscreen_product)
    claims = _extract_claims(corpus, _clean_cell(row.get("overview")), is_sunscreen_product)
    audience = _extract_audience(corpus, _clean_cell(row.get("skin_type")))
    positioning = _extract_positioning(corpus, price_val)
    trust = _extract_trust_signals(corpus, rating, review_count, review_p75)
    domain = _classify_domain(row, corpus, category["category"])

    product_id = _build_product_id(brand, name)

    return {
        "product_id": product_id,
        "product_name": name,
        "brand": brand,
        "price": price_info,
        "category": category,
        "positioning": positioning,
        "domain": domain,
        "ingredients": ingredients,
        "claims": claims,
        "audience": audience,
        "trust": trust,
        "rating": rating,
        "review_count": review_count,
        "image_url": _clean_cell(row.get("image")),
        "product_url": _clean_cell(row.get("link")),
        "source_pharmacy": CONFIG["PREFIX"],
    }


# ---------------------------------------------------------------------------
# KNOWLEDGE GRAPH
# ---------------------------------------------------------------------------


def build_knowledge_graph(records: list[dict]) -> list[dict]:
    triples = []

    for r in records:
        pid = r["product_id"]

        triples.append({"source": pid, "relation": "named", "target": r["product_name"]})
        triples.append({"source": pid, "relation": "belongs_to_brand", "target": r["brand"]})
        triples.append({"source": pid, "relation": "categorized_as", "target": r["category"]["category"]})
        triples.append({"source": pid, "relation": "positioned_as", "target": r["positioning"]["positioning"]})
        triples.append({"source": pid, "relation": "in_domain", "target": r["domain"]["domain"]})

        price_val = r["price"].get("value")
        if price_val:
            triples.append({"source": pid, "relation": "priced_at_egp", "target": str(int(price_val))})

        for ing in r["ingredients"]:
            triples.append({"source": pid, "relation": "contains_ingredient", "target": ing["ingredient"]})
            for benefit in ing["benefits"]:
                triples.append({"source": pid, "relation": "delivers_benefit", "target": benefit})
                triples.append({"source": ing["ingredient"], "relation": "provides", "target": benefit})

        for claim in r["claims"]:
            triples.append({"source": pid, "relation": "has_claim", "target": claim["claim"]})

        for aud in r["audience"]:
            triples.append({"source": pid, "relation": "targets_audience", "target": aud["audience"]})

        for signal in r["trust"]["signals"]:
            triples.append({"source": pid, "relation": "has_trust_signal", "target": signal})

        if r["rating"]:
            triples.append({"source": pid, "relation": "rated", "target": str(r["rating"])})

    return triples


# ---------------------------------------------------------------------------
# SEMANTIC RECORDS
# ---------------------------------------------------------------------------


def build_semantic_record(row: pd.Series, swot_rec: dict) -> dict:
    return {
        **swot_rec,
        "corpus": _make_corpus(row),
    }


# ---------------------------------------------------------------------------
# AUDIT
# ---------------------------------------------------------------------------


def _record_brief(record: dict) -> dict:
    return {
        "product_id": record.get("product_id"),
        "product_name": record.get("product_name"),
        "category": record.get("category", {}).get("category"),
        "category_basis": record.get("category", {}).get("basis"),
        "domain": record.get("domain", {}).get("domain"),
        "domain_basis": record.get("domain", {}).get("basis"),
        "domain_evidence": record.get("domain", {}).get("evidence", []),
    }


def _sample(records: list[dict], limit: int = 10) -> list[dict]:
    return [_record_brief(record) for record in records[:limit]]


def build_catalog_quality_checks(records: list[dict]) -> dict:
    """
    Audit catalog-scope confusion without changing records.

    This intentionally checks for contradictions and suspicious cases so the
    downstream SWOT can choose the correct scope instead of silently mixing
    skincare, bodycare, haircare, medicine, and supplements.
    """
    category_domain_mismatches = []
    skincare_with_noncore_name_signal = []
    supplement_medicine_conflicts = []
    medicine_skincare_conflicts = []
    noncore_without_evidence = []
    unknown_categories = []
    sunscreen_without_claim = []
    sun_claim_without_sunscreen = []

    for record in records:
        name = str(record.get("product_name") or "").lower()
        category = record.get("category", {}).get("category")
        domain = record.get("domain", {}).get("domain")
        expected_domain = CATEGORY_EXPECTED_DOMAIN.get(category)

        if expected_domain and domain != expected_domain:
            category_domain_mismatches.append(record)

        if category == "other":
            unknown_categories.append(record)

        if domain != "skincare" and not record.get("domain", {}).get("evidence"):
            noncore_without_evidence.append(record)

        if domain == "skincare":
            noncore_signals = [
                _find_first_term(name, BODYCARE_STRONG_TERMS + BODYCARE_WEAK_NAME_TERMS),
                _find_first_term(name, HAIRCARE_STRONG_TERMS),
                "medicine_context" if _has_medicine_context(name) else None,
                "supplement_context" if (
                    _find_first_term(name, SUPPLEMENT_STRONG_TERMS)
                    or _has_capsule_supplement_context(name)
                ) else None,
            ]
            if any(noncore_signals):
                skincare_with_noncore_name_signal.append(record)

        if domain == "supplement" and _has_medicine_context(name):
            supplement_medicine_conflicts.append(record)

        if domain == "medicine" and _find_first_term(name, SKINCARE_FORM_TERMS):
            medicine_skincare_conflicts.append(record)

        has_sun_claim = any(
            claim.get("claim") == "sun_protection"
            for claim in record.get("claims", [])
        )
        is_sunscreen_category = category == "sunscreen"
        if is_sunscreen_category and not has_sun_claim:
            sunscreen_without_claim.append(record)
        if has_sun_claim and not is_sunscreen_category:
            sun_claim_without_sunscreen.append(record)

    issue_counts = {
        "category_domain_mismatches": len(category_domain_mismatches),
        "skincare_with_noncore_name_signal": len(skincare_with_noncore_name_signal),
        "supplement_medicine_conflicts": len(supplement_medicine_conflicts),
        "medicine_skincare_conflicts": len(medicine_skincare_conflicts),
        "noncore_without_evidence": len(noncore_without_evidence),
        "unknown_categories": len(unknown_categories),
        "sunscreen_without_sun_claim": len(sunscreen_without_claim),
        "sun_claim_without_sunscreen": len(sun_claim_without_sunscreen),
    }

    total_issues = sum(issue_counts.values())
    return {
        "status": "ok" if total_issues == 0 else "review_needed",
        "total_issues": total_issues,
        "issue_counts": issue_counts,
        "samples": {
            "category_domain_mismatches": _sample(category_domain_mismatches),
            "skincare_with_noncore_name_signal": _sample(skincare_with_noncore_name_signal),
            "supplement_medicine_conflicts": _sample(supplement_medicine_conflicts),
            "medicine_skincare_conflicts": _sample(medicine_skincare_conflicts),
            "noncore_without_evidence": _sample(noncore_without_evidence),
            "unknown_categories": _sample(unknown_categories),
            "sunscreen_without_sun_claim": _sample(sunscreen_without_claim),
            "sun_claim_without_sunscreen": _sample(sun_claim_without_sunscreen),
        },
    }


def build_audit(initial: int, records: list[dict], dropped: list[dict], kg: list[dict]) -> dict:
    n = len(records)
    if n == 0:
        return {"error": "no records"}

    def _cov(field_fn) -> float:
        return round(100 * sum(1 for r in records if field_fn(r)) / n, 2)

    claim_counter = Counter(c["claim"] for r in records for c in r["claims"])
    aud_counter = Counter(a["audience"] for r in records for a in r["audience"])
    pos_counter = Counter(r["positioning"]["positioning"] for r in records)
    cat_counter = Counter(r["category"]["category"] for r in records)
    domain_counter = Counter(r["domain"]["domain"] for r in records)

    sunscreen_category_count = cat_counter.get("sunscreen", 0)
    sun_claim_count = claim_counter.get("sun_protection", 0)
    core_skincare_count = domain_counter.get("skincare", 0)
    non_skincare_count = sum(
        count for domain, count in domain_counter.items()
        if domain not in {"skincare"}
    )
    catalog_quality_checks = build_catalog_quality_checks(records)

    return {
        "source_pharmacy": CONFIG["PREFIX"],
        "initial_rows": initial,
        "final_rows": n,
        "dropped_rows": len(dropped),
        "price_coverage_pct": _cov(lambda r: r["price"]["value"] is not None),
        "category_coverage_pct": _cov(lambda r: r["category"]["category"] != "other"),
        "ingredient_coverage_pct": _cov(lambda r: len(r["ingredients"]) > 0),
        "claim_coverage_pct": _cov(lambda r: len(r["claims"]) > 0),
        "audience_coverage_pct": _cov(lambda r: len(r["audience"]) > 0),
        "trust_coverage_pct": _cov(lambda r: len(r["trust"]["signals"]) > 0),
        "rating_coverage_pct": _cov(lambda r: r["rating"] is not None),
        "review_count_coverage_pct": _cov(lambda r: r["review_count"] > 0),
        "knowledge_graph_edges": len(kg),
        "positioning_distribution": dict(pos_counter),
        "category_distribution": dict(cat_counter),
        "domain_distribution": dict(domain_counter),
        "catalog_scope_summary": {
            "core_skincare_products": core_skincare_count,
            "non_core_products": non_skincare_count,
            "non_core_pct": round(100 * non_skincare_count / n, 2),
            "recommended_swot_scope": "Use the skincare-only SWOT input for skincare-brand SWOT. Keep the full file for broader pharmacy assortment analysis.",
        },
        "top_claims": dict(claim_counter.most_common(10)),
        "top_audiences": dict(aud_counter.most_common(10)),
        "spf_quality_check": {
            "sunscreen_category_products": sunscreen_category_count,
            "sun_protection_claim_products": sun_claim_count,
            "status": "ok" if sun_claim_count <= sunscreen_category_count else "review_needed",
        },
        "domain_quality_check": {
            "non_skincare_products": non_skincare_count,
            "status": "ok",
            "note": "Non-skincare domains require strong evidence from product name or raw category.",
        },
        "catalog_quality_checks": catalog_quality_checks,
    }


# ---------------------------------------------------------------------------
# EXPORT
# ---------------------------------------------------------------------------


def _safe_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _safe_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_json(v) for v in obj]
    if isinstance(obj, float) and math.isnan(obj):
        return None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_safe_json(data), f, ensure_ascii=False, indent=2)
    print(f"  OK {path.name} ({path.stat().st_size // 1024} KB)")


# ---------------------------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------------------------


def run_pipeline() -> dict:
    prefix = CONFIG["PREFIX"]
    out_dir = Path(CONFIG["OUTPUT_DIR"])
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[{prefix.upper()}] Loading {CONFIG['INPUT_FILE']} ...")
    df = pd.read_csv(CONFIG["INPUT_FILE"])
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    initial_rows = len(df)
    print(f"  Loaded {initial_rows} rows, {len(df.columns)} columns")

    for col in df.columns:
        df[col] = df[col].apply(_clean_cell)

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["name", "brand"], keep="first").reset_index(drop=True)
    deduped = before_dedup - len(df)
    print(f"  Removed {deduped} duplicates -> {len(df)} unique products")

    dropped_records: list[dict] = []

    df["_price_parsed"] = df["price"].apply(lambda x: _extract_price(x)["value"])
    no_price = df["_price_parsed"].isna().sum()
    print(f"  Products without parseable price: {no_price}")

    def _parse_rc(row):
        stars = re.findall(r"\[(\d)\u2605\]", str(row.get("reviews", "")))
        parsed = len(stars)
        m = re.search(r"\d+", str(row.get("review_count", "")))
        col_rc = int(m.group()) if m else 0
        return max(parsed, col_rc)

    df["_review_count_tmp"] = df.apply(_parse_rc, axis=1)
    rc_values = df["_review_count_tmp"][df["_review_count_tmp"] > 0].tolist()
    review_p75 = float(np.percentile(rc_values, 75)) if rc_values else 0.0
    print(f"  Review-count p75 threshold: {review_p75:.0f}")

    print(f"  Extracting intelligence for {len(df)} products ...")
    swot_records: list[dict] = []
    semantic_records: list[dict] = []

    for _, row in df.iterrows():
        rec = build_swot_record(row, review_p75)
        srec = build_semantic_record(row, rec)
        swot_records.append(rec)
        semantic_records.append(srec)

    print("  Building knowledge graph ...")
    kg = build_knowledge_graph(swot_records)

    audit = build_audit(initial_rows, swot_records, dropped_records, kg)
    skincare_swot_records = [
        record for record in swot_records
        if record.get("domain", {}).get("domain") == "skincare"
    ]

    flat_rows = []
    for r in swot_records:
        flat_rows.append(
            {
                "product_id": r["product_id"],
                "product_name": r["product_name"],
                "brand": r["brand"],
                "price_value": r["price"]["value"],
                "price_approx": r["price"]["approximate"],
                "category": r["category"]["category"],
                "category_conf": r["category"]["confidence"],
                "positioning": r["positioning"]["positioning"],
                "positioning_conf": r["positioning"]["confidence"],
                "domain": r["domain"]["domain"],
                "rating": r["rating"],
                "review_count": r["review_count"],
                "trust_signals": "|".join(r["trust"]["signals"]),
                "trust_score": r["trust"]["score"],
                "ingredients": "|".join(i["ingredient"] for i in r["ingredients"]),
                "ingredient_count": len(r["ingredients"]),
                "claims": "|".join(c["claim"] for c in r["claims"]),
                "claim_count": len(r["claims"]),
                "audiences": "|".join(a["audience"] for a in r["audience"]),
                "audience_count": len(r["audience"]),
                "image_url": r["image_url"],
                "product_url": r["product_url"],
            }
        )
    flat_df = pd.DataFrame(flat_rows)
    skincare_flat_df = flat_df[flat_df["domain"] == "skincare"].copy()

    print(f"\n[{prefix.upper()}] Writing outputs to {out_dir} ...")

    _write_json(out_dir / f"{prefix}_products_for_swot.json", swot_records)
    _write_json(out_dir / f"{prefix}_products_for_swot_skincare_only.json", skincare_swot_records)
    _write_json(out_dir / f"{prefix}_products_clean.json", swot_records)
    _write_json(out_dir / f"{prefix}_products_semantic.json", semantic_records)
    _write_json(out_dir / f"{prefix}_product_knowledge_graph.json", kg)
    _write_json(out_dir / f"{prefix}_pipeline_audit.json", audit)

    flat_df.to_csv(out_dir / f"{prefix}_products_clean.csv", index=False, encoding="utf-8-sig")
    print(f"  OK {prefix}_products_clean.csv ({len(flat_df)} rows)")

    skincare_flat_df.to_csv(
        out_dir / f"{prefix}_products_clean_skincare_only.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(f"  OK {prefix}_products_clean_skincare_only.csv ({len(skincare_flat_df)} rows)")

    dropped_df = pd.DataFrame(dropped_records) if dropped_records else pd.DataFrame()
    dropped_df.to_csv(out_dir / f"{prefix}_dropped_records.csv", index=False)
    print(f"  OK {prefix}_dropped_records.csv ({len(dropped_df)} rows)")

    print(f"\n{'=' * 60}")
    print(f"  PIPELINE COMPLETE - {prefix.upper()}")
    print(f"{'=' * 60}")
    print(f"  Products        : {len(swot_records)}")
    print(f"  KG edges        : {len(kg)}")
    print(f"  Price coverage  : {audit['price_coverage_pct']}%")
    print(f"  Category cov.   : {audit['category_coverage_pct']}%")
    print(f"  Ingredient cov. : {audit['ingredient_coverage_pct']}%")
    print(f"  Claim coverage  : {audit['claim_coverage_pct']}%")
    print(f"  Audience cov.   : {audit['audience_coverage_pct']}%")
    print(f"  Rating coverage : {audit['rating_coverage_pct']}%")
    print(f"  Positioning dist: {audit['positioning_distribution']}")
    print(f"  Category dist.  : {audit['category_distribution']}")
    print(f"  Domain dist.    : {audit['domain_distribution']}")
    print(f"  SWOT scope      : {audit['catalog_scope_summary']}")
    print(f"  Top claims      : {list(audit['top_claims'].keys())[:5]}")
    print(f"  SPF check       : {audit['spf_quality_check']}")
    print(f"  Domain check    : {audit['domain_quality_check']}")
    print(f"  Catalog QA      : {audit['catalog_quality_checks']['status']} "
          f"({audit['catalog_quality_checks']['total_issues']} issues)")
    print(f"{'=' * 60}\n")

    return audit


# ---------------------------------------------------------------------------
# MULTI-PHARMACY RUNNER
# ---------------------------------------------------------------------------


def run_all_pharmacies(pharmacy_configs: list[dict]) -> list[dict]:
    audits = []
    for cfg in pharmacy_configs:
        CONFIG.update(cfg)
        audit = run_pipeline()
        audits.append(audit)
    return audits


if __name__ == "__main__":
    pharmacies_to_run = [
        {
            "INPUT_FILE": "/content/drive/MyDrive/Grad_Project/Seif_Pharmacy/seif_ready_for_pipeline.csv",  # Update path if needed
            "OUTPUT_DIR": "./outputs",
            "PREFIX": "seif"
        },
        {
            "INPUT_FILE": "/content/drive/MyDrive/Grad_Project/anwar/anwar_ready_for_pipeline.csv", # Update path if needed
            "OUTPUT_DIR": "./outputs",
            "PREFIX": "anwar"
        }
    ]
    
    # This will override the global CONFIG for each file and generate separate intelligence outputs
    run_all_pharmacies(pharmacies_to_run)
