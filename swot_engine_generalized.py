"""
Pharmacy - Evidence-Based SWOT Engine
===========================================

Computes brand_strengths, brand_weaknesses, market_opportunities,
and market_threats from structured product intelligence.

Each SWOT finding is backed by:
  - computed metric values
  - product-level evidence records
  - a confidence score derived from data coverage
  - a severity / magnitude rating

CLI usage:
    python swot_engine.py ^
        --products products_for_swot.json ^
        --brand brand_profile_cleaned.json ^
        --output swot_output.json

Optional competitor usage:
    python swot_engine.py ^
        --products products_for_swot.json ^
        --brand brand_profile_cleaned.json ^
        --competitors competitor1_products.json competitor2_products.json ^
        --output swot_output.json

Notebook / Colab usage:
    main([
        "--products", "/content/products_for_swot.json",
        "--brand", "/content/brand_profile_cleaned.json",
        "--output", "/content/swot_output.json",
    ])
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class Evidence:
    """A single data point that supports a SWOT finding."""

    metric: str
    value: Any
    unit: str = ""
    note: str = ""


@dataclass
class SWOTFinding:
    """One entry in a SWOT quadrant."""

    id: str
    title: str
    description: str
    evidence: list[Evidence] = field(default_factory=list)
    confidence: float = 0.0
    magnitude: str = "medium"
    data_coverage: float = 0.0
    tags: list[str] = field(default_factory=list)
    sample_products: list[str] = field(default_factory=list)


@dataclass
class SWOTOutput:
    brand_name: str
    total_products: int
    data_coverage_summary: dict[str, Any]
    brand_strengths: list[SWOTFinding]
    brand_weaknesses: list[SWOTFinding]
    market_opportunities: list[SWOTFinding]
    market_threats: list[SWOTFinding]
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _safe_mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _safe_median(values: list[float]) -> float:
    if not values:
        return 0.0
    values = sorted(values)
    mid = len(values) // 2
    if len(values) % 2:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2


def _pct(part: int | float, total: int | float) -> float:
    return round(100 * part / total, 1) if total else 0.0


def _confidence_from_coverage(coverage_pct: float) -> float:
    """
    Map data coverage percentage to confidence score.

    <20%   -> 0.3
    20-50% -> 0.5
    50-80% -> 0.7
    >=80%  -> 0.9
    """
    if coverage_pct >= 80:
        return 0.9
    if coverage_pct >= 50:
        return 0.7
    if coverage_pct >= 20:
        return 0.5
    return 0.3


def _magnitude(score: float, thresholds: tuple[float, float, float]) -> str:
    """Return low, medium, high, or critical for a score."""
    low_max, medium_max, high_max = thresholds
    if score <= low_max:
        return "low"
    if score <= medium_max:
        return "medium"
    if score <= high_max:
        return "high"
    return "critical"


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        if math.isnan(value):
            return None
        return float(value)
    return None


def _price_value(product: dict[str, Any]) -> float | None:
    price = product.get("price") or {}
    value = _as_number(price.get("value"))
    if value is None or value <= 0:
        return None
    return value


def _top_products(records: list[dict[str, Any]], n: int = 5) -> list[str]:
    """Return top-n product names by review count."""
    ranked = sorted(
        [r for r in records if (r.get("review_count") or 0) > 0],
        key=lambda r: r.get("review_count") or 0,
        reverse=True,
    )
    return [str(r.get("product_name") or r.get("name") or "Unnamed product") for r in ranked[:n]]


def _nearest_rank_percentile(values: list[int], percentile: float) -> int:
    if not values:
        return 0
    values = sorted(values)
    idx = max(0, min(len(values) - 1, math.ceil(percentile * len(values)) - 1))
    return values[idx]


def _slug(value: str) -> str:
    cleaned = []
    for ch in value.lower().strip():
        if ch.isalnum():
            cleaned.append(ch)
        elif cleaned and cleaned[-1] != "_":
            cleaned.append("_")
    return "".join(cleaned).strip("_") or "unknown"


def _load_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_serialise(payload), f, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Metrics extraction
# ---------------------------------------------------------------------------


class MetricsEngine:
    """
    Pre-computes aggregate metrics from a product list.

    Downstream SWOT rules query this object instead of re-iterating through the
    raw products each time.
    """

    def __init__(self, products: list[dict[str, Any]]):
        self.products = products
        self.n = len(products)

        self._compute_pricing()
        self._compute_categories()
        self._compute_positioning()
        self._compute_claims()
        self._compute_audience()
        self._compute_trust()
        self._compute_ingredients()
        self._compute_reviews()
        self._compute_domains()
        self._compute_coverage_summary()

    def _compute_pricing(self) -> None:
        prices = [_price_value(r) for r in self.products]
        prices = [p for p in prices if p is not None]

        self.prices = prices
        self.price_n = len(prices)
        self.price_mean = _safe_mean(prices)
        self.price_median = _safe_median(prices)

        tiers = {"budget": 0, "mid": 0, "premium": 0, "luxury": 0}
        for price in prices:
            if price < 200:
                tiers["budget"] += 1
            elif price < 500:
                tiers["mid"] += 1
            elif price < 1000:
                tiers["premium"] += 1
            else:
                tiers["luxury"] += 1

        self.price_tiers = tiers
        self.price_tier_pcts = {k: _pct(v, self.price_n) for k, v in tiers.items()}

    def _compute_categories(self) -> None:
        categories = [
            r["category"]["category"]
            for r in self.products
            if r.get("category") and r["category"].get("category")
        ]
        self.category_counter = Counter(categories)
        self.category_n = len(categories)
        self.category_coverage = _pct(self.category_n, self.n)

    def _compute_positioning(self) -> None:
        rows = [
            (r["positioning"]["positioning"], r["positioning"].get("confidence", 0))
            for r in self.products
            if r.get("positioning") and r["positioning"].get("positioning")
        ]
        self.positioning_counter = Counter(positioning for positioning, _ in rows)
        self.positioning_n = len(rows)
        self.positioning_coverage = _pct(self.positioning_n, self.n)

        conf_by_positioning: dict[str, list[float]] = defaultdict(list)
        for positioning, confidence in rows:
            numeric_confidence = _as_number(confidence)
            if numeric_confidence is not None:
                conf_by_positioning[positioning].append(numeric_confidence)

        self.positioning_confidence = {
            positioning: _safe_mean(values)
            for positioning, values in conf_by_positioning.items()
        }

    def _compute_claims(self) -> None:
        all_claims: list[str] = []
        high_conf_claims: list[str] = []
        products_with_claims = 0

        for product in self.products:
            claims = product.get("claims") or []
            if claims:
                products_with_claims += 1

            for claim in claims:
                label = claim.get("claim")
                if not label:
                    continue
                all_claims.append(label)
                confidence = _as_number(claim.get("confidence")) or 0.0
                if confidence >= 0.8:
                    high_conf_claims.append(label)

        self.claim_counter = Counter(all_claims)
        self.hi_conf_claim_counter = Counter(high_conf_claims)
        self.claims_products = products_with_claims
        self.claims_coverage = _pct(products_with_claims, self.n)

    def _compute_audience(self) -> None:
        all_audiences: list[str] = []
        products_with_audience = 0

        for product in self.products:
            audiences = product.get("audience") or []
            if audiences:
                products_with_audience += 1

            for audience in audiences:
                label = audience.get("audience")
                if label and label != "men":
                    all_audiences.append(label)

        self.audience_counter = Counter(all_audiences)
        self.audience_products = products_with_audience
        self.audience_coverage = _pct(products_with_audience, self.n)

        self.audience_claim_cross: dict[str, Counter[str]] = defaultdict(Counter)
        for product in self.products:
            audiences = [
                a["audience"]
                for a in (product.get("audience") or [])
                if a.get("audience") and a["audience"] != "men"
            ]
            claims = [
                c["claim"]
                for c in (product.get("claims") or [])
                if c.get("claim")
            ]
            for audience in audiences:
                self.audience_claim_cross[audience].update(claims)

    def _compute_trust(self) -> None:
        all_signals: list[str] = []
        products_with_trust = 0

        for product in self.products:
            trust = product.get("trust") or {}
            signals = trust.get("signals") or []
            if signals:
                products_with_trust += 1
            all_signals.extend(signals)

        self.trust_counter = Counter(all_signals)
        self.trust_products = products_with_trust
        self.trust_coverage = _pct(products_with_trust, self.n)

    def _compute_ingredients(self) -> None:
        all_ingredients: list[str] = []
        all_benefits: list[str] = []
        products_with_ingredients = 0

        for product in self.products:
            ingredients = product.get("ingredients") or []
            if ingredients:
                products_with_ingredients += 1

            for ingredient in ingredients:
                label = ingredient.get("ingredient")
                if label:
                    all_ingredients.append(label)
                all_benefits.extend(ingredient.get("benefits") or [])

        self.ingredient_counter = Counter(all_ingredients)
        self.benefit_counter = Counter(all_benefits)
        self.ingredient_products = products_with_ingredients
        self.ingredient_coverage = _pct(products_with_ingredients, self.n)

    def _compute_reviews(self) -> None:
        ratings: list[float] = []
        review_counts: list[int] = []

        for product in self.products:
            rating = _as_number(product.get("rating"))
            review_count = _as_number(product.get("review_count"))

            if rating is not None:
                ratings.append(rating)
            if review_count is not None and review_count > 0:
                review_counts.append(int(review_count))

        self.rating_values = ratings
        self.review_counts = review_counts
        self.rating_n = len(ratings)
        self.rating_mean = _safe_mean(ratings)
        self.review_n = len(review_counts)
        self.review_mean = _safe_mean(review_counts)
        self.review_median = _safe_median([float(x) for x in review_counts])
        self.review_coverage = _pct(self.review_n, self.n)
        self.review_p90 = _nearest_rank_percentile(review_counts, 0.90)
        self.high_volume_products = [
            product
            for product in self.products
            if (product.get("review_count") or 0) >= self.review_p90 and self.review_p90 > 0
        ]

    def _compute_domains(self) -> None:
        domains = [
            r["domain"]["domain"]
            for r in self.products
            if r.get("domain") and r["domain"].get("domain")
        ]
        self.domain_counter = Counter(domains)
        self.domain_n = len(domains)
        self.domain_coverage = _pct(self.domain_n, self.n)

    def _compute_coverage_summary(self) -> None:
        self.coverage_summary = {
            "total_products": self.n,
            "price_coverage_pct": _pct(self.price_n, self.n),
            "category_coverage_pct": self.category_coverage,
            "positioning_coverage_pct": self.positioning_coverage,
            "claims_coverage_pct": self.claims_coverage,
            "audience_coverage_pct": self.audience_coverage,
            "trust_coverage_pct": self.trust_coverage,
            "ingredient_coverage_pct": self.ingredient_coverage,
            "rating_coverage_pct": _pct(self.rating_n, self.n),
            "review_count_coverage_pct": self.review_coverage,
            "domain_coverage_pct": self.domain_coverage,
        }

    def average_price_for(self, predicate: Callable[[dict[str, Any]], bool]) -> float:
        prices = [
            price
            for product in self.products
            if predicate(product)
            for price in [_price_value(product)]
            if price is not None
        ]
        return _safe_mean(prices)

    def brand_price_means(self) -> dict[str, float]:
        values: dict[str, list[float]] = defaultdict(list)
        for product in self.products:
            brand = product.get("brand")
            price = _price_value(product)
            if brand and price is not None:
                values[str(brand)].append(price)
        return {brand: _safe_mean(prices) for brand, prices in values.items()}

    def brand_set(self) -> set[str]:
        return {
            str(product.get("brand")).strip().lower()
            for product in self.products
            if product.get("brand")
        }


# ---------------------------------------------------------------------------
# SWOT rules: strengths
# ---------------------------------------------------------------------------


class StrengthsEngine:
    def __init__(self, metrics: MetricsEngine, brand: dict[str, Any]):
        self.m = metrics
        self.brand = brand
        self.brand_name = brand.get("brand_name", "The brand")
        self.products = metrics.products
        self.findings: list[SWOTFinding] = []

    def run(self) -> list[SWOTFinding]:
        self._broad_price_accessibility()
        self._dual_positioning_strategy()
        self._moisturizer_category_leadership()
        self._brightening_claim_dominance()
        self._review_volume_social_proof()
        self._brand_trust_infrastructure()
        self._clinical_anchor_brands()
        return self.findings

    def _broad_price_accessibility(self) -> None:
        tiers = self.m.price_tiers
        tier_pcts = self.m.price_tier_pcts
        active_tiers = [tier for tier, pct in tier_pcts.items() if pct >= 10]

        if len(active_tiers) < 3:
            return

        self.findings.append(
            SWOTFinding(
                id="S1_price_range_accessibility",
                title="Broad price accessibility across market tiers",
                description=(
                    f"{self.brand_name}'s catalog spans multiple price tiers, from budget products "
                    "through premium and luxury options. This gives the brand room to "
                    "serve value-seeking shoppers while still protecting margin in "
                    f"higher price bands; the mid tier is {tier_pcts['mid']}% of priced SKUs."
                ),
                evidence=[
                    Evidence("budget_products", tiers["budget"], "products", f"{tier_pcts['budget']}% under 200 EGP"),
                    Evidence("mid_products", tiers["mid"], "products", f"{tier_pcts['mid']}% from 200-500 EGP"),
                    Evidence("premium_products", tiers["premium"], "products", f"{tier_pcts['premium']}% from 500-1,000 EGP"),
                    Evidence("luxury_products", tiers["luxury"], "products", f"{tier_pcts['luxury']}% at 1,000+ EGP"),
                    Evidence("price_mean", round(self.m.price_mean), "EGP", "mean catalog price"),
                    Evidence("price_median", round(self.m.price_median), "EGP", "median catalog price"),
                ],
                confidence=_confidence_from_coverage(_pct(self.m.price_n, self.m.n)),
                magnitude="high",
                data_coverage=_pct(self.m.price_n, self.m.n),
                tags=["pricing", "accessibility", "market_coverage"],
            )
        )

    def _dual_positioning_strategy(self) -> None:
        positioning = self.m.positioning_counter
        mass = positioning.get("mass_market", 0)
        premium = positioning.get("premium", 0)
        natural = positioning.get("natural", 0)

        mass_pct = _pct(mass, self.m.n)
        premium_pct = _pct(premium, self.m.n)
        natural_pct = _pct(natural, self.m.n)

        if mass_pct < 15 or premium_pct < 10:
            return

        avg_premium_price = self.m.average_price_for(
            lambda p: p.get("positioning", {}).get("positioning") == "premium"
        )

        self.findings.append(
            SWOTFinding(
                id="S2_dual_positioning_strategy",
                title="Simultaneous mass-market reach and premium revenue lane",
                description=(
                    f"{mass_pct}% of the catalog is positioned as mass market while "
                    f"{premium_pct}% is premium, giving {self.brand_name} both a traffic-driving "
                    "everyday segment and a higher-margin revenue lane. The natural "
                    f"segment adds a third path at {natural_pct}% of the catalog."
                ),
                evidence=[
                    Evidence("mass_market_products", mass, "products", f"{mass_pct}% of catalog"),
                    Evidence("premium_products", premium, "products", f"{premium_pct}% of catalog"),
                    Evidence("premium_avg_price", round(avg_premium_price), "EGP", "average premium-positioned price"),
                    Evidence("natural_products", natural, "products", f"{natural_pct}% of catalog"),
                    Evidence("clinical_products", positioning.get("clinical", 0), "products", "specialist segment anchor"),
                ],
                confidence=_confidence_from_coverage(self.m.positioning_coverage),
                magnitude="high",
                data_coverage=self.m.positioning_coverage,
                tags=["positioning", "revenue_mix", "market_segmentation"],
            )
        )

    def _moisturizer_category_leadership(self) -> None:
        categories = self.m.category_counter
        moisturizer_n = categories.get("moisturizer", 0)
        moisturizer_pct = _pct(moisturizer_n, self.m.category_n)

        if moisturizer_pct < 40:
            return

        moisturizer_products = [
            product
            for product in self.products
            if product.get("category", {}).get("category") == "moisturizer"
        ]

        self.findings.append(
            SWOTFinding(
                id="S3_moisturizer_category_leadership",
                title="Dominant moisturizer depth makes hydration a core identity",
                description=(
                    f"Moisturizers represent {moisturizer_pct}% of {self.brand_name}'s categorized "
                    f"skincare catalog ({moisturizer_n} products). That depth creates "
                    "a clear hydration destination, improves internal cross-sell paths, "
                    "and strengthens category-level search relevance."
                ),
                evidence=[
                    Evidence("moisturizer_count", moisturizer_n, "products", f"{moisturizer_pct}% of categorized catalog"),
                    Evidence("cleanser_count", categories.get("facial_cleanser", 0), "products", "second category benchmark"),
                    Evidence("serum_count", categories.get("serum", 0), "products", "active-led growth category"),
                    Evidence("sunscreen_count", categories.get("sunscreen", 0), "products", "SPF gap signal"),
                ],
                confidence=_confidence_from_coverage(self.m.category_coverage),
                magnitude="high",
                data_coverage=self.m.category_coverage,
                tags=["category_dominance", "hydration", "seo"],
                sample_products=_top_products(moisturizer_products),
            )
        )

    def _brightening_claim_dominance(self) -> None:
        claims = self.m.hi_conf_claim_counter
        brightening = claims.get("brightening", 0)
        hydration = claims.get("hydration", 0)
        anti_acne = claims.get("anti_acne", 0)

        if brightening < 50:
            return

        self.findings.append(
            SWOTFinding(
                id="S4_brightening_claim_leadership",
                title="Brightening and hydration dominate product claims",
                description=(
                    f"{self.brand_name} carries {brightening} high-confidence brightening products "
                    f"and {hydration} high-confidence hydration products. These two "
                    "claim families match high-demand skincare concerns and give the brand "
                    "a strong content and merchandising base."
                ),
                evidence=[
                    Evidence("brightening_products", brightening, "products", f"{_pct(brightening, self.m.n)}% of catalog"),
                    Evidence("hydration_products", hydration, "products", f"{_pct(hydration, self.m.n)}% of catalog"),
                    Evidence("anti_acne_products", anti_acne, "products", "third claim benchmark"),
                    Evidence("anti_aging_products", claims.get("anti_aging", 0), "products", "premium claim benchmark"),
                    Evidence("claims_coverage", self.m.claims_coverage, "%", "products with at least one extracted claim"),
                ],
                confidence=_confidence_from_coverage(self.m.claims_coverage),
                magnitude="high",
                data_coverage=self.m.claims_coverage,
                tags=["claims", "brightening", "hydration", "market_alignment"],
            )
        )

    def _review_volume_social_proof(self) -> None:
        high_volume_products = self.m.high_volume_products
        if not high_volume_products:
            return

        total_reviews = sum(product.get("review_count", 0) or 0 for product in high_volume_products)
        max_reviews = max((product.get("review_count", 0) or 0 for product in high_volume_products), default=0)

        self.findings.append(
            SWOTFinding(
                id="S5_review_volume_social_proof",
                title="Top products carry strong social proof",
                description=(
                    f"Products at or above the p90 review threshold ({self.m.review_p90} "
                    f"reviews) collectively hold {total_reviews:,} reviews. Review "
                    "density on these anchor products can support conversion, search "
                    "ranking, and consumer confidence, even if the broader catalog is sparse."
                ),
                evidence=[
                    Evidence("high_volume_product_count", len(high_volume_products), "products", "at or above p90 review threshold"),
                    Evidence("total_reviews_top_decile", total_reviews, "reviews", "aggregated on high-volume products"),
                    Evidence("max_review_count", max_reviews, "reviews", "highest single-product review count"),
                    Evidence("review_count_coverage", self.m.review_coverage, "%", "products with at least one review"),
                ],
                confidence=_confidence_from_coverage(self.m.review_coverage),
                magnitude="medium",
                data_coverage=self.m.review_coverage,
                tags=["social_proof", "reviews", "trust", "conversion"],
                sample_products=_top_products(high_volume_products),
            )
        )

    def _brand_trust_infrastructure(self) -> None:
        brand_signals = self.brand.get("marketing_assets", {}).get("trust_signals", [])
        social = self.brand.get("social_channels", {})
        social_count = len([value for value in social.values() if value])

        if len(brand_signals) < 5:
            return

        self.findings.append(
            SWOTFinding(
                id="S6_brand_trust_infrastructure",
                title="Strong platform-level trust infrastructure",
                description=(
                    f"{self.brand_name} has {len(brand_signals)} platform-level trust signals "
                    "covering common e-commerce concerns such as delivery, payment, "
                    "returns, and loyalty. Combined with active social channels, this "
                    "creates a trust layer above individual product-page evidence."
                ),
                evidence=[
                    Evidence("platform_trust_signals", len(brand_signals), "signals", "on-site trust elements"),
                    Evidence("social_channels", social_count, "channels", ", ".join(social.keys())),
                    Evidence("product_trust_signals", self.m.trust_products, "products", f"{self.m.trust_coverage}% carry product-level trust signals"),
                ],
                confidence=0.95,
                magnitude="high",
                data_coverage=100.0,
                tags=["trust", "brand", "delivery", "loyalty", "ecommerce"],
            )
        )

    def _clinical_anchor_brands(self) -> None:
        clinical_brands: dict[str, list[float]] = defaultdict(list)
        for product in self.products:
            if product.get("positioning", {}).get("positioning") != "clinical":
                continue
            brand = product.get("brand")
            rating = _as_number(product.get("rating"))
            if brand and rating is not None:
                clinical_brands[str(brand)].append(rating)

        if not clinical_brands:
            return

        top_clinical = sorted(
            clinical_brands.items(),
            key=lambda item: (-_safe_mean(item[1]), -len(item[1]), item[0]),
        )[:5]
        clinical_count = self.m.positioning_counter.get("clinical", 0)
        clinical_pct = _pct(clinical_count, self.m.n)
        clinical_avg_price = self.m.average_price_for(
            lambda p: p.get("positioning", {}).get("positioning") == "clinical"
        )

        self.findings.append(
            SWOTFinding(
                id="S7_clinical_anchor_brands",
                title="Clinical brands anchor dermatological credibility",
                description=(
                    f"Clinical-positioned products represent {clinical_pct}% of the "
                    f"catalog ({clinical_count} products), but the rated clinical brands "
                    f"can still function as credibility anchors for {self.brand_name}'s pharmacy-led "
                    "skincare positioning."
                ),
                evidence=[
                    Evidence("clinical_product_count", clinical_count, "products", f"{clinical_pct}% of catalog"),
                    Evidence("clinical_avg_price", round(clinical_avg_price), "EGP", "average clinical-positioned price"),
                    *[
                        Evidence(
                            f"brand_{_slug(brand)}_avg_rating",
                            round(_safe_mean(ratings), 2),
                            "stars",
                            f"{brand} - {len(ratings)} rated products",
                        )
                        for brand, ratings in top_clinical
                    ],
                ],
                confidence=_confidence_from_coverage(_pct(self.m.rating_n, self.m.n)),
                magnitude="medium",
                data_coverage=_pct(self.m.rating_n, self.m.n),
                tags=["clinical", "brand_equity", "dermatology", "premium"],
                sample_products=[brand for brand, _ in top_clinical],
            )
        )


# ---------------------------------------------------------------------------
# SWOT rules: weaknesses
# ---------------------------------------------------------------------------


class WeaknessesEngine:
    def __init__(self, metrics: MetricsEngine, brand: dict[str, Any]):
        self.m = metrics
        self.brand_name = brand.get("brand_name", "The brand")
        self.products = metrics.products
        self.findings: list[SWOTFinding] = []

    def run(self) -> list[SWOTFinding]:
        self._sunscreen_category_gap()
        self._clinical_segment_underdevelopment()
        self._acne_audience_targeting_mismatch()
        self._ingredient_transparency_deficit()
        self._rating_coverage_gap()
        self._sensitive_skin_underservice()
        self._catalog_non_skincare_dilution()
        return self.findings

    def _sunscreen_category_gap(self) -> None:
        sunscreen_n = self.m.category_counter.get("sunscreen", 0)
        moisturizer_n = self.m.category_counter.get("moisturizer", 0)
        sunscreen_pct = _pct(sunscreen_n, self.m.n)
        ratio = round(moisturizer_n / max(sunscreen_n, 1), 1)

        if sunscreen_pct > 8:
            return

        self.findings.append(
            SWOTFinding(
                id="W1_sunscreen_category_gap",
                title="Underdeveloped sunscreen category despite climate fit",
                description=(
                    f"Sunscreen products represent only {sunscreen_pct}% of the catalog "
                    f"({sunscreen_n} products), while moisturizers account for "
                    f"{moisturizer_n} products. That creates a {ratio}x category-depth "
                    "gap in a market where SPF is a natural pharmacy-led skincare need."
                ),
                evidence=[
                    Evidence("sunscreen_products", sunscreen_n, "products", f"{sunscreen_pct}% of catalog"),
                    Evidence("moisturizer_products", moisturizer_n, "products", f"{ratio}x sunscreen count"),
                    Evidence("category_coverage", self.m.category_coverage, "%", "products with category labels"),
                ],
                confidence=_confidence_from_coverage(self.m.category_coverage),
                magnitude="high",
                data_coverage=self.m.category_coverage,
                tags=["category_gap", "sunscreen", "spf", "climate_mismatch"],
            )
        )

    def _clinical_segment_underdevelopment(self) -> None:
        clinical_n = self.m.positioning_counter.get("clinical", 0)
        clinical_pct = _pct(clinical_n, self.m.n)
        dermatologist_signals = self.m.trust_counter.get("dermatologist_positioning", 0)
        clinical_avg_price = self.m.average_price_for(
            lambda p: p.get("positioning", {}).get("positioning") == "clinical"
        )

        if clinical_pct > 15:
            return

        self.findings.append(
            SWOTFinding(
                id="W2_clinical_segment_underdevelopment",
                title="Clinical and dermocosmetic segment is underdeveloped",
                description=(
                    f"Only {clinical_n} products ({clinical_pct}% of the catalog) carry "
                    f"clinical positioning. If {self.brand_name} wants to credibly own pharmacy-led "
                    "dermocosmetics, this segment needs more depth and clearer product-page "
                    "trust signals."
                ),
                evidence=[
                    Evidence("clinical_positioned_products", clinical_n, "products", f"{clinical_pct}% of catalog"),
                    Evidence("dermatologist_trust_signals", dermatologist_signals, "products", "products with dermatologist trust signal"),
                    Evidence("clinical_avg_price", round(clinical_avg_price), "EGP", "average clinical-positioned price"),
                    Evidence("mass_market_products", self.m.positioning_counter.get("mass_market", 0), "products", "comparison segment"),
                ],
                confidence=_confidence_from_coverage(self.m.positioning_coverage),
                magnitude="high",
                data_coverage=self.m.positioning_coverage,
                tags=["clinical", "positioning_gap", "dermocosmetics"],
            )
        )

    def _acne_audience_targeting_mismatch(self) -> None:
        anti_acne_claims = self.m.claim_counter.get("anti_acne", 0)
        acne_prone_audience = self.m.audience_counter.get("acne_prone", 0)

        if anti_acne_claims < 50:
            return

        mismatch_ratio = anti_acne_claims / max(acne_prone_audience, 1)

        self.findings.append(
            SWOTFinding(
                id="W3_acne_audience_targeting_mismatch",
                title="Anti-acne claims are not matched by acne-prone targeting",
                description=(
                    f"{self.brand_name} has {anti_acne_claims} anti-acne claim records but only "
                    f"{acne_prone_audience} acne-prone audience tags, a "
                    f"{round(mismatch_ratio, 1)}x mismatch. The products may exist, "
                    "but the targeting layer is too thin for concern-led shopping."
                ),
                evidence=[
                    Evidence("anti_acne_claim_products", anti_acne_claims, "products", "products carrying anti-acne claim"),
                    Evidence("acne_prone_audience_tagged", acne_prone_audience, "products", "products targeted to acne-prone audience"),
                    Evidence("targeting_gap_ratio", round(mismatch_ratio, 1), "x", "claims-to-audience mismatch"),
                ],
                confidence=min(
                    _confidence_from_coverage(self.m.claims_coverage),
                    _confidence_from_coverage(self.m.audience_coverage),
                ),
                magnitude="critical",
                data_coverage=max(self.m.claims_coverage, self.m.audience_coverage),
                tags=["audience_mismatch", "acne", "targeting", "campaign_readiness"],
            )
        )

    def _ingredient_transparency_deficit(self) -> None:
        ingredient_pct = self.m.ingredient_coverage
        if ingredient_pct > 60:
            return

        self.findings.append(
            SWOTFinding(
                id="W4_ingredient_transparency_deficit",
                title="Ingredient transparency is weak",
                description=(
                    f"Only {self.m.ingredient_products} of {self.m.n} products "
                    f"({ingredient_pct}%) have extractable ingredient data. This limits "
                    "digital shelf quality, ingredient-led search, skincare matching, "
                    "and consumer confidence for ingredient-aware shoppers."
                ),
                evidence=[
                    Evidence("products_with_ingredients", self.m.ingredient_products, "products", f"{ingredient_pct}% of catalog"),
                    Evidence("products_missing_ingredients", self.m.n - self.m.ingredient_products, "products", f"{round(100 - ingredient_pct, 1)}% of catalog"),
                ],
                confidence=0.95,
                magnitude="high",
                data_coverage=100.0,
                tags=["ingredients", "transparency", "digital_shelf", "personalization"],
            )
        )

    def _rating_coverage_gap(self) -> None:
        rated_pct = _pct(self.m.rating_n, self.m.n)
        if rated_pct > 50:
            return

        self.findings.append(
            SWOTFinding(
                id="W5_rating_coverage_gap",
                title="Star ratings are missing across most of the catalog",
                description=(
                    f"Only {self.m.rating_n} of {self.m.n} products ({rated_pct}%) "
                    "carry star ratings. Sparse rating coverage weakens trust and makes "
                    "it easier for competitors with richer review data to win the final "
                    "conversion."
                ),
                evidence=[
                    Evidence("rated_products", self.m.rating_n, "products", f"{rated_pct}% of catalog"),
                    Evidence("unrated_products", self.m.n - self.m.rating_n, "products", "no star rating"),
                    Evidence("median_review_count", round(self.m.review_median, 1), "reviews", "median among products with reviews"),
                    Evidence("mean_rating_on_rated", round(self.m.rating_mean, 2), "stars", "average among rated products"),
                ],
                confidence=0.95,
                magnitude="high",
                data_coverage=100.0,
                tags=["ratings", "social_proof", "conversion", "trust_gap"],
            )
        )

    def _sensitive_skin_underservice(self) -> None:
        sensitive_n = self.m.audience_counter.get("sensitive_skin", 0)
        dry_n = self.m.audience_counter.get("dry_skin", 0)
        oily_n = self.m.audience_counter.get("oily_skin", 0)

        if sensitive_n > oily_n and sensitive_n > 100:
            return

        self.findings.append(
            SWOTFinding(
                id="W6_sensitive_skin_underservice",
                title="Sensitive skin is underrepresented in targeting",
                description=(
                    f"{sensitive_n} products are explicitly targeted to sensitive skin, "
                    f"compared with {dry_n} dry-skin and {oily_n} oily-skin tags. "
                    "This creates a missed opportunity for a high-trust, pharmacy-fit "
                    "consumer segment."
                ),
                evidence=[
                    Evidence("sensitive_skin_products", sensitive_n, "products", "targeted to sensitive skin"),
                    Evidence("dry_skin_products", dry_n, "products", "targeted to dry skin"),
                    Evidence("oily_skin_products", oily_n, "products", "targeted to oily skin"),
                    Evidence("audience_coverage", self.m.audience_coverage, "%", "products with audience tags"),
                ],
                confidence=_confidence_from_coverage(self.m.audience_coverage),
                magnitude="medium",
                data_coverage=self.m.audience_coverage,
                tags=["sensitive_skin", "audience_gap", "targeting"],
            )
        )

    def _catalog_non_skincare_dilution(self) -> None:
        skincare_n = self.m.domain_counter.get("skincare", 0)
        other_n = self.m.domain_counter.get("other", 0)
        haircare_n = self.m.domain_counter.get("haircare", 0)
        supplement_n = self.m.domain_counter.get("supplement", 0)
        non_skincare_n = other_n + haircare_n + supplement_n
        non_skincare_pct = _pct(non_skincare_n, self.m.n)

        if non_skincare_pct < 10:
            return

        self.findings.append(
            SWOTFinding(
                id="W7_catalog_domain_dilution",
                title="Non-skincare products dilute category focus",
                description=(
                    f"{non_skincare_n} products ({non_skincare_pct}%) fall outside "
                    f"skincare. If {self.brand_name} is positioning itself as a skincare destination, "
                    "domain dilution can weaken topical authority, merchandising clarity, "
                    "and SEO relevance."
                ),
                evidence=[
                    Evidence("skincare_products", skincare_n, "products", f"{_pct(skincare_n, self.m.n)}% of catalog"),
                    Evidence("non_skincare_products", non_skincare_n, "products", f"{non_skincare_pct}% of catalog"),
                    Evidence("haircare_products", haircare_n, "products", "largest non-skincare domain if present"),
                    Evidence("other_domain_products", other_n, "products", "unclassified or general domain"),
                ],
                confidence=_confidence_from_coverage(self.m.domain_coverage),
                magnitude="low",
                data_coverage=self.m.domain_coverage,
                tags=["catalog_focus", "domain_dilution", "seo"],
            )
        )


# ---------------------------------------------------------------------------
# SWOT rules: opportunities
# ---------------------------------------------------------------------------


class OpportunitiesEngine:
    def __init__(
        self,
        metrics: MetricsEngine,
        brand: dict[str, Any],
        competitor_metrics: list[MetricsEngine] | None = None,
    ):
        self.m = metrics
        self.brand_name = brand.get("brand_name", "The brand")
        self.products = metrics.products
        self.competitors = competitor_metrics or []
        self.findings: list[SWOTFinding] = []

    def run(self) -> list[SWOTFinding]:
        self._spf_market_expansion()
        self._anti_aging_underexplored()
        self._serum_premium_growth()
        self._acne_prone_dedicated_line()
        self._hyperpigmentation_whitespace()

        if self.competitors:
            self._cross_pharmacy_price_gaps()
            self._competitor_assortment_gaps()
        else:
            self._placeholder_competitor_opportunity()

        return self.findings

    def _spf_market_expansion(self) -> None:
        sunscreen_n = self.m.category_counter.get("sunscreen", 0)
        sunscreen_pct = _pct(sunscreen_n, self.m.n)
        target_count = max(80, sunscreen_n * 3)

        self.findings.append(
            SWOTFinding(
                id="O1_spf_market_expansion",
                title="Sunscreen expansion can fill a high-fit catalog gap",
                description=(
                    f"{self.brand_name} currently has {sunscreen_n} sunscreen products "
                    f"({sunscreen_pct}% of catalog). Expanding SPF depth to roughly "
                    f"{target_count} SKUs would create a stronger pharmacy-led sun-care "
                    "destination and directly address the sunscreen weakness."
                ),
                evidence=[
                    Evidence("current_sunscreen_products", sunscreen_n, "products", f"{sunscreen_pct}% of catalog"),
                    Evidence("target_expansion", target_count, "products", "suggested near-term range"),
                    Evidence("category_coverage", self.m.category_coverage, "%", "products with category labels"),
                ],
                confidence=_confidence_from_coverage(self.m.category_coverage),
                magnitude="high",
                data_coverage=self.m.category_coverage,
                tags=["sunscreen", "spf", "market_expansion", "dermatology"],
            )
        )

    def _anti_aging_underexplored(self) -> None:
        anti_aging = self.m.claim_counter.get("anti_aging", 0)
        brightening = self.m.claim_counter.get("brightening", 0)
        anti_aging_pct = _pct(anti_aging, self.m.n)
        brightening_pct = _pct(brightening, self.m.n)

        if anti_aging_pct > 15:
            return

        self.findings.append(
            SWOTFinding(
                id="O2_anti_aging_market_opportunity",
                title="Anti-aging claim space is underexplored",
                description=(
                    f"Anti-aging products ({anti_aging}, {anti_aging_pct}% of catalog) "
                    f"are materially outnumbered by brightening products ({brightening}, "
                    f"{brightening_pct}%). This suggests room to grow retinol, peptide, "
                    "firming, and repair-led ranges at higher price points."
                ),
                evidence=[
                    Evidence("anti_aging_products", anti_aging, "products", f"{anti_aging_pct}% of catalog"),
                    Evidence("brightening_products", brightening, "products", f"{brightening_pct}% comparison benchmark"),
                    Evidence("anti_aging_benefit_ingredients", self.m.benefit_counter.get("anti_aging", 0), "ingredients", "ingredient-level anti-aging signals"),
                ],
                confidence=_confidence_from_coverage(self.m.claims_coverage),
                magnitude="medium",
                data_coverage=self.m.claims_coverage,
                tags=["anti_aging", "retinol", "premium_segment", "demographics"],
            )
        )

    def _serum_premium_growth(self) -> None:
        serum_n = self.m.category_counter.get("serum", 0)
        serum_pct = _pct(serum_n, self.m.n)
        premium_serum_prices = [
            price
            for product in self.products
            if product.get("category", {}).get("category") == "serum"
            and product.get("positioning", {}).get("positioning") == "premium"
            for price in [_price_value(product)]
            if price is not None
        ]
        avg_premium_serum = _safe_mean(premium_serum_prices)
        target_count = max(250, serum_n + 50)

        self.findings.append(
            SWOTFinding(
                id="O3_serum_premium_growth",
                title="Serums are a high-margin growth opportunity",
                description=(
                    f"Serums account for {serum_n} products ({serum_pct}% of catalog). "
                    f"Premium-positioned serums average EGP {round(avg_premium_serum)}, "
                    "making the category attractive for active-ingredient education and "
                    "higher-margin merchandising."
                ),
                evidence=[
                    Evidence("serum_count", serum_n, "products", f"{serum_pct}% of catalog"),
                    Evidence("premium_serum_avg_price", round(avg_premium_serum), "EGP", "premium serum average price"),
                    Evidence("premium_serum_count", len(premium_serum_prices), "products", "premium-positioned serums with price"),
                    Evidence("target_serum_depth", target_count, "products", "suggested longer-term SKU depth"),
                ],
                confidence=_confidence_from_coverage(min(self.m.category_coverage, _pct(self.m.price_n, self.m.n))),
                magnitude="medium",
                data_coverage=self.m.category_coverage,
                tags=["serums", "premium", "actives", "growth"],
            )
        )

    def _acne_prone_dedicated_line(self) -> None:
        acne_audience = self.m.audience_counter.get("acne_prone", 0)
        anti_acne = self.m.claim_counter.get("anti_acne", 0)
        targeting_gap = max(anti_acne - acne_audience, 0)

        self.findings.append(
            SWOTFinding(
                id="O4_acne_dedicated_collection",
                title="A dedicated acne collection can unlock existing product depth",
                description=(
                    f"{self.brand_name} has {anti_acne} anti-acne claim records but only "
                    f"{acne_audience} acne-prone audience tags. A curated Acne Edit "
                    "can improve discovery with minimal new assortment investment."
                ),
                evidence=[
                    Evidence("anti_acne_claim_products", anti_acne, "products", "already carry anti-acne claims"),
                    Evidence("acne_audience_tagged", acne_audience, "products", "currently targeted to acne audience"),
                    Evidence("targeting_gap", targeting_gap, "products", "claim depth not matched by targeting"),
                ],
                confidence=min(
                    _confidence_from_coverage(self.m.claims_coverage),
                    _confidence_from_coverage(self.m.audience_coverage),
                ),
                magnitude="medium",
                data_coverage=max(self.m.claims_coverage, self.m.audience_coverage),
                tags=["acne", "curation", "collection", "zero_cost_opportunity"],
            )
        )

    def _hyperpigmentation_whitespace(self) -> None:
        hyperpigmentation = self.m.claim_counter.get("hyperpigmentation", 0)
        brightening = self.m.claim_counter.get("brightening", 0)
        ratio = hyperpigmentation / max(brightening, 1)

        self.findings.append(
            SWOTFinding(
                id="O5_hyperpigmentation_specialist_positioning",
                title="Hyperpigmentation can become a specialist positioning lane",
                description=(
                    f"{self.brand_name} has {hyperpigmentation} hyperpigmentation claim records "
                    f"against {brightening} broader brightening claim records. Turning "
                    "specific hyperpigmentation products into a dedicated content and "
                    "curation lane would create a more clinical, high-intent journey."
                ),
                evidence=[
                    Evidence("hyperpigmentation_products", hyperpigmentation, "products", "specific hyperpigmentation claim"),
                    Evidence("brightening_products", brightening, "products", "general brightening claim"),
                    Evidence("specificity_ratio", round(ratio, 2), "", "hyperpigmentation-to-brightening ratio"),
                ],
                confidence=_confidence_from_coverage(self.m.claims_coverage),
                magnitude="medium",
                data_coverage=self.m.claims_coverage,
                tags=["hyperpigmentation", "specialist", "dermatology", "content_strategy"],
            )
        )

    def _cross_pharmacy_price_gaps(self) -> None:
        brand_prices = self.m.brand_price_means()
        gaps: list[tuple[str, int, int, int]] = []

        for competitor in self.competitors:
            competitor_prices = competitor.brand_price_means()
            for brand in set(brand_prices) & set(competitor_prices):
                competitor_avg = competitor_prices[brand]
                if competitor_avg <= 0:
                    continue
                brand_avg = brand_prices[brand]
                diff_pct = (brand_avg - competitor_avg) / competitor_avg * 100
                if abs(diff_pct) > 10:
                    gaps.append((brand, round(brand_avg), round(competitor_avg), round(diff_pct)))

        if not gaps:
            return

        gaps = sorted(gaps, key=lambda row: abs(row[3]), reverse=True)
        self.findings.append(
            SWOTFinding(
                id="O6_price_competitiveness_gaps",
                title="Cross-pharmacy price gaps create pricing opportunities",
                description=(
                    f"Found {len(gaps)} shared-brand price gaps where {self.brand_name} differs "
                    "from competitor averages by more than 10%. These brands should be "
                    "reviewed for price-match, premiumization, or promotion strategy."
                ),
                evidence=[
                    Evidence(
                        f"brand_{_slug(brand)}",
                        brand_price,
                        "EGP",
                        f"{self.brand_name} EGP {brand_price} vs competitor EGP {competitor_price} ({diff_pct:+d}%)",
                    )
                    for brand, brand_price, competitor_price, diff_pct in gaps[:10]
                ],
                confidence=0.8,
                magnitude="medium",
                data_coverage=min(_pct(self.m.price_n, self.m.n), *[_pct(c.price_n, c.n) for c in self.competitors]),
                tags=["pricing", "competitive", "cross_pharmacy"],
            )
        )

    def _competitor_assortment_gaps(self) -> None:
        target_brands = self.m.brand_set()
        competitor_brand_counter: Counter[str] = Counter()

        for competitor in self.competitors:
            competitor_brand_counter.update(competitor.brand_set() - target_brands)

        missing = competitor_brand_counter.most_common(10)
        if not missing:
            return

        self.findings.append(
            SWOTFinding(
                id="O7_competitor_assortment_gaps",
                title="Competitor-only brands reveal assortment expansion options",
                description=(
                    f"Competitor files contain {len(competitor_brand_counter)} brands "
                    f"not found in {self.brand_name}'s current enriched catalog. The most repeated "
                    "competitor-only brands are candidates for procurement review."
                ),
                evidence=[
                    Evidence(f"missing_brand_{_slug(brand)}", count, "competitors", f"present in competitor data but absent from {self.brand_name}")
                    for brand, count in missing
                ],
                confidence=0.75,
                magnitude="medium",
                data_coverage=100.0,
                tags=["assortment", "competitor_analysis", "procurement"],
            )
        )

    def _placeholder_competitor_opportunity(self) -> None:
        self.findings.append(
            SWOTFinding(
                id="O_competitor_gaps_pending",
                title="[Pending] Cross-pharmacy opportunities require competitor data",
                description=(
                    "True market opportunities such as competitor-only brands, category "
                    "whitespace, and price gaps require enriched competitor product files. "
                    "Re-run this engine with --competitors once those files are ready."
                ),
                evidence=[
                    Evidence("brand_products", self.m.n, "products", f"current enriched {self.brand_name} catalog"),
                    Evidence("competitor_files", 0, "files", "no competitor files supplied"),
                ],
                confidence=0.0,
                magnitude="critical",
                data_coverage=0.0,
                tags=["competitor_analysis", "pending", "cross_pharmacy"],
            )
        )


# ---------------------------------------------------------------------------
# SWOT rules: threats
# ---------------------------------------------------------------------------


class ThreatsEngine:
    def __init__(
        self,
        metrics: MetricsEngine,
        brand: dict[str, Any],
        competitor_metrics: list[MetricsEngine] | None = None,
    ):
        self.m = metrics
        self.brand = brand
        self.brand_name = brand.get("brand_name", "The brand")
        self.competitors = competitor_metrics or []
        self.findings: list[SWOTFinding] = []

    def run(self) -> list[SWOTFinding]:
        self._review_desert_conversion_risk()
        self._mass_market_commoditisation()
        self._ingredient_misinformation_risk()
        self._clinical_competition_risk()

        if self.competitors:
            self._competitor_strength_threats()
        else:
            self._placeholder_competitor_threat()

        return self.findings

    def _review_desert_conversion_risk(self) -> None:
        unrated = self.m.n - self.m.rating_n
        unrated_pct = _pct(unrated, self.m.n)

        self.findings.append(
            SWOTFinding(
                id="T1_review_desert_conversion_risk",
                title="Sparse reviews create conversion risk",
                description=(
                    f"{unrated} products ({unrated_pct}%) have no star rating. In a "
                    "price-sensitive e-commerce journey, competitors with richer ratings "
                    "and review counts can win conversions even when assortment overlaps."
                ),
                evidence=[
                    Evidence("unrated_products", unrated, "products", f"{unrated_pct}% of catalog"),
                    Evidence("median_review_count", round(self.m.review_median, 1), "reviews", "median among reviewed products"),
                    Evidence("rating_coverage", _pct(self.m.rating_n, self.m.n), "%", "products with star ratings"),
                ],
                confidence=0.9,
                magnitude="high",
                data_coverage=100.0,
                tags=["reviews", "ugc", "conversion_risk", "competitive_threat"],
            )
        )

    def _mass_market_commoditisation(self) -> None:
        mass_market_n = self.m.positioning_counter.get("mass_market", 0)
        mass_market_pct = _pct(mass_market_n, self.m.n)

        if mass_market_pct < 40:
            return

        self.findings.append(
            SWOTFinding(
                id="T2_mass_market_commoditisation",
                title="Mass-market exposure increases price-war risk",
                description=(
                    f"{mass_market_pct}% of {self.brand_name}'s catalog is mass-market positioned. "
                    "This segment is easier for large marketplaces and competitor "
                    "pharmacies to undercut because switching costs are low and products "
                    "are more interchangeable."
                ),
                evidence=[
                    Evidence("mass_market_products", mass_market_n, "products", f"{mass_market_pct}% of catalog"),
                    Evidence("premium_products", self.m.positioning_counter.get("premium", 0), "products", "margin-protective comparison tier"),
                ],
                confidence=_confidence_from_coverage(self.m.positioning_coverage),
                magnitude="high",
                data_coverage=self.m.positioning_coverage,
                tags=["commoditisation", "price_war", "mass_market", "margin"],
            )
        )

    def _ingredient_misinformation_risk(self) -> None:
        ingredient_pct = self.m.ingredient_coverage
        if ingredient_pct > 60:
            return

        self.findings.append(
            SWOTFinding(
                id="T3_ingredient_misinformation_risk",
                title="Low ingredient transparency creates trust and compliance risk",
                description=(
                    f"Ingredient coverage is {ingredient_pct}%, which limits {self.brand_name}'s "
                    "ability to verify ingredient claims, support allergen-aware shoppers, "
                    "and power reliable skincare recommendations. Competitors with fuller "
                    "ingredient data can appear more trustworthy."
                ),
                evidence=[
                    Evidence("ingredient_coverage", ingredient_pct, "%", "products with ingredient lists"),
                    Evidence("missing_ingredients", self.m.n - self.m.ingredient_products, "products", "no extractable ingredient data"),
                ],
                confidence=0.85,
                magnitude="medium",
                data_coverage=100.0,
                tags=["regulatory", "ingredients", "transparency", "risk"],
            )
        )

    def _clinical_competition_risk(self) -> None:
        clinical_n = self.m.positioning_counter.get("clinical", 0)
        clinical_pct = _pct(clinical_n, self.m.n)
        clinical_avg_price = self.m.average_price_for(
            lambda p: p.get("positioning", {}).get("positioning") == "clinical"
        )
        clinical_brand_count = len(
            {
                product.get("brand")
                for product in self.m.products
                if product.get("brand")
                and product.get("positioning", {}).get("positioning") == "clinical"
            }
        )

        self.findings.append(
            SWOTFinding(
                id="T4_clinical_specialist_competition",
                title="Specialist clinical players can out-position the brand",
                description=(
                    f"{self.brand_name}'s clinical segment is {clinical_n} products "
                    f"({clinical_pct}% of catalog). Specialist dermocosmetic retailers "
                    "or dermatology-first competitors can win authority in this higher "
                    f"trust, higher-loyalty segment if {self.brand_name} does not deepen it."
                ),
                evidence=[
                    Evidence("brand_clinical_products", clinical_n, "products", f"{clinical_pct}% of catalog"),
                    Evidence("clinical_avg_price", round(clinical_avg_price), "EGP", "average clinical-positioned price"),
                    Evidence("clinical_brand_count", clinical_brand_count, "brands", "brands in clinical segment"),
                ],
                confidence=_confidence_from_coverage(self.m.positioning_coverage),
                magnitude="medium",
                data_coverage=self.m.positioning_coverage,
                tags=["clinical", "specialist_competition", "dermocosmetics"],
            )
        )

    def _competitor_strength_threats(self) -> None:
        brand_premium_pct = _pct(self.m.positioning_counter.get("premium", 0), self.m.n)
        brand_sunscreen_pct = _pct(self.m.category_counter.get("sunscreen", 0), self.m.n)

        for idx, competitor in enumerate(self.competitors, 1):
            competitor_premium_pct = _pct(competitor.positioning_counter.get("premium", 0), competitor.n)
            competitor_sunscreen_pct = _pct(competitor.category_counter.get("sunscreen", 0), competitor.n)

            if competitor_premium_pct > brand_premium_pct:
                self.findings.append(
                    SWOTFinding(
                        id=f"T_competitor_{idx}_premium_threat",
                        title=f"Competitor {idx} has stronger premium positioning",
                        description=(
                            f"Competitor {idx} has {competitor_premium_pct}% premium "
                            f"products versus {self.brand_name}'s {brand_premium_pct}%. If that "
                            f"competitor captures premium shoppers, {self.brand_name} becomes more "
                            "dependent on lower-margin mass-market volume."
                        ),
                        evidence=[
                            Evidence("brand_premium_pct", brand_premium_pct, "%", ""),
                            Evidence(f"competitor_{idx}_premium_pct", competitor_premium_pct, "%", ""),
                        ],
                        confidence=_confidence_from_coverage(competitor.positioning_coverage),
                        magnitude="medium",
                        data_coverage=competitor.positioning_coverage,
                        tags=["competitor", "premium", "threat"],
                    )
                )

            if competitor_sunscreen_pct > brand_sunscreen_pct:
                self.findings.append(
                    SWOTFinding(
                        id=f"T_competitor_{idx}_spf_threat",
                        title=f"Competitor {idx} is stronger in sunscreen depth",
                        description=(
                            f"Competitor {idx} has {competitor_sunscreen_pct}% sunscreen "
                            f"share versus {self.brand_name}'s {brand_sunscreen_pct}%. That can make "
                            "the competitor more credible for sun-care and dermatologist-led "
                            "SPF journeys."
                        ),
                        evidence=[
                            Evidence("brand_sunscreen_pct", brand_sunscreen_pct, "%", ""),
                            Evidence(f"competitor_{idx}_sunscreen_pct", competitor_sunscreen_pct, "%", ""),
                        ],
                        confidence=_confidence_from_coverage(competitor.category_coverage),
                        magnitude="medium",
                        data_coverage=competitor.category_coverage,
                        tags=["competitor", "sunscreen", "spf", "threat"],
                    )
                )

    def _placeholder_competitor_threat(self) -> None:
        self.findings.append(
            SWOTFinding(
                id="T_competitor_threats_pending",
                title="[Pending] Competitive threats require competitor data",
                description=(
                    "Specific competitive threats such as competitor pricing advantages, "
                    "superior category depth, and stronger positioning require enriched "
                    "competitor product files. Re-run this engine with --competitors once "
                    "those files are ready."
                ),
                evidence=[
                    Evidence("competitor_files", 0, "files", "no competitor files supplied"),
                ],
                confidence=0.0,
                magnitude="critical",
                data_coverage=0.0,
                tags=["competitor_analysis", "pending"],
            )
        )


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------


def _serialise(obj: Any) -> Any:
    """Recursively convert dataclasses and non-serialisable numeric values."""
    if hasattr(obj, "__dataclass_fields__"):
        return {key: _serialise(value) for key, value in asdict(obj).items()}
    if isinstance(obj, list):
        return [_serialise(item) for item in obj]
    if isinstance(obj, dict):
        return {key: _serialise(value) for key, value in obj.items()}
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


class SWOTEngine:
    def __init__(
        self,
        products_path: str | Path,
        brand_path: str | Path,
        competitor_paths: list[str | Path] | None = None,
    ):
        print(f"[SWOT] Loading products from {products_path}")
        self.products = _load_json(products_path)

        print(f"[SWOT] Loading brand profile from {brand_path}")
        self.brand = _load_json(brand_path)

        self.competitor_products: list[list[dict[str, Any]]] = []
        self.competitor_metrics: list[MetricsEngine] = []
        for competitor_path in competitor_paths or []:
            print(f"[SWOT] Loading competitor data from {competitor_path}")
            competitor_products = _load_json(competitor_path)
            self.competitor_products.append(competitor_products)
            self.competitor_metrics.append(MetricsEngine(competitor_products))

        print(f"[SWOT] Computing metrics over {len(self.products)} products")
        self.metrics = MetricsEngine(self.products)

    def run(self) -> SWOTOutput:
        print("[SWOT] Running Strengths engine")
        strengths = StrengthsEngine(self.metrics, self.brand).run()

        print("[SWOT] Running Weaknesses engine")
        weaknesses = WeaknessesEngine(self.metrics, self.brand).run()

        print("[SWOT] Running Opportunities engine")
        opportunities = OpportunitiesEngine(
            self.metrics,
            self.brand,
            self.competitor_metrics or None,
        ).run()

        print("[SWOT] Running Threats engine")
        threats = ThreatsEngine(
            self.metrics,
            self.brand,
            self.competitor_metrics or None,
        ).run()

        output = SWOTOutput(
            brand_name=self.brand.get("brand_name", "The Brand"),
            total_products=self.metrics.n,
            data_coverage_summary=self.metrics.coverage_summary,
            brand_strengths=strengths,
            brand_weaknesses=weaknesses,
            market_opportunities=opportunities,
            market_threats=threats,
            metadata={
                "engine_version": "1.1.0",
                "competitor_count": len(self.competitor_metrics),
                "findings_count": {
                    "strengths": len(strengths),
                    "weaknesses": len(weaknesses),
                    "opportunities": len(opportunities),
                    "threats": len(threats),
                    "total": len(strengths) + len(weaknesses) + len(opportunities) + len(threats),
                },
                "coverage_warnings": [
                    key
                    for key, value in self.metrics.coverage_summary.items()
                    if isinstance(value, float)
                    and value < 30
                    and key not in {"rating_coverage_pct", "review_count_coverage_pct"}
                ],
            },
        )

        self._print_summary(output)
        return output

    @staticmethod
    def _print_summary(output: SWOTOutput) -> None:
        print("\n" + "=" * 72)
        print(f"  SWOT ENGINE - {output.brand_name}")
        print("=" * 72)

        quadrants = [
            ("brand_strengths", "Strengths"),
            ("brand_weaknesses", "Weaknesses"),
            ("market_opportunities", "Opportunities"),
            ("market_threats", "Threats"),
        ]

        for attr, label in quadrants:
            findings = getattr(output, attr)
            print(f"\n  {label} ({len(findings)})")
            for finding in findings:
                magnitude = f"[{finding.magnitude.upper()}]".ljust(11)
                confidence = f"conf={finding.confidence:.0%}"
                print(f"    {magnitude} {confidence}  {finding.title[:72]}")

        meta = output.metadata
        print(f"\n  Total findings: {meta['findings_count']['total']}")
        if meta["coverage_warnings"]:
            print(f"  Low-coverage fields: {', '.join(meta['coverage_warnings'])}")
        print("=" * 72 + "\n")


def run_swot(
    products_path: str | Path,
    brand_path: str | Path,
    output_path: str | Path | None = "swot_output.json",
    competitor_paths: list[str | Path] | None = None,
) -> SWOTOutput:
    """Programmatic API for notebooks and pipelines."""
    engine = SWOTEngine(
        products_path=products_path,
        brand_path=brand_path,
        competitor_paths=competitor_paths,
    )
    result = engine.run()

    if output_path:
        _write_json(output_path, result)
        output_path = Path(output_path)
        print(f"[SWOT] Output written to {output_path} ({output_path.stat().st_size // 1024} KB)")

    return result


def main(argv: list[str] | None = None) -> SWOTOutput:
    """
    CLI entrypoint.

    Pass argv explicitly in notebooks:
        main(["--products", "...json", "--brand", "...json"])
    """
    parser = argparse.ArgumentParser(description="Pharmacy SWOT Engine")
    parser.add_argument("--products", required=True, help="Path to products_for_swot.json")
    parser.add_argument("--brand", required=True, help="Path to brand_profile_cleaned.json")
    parser.add_argument("--competitors", nargs="*", help="Optional competitor JSON paths")
    parser.add_argument("--output", default="swot_output.json", help="Output file path")
    args = parser.parse_args(argv)

    return run_swot(
        products_path=args.products,
        brand_path=args.brand,
        output_path=args.output,
        competitor_paths=args.competitors,
    )


def _running_inside_notebook() -> bool:
    return "ipykernel" in sys.modules


if __name__ == "__main__":
    if _running_inside_notebook():
        print(
            "[SWOT] Engine loaded in a notebook. "
            "Call main([...]) or run_swot(...) with your JSON paths."
        )
    else:
        main()