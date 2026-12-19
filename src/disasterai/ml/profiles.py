"""Hazard profiles of Colombian municipalities: PCA and k-means on compositions.

Each municipality with enough events (2019-2025) is described by the *mix* of hazards it
reports: the shares of floods, landslides, wildfires, storms, structural fires and the rest.
How many events it reports depends on its size and on how actively it reports, so the
volume is kept apart as a descriptor and not used for clustering.

Shares are compositional data (they sum to one), so they are moved to the centred log-ratio
(CLR) space before PCA and k-means: there, distances compare ratios between hazards rather
than raw shares, and a zero count is handled with a pseudo-count. The number of clusters is
chosen by the silhouette score among the values of k whose clusters are stable under
bootstrap resampling (mean adjusted Rand index at least ``MIN_STABILITY``).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from disasterai.colombia import NATURAL_REGIONS, REGION_ORDER
from disasterai.events import Event

PROFILE_HAZARDS = ("flood", "mass_movement", "wildfire", "storm", "structural_fire")
PARTS = (*PROFILE_HAZARDS, "other")
PART_LABELS = {
    "flood": "floods",
    "mass_movement": "landslides",
    "wildfire": "wildfires",
    "storm": "storms",
    "structural_fire": "structural fires",
    "other": "other",
}
MIN_EVENTS = 10
PSEUDO_COUNT = 0.5
MIN_STABILITY = 0.8


@dataclass
class MunicipalityTable:
    codes: list[str]
    names: list[str]
    latitudes: np.ndarray
    longitudes: np.ndarray
    counts: np.ndarray  # municipalities x PARTS
    people_per_year: np.ndarray
    years: int
    excluded: int  # municipalities with events but fewer than min_events

    @property
    def events_per_year(self) -> np.ndarray:
        return self.counts.sum(axis=1) / self.years

    @property
    def regions(self) -> list[str]:
        return [NATURAL_REGIONS.get(code[:2], "unknown") for code in self.codes]


def municipality_table(events: Iterable[Event], min_events: int = MIN_EVENTS) -> MunicipalityTable:
    """Hazard counts per Colombian municipality (events located at municipality level)."""
    by_code: dict[str, list[Event]] = defaultdict(list)
    for event in events:
        if event.country == "CO" and event.admin2_code:
            by_code[event.admin2_code].append(event)
    if not by_code:
        raise ValueError("no Colombian events located at municipality level")
    all_years = {e.start_date[:4] for rows in by_code.values() for e in rows}
    years = int(max(all_years)) - int(min(all_years)) + 1
    kept = sorted(code for code, rows in by_code.items() if len(rows) >= min_events)
    counts, people, names, lats, lons = [], [], [], [], []
    for code in kept:
        rows = by_code[code]
        tally = Counter(e.hazard if e.hazard in PROFILE_HAZARDS else "other" for e in rows)
        counts.append([tally[part] for part in PARTS])
        people.append(sum(e.people_affected or 0 for e in rows) / years)
        located = next((e for e in rows if e.latitude is not None), rows[0])
        names.append(located.admin2_name or code)
        lats.append(located.latitude if located.latitude is not None else np.nan)
        lons.append(located.longitude if located.longitude is not None else np.nan)
    return MunicipalityTable(
        codes=kept,
        names=names,
        latitudes=np.array(lats, dtype=float),
        longitudes=np.array(lons, dtype=float),
        counts=np.array(counts, dtype=float).reshape(-1, len(PARTS)),
        people_per_year=np.array(people, dtype=float),
        years=years,
        excluded=len(by_code) - len(kept),
    )


def clr(counts: np.ndarray, pseudo: float = PSEUDO_COUNT) -> np.ndarray:
    """Centred log-ratio of each row of counts (a pseudo-count replaces zeros)."""
    logs = np.log(np.asarray(counts, dtype=float) + pseudo)
    return logs - logs.mean(axis=1, keepdims=True)


def closure(clr_rows: np.ndarray) -> np.ndarray:
    """Back from CLR to shares; applied to a mean CLR it gives the geometric-mean mix."""
    expd = np.exp(np.atleast_2d(clr_rows))
    return expd / expd.sum(axis=1, keepdims=True)


def select_k(
    x: np.ndarray, ks: Iterable[int] = range(2, 9), boots: int = 50, seed: int = 0
) -> list[dict]:
    """Silhouette and bootstrap stability of k-means for each k.

    Stability: k-means is refitted on ``boots`` bootstrap samples; each refit labels every
    point and is compared with the full-data labels by the adjusted Rand index (1 = the
    same partition, 0 = chance).
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, silhouette_score

    rng = np.random.default_rng(seed)
    rows = []
    for k in ks:
        model = KMeans(k, n_init=20, random_state=seed).fit(x)
        scores = []
        for b in range(boots):
            sample = x[rng.integers(0, len(x), len(x))]
            refit = KMeans(k, n_init=5, random_state=seed + b + 1).fit(sample)
            scores.append(adjusted_rand_score(model.labels_, refit.predict(x)))
        rows.append(
            {
                "k": k,
                "silhouette": float(silhouette_score(x, model.labels_)),
                "stability": float(np.mean(scores)),
                "sizes": sorted(np.bincount(model.labels_).tolist(), reverse=True),
            }
        )
    return rows


def choose_k(candidates: list[dict], min_stability: float = MIN_STABILITY) -> int:
    """Highest silhouette among stable k; if none is stable, the most stable k."""
    stable = [c for c in candidates if c["stability"] >= min_stability]
    if stable:
        return max(stable, key=lambda c: c["silhouette"])["k"]
    return max(candidates, key=lambda c: c["stability"])["k"]


def profile_name(shares: np.ndarray) -> str:
    """``"wildfires (65%)"`` for one dominant part, else the top two parts."""
    order = np.argsort(shares)[::-1]
    first, second = order[0], order[1]
    if shares[first] >= 0.5:
        return f"{PART_LABELS[PARTS[first]]} ({shares[first]:.0%})"
    return (
        f"{PART_LABELS[PARTS[first]]} ({shares[first]:.0%}) and "
        f"{PART_LABELS[PARTS[second]]} ({shares[second]:.0%})"
    )


@dataclass
class Profiles:
    table: MunicipalityTable
    x: np.ndarray  # CLR coordinates
    labels: np.ndarray  # cluster per municipality, 0 = largest cluster
    candidates: list[dict]
    k: int
    pca_scores: np.ndarray  # first two principal components
    pca_variance: list[float]  # explained variance ratio of every component
    pca_loadings: np.ndarray  # components x PARTS

    def cluster_shares(self) -> np.ndarray:
        return np.vstack([closure(self.x[self.labels == c].mean(axis=0))[0] for c in range(self.k)])

    def names(self) -> list[str]:
        return [profile_name(shares) for shares in self.cluster_shares()]

    def region_table(self) -> dict[str, list[int]]:
        """Municipalities per natural region and cluster."""
        table = {region: [0] * self.k for region in REGION_ORDER}
        for region, label in zip(self.table.regions, self.labels, strict=True):
            table.setdefault(region, [0] * self.k)[label] += 1
        return {region: row for region, row in table.items() if sum(row)}


def fit_profiles(
    table: MunicipalityTable, k: int | None = None, boots: int = 50, seed: int = 0
) -> Profiles:
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    x = clr(table.counts)
    candidates = select_k(x, boots=boots, seed=seed)
    k = k or choose_k(candidates)
    raw = KMeans(k, n_init=20, random_state=seed).fit(x).labels_
    # Number clusters by size, largest first, so labels do not depend on k-means' seed.
    order = np.argsort(-np.bincount(raw, minlength=k), kind="stable")
    labels = np.argsort(order)[raw]
    pca = PCA(random_state=seed).fit(x)
    return Profiles(
        table=table,
        x=x,
        labels=labels,
        candidates=candidates,
        k=k,
        pca_scores=pca.transform(x)[:, :2],
        pca_variance=pca.explained_variance_ratio_.tolist(),
        pca_loadings=pca.components_,
    )
