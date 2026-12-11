"""Recompute topic shares and similarity diagnostics from archived measurements."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
SUPPLEMENT = ROOT / "supplementary"
OUTPUT = ROOT / "build" / "tables"
TOPICS = ["T1", "T2", "T3", "T4", "T5"]


def csv(name):
    return pd.read_csv(SUPPLEMENT / (name + ".csv"))


def compare(actual, reference, label, tolerance=1e-12):
    np.testing.assert_allclose(actual, reference, rtol=0, atol=tolerance, err_msg=label)
    return float(np.max(np.abs(np.asarray(actual) - np.asarray(reference))))


def topic_shares():
    posteriors = csv("Segment-Probabilities")
    compare(posteriors[TOPICS].sum(axis=1), np.ones(len(posteriors)), "posterior normalization")
    diagnostics = csv("segmentation_preprocessing_diagnostics").query("eligible_lda")
    segments = posteriors.merge(
        diagnostics[["doc_id", "line_no", "lemma_token_count"]],
        left_on=["doc_id", "line"], right_on=["doc_id", "line_no"],
        how="left", validate="one_to_one",
    )
    reference = csv("Topic-Profiles").pivot(index="doc_id", columns="topic", values="archived")
    historical = set(diagnostics.doc_id)
    rows = {}
    for doc, group in segments.groupby("doc_id"):
        weights = group.lemma_token_count if doc in historical else group.vocabulary_mass.clip(lower=1)
        if weights.isna().any() or (weights <= 0).any():
            raise ValueError(f"Invalid segment weights for {doc}")
        rows[doc] = np.average(group[TOPICS], weights=weights, axis=0)
    shares = pd.DataFrame.from_dict(rows, orient="index", columns=TOPICS).sort_index()
    assert shares.shape == (14, 5) and len(historical) == 6
    error = compare(shares, reference.loc[shares.index, TOPICS], "document topic shares")
    shares.rename_axis("doc_id").to_csv(OUTPUT / "topic_shares.csv")
    print(f"70 topic shares; maximum absolute difference {error:.3g}")


def similarity():
    pairs = csv("pair_features")
    matrices = {}
    for metric, count in [("tfidf", 14), ("jaccard", 14), ("sbert", 18), ("centered", 18), ("dice", 6)]:
        file = {"centered": "sbert_centered_matrix", "dice": "dice_lemma_concept_full"}.get(metric, metric + "_us_clean")
        matrix = pd.read_csv(SUPPLEMENT / (file + ".csv"), index_col=0)
        assert matrix.shape == (count, count) and matrix.index.tolist() == matrix.columns.tolist()
        compare(matrix, matrix.T, file, 1e-6)
        compare(np.diag(matrix), np.ones(count), file, 1e-6)
        matrices[metric] = matrix
        if metric != "dice":
            selected = pairs[pairs.a.isin(matrix.index) & pairs.b.isin(matrix.index)]
            compare([matrix.loc[a,b] for a,b in zip(selected.a,selected.b)], selected[metric], metric, 1e-6)
            assert pairs[metric].notna().sum() == count * (count - 1) // 2
    english = pairs.dropna(subset=["tfidf", "jaccard", "sbert"])
    assert len(english) == 91 and len(pairs) == 153
    agreement = pd.read_csv(ROOT / "results/descriptive/agreement.csv")
    agreement["recomputed"] = [english[r.metric_a].corr(english[r.metric_b], method="spearman") for r in agreement.itertuples()]
    compare(agreement.recomputed, agreement.rho, "representation agreement")
    agreement.to_csv(OUTPUT / "agreement.csv", index=False)

    partial = csv("partial_ranks")
    recovered = []
    for row in partial.itertuples():
        design = np.column_stack([np.ones(len(english))] + [
            rankdata(english[row.unit + "_" + key]) for key in row.controls.split("+")
        ])
        ranks = np.column_stack([rankdata(english[col]) for col in (row.x, row.y)])
        residuals = ranks - design @ np.linalg.lstsq(design, ranks, rcond=None)[0]
        recovered.append(np.corrcoef(residuals.T)[0, 1])
    error = compare(recovered, partial.partial_rho, "length adjustment")
    partial.assign(recomputed=recovered).to_csv(OUTPUT / "partial_correlations.csv", index=False)
    loo = csv("leave_one_out")
    recovered = []
    for row in loo.itertuples():
        support = english if row.scope == "English" else pairs
        kept = support[(support.a != row.excluded) & (support.b != row.excluded)]
        assert len(kept) == row.remaining_pairs
        recovered.append(kept[row.x].corr(kept[row.y], method="spearman"))
    compare(recovered, loo.loo_rho, "document exclusion")
    br = csv("brazil_partner_ranks")
    for metric, group in br.groupby("metric"):
        matrix = matrices[metric]
        assert set(group.partner) == set(matrix.index) - {"BR_2023", "BR_2025"}
        delta = matrix.loc["BR_2025",group.partner] - matrix.loc["BR_2023",group.partner]
        compare(delta, group.gain, metric, 1e-6)
        compare(delta.rank(ascending=False), group.gain_rank, "partner ranks")
    print(f"{len(partial)} partial correlations; maximum absolute difference {error:.3g}; {len(loo)} exclusion diagnostics")


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    topic_shares()
    similarity()

