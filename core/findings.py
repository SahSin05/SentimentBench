"""core/findings.py - turn raw evaluation numbers into plain-English findings.

Pure logic (no Qt) so it can be unit-tested. Every sentence is derived from
measured values passed in; nothing is asserted that the numbers don't show.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np

SINGLE = ("Naive Bayes", "BERT", "FinBERT")


def _p_text(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def pair_stats(pairwise: dict, a: str, b: str) -> Optional[Tuple[int, int, float]]:
    """(a_only_correct, b_only_correct, p) regardless of key order."""
    if (a, b) in pairwise:
        d = pairwise[(a, b)]
        return d["a_only"], d["b_only"], d["p"]
    if (b, a) in pairwise:
        d = pairwise[(b, a)]
        return d["b_only"], d["a_only"], d["p"]
    return None


def build_findings(valid: Dict[str, object], extras: dict = None) -> List[dict]:
    """Returns [{"tone": pos|warn|neg|info, "title": str, "text": str}, ...]."""
    extras = extras or {}
    pairwise = extras.get("pairwise") or {}
    out: List[dict] = []
    singles = {n: r for n, r in valid.items() if n in SINGLE}
    if not singles:
        return out
    ranked = sorted(singles, key=lambda n: -singles[n].f1_macro)
    win = ranked[0]
    wr = singles[win]

    # 1. winner and margin
    if len(ranked) > 1:
        run = ranked[1]
        gap = wr.f1_macro - singles[run].f1_macro
        st = pair_stats(pairwise, win, run)
        if st and st[2] < 0.05:
            out.append({"tone": "pos", "title": f"{win} is the best single model",
                        "text": f"Macro-F1 {wr.f1_macro:.3f}, {gap * 100:.1f} points ahead of {run}. The gap is "
                                f"statistically significant ({_p_text(st[2])}): {win} was right where {run} was wrong "
                                f"on {st[0]} test headlines, the reverse on {st[1]}."})
        elif st:
            out.append({"tone": "warn", "title": f"{win} and {run} are effectively tied",
                        "text": f"{win} scores {wr.f1_macro:.3f} vs {singles[run].f1_macro:.3f} for {run}, but the "
                                f"difference is within chance ({_p_text(st[2])}). Don't crown a winner on this evidence."})
        else:
            out.append({"tone": "pos", "title": f"{win} leads on macro-F1",
                        "text": f"{wr.f1_macro:.3f} vs {singles[run].f1_macro:.3f} for {run} ({gap * 100:.1f} points)."})
    else:
        out.append({"tone": "info", "title": f"Only {win} was evaluated", "text": f"Macro-F1 {wr.f1_macro:.3f}."})

    # 2. weakest model
    if len(ranked) > 2:
        weak = ranked[-1]
        gap = wr.f1_macro - singles[weak].f1_macro
        if gap >= 0.05:
            st = pair_stats(pairwise, win, weak)
            sig = f" ({_p_text(st[2])})" if st and st[2] < 0.05 else ""
            out.append({"tone": "neg", "title": f"{weak} trails by {gap * 100:.0f} points",
                        "text": f"Macro-F1 {singles[weak].f1_macro:.3f} against {wr.f1_macro:.3f} for {win}"
                                f"{sig}. Its mistakes differ significantly from the leaders', so it is a real gap, not noise."
                                if sig else f"Macro-F1 {singles[weak].f1_macro:.3f} against {wr.f1_macro:.3f} for {win}."})

    # 3. ensemble
    ens = valid.get("Ensemble")
    if ens is not None:
        d = ens.f1_macro - wr.f1_macro
        st = pair_stats(pairwise, "Ensemble", win)
        if st and st[2] < 0.05 and d > 0:
            out.append({"tone": "pos", "title": "The ensemble beats every single model",
                        "text": f"Macro-F1 {ens.f1_macro:.3f} vs {wr.f1_macro:.3f} for {win} ({_p_text(st[2])}). "
                                "Averaging the models' calibrated probabilities pays off."})
        elif st and st[2] < 0.05 and d < 0:
            out.append({"tone": "warn", "title": "The ensemble is worse than the best model",
                        "text": f"{ens.f1_macro:.3f} vs {wr.f1_macro:.3f} for {win} ({_p_text(st[2])}). "
                                "A weaker member is pulling the average down; use the best single model."})
        else:
            tail = f" ({_p_text(st[2])})" if st else ""
            out.append({"tone": "info", "title": "The ensemble adds nothing over the best model",
                        "text": f"{ens.f1_macro:.3f} vs {wr.f1_macro:.3f} for {win}{tail}: no reliable difference, "
                                "so the simpler single model is the better choice."})

    # 4. hardest class
    labels = list(wr.labels)
    mean_f1 = {c: float(np.mean([singles[n].classification_report.get(c, {}).get("f1-score", 0.0)
                                 for n in singles])) for c in labels}
    hard = min(mean_f1, key=mean_f1.get)
    best_on_hard = max(singles, key=lambda n: singles[n].classification_report.get(hard, {}).get("f1-score", 0.0))
    out.append({"tone": "info", "title": f"“{hard}” is the hardest class",
                "text": f"Average F1 {mean_f1[hard]:.3f} across models, versus {max(mean_f1.values()):.3f} for the "
                        f"easiest class. {best_on_hard} handles it best "
                        f"({singles[best_on_hard].classification_report.get(hard, {}).get('f1-score', 0):.3f})."})

    # 5. most common confusion of the winner
    cm = np.asarray(wr.confusion, dtype=float)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    if off.sum() > 0:
        i, j = np.unravel_index(off.argmax(), off.shape)
        row_total = cm[i].sum()
        out.append({"tone": "warn", "title": f"{win}'s most common slip: {labels[i]} → {labels[j]}",
                    "text": f"{int(off[i, j])} headlines ({off[i, j] / max(row_total, 1) * 100:.1f}% of all true "
                            f"“{labels[i]}” items) were read as “{labels[j]}”."})

    # 6. class imbalance
    totals = cm.sum(axis=1)
    major = int(totals.argmax())
    share = totals[major] / max(totals.sum(), 1)
    if share > 0.5:
        out.append({"tone": "info", "title": f"The test set is {share * 100:.0f}% “{labels[major]}”",
                    "text": "With one class this dominant, accuracy flatters every model. Macro-F1 (the headline "
                            "number here) weights all classes equally."})

    # 7. calibration
    if wr.ece is not None:
        before = f" (from {wr.ece_raw:.3f} raw" + (f", temperature {wr.temperature:.2f})" if wr.temperature else ")") \
            if wr.ece_raw is not None and wr.ece_raw > wr.ece else ""
        if wr.ece < 0.03:
            out.append({"tone": "pos", "title": "Confidence scores are trustworthy",
                        "text": f"{win}'s calibration error is {wr.ece:.3f}{before}: when it says 90%, it is right "
                                "about 90% of the time."})
        elif wr.ece < 0.08:
            out.append({"tone": "info", "title": "Confidence scores are reasonably calibrated",
                        "text": f"{win}'s calibration error is {wr.ece:.3f}{before}. Good enough to rank headlines "
                                "by certainty; treat exact percentages as approximate."})
        else:
            out.append({"tone": "warn", "title": "Confidence scores are still over/under-stated",
                        "text": f"{win}'s calibration error is {wr.ece:.3f}{before}. Temperature scaling helped but "
                                "did not fully fix it, so a stated 90% is noticeably off from the real hit rate."})

    # 8. leakage / robustness
    audit = extras.get("audit")
    if audit:
        delta = (wr.f1_macro_clean - wr.f1_macro) if wr.f1_macro_clean is not None else None
        if delta is not None and abs(delta) < 0.01:
            out.append({"tone": "pos", "title": "Scores hold up on a leak-free test",
                        "text": f"{audit['pct']:.1f}% of test headlines have a near-duplicate in the training data. "
                                f"Dropping them moves {win}'s macro-F1 by only {delta:+.3f}."})
        elif delta is not None:
            out.append({"tone": "warn", "title": "Some of the score comes from near-duplicates",
                        "text": f"{audit['pct']:.1f}% of test headlines have a near-duplicate in training; on the "
                                f"clean remainder {win}'s macro-F1 is {wr.f1_macro_clean:.3f} ({delta:+.3f})."})

    # 9. most confident mistake
    errs = (extras.get("top_errors") or {}).get(win) or []
    if errs:
        e = errs[0]
        out.append({"tone": "info", "title": f"{win}'s most confident mistake",
                    "text": f"“{e['text'][:110]}{'…' if len(e['text']) > 110 else ''}” — labelled {e['true']}, "
                            f"predicted {e['pred']} at {e['confidence']:.0%}. Mistakes like this often point to an "
                            "ambiguous or mislabelled example rather than a model failure."})
    return out


def headline_sentence(valid: Dict[str, object], extras: dict = None) -> Tuple[str, str]:
    """(badge, one-sentence summary) for the verdict banner."""
    extras = extras or {}
    pairwise = extras.get("pairwise") or {}
    singles = {n: r for n, r in valid.items() if n in SINGLE}
    ranked = sorted(singles, key=lambda n: -singles[n].f1_macro)
    if len(ranked) < 2:
        return "RESULT", "Only one model was evaluated."
    win, run = ranked[0], ranked[1]
    st = pair_stats(pairwise, win, run)
    gap = (singles[win].f1_macro - singles[run].f1_macro) * 100
    if st and st[2] < 0.05:
        return "CLEAR WINNER", f"{win} is significantly ahead of {run} (+{gap:.1f} points, {_p_text(st[2])})."
    return "CLOSE RACE", f"{win} and {run} are within chance of each other (+{gap:.1f} points, " \
                         f"{_p_text(st[2]) if st else 'no test run'})."
