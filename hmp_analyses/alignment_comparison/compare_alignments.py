"""Classify healthiness within each participant at three matched time origins."""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT.parents[1]))
from hmp_analyses.alignment_comparison import lda
from hmp_analyses.alignment_comparison.matched import (
    LABELS,
    arguments,
    fingerprint,
    inclusion_status,
    input_stamp,
    load_pair,
    run_subjects,
)
from hmp_analyses.alignment_comparison.reporting import group_report


def calculate(subject, native, hmp):
    """Reuse the same stratified image splits at every bin and landmark."""
    start = time.perf_counter()
    arrays, y, groups, times, meta = load_pair(native, hmp, subject)
    if inclusion_status(meta) != "ok":
        return dict(
            **meta,
            status=inclusion_status(meta),
            times=times.tolist(),
            seconds=time.perf_counter() - start,
        )
    curves = lda.lda_curves(dict(zip(LABELS, arrays, strict=True)), y, groups)
    return dict(
        **meta,
        status="ok",
        times=times.tolist(),
        curves=curves,
        seconds=time.perf_counter() - start,
    )


def cached_subject(subject, native, hmp, out, fingerprint):
    cache = Path(out) / f"{subject}.json"
    if cache.exists():
        try:
            old = json.loads(cache.read_text())
        except json.JSONDecodeError:
            old = {}
        if old.get("fingerprint") == fingerprint:
            return old
    result = calculate(subject, native, hmp)
    result["fingerprint"] = fingerprint
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(result))
    tmp.replace(cache)
    return result


def main():
    args = arguments(ROOT, __doc__)
    stamp = input_stamp([args.native, args.hmp], __file__, lda.__file__)
    stamp["protocol"] = (
        "Healthy trials matched across landmarks, train-fold StandardScaler and shrinkage LDA, 5 stratified image folds with seed 0"
    )
    stamp["recordings"] = len(args.subjects)
    results = run_subjects(
        cached_subject,
        args.subjects,
        args.workers,
        args.native,
        args.hmp,
        args.out,
        fingerprint(stamp),
    )
    group_report(results, args.out)
    (args.out / "protocol.json").write_text(json.dumps(stamp, indent=2) + "\n")
    print(
        f"FINISHED: own model, {sum(r['status']=='ok' for r in results)} participants", flush=True
    )


if __name__ == "__main__":
    main()
