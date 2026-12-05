"""The null calibration runs the analysis itself on data without any effect (docs/calibration.md holds the full run)."""
from samebits.analysis.calibrate import needed_cells, replicate, report
from samebits.analysis.synth import null_effects, generate


def test_the_null_data_has_no_effect_and_the_report_counts_it():
    cells = needed_cells()
    _, p = generate(null_effects(), seed=0, cells=cells)
    assert len({(item, bench, config.split("/")[0], v) for (config, bench, item), v in p.items()}) == len(
        {(item, bench, config.split("/")[0]) for config, bench, item in p})       # a quant has its reference's chance
    results = [{**replicate(r, n_boot=100, n_perm=100, cells=cells), "n_boot": 100, "n_perm": 100, "cpu_s": 0.1}
               for r in range(2)]
    for prefix, count in (("H1 format effect", 8), ("H2 interaction", 4), ("H4 slope", 3), ("H4 slope without 4k", 3),
                          ("H5 damage", 6), ("H5 damage 2B - 9B", 2)):
        got = [k for k in results[0]["hits"] if k.split("|")[0] == prefix and k.endswith("|coverage")]
        assert len(got) == count, prefix
    text = report(results, workers=1)
    assert "--reps 2" in text and "100 bootstrap resamples" in text and "H1 headline supported" in text
