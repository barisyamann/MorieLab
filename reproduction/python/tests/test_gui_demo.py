"""The live-demo GUI backend runs end to end on a TIP2018 sample (untrained test models)."""
import pytest

import gui_demo


@pytest.mark.skipif(not (gui_demo.SAMPLE / "test" / "manifest.csv").exists(), reason="sample missing")
def test_gui_backend_runs_on_a_sample():
    b = gui_demo.Backend(random_weights=True)
    info = b.info()
    assert len(info["samples"]) == 24 and {m["hybrid"] for m in info["models"]} >= {True, False}
    name = info["samples"][0]["name"]
    out = b.run({"sample": name, "classical": ["full_dc"],
                 "models": ["test_random_cnn", "test_random_hybrid"]})
    titles = [c["title"] for c in out["cards"]]
    assert titles[0].startswith("Input") and titles[-1].startswith("Reference")
    assert all(c["img"].startswith("data:image/png;base64,") for c in out["cards"])
    classical = out["cards"][1]
    assert classical["psnr"] > out["cards"][0]["psnr"]          # Full DC improves this sample
    hybrid = next(s for s in out["stages"] if s["hybrid"])
    assert len(hybrid["panels"]) == 5                            # spectrum, mask, filtered, tone, output
