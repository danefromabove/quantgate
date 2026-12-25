from pathlib import Path
import tomllib

import quantgate

REPO = Path(__file__).resolve().parent.parent


def test_version_sync_and_public_exports():
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert quantgate.__version__ == "0.2.0"
    assert pyproject["project"]["version"] == quantgate.__version__
    citation = (REPO / "CITATION.cff").read_text(encoding="utf-8")
    assert f"version: {quantgate.__version__}" in citation
    for sym in quantgate.__all__:
        assert hasattr(quantgate, sym), f"Missing exported symbol: {sym}"


def test_docs_and_joss_artifacts_clean():
    defective_ids = ("p-c98dd1bccc3f", "p-2eb292ef4d6e", "p-ee2ee466a82f")
    for rel in ["paper/paper.md", "paper/paper.bib", "CHANGELOG.md", "README.md", "AI_DISCLOSURE.md", "CITATION.cff"]:
        p = REPO / rel
        assert p.exists() and p.stat().st_size > 200, f"Missing or empty: {rel}"
        txt = p.read_text(encoding="utf-8")
        assert "/Users/" not in txt, f"Private path leak in {rel}"
        for bad_id in defective_ids:
            assert bad_id not in txt, f"Defective corpus ID {bad_id} in {rel}"
