"""Entry points and packages must compile. Guards the app.py SyntaxError."""

from __future__ import annotations

import py_compile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _python_files() -> list[Path]:
    files = [ROOT / "app.py", ROOT / "main.py"]
    for folder in ("src", "scripts", "tests"):
        files.extend(sorted((ROOT / folder).rglob("*.py")))
    return files


def test_app_py_parses():
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    compile(source, "app.py", "exec")
    assert "runpy.run_path(" in source
    assert source.count("(") == source.count(")")


def test_entry_points_and_packages_compile(tmp_path):
    files = _python_files()
    assert any(path.name == "app.py" for path in files)
    assert any(path.name == "main.py" for path in files)
    assert any(path.name == "generate_examples.py" for path in files)
    for path in files:
        py_compile.compile(
            str(path),
            cfile=str(tmp_path / f"{path.stem}.pyc"),
            doraise=True,
        )


def test_requirements_and_readme_polish():
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "python-docx" in requirements
    assert "matplotlib" not in requirements

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "sir-network-simulation/" in readme
    assert "semo/" not in readme
    assert "d:\\semo" not in readme
    assert "source .venv/bin/activate" in readme
    assert r".\.venv\Scripts\Activate.ps1" in readme

    examples = (ROOT / "scripts" / "generate_examples.py").read_text(encoding="utf-8")
    assert "n_repetitions=2" not in examples
    assert "n_repetitions=10" in examples

    simulation_tests = (ROOT / "tests" / "test_simulation.py").read_text(encoding="utf-8")
    assert "خ³" not in simulation_tests
    assert "خ²" not in simulation_tests
    assert "γ" in simulation_tests
    assert "β" in simulation_tests


def test_arabic_warnings_and_stored_export_in_ui():
    text = (ROOT / "main.py").read_text(encoding="utf-8")
    assert "غير متصلة" in text
    assert "الحد الأقصى للخطوات" in text
    assert "حدّ أدنى" in text
    assert "متوسط التكرارات" in text

    checkbox_at = text.find('key="net_show_final"')
    assert checkbox_at != -1
    window = text[max(0, checkbox_at - 500) : checkbox_at + 40]
    assert "value=" not in window

    export_block = text.split('if st.button("تصدير النتائج"):', 1)[1].split(
        'st.success("تم الحفظ في مجلد outputs/")', 1
    )[0]
    assert "export_cfg = stored_exp.config" in export_block
    assert "export_cfg = stored_res.config" in export_block
    assert "export_config_json(\n                    cfg," not in export_block
