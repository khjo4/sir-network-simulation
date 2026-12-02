"""
نقطة تشغيل بديلة للتوافق.
شغّل بأي من الأمرين:
  streamlit run main.py
  streamlit run app.py
"""

from pathlib import Path
import runpy

runpy.run_path(
    str(Path(__file__).resolve().parent / "main.py"),
    run_name="__main__",
)

