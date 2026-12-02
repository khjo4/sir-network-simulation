"""توليد ملفات مثال في مجلد outputs/"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.epidemic import SimulationConfig
from src.experiments import ExperimentRunner
from src.metrics import compute_metrics
from src.network import NetworkGenerator


def main() -> None:
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    runner = ExperimentRunner(base_seed=42)

    cfg = SimulationConfig(
        n=60,
        beta=0.3,
        gamma=0.1,
        initial_infected=2,
        max_steps=60,
        seed=42,
        network_type="watts_strogatz",
        network_params={"k": 4, "p": 0.1},
    )
    result = runner.run_single(cfg)
    metrics = compute_metrics(result)
    ExperimentRunner.export_timeseries_csv(result, out / "مثال_سلاسل_زمنية.csv")
    ExperimentRunner.export_config_json(
        cfg, out / "مثال_إعدادات.json", extra={"metrics": metrics.to_dict()}
    )

    exp = runner.run_repeated(cfg, n_repetitions=3)
    ExperimentRunner.export_timeseries_csv(exp, out / "مثال_متوسط.csv")
    ExperimentRunner.export_metrics_csv(exp, out / "مثال_مؤشرات.csv")

    g, params = NetworkGenerator.generate("barabasi_albert", 60, seed=42, m=2)
    stats = NetworkGenerator.compute_stats(g, "barabasi_albert", params)
    ExperimentRunner.export_network_stats_csv(stats, out / "مثال_إحصائيات_شبكة.csv")

    comparison = runner.compare_networks(
        n=40, beta=0.3, gamma=0.1, max_steps=40, n_repetitions=10, seed=42
    )
    ExperimentRunner.export_comparison_csv(comparison, out / "مثال_مقارنة.csv")
    print("تم الحفظ في outputs/")


if __name__ == "__main__":
    main()
