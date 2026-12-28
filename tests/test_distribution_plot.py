"""分布绘图公共层测试：PNG 生成 + CSV 内容。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from em_recon_agent.scripts.distribution_plot import plot_distribution, write_csv


class TestPlotDistribution:
    """plot_distribution 输出验证。"""

    def test_creates_png(self, tmp_path: Path) -> None:
        out = tmp_path / "test.png"
        values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        plot_distribution(values, "Test", "x (units)", out)
        assert out.exists()
        assert out.stat().st_size > 1000  # 非空 PNG

    def test_log_x_creates_png(self, tmp_path: Path) -> None:
        out = tmp_path / "logx.png"
        values = np.logspace(1, 5, 100)
        plot_distribution(values, "Log Test", "x (nm)", out, log_x=True)
        assert out.exists()
        assert out.stat().st_size > 1000

    def test_empty_values_no_file(self, tmp_path: Path) -> None:
        out = tmp_path / "empty.png"
        plot_distribution(np.array([]), "Empty", "x", out)
        assert not out.exists()

    def test_log_x_small_values_no_crash(self, tmp_path: Path) -> None:
        """log_x=True 但所有值 ≤1 时不崩溃（退化为线性 bin）。"""
        out = tmp_path / "small_logx.png"
        values = np.array([0.1, 0.2, 0.3, 0.5])
        plot_distribution(values, "Small", "x", out, log_x=True)
        assert out.exists()
        assert out.stat().st_size > 1000

    def test_inf_values_filtered(self, tmp_path: Path) -> None:
        """含 inf 值时过滤后正常绘图。"""
        out = tmp_path / "inf.png"
        values = np.array([1.0, 2.0, 3.0, np.inf, 5.0])
        plot_distribution(values, "With Inf", "x", out)
        assert out.exists()
        assert out.stat().st_size > 1000


class TestWriteCsv:
    """write_csv 内容验证。"""

    def test_basic_csv(self, tmp_path: Path) -> None:
        out = tmp_path / "data.csv"
        rows = [("1", 1, 100.0), ("1", 2, 200.5), ("2", 1, 50.0)]
        write_csv(out, rows)
        lines = out.read_text(encoding="utf-8").strip().splitlines()
        assert lines[0] == "volume_id,instance_id,value"
        assert len(lines) == 4  # header + 3 rows
        assert "1,1,100.0" in lines[1]

    def test_custom_header(self, tmp_path: Path) -> None:
        out = tmp_path / "custom.csv"
        rows = [("vol1", 1, 42.0)]
        write_csv(out, rows, header=["vol", "id", "val"])
        lines = out.read_text(encoding="utf-8").strip().splitlines()
        assert lines[0] == "vol,id,val"

    def test_empty_rows(self, tmp_path: Path) -> None:
        out = tmp_path / "empty.csv"
        write_csv(out, [])
        lines = out.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1  # header only
