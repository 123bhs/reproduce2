#!/usr/bin/env python3
"""
定位并分析“停车冷却段”（典型表现：motor_speed≈0 且 torque≈0）的数据脚本。

目标：
1) 在原始 CSV（Data/measures_v2.csv）中，找到指定 profile 的“停车冷却段”区间（按 downsample 后的时间轴）。
2) 输出 4~6 小时窗口内的关键统计（速度/转矩是否为 0、各温度节点的冷却斜率）。
3) 导出 downsample 后的连续时间序列 CSV，方便你用 Excel/Matplotlib 画图核对。

注意：
- 本脚本不依赖 pandas/numpy（仅用标准库），可直接运行。
- 时间轴默认按原始采样 0.5s + down=8 → 4s/step（与你现有绘图 time_axis 一致）。
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import math
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass
class DownsampledProfile:
    profile_id: int
    dt_sec: float
    t_hour: List[float]
    motor_speed: List[float]
    torque: List[float]
    i_d: List[float]
    i_q: List[float]
    u_d: List[float]
    u_q: List[float]
    ambient: List[float]
    coolant: List[float]
    pm: List[float]
    stator_yoke: List[float]
    stator_tooth: List[float]
    stator_winding: List[float]


def _overlap(a0: float, a1: float, b0: float, b1: float) -> bool:
    """区间 [a0,a1] 与 [b0,b1] 是否有交集。"""
    return not (a1 < b0 or b1 < a0)


def _find_runs(mask: Sequence[bool]) -> List[Tuple[int, int]]:
    """返回 True 连续区间的 (start_idx, end_idx)（闭区间）。"""
    runs: List[Tuple[int, int]] = []
    start: Optional[int] = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        if (not v) and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def _slice_indices_by_time(t_hour: Sequence[float], t0: float, t1: float) -> Tuple[int, int]:
    """
    将时间窗口 [t0,t1] 映射成下标区间 [i0,i1]（闭区间）。
    若 t_hour 为空或窗口不相交，返回 (-1,-2) 表示空。
    """
    if not t_hour:
        return -1, -2
    # 找到第一个 >= t0 的 idx
    i0 = None
    for i, th in enumerate(t_hour):
        if th >= t0:
            i0 = i
            break
    if i0 is None:
        return -1, -2
    # 找到最后一个 <= t1 的 idx
    i1 = None
    for i in range(len(t_hour) - 1, -1, -1):
        if t_hour[i] <= t1:
            i1 = i
            break
    if i1 is None or i1 < i0:
        return -1, -2
    return i0, i1


def _summarize_window(
    name: str,
    t_hour: Sequence[float],
    series: Dict[str, Sequence[float]],
    t0: float,
    t1: float,
) -> str:
    """输出时间窗口内的起止值/变化量/斜率（°C/h 等）。"""
    i0, i1 = _slice_indices_by_time(t_hour, t0, t1)
    if i1 < i0:
        return f"[{name}] window {t0:.2f}~{t1:.2f}h: (no data)\n"

    th0, th1 = t_hour[i0], t_hour[i1]
    dt_h = max(th1 - th0, 1e-12)

    lines = [f"[{name}] window {th0:.3f}~{th1:.3f}h (Δt={dt_h:.3f}h)"]
    for k, v in series.items():
        v0 = float(v[i0])
        v1 = float(v[i1])
        dv = v1 - v0
        slope = dv / dt_h
        lines.append(f"  - {k}: start={v0:.6g}, end={v1:.6g}, Δ={dv:.6g}, slope={slope:.6g}/h")
    return "\n".join(lines) + "\n"


def _write_timeseries_csv(p: DownsampledProfile, out_path: str) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "t_hour",
                "motor_speed",
                "torque",
                "i_d",
                "i_q",
                "u_d",
                "u_q",
                "ambient",
                "coolant",
                "pm",
                "stator_yoke",
                "stator_tooth",
                "stator_winding",
            ]
        )
        for i in range(len(p.t_hour)):
            w.writerow(
                [
                    p.t_hour[i],
                    p.motor_speed[i],
                    p.torque[i],
                    p.i_d[i],
                    p.i_q[i],
                    p.u_d[i],
                    p.u_q[i],
                    p.ambient[i],
                    p.coolant[i],
                    p.pm[i],
                    p.stator_yoke[i],
                    p.stator_tooth[i],
                    p.stator_winding[i],
                ]
            )


def _analyze_profile(
    p: DownsampledProfile,
    out_dir: str,
    t_focus0: float,
    t_focus1: float,
    eps_speed: float,
    eps_torque: float,
    min_stop_len: int,
) -> None:
    # 1) 导出连续时间序列（便于画图核对）
    _write_timeseries_csv(p, os.path.join(out_dir, f"profile_{p.profile_id}_downsampled_timeseries.csv"))

    # 2) 定位“停车段”：motor_speed≈0 且 torque≈0（downsample 后）
    stop_mask = [
        (abs(p.motor_speed[i]) <= eps_speed) and (abs(p.torque[i]) <= eps_torque) for i in range(len(p.t_hour))
    ]
    stop_runs = [(s, e) for (s, e) in _find_runs(stop_mask) if (e - s + 1) >= min_stop_len]

    # 3) 输出分析报告
    report_lines: List[str] = []
    report_lines.append(f"===== Profile {p.profile_id} =====")
    report_lines.append(f"downsample_dt_sec: {p.dt_sec}")
    report_lines.append(f"downsample_len: {len(p.t_hour)} (total_hours≈{(p.t_hour[-1] if p.t_hour else 0):.3f})")
    report_lines.append("")

    # 3.1 4~6h（默认）窗口统计：关键用来验证你说的“停车冷却段”
    report_lines.append(
        _summarize_window(
            name="Focus",
            t_hour=p.t_hour,
            series={
                "motor_speed": p.motor_speed,
                "torque": p.torque,
                "pm": p.pm,
                "stator_tooth": p.stator_tooth,
                "stator_winding": p.stator_winding,
                "stator_yoke": p.stator_yoke,
                "coolant": p.coolant,
                "ambient": p.ambient,
            },
            t0=t_focus0,
            t1=t_focus1,
        ).rstrip("\n")
    )
    report_lines.append("")

    # 3.2 停车段列表（标注是否与 4~6h 窗口相交）
    report_lines.append(f"Stop runs (|speed|<={eps_speed}, |torque|<={eps_torque}, len>={min_stop_len} steps):")
    if not stop_runs:
        report_lines.append("  (none)")
    else:
        for s, e in stop_runs:
            t0 = p.t_hour[s]
            t1 = p.t_hour[e]
            dur_h = (e - s + 1) * p.dt_sec / 3600.0
            tag = "OVERLAP_FOCUS" if _overlap(t0, t1, t_focus0, t_focus1) else ""
            # 温度冷却速度（用端点差值近似）
            pm_slope = (p.pm[e] - p.pm[s]) / max((t1 - t0), 1e-12)
            st_slope = (p.stator_tooth[e] - p.stator_tooth[s]) / max((t1 - t0), 1e-12)
            report_lines.append(
                f"  - idx[{s}:{e}]  time[{t0:.3f}~{t1:.3f}]h  dur≈{dur_h:.3f}h  "
                f"pm_slope≈{pm_slope:.4g}/h  st_slope≈{st_slope:.4g}/h  {tag}"
            )

    report_path = os.path.join(out_dir, f"profile_{p.profile_id}_report.txt")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")

    print(f"[OK] profile={p.profile_id} -> {report_path}")


def _load_and_analyze(
    csv_path: str,
    profiles: Sequence[int],
    out_dir: str,
    down: int,
    dt_raw_sec: float,
    t_focus0: float,
    t_focus1: float,
    eps_speed: float,
    eps_torque: float,
    min_stop_len: int,
) -> None:
    profiles_set = set(int(x) for x in profiles)
    remaining = set(profiles_set)

    dt_sec = float(dt_raw_sec) * int(down)

    # 需要读取的列（按你仓库的 measures_v2.csv 列名）
    required_cols = [
        "profile_id",
        "motor_speed",
        "torque",
        "i_d",
        "i_q",
        "u_d",
        "u_q",
        "ambient",
        "coolant",
        "pm",
        "stator_yoke",
        "stator_tooth",
        "stator_winding",
    ]

    with open(csv_path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        col2idx = {name: i for i, name in enumerate(header)}
        missing = [c for c in required_cols if c not in col2idx]
        if missing:
            raise SystemExit(f"CSV 缺少列: {missing}\nheader={header}")

        def get(row: List[str], name: str) -> str:
            return row[col2idx[name]]

        current_pid: Optional[int] = None
        active = False

        # downsample 累积器
        acc_count = 0
        acc_sum: Dict[str, float] = {}

        # downsample 输出序列
        t_hour: List[float] = []
        series: Dict[str, List[float]] = {k: [] for k in required_cols if k != "profile_id"}

        def flush_bin() -> None:
            nonlocal acc_count
            if acc_count <= 0:
                return
            idx = len(t_hour)
            t_hour.append(idx * dt_sec / 3600.0)
            for k in series.keys():
                series[k].append(acc_sum.get(k, 0.0) / acc_count)
            acc_count = 0
            acc_sum.clear()

        def finalize_profile(pid: int) -> None:
            # flush 最后一箱
            flush_bin()
            p = DownsampledProfile(
                profile_id=pid,
                dt_sec=dt_sec,
                t_hour=t_hour,
                motor_speed=series["motor_speed"],
                torque=series["torque"],
                i_d=series["i_d"],
                i_q=series["i_q"],
                u_d=series["u_d"],
                u_q=series["u_q"],
                ambient=series["ambient"],
                coolant=series["coolant"],
                pm=series["pm"],
                stator_yoke=series["stator_yoke"],
                stator_tooth=series["stator_tooth"],
                stator_winding=series["stator_winding"],
            )
            _analyze_profile(
                p=p,
                out_dir=out_dir,
                t_focus0=t_focus0,
                t_focus1=t_focus1,
                eps_speed=eps_speed,
                eps_torque=eps_torque,
                min_stop_len=min_stop_len,
            )

        for row in reader:
            pid = int(get(row, "profile_id"))
            if current_pid is None:
                current_pid = pid
                active = pid in profiles_set
                # 重置容器
                acc_count = 0
                acc_sum = {}
                t_hour = []
                series = {k: [] for k in series.keys()}

            if pid != current_pid:
                # profile 切换：如果上一个是目标 profile，收尾并分析
                if active:
                    finalize_profile(current_pid)
                    remaining.discard(current_pid)
                    if not remaining:
                        break

                # 切到新 profile，重置
                current_pid = pid
                active = pid in profiles_set
                acc_count = 0
                acc_sum = {}
                t_hour = []
                series = {k: [] for k in series.keys()}

            if not active:
                continue

            # 累加当前 bin（只在目标 profile 内做浮点解析，提高速度）
            acc_count += 1
            for k in series.keys():
                acc_sum[k] = acc_sum.get(k, 0.0) + float(get(row, k))

            if acc_count >= down:
                flush_bin()

        # 文件结束：处理最后一个 profile
        if current_pid is not None and active and current_pid in remaining:
            finalize_profile(current_pid)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze zero-speed/zero-torque cooling segments in measures_v2.csv")
    parser.add_argument("--csv", type=str, default="./Data/measures_v2.csv", help="Path to measures_v2.csv")
    parser.add_argument(
        "--profiles",
        type=int,
        nargs="+",
        default=[65, 72],
        help="Profile ids to analyze (default: test profiles 65 72)",
    )
    parser.add_argument("--down", type=int, default=8, help="Downsample factor (same as training down_rate)")
    parser.add_argument("--dt_raw_sec", type=float, default=0.5, help="Raw sample period (sec), default 0.5s")
    parser.add_argument("--focus_t0", type=float, default=4.0, help="Focus window start hour (default 4.0)")
    parser.add_argument("--focus_t1", type=float, default=6.0, help="Focus window end hour (default 6.0)")
    # 说明：本脚本读取的是“原始量纲”的 motor_speed/torque（未做 LoadData.py 的归一化），
    # 因此默认阈值给一个较小但不苛刻的数（0.01），便于识别“接近 0”的停车段。
    parser.add_argument("--eps_speed", type=float, default=0.01, help="Zero threshold for motor_speed (after downsample)")
    parser.add_argument("--eps_torque", type=float, default=0.01, help="Zero threshold for torque (after downsample)")
    # 默认只关心“持续一段时间”的停车段：150 step * 4s ≈ 10min（若 dt_raw_sec=0.5, down=8）
    parser.add_argument("--min_stop_len", type=int, default=150, help="Minimum stop-run length (downsample steps)")
    parser.add_argument(
        "--out_dir",
        type=str,
        default="",
        help="Output directory (default: ./logs/data_analysis_YYYYMMDD_HHMMSS)",
    )
    args = parser.parse_args()

    out_dir = args.out_dir.strip()
    if not out_dir:
        ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = os.path.join("./logs", f"data_analysis_{ts}")
    os.makedirs(out_dir, exist_ok=True)

    _load_and_analyze(
        csv_path=args.csv,
        profiles=args.profiles,
        out_dir=out_dir,
        down=args.down,
        dt_raw_sec=args.dt_raw_sec,
        t_focus0=args.focus_t0,
        t_focus1=args.focus_t1,
        eps_speed=args.eps_speed,
        eps_torque=args.eps_torque,
        min_stop_len=args.min_stop_len,
    )

    print(f"[Done] outputs in: {out_dir}")


if __name__ == "__main__":
    main()
