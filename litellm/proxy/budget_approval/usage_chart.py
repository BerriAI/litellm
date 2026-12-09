import base64
import io
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from typing import Final

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["text.parse_math"] = False
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from litellm.proxy.budget_approval.models import DailySpendPoint, ModelSpendSlice, UsageChartData


def _format_usd(amount: float) -> str:
    if amount >= 1.0:
        return f"${amount:,.2f}"
    if amount >= 0.01:
        return f"${amount:.4f}"
    return f"${amount:.6f}"


def _build_cumulative(points: Sequence[DailySpendPoint]) -> tuple[float, ...]:
    running = 0.0
    totals: list[float] = []  # mutable-ok: accumulating prefix sums into a tuple
    for point in points:
        running += point.spend
        totals.append(running)
    return tuple(totals)


def _normalize_points(
    daily_points: Sequence[DailySpendPoint],
    current_spend: float,
) -> tuple[DailySpendPoint, ...]:
    if daily_points:
        return tuple(daily_points)
    today: Final = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    yesterday: Final = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")
    return (
        DailySpendPoint(date=yesterday, spend=0.0, requests=0),
        DailySpendPoint(date=today, spend=max(current_spend, 0.0), requests=1),
    )


class BudgetUsageChartGenerator:
    """Renders a PNG usage chart for virtual-key budget approval cards."""

    def render_png(self, data: UsageChartData) -> bytes:
        points: Final = _normalize_points(data.daily_points, data.current_spend)
        dates: Final = tuple(p.date[5:] if len(p.date) == 10 else p.date for p in points)
        daily_values: Final = tuple(p.spend for p in points)
        cumulative_values: Final = _build_cumulative(points)
        threshold_amount: Final = data.current_max_budget * (data.threshold_pct / 100.0)
        utilization_pct: Final = (
            (data.current_spend / data.current_max_budget) * 100.0 if data.current_max_budget > 0 else 0.0
        )

        has_models: Final = len(data.model_slices) > 0
        fig, axes = plt.subplots(
            1,
            2 if has_models else 1,
            figsize=(9.6, 3.8) if has_models else (7.2, 3.8),
            gridspec_kw={"width_ratios": [2.2, 1.1]} if has_models else None,
            dpi=150,
        )
        fig.patch.set_facecolor("#FFFFFF")

        if has_models:
            spend_ax: Axes = axes[0]
            model_ax: Axes | None = axes[1]
        else:
            spend_ax = axes
            model_ax = None

        self._draw_spend_axis(
            ax=spend_ax,
            dates=dates,
            daily_values=daily_values,
            cumulative_values=cumulative_values,
            max_budget=data.current_max_budget,
            threshold_amount=threshold_amount,
            threshold_pct=data.threshold_pct,
        )

        if model_ax is not None:
            self._draw_model_axis(ax=model_ax, slices=data.model_slices)

        fig.suptitle(
            f"{data.key_label}  |  {data.team_label}  |  {_format_usd(data.current_spend)} / "
            f"{_format_usd(data.current_max_budget)} ({utilization_pct:.1f}%)",
            fontsize=10.5,
            fontweight="bold",
            color="#0F172A",
            y=0.97,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))

        buffer: Final = io.BytesIO()
        fig.savefig(buffer, format="png", facecolor=fig.get_facecolor())
        plt.close(fig)
        return buffer.getvalue()

    def render_base64(self, data: UsageChartData) -> str:
        return base64.b64encode(self.render_png(data)).decode("ascii")

    @staticmethod
    def _draw_spend_axis(
        *,
        ax: Axes,
        dates: Sequence[str],
        daily_values: Sequence[float],
        cumulative_values: Sequence[float],
        max_budget: float,
        threshold_amount: float,
        threshold_pct: int,
    ) -> None:
        positions: Final = tuple(range(len(dates)))
        ax.set_facecolor("#F8FAFC")
        ax.bar(positions, daily_values, width=0.55, color="#93C5FD", label="Daily spend", zorder=2)
        ax.plot(
            positions,
            cumulative_values,
            color="#2563EB",
            linewidth=2.2,
            marker="o",
            markersize=5,
            label="Cumulative spend",
            zorder=3,
        )
        ax.axhline(
            threshold_amount,
            color="#F59E0B",
            linestyle="--",
            linewidth=1.5,
            label=f"{threshold_pct}% alert ({_format_usd(threshold_amount)})",
            zorder=4,
        )
        ax.axhline(
            max_budget,
            color="#DC2626",
            linestyle="-",
            linewidth=1.6,
            label=f"Budget cap ({_format_usd(max_budget)})",
            zorder=4,
        )
        y_ceiling: Final = max(max_budget * 1.18, max(cumulative_values, default=0.0) * 1.18, 1e-6)
        ax.set_ylim(0, y_ceiling)
        ax.set_xticks(positions)
        ax.set_xticklabels(dates, fontsize=8, color="#334155")
        ax.tick_params(axis="y", labelsize=8, colors="#334155")
        ax.set_title("Spend Trajectory vs Budget Cap", fontsize=9.5, fontweight="bold", color="#1E293B", pad=8)
        ax.grid(axis="y", linestyle=":", alpha=0.5, color="#CBD5E1", zorder=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0")

    @staticmethod
    def _draw_model_axis(*, ax: Axes, slices: Sequence[ModelSpendSlice]) -> None:
        top_slices: Final = tuple(slices[:5])
        labels: Final = tuple(s.model[:22] for s in top_slices)
        values: Final = tuple(s.spend for s in top_slices)
        positions: Final = tuple(range(len(top_slices)))
        ax.set_facecolor("#F8FAFC")
        ax.barh(positions, values, color="#6366F1", height=0.55, zorder=2)
        ax.set_yticks(positions)
        ax.set_yticklabels(labels, fontsize=8, color="#334155")
        ax.invert_yaxis()
        ax.tick_params(axis="x", labelsize=8, colors="#334155")
        ax.set_title("Spend by Model", fontsize=9.5, fontweight="bold", color="#1E293B", pad=8)
        ax.grid(axis="x", linestyle=":", alpha=0.5, color="#CBD5E1", zorder=1)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
