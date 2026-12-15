"""Draw the split pipeline (pipeline.EXTRACTORS["split"]) for slides.
Usage: python docs/split_pipeline/draw_split_pipeline.py  -> split_pipeline.{png,svg} next to this file."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "Noto Sans CJK KR", "svg.fonttype": "none"})  # svg keeps text editable

W, H = 16.9, 7.7                     # inches; axes use inches as units
BW, BH, GAP, X0 = 2.45, 1.05, 0.32, 0.3
STYLE = {  # kind: (edge, fill, sub-text color)
    "llm": ("#d9822b", "#fdf0e2", "#b5651d"),
    "op": ("#3b6fb6", "#eaf1fb", "#2f4b7c"),
    "data": ("#7a828c", "#f3f4f6", "#555b63"),
    "out": ("#2a9d8f", "#e6f5f3", "#1f6f66"),
}
LINE = "#5b6573"


def cx(col):
    return X0 + col * (BW + GAP) + BW / 2


def box(ax, col, bottom, name, kind, *subs, h=BH):
    edge, fill, sub = STYLE[kind]
    x = cx(col) - BW / 2
    ax.add_patch(FancyBboxPatch((x, bottom), BW, h, boxstyle="round,pad=0,rounding_size=0.12",
                                facecolor=fill, edgecolor=edge, lw=2))
    lines = [(name, 14, "bold", "#1f2328")] + [(s, 11.5, "normal", sub) for s in subs]
    step = 0.27
    top = bottom + h / 2 + step * (len(lines) - 1) / 2 + (0.03 if subs else 0)
    for i, (text, size, weight, color) in enumerate(lines):
        ax.text(cx(col), top - i * step - (0.05 if i else 0), text, ha="center", va="center",
                fontsize=size, weight=weight, color=color)


def arrow(ax, xy_from, xy_to, dashed=False):
    ax.annotate("", xy=xy_to, xytext=xy_from,
                arrowprops=dict(arrowstyle="-|>", color=LINE, lw=1.6, mutation_scale=16,
                                linestyle=(0, (4, 3)) if dashed else "-", shrinkA=0, shrinkB=0))


fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

R1, R2 = 4.45, 2.15                   # bottoms of the two operator rows
Q = 6.6                               # bottom of the query row

# split section highlight
ax.add_patch(FancyBboxPatch((cx(3) - BW / 2 - 0.15, 3.9), cx(5) - cx(3) + BW + 0.3, 1.76,
                            boxstyle="round,pad=0,rounding_size=0.18", facecolor="#fff8ef",
                            edgecolor="#f0c38e", lw=1.4, linestyle=(0, (5, 3)), zorder=0))
ax.text(cx(4), 4.13, "split 추출 :  카테고리 발췌  →  감정 판정", ha="center", va="center",
        fontsize=12.5, weight="bold", color="#b5651d")

# query row
box(ax, 0, Q, "자연어 질의", "data", h=0.8)
box(ax, 1, Q, "parse_question", "llm", "LLM · 질의당 1회", h=0.8)
arrow(ax, (cx(0) + BW / 2, Q + 0.4), (cx(1) - BW / 2, Q + 0.4), dashed=True)
BUS = 6.22
ax.plot([cx(1), cx(1)], [Q, BUS], color=LINE, lw=1.6, ls=(0, (4, 3)))
ax.plot([cx(1), cx(4)], [BUS, BUS], color=LINE, lw=1.6, ls=(0, (4, 3)))
for col, label in [(1, "기업"), (2, "기간"), (4, "카테고리")]:
    arrow(ax, (cx(col), BUS), (cx(col), R1 + BH), dashed=True)
    ax.text(cx(col) + 0.09, (BUS + R1 + BH) / 2 + 0.03, label, fontsize=11, color=LINE, va="center")

# row 1: select reviews, then split extraction
box(ax, 0, R1, "기업 리뷰 CSV", "data", "리뷰 1건 = 1행")
box(ax, 1, R1, "by_company", "op", "기업명 매칭")
box(ax, 2, R1, "by_period", "op", "연·월 기간 필터")
box(ax, 3, R1, "SemExtractCategory", "llm", "LLM · 리뷰당 1회", "→ (리뷰, 카테고리) 발췌")
box(ax, 4, R1, "by_categories", "op", "요청 카테고리만 남김")
box(ax, 5, R1, "SemSentiment", "llm", "LLM · 발췌 행당 1회", "→ 감정 · 이유 추가")
for col in range(5):
    arrow(ax, (cx(col) + BW / 2, R1 + BH / 2), (cx(col + 1) - BW / 2, R1 + BH / 2))

# wrap from row 1 to row 2
TURN = 3.55
ax.plot([cx(5), cx(5), cx(0)], [R1, TURN, TURN], color=LINE, lw=1.6)
arrow(ax, (cx(0), TURN), (cx(0), R2 + BH))
ax.text((cx(0) + cx(3)) / 2 + 0.6, TURN + 0.1, "발췌·감정 표   (리뷰, 카테고리)당 1행",
        ha="center", va="bottom", fontsize=11, color=LINE)

# row 2: summarize, aggregate, join
box(ax, 0, R2, "SemIssueGroup", "llm", "LLM · (기업, 카테고리)당 1회", "→ 요약 · 쟁점 · 건수")
box(ax, 1, R2, "aggregate", "op", "pos_ratio = 긍정 / 전체")
box(ax, 2, R2, "SemInterviewSummary", "llm", "LLM · 기업당 1회 이상", "→ 면접 후기 요약")
box(ax, 3, R2, "join_company_salaries", "op", "직종 연봉 결합")
box(ax, 4, R2, "결과 표", "out", "(기업, 카테고리)당 1행")
for col in range(4):
    arrow(ax, (cx(col) + BW / 2, R2 + BH / 2), (cx(col + 1) - BW / 2, R2 + BH / 2))

# optional side inputs
IN = 0.55
box(ax, 2, IN, "면접 후기 CSV", "data", "선택 입력", h=0.8)
box(ax, 3, IN, "연봉 CSV", "data", "선택 입력", h=0.8)
for col in (2, 3):
    arrow(ax, (cx(col), IN + 0.8), (cx(col), R2))
    ax.text(cx(col) + 0.09, (IN + 0.8 + R2) / 2, "company_id", fontsize=10.5, color=LINE, va="center")

# legend
lx, ly = cx(4) - BW / 2 + 0.05, 1.42
for i, (kind, text) in enumerate([("llm", "LLM 호출 연산자"), ("op", "일반 연산자"), ("data", "입력 데이터")]):
    edge, fill, _ = STYLE[kind]
    y = ly - i * 0.36
    ax.add_patch(FancyBboxPatch((lx, y - 0.1), 0.34, 0.2, boxstyle="round,pad=0,rounding_size=0.04",
                                facecolor=fill, edgecolor=edge, lw=1.6))
    ax.text(lx + 0.48, y, text, fontsize=11, va="center", color="#333")
y = ly - 3 * 0.36
ax.plot([lx, lx + 0.34], [y, y], color=LINE, lw=1.6, ls=(0, (4, 3)))
ax.text(lx + 0.48, y, "질의 조건", fontsize=11, va="center", color="#333")

out = Path(__file__).with_name("split_pipeline")
for ext in ("png", "svg"):
    fig.savefig(out.with_suffix(f".{ext}"), dpi=200, facecolor="white")
