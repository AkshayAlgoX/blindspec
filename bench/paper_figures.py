"""Combined-run scatter plots with a small dependency-free raster backend."""

from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path

INK, BASE, FILTER, GRID = "#203045", "#165892", "#b34118", "#dbe2e9"


def frontier(points: dict) -> list:
    """Non-dominated coordinates when both axes are maximized."""
    best = -math.inf
    edge = []
    for x, y in sorted(set(points.values()), reverse=True):
        if y > best:
            edge.append((x, y))
            best = y
    return edge[::-1]


def plot_results(conditions: dict, out: Path) -> None:
    try:
        from matplotlib.figure import Figure
    except ImportError:
        Figure = None

    for field, stem, xlabel, scale in (
        ("f2p_rate", "precision_f2p_pareto", "Fail-to-pass rate (%)", 100),
        ("avg_token_cost_usd", "cost_vs_precision", "Logged USD per 1,000 assigned tasks", 1000),
    ):
        points = {c: (s[field] * scale, s["precision"] * 100) for c, s in conditions.items()
                  if s[field] is not None and s["precision"] is not None}
        edge = frontier(points) if field == "f2p_rate" else []
        largest = max((x for x, y in points.values()), default=0)
        step = 10 ** math.floor(math.log10(largest or 1))
        xmax = math.ceil(1.1 * (largest or 1) / step * 2) * step / 2
        if Figure is None:
            _raster_plot(out / stem, points, edge, xmax, xlabel)
            continue

        from matplotlib import rc_context
        from matplotlib.lines import Line2D
        from matplotlib.ticker import MaxNLocator

        with rc_context({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 12,
                         "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRID,
                         "xtick.color": INK, "ytick.color": INK}):
            fig = Figure(figsize=(5.9, 4.0))
            ax = fig.subplots()
            fig.subplots_adjust(left=.15, right=.97, bottom=.26, top=.96)
            ax.set(xlim=(-.025 * xmax, xmax), ylim=(-4, 104), xlabel=xlabel, ylabel="Precision (%)")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.set_yticks(range(0, 101, 20))
            ax.spines[["right", "top"]].set_visible(False)
            ax.tick_params(length=0, pad=6)
            ax.grid(color=GRID, linewidth=.65)
            ax.set_axisbelow(True)
            legend = [Line2D([], [], ls="", marker=marker, color=color, markersize=7, label=label)
                      for marker, color, label in (("o", BASE, "Unfiltered"), ("D", FILTER, "Filtered"))]
            if len(edge) > 1:
                line, = ax.plot(*zip(*edge), "--", lw=1.3, color="#6c7a88", label="Pareto frontier")
                legend.append(line)
            for name, (x, y) in points.items():
                filtered = name.startswith("C4_")
                color = FILTER if filtered else BASE
                ax.scatter(x, y, s=83, marker="D" if filtered else "o", color=color,
                           edgecolor="white", linewidth=1.1, zorder=3)
                left = x > .78 * xmax or (field == "avg_token_cost_usd" and name == "C4_prop")
                ax.annotate(name, (x, y), xytext=(-9 if left else 9, 12 if (x, y) in edge else 0),
                            ha="right" if left else "left", va="center", color=color,
                            textcoords="offset points", weight="bold")
            if not points:
                ax.text(.5, .5, "No defined observations", ha="center", transform=ax.transAxes)
            fig.legend(handles=legend, loc="lower center", ncol=len(legend), frameon=False,
                       columnspacing=1, handletextpad=.25, fontsize=11)
            fig.savefig(out / f"{stem}.pdf", metadata={"CreationDate": None})
            fig.savefig(out / f"{stem}.png", dpi=360)


# Each hex digit is one four-pixel row of a compact uppercase plotting font.
_FONT = dict(zip(
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ._%(),-",
    ("699996 262227 69168f e1611e 99f111 f8e11e 68e996 f11244 696996 699716 "
     "699f99 e9e99e 698896 e9999e f8e88f f8e888 698b96 99f999 722227 111196 "
     "9acdA9 88888f 9ff999 9ddbb9 699996 e99e88 6999b7 e99ea9 78611e f66666 "
     "999996 999966 999ff9 996699 996222 f1248f 000006 00000f 912489 244442 "
     "422224 000024 000f00").split()
))


def _raster_plot(path, points, edge, xmax, xlabel):
    """Draw the same observations in RGB, then share the raster between PNG and PDF."""
    w, h = 1600, 1000
    pixels = bytearray(b"\xff" * (w * h * 3))

    def rect(x, y, width, height, color):
        stripe = bytes.fromhex(color[1:]) * width
        for row in range(y, y + height):
            pos = (row * w + x) * 3
            pixels[pos:pos + len(stripe)] = stripe

    def label(x, y, text, color=INK, size=5):
        for ch in text.upper():
            for i, bits in enumerate(_FONT.get(ch, "")):
                for j in range(4):
                    if int(bits, 16) & (8 >> j):
                        rect(x + j * size, y + i * size, size, size, color)
            x += size * 5

    def xy(x, y):
        return 165 + round(1350 * x / xmax), 820 - round(7.2 * y)

    label(36, 24, "Precision (%)")
    label((w - 25 * len(xlabel)) // 2, 938, xlabel)
    for i in range(6):
        x, y = xy(i * xmax / 5, i * 20)
        rect(165, y, 1351, 2, GRID)
        rect(x, 100, 2, 720, GRID)
        tick = f"{i * xmax / 5:.3g}"
        label(x - len(tick) * 10, 858, tick, size=4)
        label(50, y - 12, str(20 * i), size=4)
    for start, end in zip(edge, edge[1:]):
        x, y = xy(*start)
        u, v = xy(*end)
        length = max(abs(u - x), abs(v - y))
        for i in range(length):
            if i % 32 < 18:
                rect(x + round((u - x) * i / length), y + round((v - y) * i / length), 4, 4, INK)
    for name, pair in points.items():
        x, y = xy(*pair)
        filtered = name.startswith("C4_")
        color = FILTER if filtered else BASE
        for i in range(-16, 17):
            r = 16 - abs(i) if filtered else math.isqrt(256 - i * i)
            rect(x - r, y + i, 2 * r + 1, 1, color)
        label(x + 30 if x < 1300 else x - 30 - 25 * len(name), y - 15, name, color)
    if not points:
        label(510, 445, "No defined observations")
    _save_raster(path, w, h, bytes(pixels))


def _save_raster(path, w, h, pixels):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    rows = b"".join(b"\0" + pixels[i:i + 3*w] for i in range(0, len(pixels), 3*w))
    path.with_suffix(".png").write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    )

    stream = zlib.compress(pixels)
    draw = b"q 480 0 0 300 0 0 cm /Im Do Q"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 480 300] /Contents 4 0 R "
        b"/Resources << /XObject << /Im 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(draw), draw),
        b"<< /Type /XObject /Subtype /Image /Width %d /Height %d /ColorSpace /DeviceRGB "
        b"/BitsPerComponent 8 /Filter /FlateDecode /Length %d >>\nstream\n%s\nendstream"
        % (w, h, len(stream), stream),
    ]
    with path.with_suffix(".pdf").open("wb") as fh:
        fh.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets = []
        for i, obj in enumerate(objects, 1):
            offsets.append(fh.tell())
            fh.write(b"%d 0 obj\n%s\nendobj\n" % (i, obj))
        xref = fh.tell()
        fh.write(b"xref\n0 6\n0000000000 65535 f \n")
        for pos in offsets:
            fh.write(b"%010d 00000 n \n" % pos)
        fh.write(b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % xref)
