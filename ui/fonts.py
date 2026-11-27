"""Shared GOST typography for Tk widgets and Matplotlib figures."""

import os
from pathlib import Path
import tkinter.font as tkfont
import tkinter as tk
from tkinter import ttk

import matplotlib
from matplotlib import font_manager
from matplotlib.ticker import ScalarFormatter, LogFormatterSciNotation


class _GostMathLabels:
    """Use the configured roman math font so missing symbols can fall back.

    Matplotlib's mathdefault selects the plain text GOST font even in its
    fallback renderer. In particular, U+2212 then becomes a dummy glyph.
    mathrm retains the same GOST digits and enables STIX symbol fallback.
    """

    def __call__(self, value, pos=None):
        return super().__call__(value, pos).replace(r'\mathdefault', r'\mathrm')

    def get_offset(self):
        return super().get_offset().replace(r'\mathdefault', r'\mathrm')


class GostScalarFormatter(_GostMathLabels, ScalarFormatter):
    pass


class GostLogFormatter(_GostMathLabels, LogFormatterSciNotation):
    pass


def configure_plot_ticks(ax):
    """Keep GOST tick labels and a real minus at every numeric scale."""
    ax.xaxis.set_major_formatter(GostScalarFormatter(useMathText=True))
    ax.yaxis.set_major_formatter(GostScalarFormatter(useMathText=True))


class FontScale:
    """Resize named, explicit and Text-tag fonts from their original sizes."""

    def __init__(self, root, family):
        self.root, self.family = root, family
        self.delta = 0
        self.named_sizes = {name: tkfont.nametofont(name, root=root).actual('size')
                            for name in tkfont.names(root)}
        self.widgets = {}
        self.tags = {}
        self._remember(root)

    def _font_spec(self, font):
        actual = tkfont.Font(root=self.root, font=font).actual()
        size = actual['size']
        size = size - self.delta if size > 0 else size + self.delta
        return (actual['family'], size, actual['weight'], actual['slant'])

    def _remember(self, widget):
        if 'font' in widget.keys() and widget not in self.widgets:
            font = str(widget.cget('font'))
            if font and font not in self.named_sizes:
                self.widgets[widget] = self._font_spec(font)
        if isinstance(widget, tk.Text):
            for tag in widget.tag_names():
                font = widget.tag_cget(tag, 'font')
                if font and (widget, tag) not in self.tags:
                    self.tags[widget, tag] = self._font_spec(font)
        for child in widget.winfo_children():
            self._remember(child)

    def set_delta(self, delta):
        self._remember(self.root)
        self.delta = delta
        def resized(size):
            return max(5, size + delta) if size > 0 else -max(5, abs(size) + delta)
        for name, size in self.named_sizes.items():
            tkfont.nametofont(name, root=self.root).configure(size=resized(size))
        for widget, spec in list(self.widgets.items()):
            if widget.winfo_exists():
                widget.configure(font=(spec[0], resized(spec[1]), *spec[2:]))
            else:
                del self.widgets[widget]
        for (widget, tag), spec in list(self.tags.items()):
            if widget.winfo_exists():
                widget.tag_configure(tag, font=(spec[0], resized(spec[1]), *spec[2:]))
            else:
                del self.tags[widget, tag]
        self.root.option_add('*Font', (self.family, 10 + delta))
        ttk.Style(self.root).configure('.', font=(self.family, 10 + delta))


def configure_fonts(root) -> str:
    """Prefer an installed GOST family and retain a usable system fallback."""
    available = {name.casefold(): name for name in tkfont.families(root)}
    preferred = ("GOST Type BU", "GOST Type AU", "GOST type B", "GOST type A")
    family = next((available[name.casefold()] for name in preferred
                   if name.casefold() in available), None)
    if family is None:
        family = next((name for key, name in sorted(available.items())
                       if "gost" in key), None)
    if family is None:
        family = tkfont.nametofont("TkDefaultFont", root=root).actual("family")

    for name in tkfont.names(root):
        tkfont.nametofont(name, root=root).configure(family=family)
    root.option_add("*Font", (family, 10))
    ttk.Style(root).configure(".", font=(family, 10))

    # Matplotlib's cached font list can predate a Windows font installation.
    # Register installed GOST files explicitly; fonts are not redistributed.
    font_dirs = (
        Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
        Path(os.environ.get("LOCALAPPDATA", str(Path.home())))
        / "Microsoft/Windows/Fonts",
    )
    for directory in font_dirs:
        if directory.is_dir():
            for path in directory.iterdir():
                if "gost" in path.name.casefold() and path.suffix.lower() in {".ttf", ".otf"}:
                    try:
                        font_manager.fontManager.addfont(str(path))
                    except (OSError, RuntimeError):
                        continue

    matplotlib.rcParams.update({
        "font.family": [family, "DejaVu Sans"],
        "axes.unicode_minus": False,
        "mathtext.fontset": "custom",
        "mathtext.rm": family,
        "mathtext.it": f"{family}:italic",
        "mathtext.bf": f"{family}:bold",
        "mathtext.bfit": f"{family}:bold:italic",
        "mathtext.sf": family,
        "mathtext.tt": family,
        "mathtext.cal": family,
        "mathtext.fallback": "stix",
    })
    return family
