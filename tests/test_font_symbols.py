"""Check rendered scientific labels, including the actual minus glyph."""

import tkinter as tk
import unittest

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser

from ui.fonts import configure_fonts, configure_plot_ticks, GostLogFormatter


class FontSymbolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tk.Tk()
        cls.root.withdraw()
        cls.family = configure_fonts(cls.root)
        cls.root.update_idletasks()

    @classmethod
    def tearDownClass(cls):
        cls.root.update_idletasks()
        cls.root.destroy()

    def check_rendered_labels(self, figure, ax):
        canvas = FigureCanvasAgg(figure)
        with self.assertNoLogs('matplotlib._mathtext', level='WARNING'):
            canvas.draw()
            labels = ax.get_xticklabels() + ax.get_yticklabels()
            labels += [ax.xaxis.get_offset_text(), ax.yaxis.get_offset_text()]
            parser = MathTextParser('path')
            minus_fonts = []
            for label in labels:
                text = label.get_text()
                if not text:
                    continue
                self.assertNotIn(r'\mathdefault', text)
                parsed = parser.parse(text, prop=FontProperties(family=self.family))
                for font, _, code, _, _ in parsed.glyphs:
                    self.assertNotEqual(code, 0xA4, 'Dummy symbol used instead of a minus')
                    if code == 0x2212:
                        self.assertNotEqual(font.get_char_index(code), 0)
                        minus_fonts.append(font.family_name)
            self.assertTrue(minus_fonts, 'The negative exponent or number was not rendered')

    def test_negative_numbers_and_scientific_offsets_use_real_minus(self):
        figure = Figure()
        ax = figure.add_subplot()
        configure_plot_ticks(ax)
        ax.set_xlim(-4e-12, -1e-12)
        ax.set_ylim(-4e12, -1e12)
        self.check_rendered_labels(figure, ax)

    def test_logarithmic_negative_exponents_use_real_minus(self):
        figure = Figure()
        ax = figure.add_subplot()
        configure_plot_ticks(ax)
        ax.set_yscale('log')
        ax.set_ylim(1e-15, 1e-10)
        ax.yaxis.set_major_formatter(GostLogFormatter())
        self.check_rendered_labels(figure, ax)


if __name__ == '__main__':
    unittest.main()
