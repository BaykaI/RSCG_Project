"""History regressions using real plot axes without requiring a display server."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from ui.main_window import MainWindow


class Value:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class HistoryList:
    def __init__(self):
        self.rows = []
        self.selected = set()

    def curselection(self):
        return sorted(self.selected)

    def delete(self, first, last):
        self.rows.clear()
        self.selected.clear()

    def insert(self, index, value):
        self.rows.append(value)

    def selection_set(self, first, last=None):
        last = len(self.rows) - 1 if last == 'end' else first if last is None else last
        self.selected.update(range(first, last + 1))


class HistoryWindow(SimpleNamespace):
    # Exercise production methods; replace only the Tk controls with simple doubles.
    for name in ('_store_current_history', 'save_current_history', '_visible_history',
                 '_refresh_history_listbox', '_selected_history_indices',
                 '_result_display_name', '_set_view_limits', '_draw_history',
                 '_redraw_if_ready', '_draw_step', '_on_plot_scroll', 'delete_selected_history',
                 'clear_history', 'clear_all'):
        locals()[name] = getattr(MainWindow, name)


def calculated_run(offset=100.):
    return SimpleNamespace(method='Прямой метод', states=[
        SimpleNamespace(missile_pos=np.array([offset + i, 10. + i]),
                        target_pos=np.array([offset + i, 20. + i]), time=float(i), params={})
        for i in range(4)
    ])


class HistoryTests(unittest.TestCase):
    def setUp(self):
        fig = Figure()
        self.app = HistoryWindow(
            history=[], _saved_history_entry=None, result=calculated_run(),
            current_step=0, save_history_var=Value(False), show_history_var=Value(True),
            history_color_var=Value('серый'), history_style_var=Value('штриховая'),
            history_listbox=HistoryList(), autoscale_var=Value(False),
            sampled_missile=None, sampled_target=None, _font_delta=0, _finishing=False,
            _session=None, fig=fig, canvas=FigureCanvasAgg(fig),
            ax=fig.add_subplot(121), table_ax=fig.add_subplot(122),
            table_help=SimpleNamespace(hide=Mock()), _scale_figure_fonts=Mock(),
            _cancel_finish=Mock(), _draw_profile_plots=Mock(), _update_nav_buttons=Mock(),
            info=Value(''), step_info=Value(''), efficiency_info=Value(''),
        )

    def test_save_while_viewing_start_preserves_all_calculated_points_and_copies(self):
        app = self.app
        self.assertTrue(app._store_current_history(force=True))
        snapshot = app.history[0]
        self.assertEqual(snapshot['missile'].shape, (4, 2))
        np.testing.assert_array_equal(snapshot['times'], [0., 1., 2., 3.])
        app.result.states[0].missile_pos[:] = -100
        np.testing.assert_array_equal(snapshot['missile'][0], [100., 10.])

    def test_repeated_save_updates_run_and_new_run_is_included_in_selection(self):
        app = self.app
        app._store_current_history(force=True)
        app.result.states.pop()
        app._store_current_history(force=True)
        self.assertEqual(len(app.history), 1)
        self.assertEqual(len(app.history[0]['missile']), 3)
        app._saved_history_entry = None  # Beginning a new run resets this reference.
        app.result = calculated_run(500.)
        app._store_current_history(force=True)
        self.assertEqual(app._selected_history_indices(), [0, 1])
        self.assertEqual(len(app._visible_history()), 2)

    def test_unchecked_automatic_save_does_not_store(self):
        self.assertFalse(self.app._store_current_history())
        self.assertEqual(self.app.history, [])

    def test_selected_history_controls_both_drawing_and_limits_without_current_run(self):
        app = self.app
        app._store_current_history(force=True)
        app._saved_history_entry = None
        app.result = calculated_run(10000.)
        app._store_current_history(force=True)
        app.result = None
        app.history_listbox.selected = {0}
        app._redraw_if_ready()
        self.assertEqual(len(app.ax.lines), 2)
        self.assertLess(app.ax.get_xlim()[1], 1000.)
        self.assertIsNotNone(app.ax.get_legend())
        app.history_listbox.selected = {1}
        app._redraw_if_ready()
        self.assertEqual(len(app.ax.lines), 2)
        self.assertGreater(app.ax.get_xlim()[0], 9000.)
        app.show_history_var.set(False)
        app._redraw_if_ready()
        self.assertEqual(len(app.ax.lines), 0)

    def test_saved_runs_can_be_zoomed_without_current_calculation(self):
        app = self.app
        app._store_current_history(force=True)
        app.result = None
        app._redraw_if_ready()
        before = app.ax.get_xlim()
        app._on_plot_scroll(SimpleNamespace(inaxes=app.ax, button='up',
                                            xdata=sum(before) / 2, ydata=20.))
        after = app.ax.get_xlim()
        self.assertLess(after[1] - after[0], before[1] - before[0])

    def test_clear_current_autosaves_and_history_remains_visible_and_can_be_deleted(self):
        app = self.app
        app.save_history_var.set(True)
        app.clear_all()
        self.assertIsNone(app.result)
        self.assertIsNone(app._saved_history_entry)
        self.assertEqual(len(app.history), 1)
        self.assertEqual(len(app.ax.lines), 2)
        app.delete_selected_history()
        self.assertEqual(app.history, [])
        self.assertEqual(len(app.ax.lines), 0)

    def test_manual_save_enables_comparison_and_does_not_duplicate_run(self):
        app = self.app
        app.show_history_var.set(False)
        app._redraw_if_ready = Mock()
        app.save_current_history()
        app.save_current_history()
        self.assertTrue(app.show_history_var.get())
        self.assertEqual(len(app.history), 1)
        self.assertEqual(app._redraw_if_ready.call_count, 2)

    def test_deleting_selected_run_does_not_select_wrong_shifted_index(self):
        app = self.app
        for offset in (100., 1000., 10000.):
            app._saved_history_entry = None
            app.result = calculated_run(offset)
            app._store_current_history(force=True)
        app.result = None
        app.history_listbox.selected = {1}
        app.delete_selected_history()
        self.assertEqual(len(app.history), 2)
        self.assertEqual(app._selected_history_indices(), [0, 1])
        app.clear_history()
        self.assertEqual(len(app.ax.lines), 0)


if __name__ == '__main__':
    unittest.main()
