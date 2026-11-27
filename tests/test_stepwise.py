"""Regression checks for lazy calculation, visible steps and stable dragging.

Run with: python -m unittest discover -s tests
"""

import tkinter as tk
import unittest
import time
import tkinter.font as tkfont
from tkinter import ttk
from types import SimpleNamespace
from unittest.mock import patch
from matplotlib.backend_bases import MouseEvent

import numpy as np

from core import simulator
from core.math2d import signed_angle_deg
from ui.main_window import MainWindow
from ui.trajectory_plot import ShelfLabel


class LazyCalculationTests(unittest.TestCase):
    def test_each_request_calculates_only_one_state_for_every_method(self):
        parameters = dict(
            missile_pos=np.array([0., -1500.]), missile_speed=300.,
            missile_course_dir=np.array([0., 1.]), target_pos=np.zeros(2),
            target_speed=150., target_course_dir=np.array([1., 0.]),
            wind=np.zeros(2), dt=.2, t_max=1., hit_threshold=1., max_normal_acc=80.,
        )
        for name in dir(simulator):
            if not name.startswith('simulate_'):
                continue
            with self.subTest(method=name):
                function = getattr(simulator, name)
                with patch.object(simulator, '_append_state', wraps=simulator._append_state) as record:
                    session = function(**parameters, incremental=True)
                    self.assertEqual(record.call_count, 0)
                    for count in range(1, 7):
                        session.advance()
                        self.assertEqual(record.call_count, count)
                        self.assertEqual(len(session.result.states), count)
                    self.assertTrue(session.done)
                    session.advance()
                    self.assertEqual(record.call_count, 6)
                batch = function(**parameters)
                for expected, actual in zip(batch.states, session.result.states):
                    np.testing.assert_array_equal(expected.missile_pos, actual.missile_pos)
                    self.assertEqual(expected.params, actual.params)


class DrawingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tk.Tk()
        cls.root.withdraw()
        cls.app = MainWindow(cls.root)
        cls.initial_values = {key: var.get() for key, var in cls.app.vars.items()}
        cls.initial_sections = {title: section['state']['expanded'] for title, section in cls.app._sections.items()}
        cls.initial_checks = {name: getattr(cls.app, name).get() for name in (
            'save_history_var', 'show_history_var', 'show_xg_var', 'show_epsilon_var',
            'show_miss_var', 'show_h_dyn_var', 'show_h_fluct_var', 'show_angles_var', 'show_velocity_lines_var',
            'show_yg_var', 'show_los_extension_var')}
        cls.app.save_history_var.set(False)
        cls.app.show_history_var.set(False)

    @classmethod
    def tearDownClass(cls):
        cls.root.destroy()

    def setUp(self):
        self.app._change_font_size(reset=True)
        self.app.clear_all()
        self.app.autoscale_var.set(False)
        for key, value in dict(mx='12000', mz='-8000', tx='0', tz='0', mcourse='120', tcourse='0').items():
            self.app.vars[key].set(value)
        self.app.method_var.set('Прямой метод')
        self.app.build_trajectory()

    def test_requested_defaults_sections_and_target_marker(self):
        for key, value in dict(mx='1000', mz='0', tx='2000', tz='3000', mcourse='45', tcourse='25', dt='1').items():
            self.assertEqual(self.initial_values[key], value)
        self.assertFalse(any(self.initial_checks.values()))
        self.assertIs(self.app.history_listbox.master, self.app._sections['Траектории']['body'])
        self.assertIs(self.app.history_buttons.master, self.app._sections['Траектории']['body'])
        self.assertIs(self.app._sections['Отображение на шаге']['container'].master,
                      self.app._sections['Траектории']['container'].master)
        self.assertLess(int(self.app._sections['Траектории']['container'].grid_info()['row']),
                        int(self.app.display_separator.grid_info()['row']))
        self.assertLess(int(self.app.display_separator.grid_info()['row']),
                        int(self.app._sections['Отображение на шаге']['container'].grid_info()['row']))
        for title, expanded in self.initial_sections.items():
            self.assertEqual(expanded, title.startswith(('ОС —', 'ОУ —')))
        app = self.app
        target = next(c for c in app.ax.collections if c.get_label() == 'Текущее ОС')
        missile = next(c for c in app.ax.collections if c.get_label() == 'Текущее ОУ')
        np.testing.assert_array_equal(target.get_offsets()[0], app.sampled_target[0])
        np.testing.assert_array_equal(target.get_sizes(), missile.get_sizes())
        np.testing.assert_allclose(target.get_facecolors()[0, :3], [209 / 255, 25 / 255, 25 / 255])
        self.assertTrue(any(text.get_text() == r'$V_{\mathrm{ОС}}$' for text in app.ax.texts))
        self.assertTrue(all(spine.get_visible() for spine in app.ax.spines.values()))

    def test_table_help_hover_click_and_redraw_lifecycle(self):
        app = self.app
        app.show_epsilon_var.set(True)
        try:
            app._redraw_if_ready()
            app.canvas.draw()
            table = app.table_ax.tables[0]
            row = next(row for (row, col), cell in table.get_celld().items()
                       if col == 0 and cell.get_text().get_text() == r'$\varepsilon$')
            cell = table[row, 1]
            box = cell.get_window_extent(app.canvas.get_renderer())
            x, y = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2
            motion = MouseEvent('motion_notify_event', app.canvas, x, y)
            app.canvas.callbacks.process('motion_notify_event', motion)
            self.assertIsNotNone(app.table_help.pending)
            self.assertEqual(app.table_help.cells, (table[row, 0], table[row, 1]))
            self.assertIn('положительного направления локальной оси Xg', app.table_help.hover_text)
            original_state = (app.current_step, len(app.result.states))
            deadline = time.monotonic() + 2
            while app.table_help.popup is None and time.monotonic() < deadline:
                self.root.update()
                time.sleep(.01)
            self.assertIsNotNone(app.table_help.popup)
            popup = app.table_help.popup
            self.assertTrue(popup.winfo_exists())
            self.assertLessEqual(popup.winfo_reqwidth(), popup.winfo_screenwidth())
            text = popup.winfo_children()[0].cget('text')
            self.assertIn('ε — угол линии визирования', text)
            self.assertIn('против часовой стрелки', text)
            self.assertEqual((app.current_step, len(app.result.states)), original_state)
            click = MouseEvent('button_press_event', app.canvas, x, y, button=1)
            app.canvas.callbacks.process('button_press_event', click)
            self.assertTrue(app.table_help.pinned)
            self.assertIsNone(app._pan_start)
            app.table_help.on_leave(SimpleNamespace())
            self.assertIsNotNone(app.table_help.popup)
            app.next_step()
            self.assertIsNone(app.table_help.popup)
            self.assertIsNone(app.table_help.pending)
            self.assertFalse(app.table_help.cells)
        finally:
            app.show_epsilon_var.set(False)
            app.table_help.hide()

    def test_table_help_cancels_hover_and_supports_method_specific_rows(self):
        app = self.app
        app.show_angles_var.set(True)
        try:
            for method in app.method_combo.cget('values'):
                app.method_var.set(method)
                app.build_trajectory()
                app.canvas.draw()
                table = app.table_ax.tables[0]
                for cell in table.get_celld().values():
                    self.assertTrue(cell._help_text)
                box = table[0, 0].get_window_extent(app.canvas.get_renderer())
                x, y = (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2
                app.table_help.on_motion(MouseEvent('motion_notify_event', app.canvas, x, y))
                pending = app.table_help.pending
                self.assertIsNotNone(pending)
                app.table_help.on_motion(MouseEvent('motion_notify_event', app.canvas, 0, 0))
                self.assertIsNone(app.table_help.pending)
                self.assertIsNone(app.table_help.popup)
                self.assertFalse(app.table_help.cells)
                np.testing.assert_allclose(table[0, 0].get_facecolor(), [1, 1, 1, 1])
                app.table_help.on_click(MouseEvent('button_press_event', app.canvas, x, y, button=1))
                self.assertIsNotNone(app.table_help.popup)
                app.table_help.on_click(MouseEvent('button_press_event', app.canvas, 0, 0, button=1))
                self.assertIsNone(app.table_help.popup)
        finally:
            app.show_angles_var.set(False)
            app.table_help.hide()

    def test_autoscale_keeps_recent_points_and_target_without_old_path(self):
        app = self.app
        for _ in range(4):
            app.next_step()
        full_span = np.ptp(app.ax.get_xlim())
        app.autoscale_var.set(True)
        app._redraw_if_ready()
        self.assertLess(np.ptp(app.ax.get_xlim()), full_span)
        required = np.vstack((app.sampled_missile[-3:], app.sampled_target[-1:]))
        for point in required:
            self.assertTrue(app.ax.get_xlim()[0] < point[0] < app.ax.get_xlim()[1])
            self.assertTrue(app.ax.get_ylim()[0] < point[1] < app.ax.get_ylim()[1])
        for i in range(app.current_step - 2, app.current_step + 1):
            self.assertTrue(any(text.get_text() == f'$C_{{{i}}}$' for text in app.ax.texts))
        app.next_step()
        point = app.sampled_target[-1]
        self.assertTrue(app.ax.get_xlim()[0] < point[0] < app.ax.get_xlim()[1])
        self.assertTrue(app.ax.get_ylim()[0] < point[1] < app.ax.get_ylim()[1])

    def test_sidebar_can_hide_without_hiding_navigation(self):
        app = self.app
        app.toggle_sidebar()
        self.assertEqual(app.sidebar.winfo_manager(), '')
        self.assertEqual(app.navigation_bar.winfo_manager(), 'grid')
        self.assertEqual(app.sidebar_toggle.cget('text'), 'Показать настройки')
        app.next_step()
        self.assertEqual(app.current_step, 1)
        app.toggle_sidebar()
        self.assertEqual(app.sidebar.winfo_manager(), 'grid')
        self.assertEqual(app.sidebar_toggle.cget('text'), 'Скрыть настройки')

    def test_start_forward_back_and_profiles_hide_future_points(self):
        app = self.app
        self.assertEqual(len(app.result.states), 1)
        for _ in range(3):
            app.next_step()
        self.assertEqual(len(app.result.states), 4)
        app.prev_step()
        self.assertEqual(app.current_step, 2)
        line = next(line for line in app.ax.lines if line.get_label() == 'Траектория ОУ')
        self.assertEqual(len(line.get_xdata()), 3)
        self.assertEqual(len(app.profile_ax_acc.lines[0].get_xdata()), 3)
        app.next_step()
        self.assertEqual(len(app.result.states), 4)
        app.next_step()
        self.assertEqual(len(app.result.states), 5)

    def test_drag_does_not_move_again_when_cursor_stays_in_place(self):
        app = self.app
        app.canvas.draw()
        app._on_plot_button_press(SimpleNamespace(inaxes=app.ax, button=1, x=250., y=250.))
        app._on_plot_motion(SimpleNamespace(x=290., y=270.))
        limits = np.array([app.ax.get_xlim(), app.ax.get_ylim()])
        for _ in range(4):
            app.canvas.draw()
            app._on_plot_motion(SimpleNamespace(x=290., y=270.))
            np.testing.assert_allclose(limits, [app.ax.get_xlim(), app.ax.get_ylim()], rtol=0, atol=1e-9)
        app._on_plot_button_release(SimpleNamespace(button=1))
        app.next_step()
        self.assertFalse(np.allclose(limits, [app.ax.get_xlim(), app.ax.get_ylim()]))
        for points in (app.sampled_missile, app.sampled_target):
            xlim, ylim = app.ax.get_xlim(), app.ax.get_ylim()
            self.assertTrue(np.all((points[:, 0] > xlim[0]) & (points[:, 0] < xlim[1])))
            self.assertTrue(np.all((points[:, 1] > ylim[0]) & (points[:, 1] < ylim[1])))

    def test_axes_use_world_zero_instead_of_an_object_position(self):
        app = self.app
        keys = ('tx', 'tz')
        old = {key: app.vars[key].get() for key in keys}
        try:
            app.vars['tx'].set('3500')
            app.vars['tz'].set('2000')
            app.build_trajectory()
            app.canvas.draw()
            origin, horizontal, vertical, _, _ = app.ax._coordinate_axes
            np.testing.assert_array_equal(origin, [0., 0.])
            screen_zero = app.ax.transData.transform([0., 0.])
            screen_y = app.ax.transAxes.transform(horizontal.xy)[1]
            screen_x = app.ax.transAxes.transform(vertical.xy)[0]
            np.testing.assert_allclose([screen_x, screen_y], screen_zero)
        finally:
            for key, value in old.items():
                app.vars[key].set(value)
        for xlim, ylim in [((10000., 11000.), (2000., 3000.)),
                           ((-11000., -10000.), (-3000., -2000.))]:
            app.ax.set_xlim(xlim)
            app.ax.set_ylim(ylim)
            app.canvas.draw()
            _, horizontal, vertical, x_label, y_label = app.ax._coordinate_axes
            for arrow in (horizontal, vertical):
                self.assertFalse(arrow.get_visible())
            self.assertEqual(x_label.get_text(), '$X$')
            self.assertEqual(y_label.get_text(), '$Y$')
            self.assertTrue(any(line.get_visible() for line in app.ax.get_xgridlines()))
            self.assertTrue(any(line.get_visible() for line in app.ax.get_ygridlines()))

    def test_wheel_zoom_scales_geometry_labels_and_marks_together(self):
        app = self.app
        app.canvas.draw()
        label = next(text for text in app.ax.texts if text.get_text() == '$C_{0}$')
        line = next(line for line in app.ax.lines if line.get_label() == 'Траектория ОУ')
        marker = next(collection for collection in app.ax.collections
                      if hasattr(collection, 'get_sizes') and len(collection.get_sizes()))
        arrow = next(text for text in app.ax.texts if getattr(text, 'arrow_patch', None) is not None)
        before = (label.get_fontsize(), line.get_linewidth(), marker.get_sizes().copy(),
                  np.array(label.get_position()), arrow.arrow_patch.get_mutation_scale())
        limits = [app.ax.get_xlim(), app.ax.get_ylim()]
        table_font = app.table_ax.tables[0][0, 0].get_text().get_fontsize()
        center = np.array([3000., -3000.])
        cursor = app.ax.transData.transform(center)
        point = app.result.states[0].missile_pos
        pixel_before = app.ax.transData.transform(point)
        app._on_plot_scroll(SimpleNamespace(inaxes=app.ax, xdata=center[0], ydata=center[1], button='up'))
        app.canvas.draw()
        self.assertAlmostEqual(label.get_fontsize(), before[0] * 1.2 ** -.04)
        self.assertAlmostEqual(line.get_linewidth(), before[1] * 1.2)
        np.testing.assert_allclose(marker.get_sizes(), before[2] * (1.2 ** -.04) ** 2)
        np.testing.assert_allclose(label.get_position(), before[3] * 1.2 ** -.04)
        self.assertAlmostEqual(arrow.arrow_patch.get_mutation_scale(), before[4] * 1.2 ** -.04)
        np.testing.assert_allclose(app.ax.transData.transform(point) - cursor, (pixel_before - cursor) * 1.2)
        self.assertAlmostEqual(app.table_ax.tables[0][0, 0].get_text().get_fontsize(), table_font)
        app._on_plot_scroll(SimpleNamespace(inaxes=app.ax, xdata=center[0], ydata=center[1], button='down'))
        app.canvas.draw()
        self.assertAlmostEqual(label.get_fontsize(), before[0])
        np.testing.assert_allclose(marker.get_sizes(), before[2])
        self.assertAlmostEqual(app.table_ax.tables[0][0, 0].get_text().get_fontsize(), table_font)
        np.testing.assert_allclose(limits, [app.ax.get_xlim(), app.ax.get_ylim()])
        app._on_plot_scroll(SimpleNamespace(inaxes=app.ax, xdata=center[0], ydata=center[1], button='up'))
        app._change_font_size(1)
        label = next(text for text in app.ax.texts if text.get_text() == '$C_{0}$')
        self.assertAlmostEqual(app._plot_zoom, 1.2)
        self.assertAlmostEqual(label.get_fontsize(), (before[0] + 1) * 1.2 ** -.04)
        self.assertAlmostEqual(app.table_ax.tables[0][0, 0].get_text().get_fontsize(),
                               table_font + 1)

    def test_velocity_arrow_survives_cropping_at_both_ends_and_labels_stay_in_frame(self):
        app = self.app
        app.fig.set_size_inches(12, 8)
        arrow = next(text for text in app.ax.texts if getattr(text, '_velocity_arrow', False))
        start, end = np.asarray(arrow.get_position()), np.asarray(arrow.xy)
        vector = end - start
        length = np.linalg.norm(vector)
        for position, halfspan in ((.2, .25), (.5, .1)):
            center = start + vector * position
            app.ax.set_xlim(center[0] - length * halfspan, center[0] + length * halfspan)
            app.ax.set_ylim(center[1] - length * halfspan, center[1] + length * halfspan)
            app.canvas.draw()
            self.assertIsNotNone(arrow._visible_segment)
            np.testing.assert_allclose(arrow.xy, end)
            np.testing.assert_allclose(arrow.get_position(), start)
            for coordinate, limits in zip(arrow._visible_segment.T, (app.ax.get_xlim(), app.ax.get_ylim())):
                self.assertTrue(np.all(coordinate > limits[0]))
                self.assertTrue(np.all(coordinate < limits[1]))
            self.assertTrue(arrow.arrow_patch.get_clip_on())
            self.assertTrue(arrow.arrow_patch.get_clip_path() is not None or
                            arrow.arrow_patch.get_clip_box() is not None)
            label = arrow._velocity_label
            self.assertTrue(label.get_visible())
            bounds = label.get_window_extent(app.canvas.get_renderer())
            self.assertGreaterEqual(bounds.x0, app.ax.bbox.x0)
            self.assertLessEqual(bounds.x1, app.ax.bbox.x1)
            self.assertGreaterEqual(bounds.y0, app.ax.bbox.y0)
            self.assertLessEqual(bounds.y1, app.ax.bbox.y1)
        center = start + length * 10
        app.ax.set_xlim(center[0], center[0] + length)
        app.ax.set_ylim(center[1], center[1] + length)
        app.canvas.draw()
        self.assertIsNone(arrow._visible_segment)
        self.assertFalse(arrow._velocity_label.get_visible())

    def test_velocity_labels_match_object_colors(self):
        app = self.app
        for name, label in [('ОУ', r'$V_{\mathrm{ОУ}}$'), ('ОС', r'$V_{\mathrm{ОС}}$')]:
            marker = next(c for c in app.ax.collections if c.get_label() == f'Текущее {name}')
            text = next(text for text in app.ax.texts if text.get_text() == label)
            from matplotlib.colors import to_rgb
            np.testing.assert_allclose(to_rgb(text.get_color()), marker.get_facecolors()[0, :3])

    def test_yg_and_los_continuations_follow_view_and_current_objects(self):
        app = self.app
        app.show_yg_var.set(True)
        app.show_los_extension_var.set(True)
        try:
            app.next_step()
            p, c = app.sampled_missile[-1], app.sampled_target[-1]
            yg = next(line for line in app.ax.lines if line.get_label() == 'Локальная ось Yg')
            for ylim in (app.ax.get_ylim(), (-15000., 10000.)):
                app.ax.set_ylim(ylim)
                np.testing.assert_allclose(yg.get_xdata(), p[0])
                np.testing.assert_allclose(yg.get_ydata(), ylim)
            extensions = [line for line in app.ax.lines if line.get_label().startswith('Продолжение ЛВ')]
            self.assertEqual(len(extensions), 2)
            for line, point, direction in zip(extensions, (p, c), (p - c, c - p)):
                np.testing.assert_allclose(line._ray_start, point)
                np.testing.assert_allclose(line._ray_direction, direction / np.linalg.norm(direction))
                self.assertEqual(line.get_linestyle(), '--')
                points = np.column_stack(line.get_data())
                self.assertGreater(len(points), 0)
                self.assertTrue(np.all((points - point) @ direction >= -1e-8))
            self.assertTrue(any(text.get_text() == '$Y_g$' for text in app.ax.texts))
        finally:
            app.show_yg_var.set(False)
            app.show_los_extension_var.set(False)
            app._redraw_if_ready()

    def test_angle_labels_are_centered_on_their_own_arcs(self):
        app = self.app
        app.show_epsilon_var.set(True)
        app.show_angles_var.set(True)
        app.method_var.set('Прямой с постоянным углом упреждения')
        app.build_trajectory()
        for zoom in (False, True):
            if zoom:
                point = app.sampled_missile[0]
                app._on_plot_scroll(SimpleNamespace(inaxes=app.ax, xdata=point[0], ydata=point[1], button='up'))
            app.canvas.draw()
            angles = [text for text in app.ax.texts if hasattr(text, '_angle_radius')]
            self.assertEqual(len(angles), 3)
            for text in angles:
                self.assertAlmostEqual(np.linalg.norm(text.xy - text._angle_center), text._angle_radius)
                np.testing.assert_array_equal(text.get_position(), [0., 0.])
                bounds = text.get_window_extent(app.canvas.get_renderer())
                np.testing.assert_allclose([(bounds.x0 + bounds.x1) / 2, (bounds.y0 + bounds.y1) / 2],
                                           app.ax.transData.transform(text.xy), atol=1.)
        self.assertTrue(any(text.get_text() == r'$V_{\mathrm{ОУ}}$' for text in app.ax.texts))
        self.assertFalse(any(text.get_text() == '$V_C$' for text in app.ax.texts))
        app.show_epsilon_var.set(False)
        app.show_angles_var.set(False)

    def test_velocity_extensions_are_forward_collinear_rays_clipped_to_view(self):
        app = self.app
        app.show_velocity_lines_var.set(True)
        try:
            app._redraw_if_ready()
            limits = [app.ax.get_xlim(), app.ax.get_ylim()]
            self.assertEqual(len(app.ax._velocity_extensions), 2)
            for line in app.ax._velocity_extensions:
                self.assertEqual(line.get_linestyle(), '--')
                points = np.column_stack(line.get_data())
                displacement = points - line._ray_start
                cross = displacement[:, 0] * line._ray_direction[1] - displacement[:, 1] * line._ray_direction[0]
                np.testing.assert_allclose(cross, 0., atol=1e-8)
                self.assertTrue(np.all(displacement @ line._ray_direction >= -1e-8))
                for axis in range(2):
                    self.assertTrue(np.all(points[:, axis] >= limits[axis][0] - 1e-8))
                    self.assertTrue(np.all(points[:, axis] <= limits[axis][1] + 1e-8))
            app._on_plot_scroll(SimpleNamespace(inaxes=app.ax, xdata=3000., ydata=-3000., button='up'))
            self.assertTrue(any(len(line.get_xdata()) for line in app.ax._velocity_extensions))
        finally:
            app.show_velocity_lines_var.set(False)
            app._redraw_if_ready()
        self.assertFalse(app.ax._velocity_extensions)

    def test_current_los_stands_out_and_zoom_preserves_velocity_arrows(self):
        app = self.app
        for _ in range(4):
            app.next_step()
        previous = next(c for c in app.ax.collections if c.get_label() == 'Предыдущие ЛВ')
        current = next(line for line in app.ax.lines if line.get_label() == 'Текущая ЛВ')
        self.assertEqual(len(previous.get_segments()), app.current_step)
        np.testing.assert_allclose(np.column_stack(current.get_data()),
                                   [app.sampled_missile[-1], app.sampled_target[-1]])
        self.assertLess(previous.get_alpha(), 1.)
        self.assertGreater(previous.get_colors()[0, 0], .3)
        for _ in range(16):
            point = app.sampled_missile[-1]
            app._on_plot_scroll(SimpleNamespace(inaxes=app.ax, xdata=point[0], ydata=point[1], button='up'))
        self.assertLessEqual(max(previous.get_linewidths()), .8)
        self.assertLessEqual(current.get_linewidth(), 1.)
        arrows = [text for text in app.ax.texts if getattr(text, '_velocity_arrow', False)]
        self.assertEqual(len(arrows), 2)
        for arrow in arrows:
            self.assertGreater(arrow.get_zorder(), current.get_zorder())
            self.assertGreater(arrow.arrow_patch.get_linewidth(), current.get_linewidth())
            self.assertGreaterEqual(arrow.arrow_patch.get_mutation_scale(), 12 * .9)
        label = next(text for text in app.ax.texts if text.get_text() == '$C_{4}$')
        self.assertGreaterEqual(label.get_fontsize(), 12 * .9)

    def test_velocity_vectors_keep_one_scale_when_distance_changes(self):
        app = self.app

        def vectors():
            return [np.asarray(text.xy) - np.asarray(text.get_position())
                    for text in app.ax.texts if getattr(text, '_velocity_arrow', False)]

        initial = np.linalg.norm(vectors(), axis=1)
        for _ in range(10):
            app.next_step()
        self.assertNotEqual(app.result.states[0].distance, app.result.states[-1].distance)
        np.testing.assert_allclose(np.linalg.norm(vectors(), axis=1), initial)
        app.autoscale_var.set(True)
        app._redraw_if_ready()
        np.testing.assert_allclose(np.linalg.norm(vectors(), axis=1), initial)

    def test_xg_extends_across_view_through_current_missile(self):
        app = self.app
        app.show_xg_var.set(True)
        try:
            app.next_step()
            line = next(line for line in app.ax.lines if line.get_label() == 'Локальная ось Xg')
            self.assertEqual(line.get_linestyle(), '--')
            for xlim in (app.ax.get_xlim(), (1000., 4000.), (-9000., -1000.)):
                app.ax.set_xlim(xlim)
                np.testing.assert_allclose(line.get_xdata(), xlim)
                np.testing.assert_allclose(line.get_ydata(), app.sampled_missile[-1, 1])
            y = app.sampled_missile[-1, 1]
            app.ax.set_ylim(y + 100., y + 300.)
            self.assertEqual(len(line.get_xdata()), 0)
        finally:
            app.show_xg_var.set(False)
            app._redraw_if_ready()

    def test_method_angle_values_in_table_follow_the_displayed_state(self):
        app = self.app
        app.show_epsilon_var.set(True)
        app.show_angles_var.set(True)
        app.method_var.set('Прямой с постоянным углом упреждения')
        try:
            app.build_trajectory()
            for _ in range(2):
                cells = app.table_ax.tables[0].get_celld()
                rows = {cell.get_text().get_text(): cells[row, 1].get_text().get_text()
                        for (row, col), cell in cells.items() if col == 0}
                state = app.result.states[app.current_step]
                los = state.target_pos - state.missile_pos
                expected = {
                    r'$\varepsilon$': signed_angle_deg(np.array([1., 0.]), los),
                    r'$\varphi$': signed_angle_deg(los, state.missile_air_vel),
                    r'$q_{\mathrm{ОС}}$': signed_angle_deg(-los, state.target_ground_vel),
                }
                for label, value in expected.items():
                    self.assertAlmostEqual(float(rows[label].removesuffix('°')), value, delta=.0051)
                app.next_step()
        finally:
            app.show_epsilon_var.set(False)
            app.show_angles_var.set(False)

    def test_parallel_labels_have_connected_horizontal_shelves(self):
        app = self.app
        app.method_var.set('Параллельное сближение')
        app.show_miss_var.set(True)
        app.autoscale_var.set(True)
        app.build_trajectory()
        app.finish_trajectory()
        deadline = time.monotonic() + 10
        while app._finishing and time.monotonic() < deadline:
            self.root.update()
        app.canvas.draw()
        labels = [text for text in app.ax.texts if isinstance(text, ShelfLabel)]
        self.assertGreaterEqual(len(labels), 5)
        for label in labels:
            xs, ys = label._leader.get_data()
            self.assertEqual(len(xs), 3)
            self.assertAlmostEqual(ys[1], ys[2])
            np.testing.assert_allclose([xs[0], ys[0]], app.ax.transData.transform(label.xy))
            bounds = label.get_window_extent(app.canvas.get_renderer())
            self.assertGreaterEqual(bounds.x0, app.ax.bbox.x0)
            self.assertLessEqual(bounds.x1, app.ax.bbox.x1)
        app.show_miss_var.set(False)

    def test_finish_calculates_the_remainder_and_can_be_cleared(self):
        app = self.app
        app.next_step()
        app.finish_trajectory()
        self.assertTrue(app._finishing)
        deadline = time.monotonic() + 10
        while app._finishing and time.monotonic() < deadline:
            self.root.update()
        self.assertFalse(app._finishing)
        self.assertTrue(app._session.done)
        self.assertEqual(app.current_step, len(app.result.states) - 1)
        self.assertTrue(app.btn_finish.instate(['disabled']))
        app.prev_step()
        self.assertFalse(app.btn_finish.instate(['disabled']))
        app.finish_trajectory()
        self.assertEqual(app.current_step, len(app.result.states) - 1)
        app.build_trajectory()
        app.finish_trajectory()
        app.clear_all()
        self.root.update()
        self.assertIsNone(app.result)
        self.assertFalse(app._finishing)
        self.assertIsNone(app._finish_after)

    def test_font_shortcut_changes_widgets_formulas_and_plot_without_resetting_steps(self):
        app = self.app
        app.canvas.draw()
        before_tk = tkfont.nametofont('TkDefaultFont').actual('size')
        before_ttk = tkfont.Font(font=ttk.Style(self.root).lookup('TLabel', 'font')).actual('size')
        before_title = app.ax.title.get_fontsize()
        before_tag = tkfont.Font(font=app.method_description_text.tag_cget('title', 'font')).actual('size')
        before_formula = max(image.width() for image in app._formula_cache.values())
        limits = [app.ax.get_xlim(), app.ax.get_ylim()]
        count = len(app.result.states)
        self.assertTrue(self.root.bind('<Control-equal>'))
        self.assertEqual(app._change_font_size(1), 'break')
        self.assertEqual(tkfont.nametofont('TkDefaultFont').actual('size'), before_tk + 1)
        self.assertEqual(app.ax.title.get_fontsize(), before_title + 1)
        self.assertEqual(tkfont.Font(font=app.method_description_text.tag_cget('title', 'font')).actual('size'), before_tag + 1)
        self.assertGreater(max(image.width() for image in app._formula_cache.values()), before_formula)
        self.assertEqual(tkfont.Font(font=ttk.Style(self.root).lookup('TLabel', 'font')).actual('size'), before_ttk + 1)
        self.assertEqual(len(app.result.states), count)
        np.testing.assert_allclose(limits, [app.ax.get_xlim(), app.ax.get_ylim()])
        app._change_font_size(reset=True)
        self.assertEqual(tkfont.nametofont('TkDefaultFont').actual('size'), before_tk)


if __name__ == '__main__':
    unittest.main()
