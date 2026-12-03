"""Technical drawing of the calculated, visible portion of a trajectory."""

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.text import Annotation
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Polygon
from matplotlib.path import Path
from matplotlib.transforms import Affine2D, IdentityTransform
from matplotlib import patheffects

from core.math2d import norm, normalize, signed_angle_deg
from core.simulator import DIRECT_LEAD_METHOD
from .fonts import configure_plot_ticks
from .table_help import variable_help


ARROW_STYLE = "-|>,head_length=0.9,head_width=0.22"


def _detail_scale(zoom):
    return zoom if zoom <= 1 else max(.9, zoom ** -.04)


def _update_velocity_extensions(ax):
    """Clip forward rays to the current view without affecting its limits."""
    bounds = (ax.get_xlim(), ax.get_ylim())
    for line in getattr(ax, '_velocity_extensions', ()):
        start, direction = line._ray_start, line._ray_direction
        enter = -float('inf') if line._ray_bidirectional else 0.
        leave = float('inf')
        for coordinate, component, (lower, upper) in zip(start, direction, bounds):
            if abs(component) <= 1e-12:
                if not lower <= coordinate <= upper:
                    enter, leave = float('inf'), -float('inf')
                    break
            else:
                first, last = sorted(((lower - coordinate) / component, (upper - coordinate) / component))
                enter, leave = max(enter, first), min(leave, last)
        if leave <= enter:
            line.set_data([], [])
        else:
            points = np.array([start + enter * direction, start + leave * direction])
            line.set_data(points[:, 0], points[:, 1])


def _velocity_extension(ax, start, direction, name, bidirectional=False):
    line, = ax.plot([], [], color='0.35', lw=.7, linestyle=(0, (5, 4)), zorder=2, label=name)
    line._ray_start = np.asarray(start)
    line._ray_direction = normalize(direction)
    line._velocity_extension = True
    line._ray_bidirectional = bidirectional
    ax._velocity_extensions.append(line)


class ShelfLabel(Annotation):
    """A label with a two-segment leader and a horizontal shelf beneath it."""

    def __init__(self, ax, point, text, offset, color='black'):
        super().__init__(text, xy=point, xytext=offset, textcoords='offset points',
                         ha='left' if offset[0] >= 0 else 'right', va='bottom',
                         fontsize=12, color=color, zorder=12,
                         bbox=dict(facecolor='white', edgecolor='none', pad=.1, alpha=.95))
        self._zoom_offset = np.asarray(offset, dtype=float)
        self._shelf_zoom = 1.
        self._leader = Line2D([], [], color=color, lw=.65, transform=IdentityTransform())
        self._leader.set_figure(ax.figure)
        self._leader.set_clip_path(ax.patch)

    def draw(self, renderer):
        if not self.get_visible() or not self._check_xy(renderer):
            return
        # Keep callouts inside the plot when zooming or panning near its edges.
        self.set_position(self._zoom_offset * min(self._shelf_zoom, 2.))
        self.update_positions(renderer)
        bounds = self.get_window_extent(renderer)
        frame = self.axes.bbox
        margin = renderer.points_to_pixels(5)
        dx = max(frame.x0 + margin - bounds.x0, 0) - max(bounds.x1 - frame.x1 + margin, 0)
        dy = max(frame.y0 + margin - bounds.y0, 0) - max(bounds.y1 - frame.y1 + margin, 0)
        offset = np.asarray(self.get_position()) + np.array([dx, dy]) / renderer.points_to_pixels(1)
        self.set_position(offset)
        self.update_positions(renderer)
        bounds = self.get_window_extent(renderer)
        anchor = self.axes.transData.transform(self.xy)
        shelf_y = bounds.y0 - renderer.points_to_pixels(2)
        near, far = (bounds.x0, bounds.x1) if bounds.x0 >= anchor[0] else (bounds.x1, bounds.x0)
        self._leader.set_data([anchor[0], near, far], [anchor[1], shelf_y, shelf_y])
        self._leader.set_linewidth(.65 * min(self._shelf_zoom ** .35, 1.6))
        self._leader.draw(renderer)
        super().draw(renderer)


def _shelf_label(ax, point, text, offset, color='black'):
    label = ShelfLabel(ax, point, text, offset, color=color)
    ax.add_artist(label)
    return label


class VelocityArrow(Annotation):
    """Keep the visible part of a velocity arrow and its label inside the frame."""

    def draw(self, renderer):
        start = np.asarray(self.get_position(), dtype=float)
        end = np.asarray(self.xy, dtype=float)
        direction = end - start
        margin = renderer.points_to_pixels(5)
        frame = self.axes.bbox
        bounds = self.axes.transData.inverted().transform(
            [[frame.x0 + margin, frame.y0 + margin],
             [frame.x1 - margin, frame.y1 - margin]])
        enter, leave = 0., 1.
        for coordinate, component, lower, upper in zip(start, direction, bounds[0], bounds[1]):
            if abs(component) <= 1e-12:
                if not lower <= coordinate <= upper:
                    enter, leave = 1., 0.
                    break
            else:
                first, last = sorted(((lower - coordinate) / component, (upper - coordinate) / component))
                enter, leave = max(enter, first), min(leave, last)
        self._velocity_label.set_visible(leave > enter)
        self._visible_segment = None
        if leave <= enter:
            return
        visible_start, visible_end = start + enter * direction, start + leave * direction
        self._visible_segment = np.array([visible_start, visible_end])
        self._velocity_label.xy = visible_end
        # Retain the true vector in data coordinates between renders.
        self.xy = visible_end
        self.set_position(visible_start)
        try:
            super().draw(renderer)
        finally:
            self.xy = end
            self.set_position(start)


def _update_coordinate_axes(ax):
    """Extend the true X/Y axes across the view without moving their origin."""
    artists = getattr(ax, '_coordinate_axes', None)
    if artists is None:
        return
    origin, horizontal, vertical, x_label, y_label = artists
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    x = float((origin[0] - xmin) / (xmax - xmin))
    y = float((origin[1] - ymin) / (ymax - ymin))
    horizontal.xy = (.985, y)
    horizontal.set_position((.015, y))
    vertical.xy = (x, .985)
    vertical.set_position((x, .015))
    x_label.set_position((.98, min(y + .025, .97)))
    y_label.set_position((max(x - .025, .015), .98))
    horizontal.set_visible(0 <= y <= 1)
    x_label.set_visible(0 <= y <= 1)
    vertical.set_visible(0 <= x <= 1)
    y_label.set_visible(0 <= x <= 1)


def _coordinate_axes(ax):
    arrows = dict(arrowstyle=ARROW_STYLE, lw=.8, color="black", mutation_scale=12)
    horizontal = ax.annotate("", xy=(.985, .5), xytext=(.015, .5),
                             xycoords="axes fraction", textcoords="axes fraction",
                             arrowprops=arrows, annotation_clip=False, zorder=3)
    vertical = ax.annotate("", xy=(.5, .985), xytext=(.5, .015),
                           xycoords="axes fraction", textcoords="axes fraction",
                           arrowprops=arrows, annotation_clip=False, zorder=3)
    x_label = ax.text(0, 0, r"$X$", transform=ax.transAxes, fontsize=13,
                      ha="right", va="bottom", zorder=5)
    y_label = ax.text(0, 0, r"$Y$", transform=ax.transAxes, fontsize=13,
                      ha="right", va="top", zorder=5)
    ax._coordinate_axes = (np.zeros(2), horizontal, vertical, x_label, y_label)
    ax.callbacks.connect('xlim_changed', _update_coordinate_axes)
    ax.callbacks.connect('ylim_changed', _update_coordinate_axes)
    _update_coordinate_axes(ax)


def scale_drawing(ax, zoom, font_delta):
    """Keep labels and arrowheads compact while zooming the data geometry.

    Original sizes are retained so zooming out exactly restores them. The
    separate parameter table, title, grid and numeric ticks keep their UI size.
    """
    def base(artist, name, value):
        if not hasattr(artist, name):
            setattr(artist, name, np.array(value, copy=True) if np.ndim(value) else value)
        return getattr(artist, name)

    for text in ax.texts:
        size = getattr(text, '_base_point_size', text.get_fontsize() - font_delta)
        detail_scale = _detail_scale(zoom)
        text.set_fontsize(max(7, (size + font_delta) * detail_scale))
        if isinstance(text, Annotation):
            if isinstance(text, ShelfLabel):
                text._shelf_zoom = detail_scale
            if text.anncoords == 'offset points':
                offset = base(text, '_zoom_offset', np.asarray(text.get_position(), dtype=float))
                text.set_position(offset * detail_scale)
            if text.arrow_patch is not None:
                patch = text.arrow_patch
                mutation = base(patch, '_zoom_mutation', patch.get_mutation_scale())
                text.arrowprops['mutation_scale'] = mutation * detail_scale
                patch.set_mutation_scale(mutation * detail_scale)
                width = base(patch, '_zoom_width', patch.get_linewidth()) * detail_scale
                patch.set_linewidth(width)
                patch.shrinkA = base(patch, '_zoom_shrink_a', patch.shrinkA) * detail_scale
                patch.shrinkB = base(patch, '_zoom_shrink_b', patch.shrinkB) * detail_scale
                if getattr(text, '_velocity_arrow', False):
                    patch.set_path_effects([patheffects.Stroke(linewidth=width + 1.4, foreground='white'),
                                            patheffects.Normal()])
    for line in ax.lines:
        width_scale = _detail_scale(zoom) if getattr(line, '_velocity_extension', False) else zoom
        width = base(line, '_zoom_width', line.get_linewidth()) * width_scale
        line.set_linewidth(min(width, getattr(line, '_max_zoom_width', float('inf'))))
        line.set_markersize(base(line, '_zoom_marker_size', line.get_markersize()) * zoom)
    for collection in ax.collections:
        is_marker = hasattr(collection, 'get_sizes')
        width_scale = _detail_scale(zoom) if is_marker else zoom
        widths = base(collection, '_zoom_widths', collection.get_linewidths())
        collection.set_linewidths(np.minimum(np.asarray(widths) * width_scale,
                                             getattr(collection, '_max_zoom_width', float('inf'))))
        if is_marker:
            sizes = base(collection, '_zoom_sizes', collection.get_sizes())
            # Scatter sizes are areas; scale the diameter like labels and arrowheads.
            collection.set_sizes(np.asarray(sizes) * _detail_scale(zoom) ** 2)
    for patch in ax.patches:
        width = base(patch, '_zoom_width', patch.get_linewidth()) * zoom
        patch.set_linewidth(min(width, getattr(patch, '_zoom_max_width', float('inf'))))
        if isinstance(patch, FancyArrowPatch):
            mutation = base(patch, '_zoom_mutation', patch.get_mutation_scale()) * _detail_scale(zoom)
            patch.set_mutation_scale(min(mutation, getattr(patch, '_zoom_max_mutation', float('inf'))))


def _label(ax, point, text, offset=(7, 6), **kwargs):
    kwargs.setdefault('bbox', dict(facecolor='white', edgecolor='none', pad=.12, alpha=.85))
    return ax.annotate(text, xy=point, xytext=offset, textcoords="offset points",
                       fontsize=12, color="black", **kwargs)


def _arrow(ax, start, end, label, offset=(7, 6), color='black'):
    arrow = VelocityArrow("", xy=end, xytext=start, annotation_clip=False,
                arrowprops=dict(arrowstyle=ARROW_STYLE, color="black", lw=1.35, mutation_scale=12), zorder=9)
    ax.add_artist(arrow)
    arrow.arrow_patch.set_clip_path(ax.patch)
    arrow.arrow_patch.set_clip_on(True)
    arrow._velocity_arrow = True
    arrow.arrow_patch.set_path_effects([patheffects.Stroke(linewidth=2.75, foreground='white'),
                                        patheffects.Normal()])
    arrow._velocity_label = _shelf_label(ax, end, label, offset, color=color)


def _angle(ax, point, first, second, radius, label):
    angle = signed_angle_deg(first, second)
    if abs(angle) < 0.5:
        return
    start = np.degrees(np.arctan2(first[1], first[0]))
    low, high = sorted((start, start + angle))
    path = Affine2D().scale(radius).translate(*point).transform_path(Path.arc(low, high))
    patch = FancyArrowPatch(path=path, arrowstyle="<|-|>,head_length=0.6,head_width=0.15",
                            mutation_scale=10, color="black", lw=.7, zorder=5)
    patch._zoom_max_mutation = 18
    patch._zoom_max_width = 1.2
    ax.add_patch(patch)
    middle = np.radians(start + angle / 2)
    midpoint = point + radius * np.array([np.cos(middle), np.sin(middle)])
    text = _label(ax, midpoint, label, offset=(0, 0), ha='center', va='center', zorder=10)
    text._angle_center = np.asarray(point)
    text._angle_radius = radius
    text._angle_patch = patch
    return text


def _hit_zone(ax, center, radius):
    """Draw inward teeth so the outer contour retains the selected radius."""
    angles = np.linspace(0., 2. * np.pi, 128, endpoint=False)
    radii = np.full(128, radius, dtype=float)
    radii[1::2] *= .96
    points = center + radii[:, None] * np.column_stack((np.cos(angles), np.sin(angles)))
    zone = Polygon(points, closed=True, fill=False, edgecolor="#d11919",
                   linewidth=.3, zorder=6, label="Зона попадания")
    zone._zoom_max_width = .3
    zone.set_gid("hit-zone")
    ax.add_patch(zone)
    _label(ax, center + np.array([radius, 0.]),
           f"Зона попадания: R = {radius:g} м", offset=(8, 8))
    return zone


def draw_trajectory(window):
    window.table_help.hide(redraw=False)
    ax, table_ax = window.ax, window.table_ax
    expansion = .008 * max(window._font_delta, 0)
    ax.set_position([.045, .08, .68 - expansion, .84])
    table_ax.set_position([.765 - expansion, .12, .22 + expansion, .76])
    ax.clear()
    configure_plot_ticks(ax)
    ax._velocity_extensions = []
    ax._coordinate_axes = None
    table_ax.clear()
    ax.set_axis_on()
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('0.3')
        spine.set_linewidth(.75)
    ax.tick_params(axis="both", length=0, labelsize=9)
    ax.set_axisbelow(True)
    ax.grid(True, color="0.82", linewidth=.6, alpha=.7)
    table_ax.set_axis_off()
    ax.set_aspect("equal", adjustable="box")
    window._draw_history()
    if window.result is None:
        window._set_view_limits()
        if window._visible_history():
            ax.legend(loc="best", fontsize=8)
        else:
            ax.text(.5, .5, "Нажмите «Начать», затем «Вперёд»", transform=ax.transAxes,
                    ha="center", va="center", fontsize=14)
        window._scale_figure_fonts(window.fig)
        return

    end = window.current_step + 1
    states = window.result.states[:end]
    mp, tp = window.sampled_missile[:end], window.sampled_target[:end]
    state = states[-1]
    p, c = mp[-1], tp[-1]
    focus = np.vstack((mp[-3:], tp[-1:])) if window.autoscale_var.get() else np.vstack((mp, tp))
    extent = max(float(np.ptp(focus, axis=0).max()), 1.)
    use_shelves = window.result.method == 'Параллельное сближение' or state.distance < extent * .08
    # One fixed velocity scale for the entire run. Previously a distance-based
    # cap shortened the arrows near the target even at constant speed.
    initial = states[0]
    reference_speed = max(norm(initial.missile_ground_vel), norm(initial.target_ground_vel), 1.)
    velocity_scale = max(initial.distance, 1.) * .08 / reference_speed
    velocity_ends = []
    velocity_rays = []
    for name, point, velocity, label, offset in (("ОУ", p, state.missile_ground_vel, r"$V_{\mathrm{ОУ}}$", (-60, 54) if use_shelves else (4, 15)),
                                                 ("ОС", c, state.target_ground_vel, r"$V_{\mathrm{ОС}}$", (54, -54) if use_shelves else (10, -16))):
        if norm(velocity) > 1e-9:
            tip = point + velocity * velocity_scale
            _arrow(ax, point, tip, label, offset=offset,
                   color='#143ccb' if name == 'ОУ' else '#d11919')
            velocity_ends.append(tip)
            velocity_rays.append((tip, normalize(velocity), f'Продолжение скорости {name}'))

    ax.plot(mp[:, 0], mp[:, 1], color="#143ccb", lw=.9, zorder=4,
            label=f"ОУ — текущая: {window.result.method}")
    target_path, = ax.plot(tp[:, 0], tp[:, 1], color="#d11919", linestyle="--",
                           lw=2., zorder=5, label="Цель — текущая траектория")
    target_path.set_path_effects([patheffects.Stroke(linewidth=3.2, foreground="white"),
                                 patheffects.Normal()])
    if len(mp) > 1:
        previous_los = LineCollection(np.stack((mp[:-1], tp[:-1]), axis=1),
                                      colors="0.7", linewidths=.5, alpha=.55,
                                      zorder=1, label='Предыдущие ЛВ')
        previous_los._max_zoom_width = .8
        ax.add_collection(previous_los)
    current_los, = ax.plot([p[0], c[0]], [p[1], c[1]], color='0.3', lw=.9,
                           zorder=3, label='Текущая ЛВ')
    current_los._max_zoom_width = 1.0
    ax.scatter([p[0]], [p[1]], s=49, color="#143ccb", edgecolors='white', linewidths=.4,
                zorder=11, label='Текущее ОУ')
    ax.scatter([c[0]], [c[1]], s=49, color="#d11919", edgecolors='white', linewidths=.4,
                zorder=11, label='Текущее ОС')
    stride = max(1, int(np.ceil(len(mp) / 16)))
    recent = set(range(max(0, len(mp) - 3), len(mp)))
    indices = sorted(recent if window.autoscale_var.get() else set(range(0, len(mp), stride)) | recent)
    previous_target = None
    for i in indices:
        latest = i == len(mp) - 1
        if latest and use_shelves:
            _shelf_label(ax, mp[i], rf"$C_{{{i}}}$", (-60, -42))
        else:
            _label(ax, mp[i], rf"$C_{{{i}}}$", offset=(8, -14))
        far_from_current = norm(tp[i] - c) > extent * .06
        if latest or (far_from_current and (previous_target is None or norm(tp[i] - previous_target) > extent * .035)):
            if latest and use_shelves:
                _shelf_label(ax, tp[i], rf"$Z_{{{i}}}$", (64, 22))
            else:
                _label(ax, tp[i], rf"$Z_{{{i}}}$", offset=(7, 12) if latest else (-4, 9))
            previous_target = tp[i]

    # The last requested step determines every visible artist and the limits.
    finished = window._session.done and end == len(window.result.states)
    radius = window._run_parameters["hit"]
    if finished and radius > 0:
        _hit_zone(ax, c, radius)
        velocity_ends.extend((c - radius, c + radius))
    window._set_view_limits(extra_points=velocity_ends)
    ax.legend(loc="best", fontsize=8)
    if window.show_velocity_lines_var.get():
        for tip, direction, name in velocity_rays:
            _velocity_extension(ax, tip, direction, name)
    if window.show_xg_var.get():
        _velocity_extension(ax, p, np.array([1., 0.]), 'Локальная ось Xg', bidirectional=True)
        ax.text(.985, p[1], r'$X_g$', transform=ax.get_yaxis_transform(),
                ha='right', va='bottom', fontsize=12, clip_on=True)
    if window.show_yg_var.get():
        _velocity_extension(ax, p, np.array([0., 1.]), 'Локальная ось Yg', bidirectional=True)
        ax.text(p[0], .985, r'$Y_g$', transform=ax.get_xaxis_transform(),
                ha='left', va='top', fontsize=12, clip_on=True)
    if window.show_los_extension_var.get() and norm(c - p) > 1e-9:
        _velocity_extension(ax, p, p - c, 'Продолжение ЛВ за ОУ')
        _velocity_extension(ax, c, c - p, 'Продолжение ЛВ за ОС')
    if ax._velocity_extensions:
        ax.callbacks.connect('xlim_changed', _update_velocity_extensions)
        ax.callbacks.connect('ylim_changed', _update_velocity_extensions)
        _update_velocity_extensions(ax)
    _coordinate_axes(ax)
    if not window.autoscale_var.get() or window.current_step < 3:
        _label(ax, (mp[0] + tp[0]) * .5, r"$l_0$", offset=(-24, 0))

    if window.show_epsilon_var.get():
        _angle(ax, p, np.array([1., 0.]), normalize(c - p), extent * .045, r"$\varepsilon$")
    method_angles = []
    if window.show_angles_var.get():
        if window.result.method == DIRECT_LEAD_METHOD:
            method_angles.append((r"$\varphi$", p, normalize(c - p), state.missile_air_vel, extent * .075))
        else:
            method_angles.append((r"$q_{\mathrm{ОУ}}$", p, normalize(c - p), state.missile_ground_vel, extent * .075))
        method_angles.append((r"$q_{\mathrm{ОС}}$", c, normalize(p - c), state.target_ground_vel, extent * .065))
        for label, point, first, velocity, radius in method_angles:
            if norm(velocity) > 1e-9:
                _angle(ax, point, first, normalize(velocity), radius, label)

    finished = window._session.done and end == len(window.result.states)
    if finished and window.show_miss_var.get():
        i = int(np.argmin([s.distance for s in states]))
        a, b = mp[i], tp[i]
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#d11919", lw=1.6, zorder=7)
        _shelf_label(ax, (a + b) * .5, r"$R_{\min}$", (95, 88))

    params = window._run_parameters
    q0 = abs(signed_angle_deg(normalize(states[0].target_ground_vel), mp[0] - tp[0]))
    rows = [[r"$q_0$", f"{q0:.1f}°"],
            [r"$l_0$, м", f"{states[0].distance:.1f}"],
            [r"$V_{\mathrm{ОС}}$, м/с", f"{params['tspeed']:g}"],
            [r"$V_{\mathrm{ОУ}}$, м/с", f"{params['mspeed']:g}"],
            [r"$a_{\max}$, м/с²", f"{params['man']:g}"],
            [r"$\Delta t$, с", f"{params['dt']:g}"],
            [r"$t$, с", f"{state.time:.2f}"],
            [r"$R$, м", f"{state.distance:.1f}"],
            [r"$a_n$, м/с²", f"{state.params.get('normal_acc_real', 0.):.2f}"]]
    if window.result.method == DIRECT_LEAD_METHOD:
        rows.insert(6, [r"$\varphi_0$", f"{state.params['lead_angle_deg']:g}°"])
    if "nav_const" in state.params:
        rows.insert(6, [r"$N$", f"{state.params['nav_const']:g}"])
    if "nav_const_p" in state.params:
        rows.insert(6, [r"$N_P;\ N_D$",
                        f"{state.params['nav_const_p']:g}; {state.params['nav_const_d']:g}"])
    if window.show_epsilon_var.get():
        rows.append([r"$\varepsilon$", f"{signed_angle_deg(np.array([1., 0.]), c - p):.2f}°"])
    for label, _, first, velocity, _ in method_angles:
        value = f"{signed_angle_deg(first, velocity):.2f}°" if norm(velocity) > 1e-9 else 'н/д'
        rows.append([label, value])
    if window.show_miss_var.get():
        rows.append([r"$|h|$, м", f"{state.params['miss_abs']:.2f}"])
    if finished:
        rows.append([r"$R_{\min}$, м", f"{min(s.distance for s in states):.2f}"])
    h_dyn, sigma = window._compute_step_errors(state)
    if window.show_h_dyn_var.get() and h_dyn is not None:
        rows.append([r"$h_{\mathrm{дин}}$, м", f"{h_dyn:.2f}"])
    if window.show_h_fluct_var.get() and sigma is not None:
        rows.append([r"$\sigma_h$, м", f"{sigma:.2f}"])
    height = min(.9, len(rows) * .052)
    table = table_ax.table(cellText=rows, cellLoc="center", colWidths=[.58, .42],
                          bbox=[0., 1. - height, 1., height])
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    for (row, col), cell in table.get_celld().items():
        cell._help_text = variable_help(rows[row][0], window.result.method)
        cell.set_edgecolor("0.3")
        cell.set_linewidth(.65)
        cell.set_facecolor("white")
    table_ax.text(0, .035, "h — мгновенная оценка\nR_min — минимум расстояния",
                  transform=table_ax.transAxes, fontsize=9, va="bottom")
    ax.set_title(window.result.method, fontsize=12, pad=14)
    details = [f"Шаг {window.current_step}; t = {state.time:.2f} с",
               f"R = {state.distance:.2f} м"]
    labels = {
        "eps_deg": ("ε", "°"), "theta_deg": ("ϑ", "°"),
        "jc_deg": ("φ_Ц", "°"), "gamma_deg": ("γ (путевой)", "°"),
        "q_deg": ("q", "°"), "q_p_deg": ("q_P", "°"), "q_c_deg": ("q_Ц", "°"),
        "lead_angle_deg": ("φ₀", "°"), "los_rate_deg_s": ("ω ЛВ", "°/с"),
        "closing_speed": ("V сближения", "м/с"), "miss_abs": ("|h|", "м"),
        "normal_acc_cmd": ("a_n требуемое", "м/с²"),
        "normal_acc_real": ("a_n реализованное", "м/с²"),
        "nav_const": ("N", ""), "nav_const_p": ("Nп", ""), "nav_const_d": ("Nд", ""),
        "lambda_ddot_rad_s2": ("Ускорение вращения ЛВ", "рад/с²"),
    }
    details += [f"{labels[key][0]} = {value:.3f} {labels[key][1]}" for key, value in state.params.items()
                if key in labels]
    if "delta" in state.params:
        units = "м/с²" if "normal_acc_cmd" in state.params else "°"
        details.append(f"Δ = {state.params['delta']:.3f} {units}")
    errors = window._format_step_errors(state)
    if errors:
        details.append(errors)
    window.step_info.set("\n".join(details))
    window._scale_figure_fonts(window.fig)
